#!/usr/bin/env python3
"""Run experiments on existing EC2 hosts over SSH, or launch roles manually."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shlex
import sys
import time

from omegaconf import OmegaConf

from experiments.scripts.distributed_config import DEFAULT_TOPOLOGY, load_distributed_config
from experiments.scripts.launcher_config import DEFAULT_CONFIG
from experiments.run_local_exp import (
    coordinator_command, node_command, make_env, load_workload_cfg, submit_workload,
)
from zkinfer.client.api import ZKInferenceClient


def submit(cfg, timeout, group=None, on_submitted=None):
    client = ZKInferenceClient(target=f"{cfg.coordinator.host}:{cfg.coordinator.port}")
    workload = load_workload_cfg(cfg.suite.workloads[0])
    request_id = submit_workload(client, cfg, workload)
    print(f"Submitted request: {request_id}", flush=True)
    if on_submitted:
        on_submitted(request_id)
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        if group is not None:
            group.raise_if_any_failed()
            for process in group.processes:
                if process.returncode() is not None:
                    raise RuntimeError(f"{process.name} exited before request completion")
        status = client.get_request_status(request_id)
        snapshot = (status.status, status.completed_jobs, status.total_jobs,
                    status.in_progress_jobs, status.failed_jobs)
        if snapshot != previous:
            print(f"Request {request_id} | {snapshot[0]} | completed={snapshot[1]}/{snapshot[2]} "
                  f"| running={snapshot[3]} | failed={snapshot[4]}", flush=True)
            previous = snapshot
        if status.status == "completed":
            return request_id
        if status.status in ("failed", "unknown"):
            raise RuntimeError(f"Request {request_id} {status.status}: {status.message}")
        time.sleep(float(cfg.launch.poll_completion_interval_sec))
    raise TimeoutError(f"Request {request_id} still running; inspect coordinator before stopping workers")


def merge_worker_reports(root, workers, request_id):
    """Use accepted node IDs for canonical artifacts; preserve raw worker trees."""
    import csv
    import shutil
    request = root / "requests" / request_id
    with (request / "reports" / "job_report.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        node, job = row["node_id"], row["job_id"]
        if node not in workers:
            raise ValueError(f"Unexpected node in job report: {node}")
        from experiments.scripts.distributed_config import valid_component
        valid_component(job, "job ID")
        source = workers[node] / "requests" / request_id / "artifacts" / "jobs" / job
        if not source.is_dir():
            raise FileNotFoundError(source)
        destination = request / "artifacts" / "jobs" / job
        shutil.copytree(source, destination)
    # Failed attempts are keyed by unique lease ID across hosts.
    for worker in workers.values():
        failed = worker / "requests" / request_id / "artifacts" / "failed_attempts"
        if failed.is_dir():
            for attempt in failed.glob("*/*"):
                if attempt.is_dir():
                    shutil.copytree(attempt, request / "artifacts" / "failed_attempts" / attempt.parent.name / attempt.name)


def run_automatic(args, user, cfg, topology, nodes):
    import subprocess
    from experiments.run_local_exp import (ActiveRunLog, ManagedProcess, ProcessGroup,
        setup_logger, wait_for_port, cleanup_request_store)
    from experiments.scripts.remote_worker import RemoteWorker
    from zkinfer.profiling.collect_reports import collect
    root = Path(cfg.paths.runs_dir)
    root.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(OmegaConf.merge(cfg, {"deployment": topology}), root / "config.yaml", resolve=True)
    active_log = ActiveRunLog()
    active_log.set_path(root / "logs" / "run.log")
    logger = setup_logger(active_log)
    group = ProcessGroup(logger)
    workers = []
    started = []
    requests = []
    success = False
    clean = True
    collected = {}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (root / "git_commit.txt").write_text(commit + "\\n")
    try:
        for name, host in nodes.items():
            worker = RemoteWorker(name, host, topology.get("ssh", {}), root, args.run_id,
                                  args.config, args.topology, args.workload, logger, active_log)
            workers.append(worker)
            worker.check(commit)
            worker.stage()
        group.add(ManagedProcess("coordinator", coordinator_command(cfg), make_env(cfg), logger, active_log))
        wait_for_port("127.0.0.1", cfg.coordinator.port, 30, group)
        for worker in workers:
            started.append(worker)
            group.add(worker)
        # Check worker-to-coordinator TCP connectivity before submission.
        # The workers then register through their ordinary polling/heartbeat RPCs.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            group.raise_if_any_failed()
            if all(w.returncode() is None for w in workers):
                # gRPC health is checked remotely before submission below.
                ready = True
                for worker in workers:
                    check = "import socket; socket.create_connection((" + repr(str(topology.coordinator.host)) + "," + str(cfg.coordinator.port) + "),5).close()"
                    try:
                        subprocess.run(worker.ssh_command(shlex.join([worker.python, "-c", check])),
                                       check=True, timeout=15)
                    except (subprocess.SubprocessError, OSError):
                        ready = False
                        break
                if ready:
                    break
            time.sleep(1)
        else:
            raise TimeoutError("Workers cannot reach coordinator")
        client_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        client_cfg.coordinator.host = "127.0.0.1"
        submit(client_cfg, args.timeout, group, requests.append)
        # Terminal status can precede final report writes.
        deadline = time.monotonic() + 60
        required = ("request_report.csv", "job_report.csv", "cache_report.csv", "transfer_overhead_report.csv")
        while time.monotonic() < deadline:
            group.raise_if_any_failed()
            reports = root / "requests" / requests[0] / "reports"
            if all((reports / name).is_file() and (reports / name).stat().st_size for name in required):
                break
            time.sleep(.5)
        else:
            raise TimeoutError("Final coordinator reports missing")
        success = True
    finally:
        try:
            # Stop workers before coordinator; collect even after failed runs.
            clean = group.stop_all()
            for worker in started:
                try:
                    collected[worker.name] = worker.collect()
                except Exception:
                    logger.exception("Cannot retrieve worker %s reports", worker.name)
                    clean = False
            if success and clean:
                for request_id in requests:
                    merge_worker_reports(root, collected, request_id)
                collect(root)
                cleanup_request_store(cfg, logger, requests)
                logger.info("Distributed experiment completed: %s", root)
            else:
                logger.warning("Retaining diagnostic S3 and local storage: %s", root)
        finally:
            active_log.close()
    if not clean:
        raise RuntimeError("Distributed shutdown or report retrieval failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", nargs="?", default="run", choices=("run", "coordinator", "worker", "submit", "collect"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--run-id")
    parser.add_argument("--node")
    parser.add_argument("--workload")
    parser.add_argument("--timeout", type=float, default=3600, help="Submission polling limit in seconds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.run_id is None:
        if args.role != "run":
            parser.error("--run-id is required for manual roles")
        from experiments.scripts.launcher_config import load_config, make_run_name
        user, _ = load_config(args.config, workload=args.workload)
        args.run_id = make_run_name(user)
    user, cfg, topology, nodes = load_distributed_config(
        args.config, args.topology, run_id=args.run_id, workload=args.workload,
        role=args.role, node_id=args.node,
    )
    root = Path(cfg.paths.runs_dir)
    command = coordinator_command(cfg) if args.role == "coordinator" else node_command(cfg) if args.role == "worker" else None
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        if command:
            print(shlex.join(command))
        return

    if args.role == "run":
        run_automatic(args, user, cfg, topology, nodes)
        return

    if args.role in ("coordinator", "worker"):
        root.mkdir(parents=True, exist_ok=True)
        snapshot = root / ("config.yaml" if args.role == "coordinator" else f"config_{args.node}.yaml")
        payload = OmegaConf.merge(cfg, {"deployment": topology})
        # Do not silently overwrite a prior experiment's configuration.
        with snapshot.open("x", encoding="utf-8") as stream:
            OmegaConf.save(payload, stream, resolve=True)
        print(f"Run directory: {root}", flush=True)
        os.execvpe(command[0], command, make_env(cfg))

    if args.role == "submit":
        logging.basicConfig(level=logging.INFO)
        submit(cfg, args.timeout)
    elif args.role == "collect":
        from zkinfer.profiling.collect_reports import collect
        for report, count in collect(root):
            print(f"{report}: {count} phase occurrences")
        # Retain S3 request artifacts until the operator confirms all reports
        # have been copied. Never delete reusable cache data here.


if __name__ == "__main__":
    main()
