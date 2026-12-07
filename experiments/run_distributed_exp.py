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
    """Submit one finite burst; do not wait for completion between submissions."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    count = int(cfg.requests.concurrency)
    mix = cfg.requests.get("mix")
    workloads = ([load_workload_cfg(name) for name, n in mix.items() for _ in range(n)]
                 if mix else [load_workload_cfg(cfg.suite.workloads[0])] * count)
    target = f"{cfg.coordinator.host}:{cfg.coordinator.port}"
    deadline = time.monotonic() + timeout

    def submit_one(workload):
        client = ZKInferenceClient(target=target, rpc_timeout=min(30, timeout))
        return submit_workload(client, cfg, workload)

    requests = []
    errors = []
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(submit_one, workload) for workload in workloads]
        for future in as_completed(futures):
            try:
                request_id = future.result()
            except Exception as exc:
                errors.append(str(exc))
                continue
            requests.append(request_id)
            if on_submitted:
                on_submitted(request_id)
            print(f"Submitted request: {request_id}", flush=True)
    if errors:
        print(f"Submission failures: {len(errors)}/{count}: {'; '.join(errors)}", flush=True)

    client = ZKInferenceClient(target=target, rpc_timeout=min(10, timeout))
    pending = set(requests)
    previous = {}
    outcomes = {}
    while pending:
        if time.monotonic() >= deadline:
            raise TimeoutError("Requests still running: " + ", ".join(sorted(pending)))
        if group is not None:
            group.raise_if_any_failed()
            for process in group.processes:
                if process.returncode() is not None:
                    raise RuntimeError(f"{process.name} exited before request completion")
        for request_id in sorted(pending):
            status = client.get_request_status(request_id)
            snapshot = (status.status, status.completed_jobs, status.total_jobs,
                        status.in_progress_jobs, status.failed_jobs)
            if snapshot != previous.get(request_id):
                print(f"Request {request_id} | {snapshot[0]} | completed={snapshot[1]}/{snapshot[2]} "
                      f"| running={snapshot[3]} | failed={snapshot[4]}", flush=True)
                previous[request_id] = snapshot
            if status.status in ("completed", "failed", "cancelled", "unknown"):
                outcomes[request_id] = status.status
                pending.remove(request_id)
        if pending:
            time.sleep(min(float(cfg.launch.poll_completion_interval_sec),
                           max(0, deadline - time.monotonic())))
    return outcomes, errors


def merge_worker_reports(root, workers, request_id):
    """Use accepted node IDs for canonical artifacts; preserve raw worker trees."""
    import csv
    import shutil
    request = root / "requests" / request_id
    with (request / "reports" / "job_report.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["job_status"].upper() != "COMPLETED":
            continue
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
    outcomes = {}
    errors = []
    clean = True
    collected = {}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (root / "git_commit.txt").write_text(commit + "\\n")
    try:
        from zkinfer.storage.shared_srs import sync_srs
        sync_srs(cfg.storage.s3_bucket, cfg.verification.srs_dir)
        for name, host in nodes.items():
            worker = RemoteWorker(name, host, topology.get("ssh", {}), root, args.run_id,
                                  args.config, args.topology, args.workload, logger, active_log)
            workers.append(worker)
            worker.check(commit)
            worker.stage()
            logger.info("Checking shared SRS on %s", name)
            command = f"cd {shlex.quote(worker.repo)} && " + shlex.join([
                worker.python, "-m", "zkinfer.storage.shared_srs", "sync",
                str(cfg.storage.s3_bucket), str(cfg.verification.srs_dir),
            ])
            subprocess.run(worker.ssh_command(command), check=True)
        env = make_env(cfg)
        env["ZKINFER_SHARED_SRS"] = "1"
        group.add(ManagedProcess("coordinator", coordinator_command(cfg), env, logger, active_log))
        wait_for_port("127.0.0.1", cfg.coordinator.port, 30, group)
        for worker in workers:
            started.append(worker)
            group.add(worker)
        from experiments.scripts.worker_readiness import wait_for_workers
        wait_for_workers(cfg.coordinator.state_db_path, nodes, group, logger,
                         timeout=args.worker_ready_timeout)
        client_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        client_cfg.coordinator.host = "127.0.0.1"
        outcomes, errors = submit(client_cfg, args.timeout, group, requests.append)
        # Terminal status can precede final report writes.
        deadline = time.monotonic() + 60
        required = ("request_report.csv", "job_report.csv", "cache_report.csv", "transfer_overhead_report.csv")
        while time.monotonic() < deadline:
            group.raise_if_any_failed()
            completed = [rid for rid, status in outcomes.items() if status == "completed"]
            if all((root / "requests" / rid / "reports" / name).is_file()
                   and (root / "requests" / rid / "reports" / name).stat().st_size
                   for rid in completed for name in required):
                break
            time.sleep(.5)
        else:
            raise TimeoutError("Final coordinator reports missing")
        success = not errors and all(status == "completed" for status in outcomes.values())
        if not success:
            logger.warning("Burst incomplete | outcomes=%s | submission errors=%s", outcomes, errors)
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
            if clean and outcomes:
                for request_id, status in outcomes.items():
                    if status == "completed":
                        merge_worker_reports(root, collected, request_id)
                if any(status == "completed" for status in outcomes.values()):
                    collect(root)
            if outcomes or errors:
                from experiments.scripts.burst_report import write_burst_report
                write_burst_report(root, cfg, outcomes, errors, len(nodes))
            if success and clean:
                cleanup_request_store(cfg, logger, requests)
                logger.info("Distributed experiment completed: %s", root)
            else:
                logger.warning("Retaining diagnostic S3 and local storage: %s", root)
        finally:
            active_log.close()
    if not clean:
        raise RuntimeError("Distributed shutdown or report retrieval failed")
    if not success:
        raise RuntimeError("Distributed burst did not complete successfully; inspect retained reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", nargs="?", default="run", choices=("run", "coordinator", "worker", "submit", "collect"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--run-id")
    parser.add_argument("--node")
    parser.add_argument("--workload")
    parser.add_argument("--timeout", type=float, default=3600, help="Submission polling limit in seconds")
    parser.add_argument("--worker-ready-timeout", type=float, default=120,
                        help="Seconds to wait for every worker to poll the coordinator")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0 or args.worker_ready_timeout <= 0:
        parser.error("Timeouts must be positive")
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
        from zkinfer.storage.shared_srs import sync_srs
        sync_srs(cfg.storage.s3_bucket, cfg.verification.srs_dir)
        env = make_env(cfg)
        env["ZKINFER_SHARED_SRS"] = "1"
        os.execvpe(command[0], command, env)

    if args.role == "submit":
        logging.basicConfig(level=logging.INFO)
        outcomes, errors = submit(cfg, args.timeout)
        if errors or any(status != "completed" for status in outcomes.values()):
            raise RuntimeError("Burst did not complete successfully")
    elif args.role == "collect":
        from zkinfer.profiling.collect_reports import collect
        for report, count in collect(root):
            print(f"{report}: {count} phase occurrences")
        # Retain S3 request artifacts until the operator confirms all reports
        # have been copied. Never delete reusable cache data here.


if __name__ == "__main__":
    main()
