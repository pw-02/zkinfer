#!/usr/bin/env python3
"""Manual cross-host smoke-test launcher. Run each role in its own terminal."""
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


def submit(cfg, timeout):
    client = ZKInferenceClient(target=f"{cfg.coordinator.host}:{cfg.coordinator.port}")
    workload = load_workload_cfg(cfg.suite.workloads[0])
    request_id = submit_workload(client, cfg, workload)
    print(f"Submitted request: {request_id}", flush=True)
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        status = client.get_request_status(request_id)
        snapshot = (status.status, status.completed_jobs, status.total_jobs,
                    status.in_progress_jobs, status.failed_jobs)
        if snapshot != previous:
            print(f"Request {request_id} | {snapshot[0]} | completed={snapshot[1]}/{snapshot[2]} "
                  f"| running={snapshot[3]} | failed={snapshot[4]}", flush=True)
            previous = snapshot
        if status.status == "completed":
            return
        if status.status in ("failed", "unknown"):
            raise RuntimeError(f"Request {request_id} {status.status}: {status.message}")
        time.sleep(float(cfg.launch.poll_completion_interval_sec))
    raise TimeoutError(f"Request {request_id} still running; inspect coordinator before stopping workers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("coordinator", "worker", "submit", "collect"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--node")
    parser.add_argument("--workload")
    parser.add_argument("--timeout", type=float, default=3600, help="Submission polling limit in seconds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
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
