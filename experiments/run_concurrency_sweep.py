#!/usr/bin/env python3
"""Sequential cold-to-warm distributed request-concurrency sweep."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import uuid

from omegaconf import OmegaConf

from experiments.scripts.distributed_config import DEFAULT_TOPOLOGY, load_distributed_config
from experiments.scripts.launcher_config import DEFAULT_CONFIG, load_config, make_run_name


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def append_summary(path, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--topology", default=DEFAULT_TOPOLOGY)
    parser.add_argument("--workload")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--warm-repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=21600,
                        help="Per-run submission polling timeout in seconds (default: 6 hours)")
    parser.add_argument("--warm-only", action="store_true",
                        help="Skip initial run and use the existing configured cache")
    parser.add_argument("--fresh-cache", action="store_true", help="Use a new isolated cache and force an initial run")
    parser.add_argument("--dry-run", action="store_true", help="Inspect cache and print plan without launching experiments")
    args = parser.parse_args()
    if (any(n < 1 for n in args.concurrency)
            or len(set(args.concurrency)) != len(args.concurrency)
            or args.warm_repeats < 1 or args.timeout <= 0):
        parser.error("Concurrency values must be distinct positive integers; repeats and timeout must be positive")

    user, _ = load_config(args.config, workload=args.workload)
    if not user.cache.circuits or not user.cache.keys:
        parser.error("Both circuit and key caches must be enabled")
    sweep_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    sweep_dir = Path("experiments/sweeps") / sweep_id
    # Reuse the configured shared cache by default; isolate only on explicit request.
    if args.fresh_cache:
        user.cache.path = str(user.cache.path).rstrip("/") + "/sweeps/" + sweep_id
    if args.warm_only and args.fresh_cache:
        parser.error("--warm-only and --fresh-cache cannot be combined")
    _, runtime, _, _ = load_distributed_config(args.config, args.topology,
        run_id=sweep_id, workload=args.workload, role="run")
    if args.fresh_cache:
        runtime.cache.path = user.cache.path
    if args.warm_only:
        initial = False
    elif args.fresh_cache:
        initial = True
    else:
        from experiments.scripts.sweep_cache_check import inspect_cache
        ready, total = inspect_cache(runtime)
        print(f"Compatible S3 cache bundles: {ready}/{total}", flush=True)
        initial = ready != total
        print("Initial R1 required (missing bundles)" if initial else
              "Cache complete: skipping initial R1", flush=True)
    plan = ([("initial", 1, 1)] if initial else [])
    plan += [("warm", n, rep) for n in args.concurrency
             for rep in range(1, args.warm_repeats + 1)]
    print(f"Sweep: {sweep_id} | workload: {user.workload}", flush=True)
    print(f"Shared cache path: {user.cache.path}", flush=True)
    print("Run order: " + ", ".join(f"{phase}:R{n}:rep{rep}" for phase, n, rep in plan), flush=True)
    if args.dry_run:
        return

    sweep_dir.mkdir(parents=True, exist_ok=False)
    topology_path = sweep_dir / "topology.yaml"
    OmegaConf.save(OmegaConf.load(args.topology), topology_path, resolve=True)
    OmegaConf.save(user, sweep_dir / "base.yaml", resolve=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (sweep_dir / "git_commit.txt").write_text(commit + "\n")
    summary = sweep_dir / "summary.csv"
    for index, (phase, n, rep) in enumerate(plan, start=1):
        if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != commit:
            raise RuntimeError("Git HEAD changed during the sweep")
        cfg = OmegaConf.create(OmegaConf.to_container(user, resolve=True))
        cfg.requests.concurrency = n
        cfg.experiment = {"sweep_id": sweep_id, "cache_phase": phase, "repetition": rep}
        run_id = make_run_name(cfg)
        path = sweep_dir / f"{index:02d}_{phase}_r{n}_rep{rep}.yaml"
        OmegaConf.save(cfg, path, resolve=True)
        # Validate the effective topology and launcher configuration before starting.
        _, runtime, _, _ = load_distributed_config(path, topology_path, run_id=run_id, role="run")
        root = Path(runtime.paths.runs_dir)
        print(f"\n=== [{index}/{len(plan)}] {phase} R{n} rep {rep}: {run_id} ===", flush=True)
        result = subprocess.run([sys.executable, "-u", "-m", "experiments.run_distributed_exp",
                                 "--config", str(path), "--topology", str(topology_path),
                                 "--run-id", run_id, "--timeout", str(args.timeout)])
        row = {"sweep_id": sweep_id, "cache_phase": phase, "concurrency": n,
               "repetition": rep, "run_id": run_id, "status": "failed",
               "completed_requests": "", "jobs": "", "key_hits": "", "circuit_hits": "",
               "makespan_s": "", "throughput_req_min": "", "mean_latency_s": "", "p95_latency_s": ""}
        try:
            if result.returncode:
                raise RuntimeError(f"Launcher exited with code {result.returncode}")
            burst, = read_csv(root / "burst_report.csv")
            row.update(completed_requests=burst["completed_requests"],
                       makespan_s=burst["proof_delivery_makespan(s)"],
                       throughput_req_min=burst["throughput(requests/min)"],
                       mean_latency_s=burst["mean_proof_delivery_latency(s)"],
                       p95_latency_s=burst["p95_proof_delivery_latency(s)"])
            if burst["burst_status"] != "completed" or int(burst["completed_requests"]) != n:
                raise RuntimeError("Incomplete burst")
            reports = sorted((root / "requests").glob("*/reports/cache_report.csv"))
            if len(reports) != n:
                raise RuntimeError("Missing cache reports")
            jobs = []
            for report in reports:
                cache_rows = read_csv(report)
                request, = read_csv(report.parent / "request_report.csv")
                if not cache_rows or len(cache_rows) != int(request["num_proof_jobs"]):
                    raise RuntimeError(f"Incomplete cache report: {report}")
                jobs.extend(cache_rows)
            def hit(job, kind):
                return any(job[f"{kind}_{where}_hit"].lower() == "true" for where in ("local", "remote"))
            row.update(jobs=len(jobs), key_hits=sum(hit(j, "key") for j in jobs),
                       circuit_hits=sum(hit(j, "circuit") for j in jobs))
            if phase == "warm" and (row["key_hits"] != len(jobs) or row["circuit_hits"] != len(jobs)):
                row["status"] = "cache_miss"
                raise RuntimeError("Warm cache misses detected; inspect reports before continuing")
            row["status"] = "completed"
        finally:
            append_summary(summary, row)
            print(f"Summary: {summary}", flush=True)
        print(f"Completed: {row['completed_requests']} requests, "
              f"key hits {row['key_hits']}/{row['jobs']}", flush=True)
    print(f"Sweep completed: {summary}", flush=True)


if __name__ == "__main__":
    main()
