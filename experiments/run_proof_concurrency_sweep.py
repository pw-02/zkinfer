#!/usr/bin/env python3
"""Profile compatible warm jobs, then compare fixed and dynamic concurrency."""
import argparse
import csv
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil
from omegaconf import OmegaConf
from experiments.scripts.launcher_config import load_config


def run_case(root, label, cfg, timeout):
    path = root / (label + ".yaml")
    OmegaConf.save(cfg, path, resolve=True)
    run_dir = None
    with path.with_suffix(".log").open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.run_local_exp",
             "--config", str(path), "--timeout", str(timeout)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
            if line.startswith("Run directory: "):
                run_dir = Path(line.strip().split(": ", 1)[1])
        code = proc.wait()
    if code or run_dir is None:
        raise RuntimeError(f"Failed {label}; inspect {path.with_suffix('.log')}")
    with (run_dir / "burst_report.csv").open() as f:
        report = next(csv.DictReader(f))
    if report["burst_status"] != "completed":
        raise RuntimeError(f"Incomplete burst: {run_dir}")
    return run_dir, report


def warm_peak(run_dir, expected_requests):
    reports = list((run_dir / "requests").glob("*/reports/job_report.csv"))
    if len(reports) != expected_requests:
        raise ValueError(f"Unexpected number of request reports in {run_dir}")
    peaks = []
    for path in reports:
        with path.open() as f:
            jobs = list(csv.DictReader(f))
        with path.with_name("cache_report.csv").open() as f:
            cache = {r["job_id"]: r for r in csv.DictReader(f)}
        if not jobs:
            raise ValueError(f"No jobs in {path}")
        for job in jobs:
            hit = cache[job["job_id"]]
            if (job["job_status"] != "COMPLETED"
                or hit["key_local_hit"].lower() != "true"
                or hit["circuit_local_hit"].lower() != "true"):
                raise ValueError(f"Not a successful warm job: {job['job_id']}")
            peak = float(job["max_process_memory(GB)"])
            if not math.isfinite(peak) or peak <= 0:
                raise ValueError(f"Invalid peak RSS: {job['job_id']}")
            peaks.append(peak)
    return max(peaks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/config/scheduling_eval.yaml")
    p.add_argument("--workloads", nargs="+", default=["nano_gpt_2_layers_32_embd", "resnet20_cifar100"])
    p.add_argument("--caps", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--profile-repeats", type=int, default=1)
    p.add_argument("--timeout", type=float, default=21600)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if min(a.repeats, a.profile_repeats, *a.caps) < 1 or a.timeout <= 0:
        p.error("Positive settings required")
    root = Path("experiments/sweeps") / datetime.now().strftime("proof_concurrency_%Y%m%d_%H%M%S_%f")
    configs = []
    for workload in a.workloads:
        base, _ = load_config(a.config, workload=workload)
        if base.storage.backend != "filesystem" or not (base.cache.keys and base.cache.circuits):
            p.error("Local filesystem and enabled caches required")
        budget = float(base.scheduling.memory_budget_gib)
        reserve = float(base.scheduling.memory_reserve_gib)
        if budget + reserve > psutil.virtual_memory().total / 1024**3:
            p.error("Memory budget plus reserve exceeds host capacity")
        if max(a.caps) * base.resources.prover_threads > base.resources.prover_cpu_budget:
            p.error("Fixed concurrency exceeds CPU budget")
        configs.append((workload, base, budget))
        print(f"{workload}: warm-up + {a.profile_repeats} profile runs; fixed {a.caps} and dynamic; {budget} GiB")
    if a.dry_run:
        return
    root.mkdir(parents=True)
    (root / "git_commit.txt").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    for workload, base, budget in configs:
        profile = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        profile.requests.concurrency = 1
        profile.scheduling.policy = "fifo"
        profile.scheduling.max_jobs_per_prover = 1
        profile.scheduling.memory_admission = "disabled"
        profile.scheduling.memory_budget_gib = None
        profile.resource_model.use_history = False
        profile.resource_model.update_history = False
        run_case(root, workload + "_warmup", profile, a.timeout)
        profile.resource_model.update_history = True
        peaks = []
        for rep in range(1, a.profile_repeats + 1):
            run_dir, _ = run_case(root, f"{workload}_profile_{rep}", profile, a.timeout)
            peaks.append(warm_peak(run_dir, 1))
        peak = max(peaks)
        print(f"{workload}: observed max RSS {peak:.3f} GiB", flush=True)
        if peak > budget:
            raise RuntimeError(f"{workload}: individual job exceeds memory budget")
        for cap in [*a.caps, None]:
            label = "dynamic" if cap is None else f"fixed_{cap}"
            for rep in range(1, a.repeats + 1):
                row = dict(workload=workload, policy=label, repetition=rep,
                           memory_budget_gib=budget, profiled_max_peak_gib=peak,
                           status="infeasible_profile_bound", run_dir="",
                           mean_latency_s="", throughput_req_h="")
                if cap is None or cap * peak <= budget:
                    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
                    cfg.scheduling.policy = "peak_lpt"
                    cfg.scheduling.max_jobs_per_prover = cap
                    cfg.scheduling.memory_admission = "whole_job" if cap is None else "disabled"
                    cfg.resource_model.use_history = True
                    cfg.resource_model.update_history = False
                    run_dir, report = run_case(root, f"{workload}_{label}_{rep}", cfg, a.timeout)
                    warm_peak(run_dir, int(cfg.requests.concurrency))
                    row.update(status="completed", run_dir=str(run_dir),
                               mean_latency_s=report["mean_proof_delivery_latency(s)"],
                               throughput_req_h=60 * float(report["throughput(requests/min)"]))
                with (root / "summary.csv").open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
    print(f"Summary: {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
