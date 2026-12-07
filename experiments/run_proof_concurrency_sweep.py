#!/usr/bin/env python3
"""Controlled local proof-concurrency sweep; profile first with identical settings."""
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from omegaconf import OmegaConf
from experiments.scripts.launcher_config import load_config, make_run_name

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/config/config.yaml")
    p.add_argument("--workloads", nargs="+", default=["nano_gpt_2_layers_32_embd", "resnet20_cifar100"])
    p.add_argument("--requests", type=int, default=8)
    p.add_argument("--caps", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cpu-budget", type=int, default=64)
    p.add_argument("--memory-reserve-gib", type=float, required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=float, default=21600)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if min(a.requests, a.threads, a.cpu_budget, a.repeats, *a.caps) < 1 or a.timeout <= 0:
        p.error("Positive settings required")
    if max(a.caps) * a.threads > a.cpu_budget:
        p.error("Fixed concurrency exceeds CPU budget")
    if a.memory_reserve_gib < 8:
        p.error("Reserve at least 8 GiB")
    root = Path("experiments/sweeps") / datetime.now().strftime("proof_concurrency_%Y%m%d_%H%M%S_%f")
    plan = []
    for workload in a.workloads:
        base, _ = load_config(a.config, workload=workload)
        if not (base.cache.keys and base.cache.circuits):
            p.error("Precomputed key and circuit caches required")
        for cap in [*a.caps, None]:
            for rep in range(1, a.repeats + 1):
                cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
                cfg.requests.concurrency = a.requests
                cfg.partitioning.enabled = True
                cfg.partitioning.size = 1
                cfg.preparation.dispatch = "batch"
                cfg.preparation.max_pending = max(a.requests, cfg.preparation.max_pending)
                cfg.scheduling.policy = "peak_lpt"
                cfg.scheduling.max_jobs_per_prover = cap
                cfg.scheduling.memory_admission = "whole_job" if cap is None else "disabled"
                cfg.scheduling.memory_reserve_gib = a.memory_reserve_gib
                cfg.resources.prover_threads = a.threads
                cfg.resources.prover_cpu_budget = a.cpu_budget
                cfg.resource_model.use_history = True
                cfg.resource_model.update_history = False
                cfg.profiling.sampling_interval_sec = 0.1
                label = "dynamic" if cap is None else f"fixed_{cap}"
                plan.append((workload, label, rep, cfg))
    for workload, label, rep, cfg in plan:
        print(workload, label, rep, "requests", a.requests, flush=True)
    if a.dry_run:
        return
    root.mkdir(parents=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (root / "git_commit.txt").write_text(commit + "\n")
    for index, (workload, label, rep, cfg) in enumerate(plan):
        if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != commit:
            raise RuntimeError("Git HEAD changed during sweep")
        path = root / f"{index:03d}_{workload}_{label}_{rep}.yaml"
        OmegaConf.save(cfg, path, resolve=True)
        log = path.with_suffix(".log")
        run_dir = None
        with log.open("w") as f:
            proc = subprocess.Popen([sys.executable, "-u", "-m", "experiments.run_local_exp",
                                     "--config", str(path), "--timeout", str(a.timeout)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                f.write(line)
                f.flush()
                print(line, end="", flush=True)
                if line.startswith("Run directory: "):
                    run_dir = Path(line.strip().split(": ", 1)[1])
            code = proc.wait()
        row = {"workload": workload, "policy": label, "repetition": rep,
               "run_dir": str(run_dir or ""), "exit_code": code,
               "status": "failed", "mean_latency_s": "", "throughput_req_h": ""}
        if run_dir and (run_dir / "burst_report.csv").is_file():
            with (run_dir / "burst_report.csv").open() as f:
                report = next(csv.DictReader(f))
            if code == 0 and report["burst_status"] == "completed":
                row.update(status="completed", mean_latency_s=report["mean_proof_delivery_latency(s)"],
                           throughput_req_h=60 * float(report["throughput(requests/min)"]))
        with (root / "summary.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if row["status"] != "completed":
            raise RuntimeError(f"Failed configuration; inspect {log} before continuing")
    print(f"Summary: {root / 'summary.csv'}")

if __name__ == "__main__":
    main()
