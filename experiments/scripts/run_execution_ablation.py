#!/usr/bin/env python3
"""Run matched batch/streaming trials locally with S3 storage.
Run from repository root. Warm-up runs are excluded from measured results.
"""
import argparse
import csv
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from omegaconf import OmegaConf

MODELS = {
    "GPT": "nano_gpt_2_layers_32_embd",
    "ResNet": "resnet20_cifar100",
    "MobileNet": "mobilenetv1_cifar10",
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=["GPT", "ResNet"])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--prover-threads", type=int, default=None)
    p.add_argument("--coordinator-threads", type=int, default=None)
    p.add_argument("--skip-warmup", action="store_true",
                   help="Use only if compatible circuit and key caches are already warm")
    a = p.parse_args()
    if any(v is not None and v < 1 for v in (a.repeats, a.jobs, a.prover_threads, a.coordinator_threads)):
        p.error("counts must be positive")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    budget = a.jobs * a.prover_threads if a.prover_threads is not None else None
    if available and budget is not None and a.coordinator_threads is not None and budget + a.coordinator_threads > available:
        p.error(f"Requested {budget + a.coordinator_threads} threads, only {available} available")
    base = OmegaConf.load("experiments/config/ablations/execution.yaml")
    base.scheduling.max_jobs_per_prover = a.jobs
    base.resources.prover_threads = a.prover_threads
    base.resources.coordinator_threads = a.coordinator_threads
    base.resources.prover_cpu_budget = budget
    sweep = "execution_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out = Path("experiments/config/ablations") / sweep
    out.mkdir(parents=True)
    fields = ["model", "dispatch", "repetition", "run", "proof_jobs",
              "first_job_ready_s", "all_jobs_ready_s", "preparation_overlap_s",
              "proof_delivery_latency_s", "verification_s"]
    def trial(model, mode, rep, warmup=False):
        cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        cfg.workload = MODELS[model]
        cfg.preparation.dispatch = mode
        cfg.experiment = {"sweep_id": sweep, "cache_phase": "initial" if warmup else "warm",
                          "repetition": 1 if warmup else rep}
        path = out / f"{model}_{mode}_{'warmup' if warmup else rep}.yaml"
        OmegaConf.save(cfg, path)
        print(f"Running {path}", flush=True)
        before = set(Path("experiments/runs").iterdir()) if Path("experiments/runs").exists() else set()
        subprocess.run([sys.executable, "-m", "experiments.run_local_exp",
                        "--config", str(path)], check=True)
        candidates = []
        for run in set(Path("experiments/runs").iterdir()) - before:
            if not (run / "config.yaml").is_file():
                continue
            rc = OmegaConf.load(run / "config.yaml")
            if (OmegaConf.select(rc, "experiment.sweep_id") == sweep
                and rc.workload == MODELS[model]
                and rc.preparation.dispatch == mode):
                candidates.append(run)
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one new run, found {candidates}")
        run = candidates[0]
        if warmup:
            return
        with (run / "burst_report.csv").open() as f:
            burst = list(csv.DictReader(f))
        if len(burst) != 1 or burst[0]["burst_status"] != "completed" or int(burst[0]["completed_requests"]) != 1:
            raise RuntimeError(f"Incomplete burst: {run}")
        reports = list(run.glob("requests/*/reports/request_report.csv"))
        if len(reports) != 1:
            raise RuntimeError(f"Expected one request report: {run}")
        with reports[0].open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 1 or rows[0]["request_status"] != "COMPLETED":
            raise RuntimeError(f"Incomplete request: {run}")
        r = rows[0]
        result = dict(model=model, dispatch=mode, repetition=rep, run=run.name,
                      proof_jobs=r["num_proof_jobs"],
                      first_job_ready_s=r["first_job_ready_time(s)"],
                      all_jobs_ready_s=r["all_jobs_ready_time(s)"],
                      preparation_overlap_s=r["preparation_overlap_time(s)"],
                      proof_delivery_latency_s=burst[0]["mean_proof_delivery_latency(s)"],
                      verification_s=r["verification_time(s)"])
        with (out / "results.csv").open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(result)
        print(result, flush=True)
    with (out / "results.csv").open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    print(f"Results: {out / 'results.csv'}", flush=True)
    for model in a.models:
        if not a.skip_warmup:
            trial(model, "batch", 1, warmup=True)
        for rep in range(1, a.repeats + 1):
            for mode in (["batch", "streaming"] if rep % 2 else ["streaming", "batch"]):
                trial(model, mode, rep)
    print(f"Completed: {out / 'results.csv'}", flush=True)

if __name__ == "__main__":
    main()
