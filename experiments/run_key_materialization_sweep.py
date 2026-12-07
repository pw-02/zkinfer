#!/usr/bin/env python3
"""Standalone PK acquisition benchmark. No inference or proof in timed trials."""
import argparse
import csv
import json
import os
import random
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

MODES = ("full", "reduced", "compact")


def worker(args):
    import ezkl
    from zkinfer.profiling.key_metrics import summarize_key_metrics
    from zkinfer.profiling.pk_page_cache import prepare_pk_page_cache
    cfg = OmegaConf.load(args.config)
    root = Path(cfg.key_dir).resolve()
    pk = root / args.mode / "pk.key"
    model = str(Path(cfg.compiled_circuit).resolve())
    if args.worker == "prepare":
        pk.parent.mkdir(parents=True, exist_ok=True)
        temp = pk.with_suffix(".tmp")
        if not ezkl.setup(model, str(pk.parent / "vk.key"), str(temp),
                          str(Path(cfg.srs).resolve()), cfg.get("witness"), False):
            raise RuntimeError("EZKL setup failed")
        temp.replace(pk)
        return
    if not hasattr(ezkl, "benchmark_load_pk"):
        raise RuntimeError("Rebuild EZKL with benchmark_load_pk binding")
    trial = Path(args.trial).resolve()
    transfer = 0.0
    if args.backend == "s3":
        import boto3
        pk = trial / "pk.key"
        client = boto3.client("s3")
        from boto3.s3.transfer import TransferConfig
        limit = cfg.get("bandwidth_mib_s")
        options = dict(max_concurrency=10, preferred_transfer_client="classic")
        if limit is not None:
            options["max_bandwidth"] = int(limit * 2**20)
        start = time.perf_counter()
        client.download_file(cfg.s3_bucket, f"{cfg.s3_prefix.rstrip('/')}/{args.mode}/pk.key",
                             str(pk), Config=TransferConfig(**options))
        transfer = time.perf_counter() - start
    try:
        size = pk.stat().st_size
        page = prepare_pk_page_cache(pk, evict=bool(cfg.evict_page_cache))
        elapsed = ezkl.benchmark_load_pk(model, str(pk))
        metrics = summarize_key_metrics(trial / "halo2_key_metrics.csv")
        if metrics.get("pk_representation") != args.mode or metrics.get("pk_materialization_count") != 1:
            raise RuntimeError(f"Unexpected native key metrics: {metrics}")
        for k in ("pk_deserialization_time(s)", "pk_reconstruction_time(s)", "pk_materialization_time(s)"):
            if k not in metrics:
                raise RuntimeError(f"Missing metric {k}")
        row = dict(representation=args.mode, backend=args.backend, repetition=args.rep,
                   bandwidth_mib_s=cfg.get("bandwidth_mib_s"),
                   size_bytes=size, size_gib=size/2**30, transfer_s=transfer,
                   deserialize_s=metrics["pk_deserialization_time(s)"],
                   reconstruct_s=metrics["pk_reconstruction_time(s)"],
                   materialize_s=elapsed, acquisition_s=transfer+elapsed,
                   download_gib_s=size/2**30/transfer if transfer else None,
                   peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                   threads=int(cfg.threads), **page)
        (trial / "result.json").write_text(json.dumps(row, indent=2))
    finally:
        if args.backend == "s3":
            pk.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/config/key_materialization.yaml")
    p.add_argument("--prepare", action="store_true", help="Generate each representation before trials")
    p.add_argument("--upload", action="store_true", help="Upload prepared keys before trials")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--worker", choices=["prepare", "measure"], help=argparse.SUPPRESS)
    p.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    p.add_argument("--backend", help=argparse.SUPPRESS)
    p.add_argument("--trial", help=argparse.SUPPRESS)
    p.add_argument("--rep", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a)
        return
    cfg = OmegaConf.load(a.config)
    if int(cfg.threads) < 1 or int(cfg.repeats) < 1:
        p.error("Positive threads and repeats required")
    for key in ("compiled_circuit", "srs"):
        if not Path(cfg[key]).is_file():
            p.error(f"Missing {key}: {cfg[key]}")
    if not set(cfg.backends) <= {"filesystem", "s3"}:
        p.error("Unsupported backend")
    if (a.upload or "s3" in cfg.backends) and (not cfg.s3_bucket or not cfg.s3_prefix.strip("/")):
        p.error("Set a dedicated S3 bucket/prefix")
    import ezkl
    if not hasattr(ezkl, "benchmark_load_pk"):
        p.error("Installed EZKL lacks benchmark_load_pk; rebuild first")
    root = Path(cfg.key_dir).resolve()
    out = Path("experiments/runs") / ("pk_acquisition_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    OmegaConf.save(cfg, out / "config.yaml")
    (out / "git_commit.txt").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    def launch(mode, stage, trial, extra=()):
        trial.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, RAYON_NUM_THREADS=str(cfg.threads), EZKL_PK_REPRESENTATION=mode,
                   ZKINFER_HALO2_KEY_METRICS_FILE=str((trial / "halo2_key_metrics.csv").resolve()),
                   EZKL_LOG_DIR=str(trial.resolve()))
        cmd = [sys.executable, "-u", "-m", "experiments.run_key_materialization_sweep",
               "--config", a.config, "--worker", stage, "--mode", mode, "--trial", str(trial), *extra]
        with (trial / "run.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    for mode in MODES:
        pk = root / mode / "pk.key"
        if a.prepare:
            if pk.exists():
                raise RuntimeError(f"Refusing to overwrite {pk}; choose a new key_dir")
            print(f"Preparing {mode}", flush=True)
            launch(mode, "prepare", out / ("prepare_" + mode))
        if a.upload:
            import boto3
            boto3.client("s3").upload_file(str(pk), cfg.s3_bucket,
                                         f"{cfg.s3_prefix.rstrip('/')}/{mode}/pk.key")
        if "filesystem" in cfg.backends and not pk.is_file():
            p.error(f"Missing {pk}; run with --prepare")
    if a.prepare_only:
        return
    plan = [(mode, backend, rep) for rep in range(1, int(cfg.repeats)+1)
            for mode in MODES for backend in cfg.backends]
    random.Random(int(cfg.seed)).shuffle(plan)
    rows = []
    for mode, backend, rep in plan:
        trial = out / f"{backend}_{mode}_{rep}"
        print(f"Measuring {trial.name}", flush=True)
        try:
            launch(mode, "measure", trial, ["--backend", backend, "--rep", str(rep)])
            row = json.loads((trial / "result.json").read_text())
            row["status"] = "completed"
        except subprocess.CalledProcessError as exc:
            row = dict(representation=mode, backend=backend, repetition=rep, status="failed", exit_code=exc.returncode)
        rows.append(row)
        fields = sorted(set().union(*(r.keys() for r in rows)))
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Summary: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
