#!/usr/bin/env python3
"""Prepare partitioned circuits once and measure S3 PK loading without proving."""
import argparse
import asyncio
import csv
import hashlib
import json
import logging
import os
import random
import subprocess
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

MODES = ("full", "reduced", "compact")
MODELS = ("nano_gpt_2_layers_32_embd", "resnet20_cifar100", "mobilenetv1_cifar10", "vae_decoder")


def digest(path):
    from zkinfer.storage.shared_store import sha256_file
    return sha256_file(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/config/key_materialization_models.yaml")
    p.add_argument("--workload", choices=MODELS, required=True)
    p.add_argument("--repeats", type=int)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cfg = OmegaConf.load(a.config)
    repeats = a.repeats if a.repeats is not None else int(cfg.repeats)
    if repeats < 1 or int(cfg.threads) < 1:
        p.error("Positive threads and repetitions required")
    cfg.repeats = repeats
    # This evaluation measures native S3 performance, not a bandwidth sweep.
    cfg.bandwidths_mib_s = [None]
    base = Path(cfg.workspace).resolve() / a.workload
    prefix = cfg.s3_prefix.rstrip("/") + "/" + a.workload
    print(f"Model: {a.workload}; S3: s3://{cfg.s3_bucket}/{prefix}; unrestricted S3 loading; repeats: {repeats}", flush=True)
    if a.dry_run:
        return
    os.environ["RAYON_NUM_THREADS"] = str(cfg.threads)
    import ezkl
    import boto3
    from botocore.exceptions import ClientError
    if not hasattr(ezkl, "benchmark_load_pk"):
        p.error("Rebuild EZKL with benchmark_load_pk first")
    logging.basicConfig(level=logging.INFO)
    base.mkdir(parents=True, exist_ok=True)
    out = Path("experiments/runs") / ("pk_loading_" + a.workload + "_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    OmegaConf.save(cfg, out / "config.yaml")
    (out / "git_commit.txt").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    manifest_path = base / "circuits.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        from zkinfer.graph.onnx_splitter import split_onnx_model_with_inputs
        from zkinfer.backends.ezkl.preparation import prepare_partitions
        w = OmegaConf.load(Path("experiments/config/workload") / (a.workload + ".yaml"))
        partitions = split_onnx_model_with_inputs(
            model_path=w.onnx_file, input_data_path=w.input_file, split_mode="single",
            split_group_size=1, simplify_model=True,
            input_shapes=OmegaConf.to_container(w.input_shapes, resolve=True) if w.get("input_shapes") else None,
            model_name=a.workload, metrics={}, strict_boundaries=True)
        prepared = prepare_partitions(partitions, base / ("prepared_" + out.name),
                                      max_propagated_scale=0, allow_rescale=True)
        manifest = {}
        for name, part in prepared.items():
            identity = hashlib.sha256((digest(part.compiled_path) + digest(part.settings_path)).encode()).hexdigest()
            if identity not in manifest:
                manifest[identity] = dict(compiled_circuit=str(part.compiled_path.resolve()),
                                          settings=str(part.settings_path.resolve()),
                                          witness=str(part.witness_path.resolve()), partitions=[])
            manifest[identity]["partitions"].append(name)
        manifest_path.write_text(json.dumps(manifest, indent=2))
    if not manifest:
        raise RuntimeError("No prepared circuits")
    (out / "circuits.json").write_text(json.dumps(manifest, indent=2))
    client = boto3.client("s3")
    srs_root = Path(cfg.srs_dir).resolve()
    srs_root.mkdir(parents=True, exist_ok=True)
    def launch(identity, mode, stage, trial, extra_cfg, rep=0):
        trial.mkdir(parents=True, exist_ok=False)
        spec = manifest[identity]
        local = base / "keys" / identity
        settings = json.loads(Path(spec["settings"]).read_text())
        k = int(settings["run_args"]["logrows"])
        srs = srs_root / f"kzg{k}.srs"
        if stage == "prepare" and not srs.exists():
            async def download():
                await ezkl.get_srs(settings_path=spec["settings"], srs_path=str(srs))
            asyncio.run(download())
        child = dict(compiled_circuit=spec["compiled_circuit"], srs=str(srs),
                     witness=spec["witness"], key_dir=str(local), threads=int(cfg.threads),
                     s3_bucket=cfg.s3_bucket, s3_prefix=prefix + "/" + identity,
                     evict_page_cache=False, **extra_cfg)
        path = trial / "config.yaml"
        OmegaConf.save(OmegaConf.create(child), path)
        env = dict(os.environ, RAYON_NUM_THREADS=str(cfg.threads), EZKL_PK_REPRESENTATION=mode,
                   ZKINFER_HALO2_KEY_METRICS_FILE=str((trial / "halo2_key_metrics.csv").resolve()),
                   EZKL_LOG_DIR=str(trial.resolve()))
        cmd = [sys.executable, "-u", "-m", "experiments.run_key_materialization_sweep",
               "--config", str(path), "--worker", stage, "--mode", mode,
               "--trial", str(trial), "--backend", "s3", "--rep", str(rep)]
        with (trial / "run.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    inventory = {}
    for identity in manifest:
        for mode in MODES:
            key = f"{prefix}/{identity}/{mode}/pk.key"
            meta_key = key + ".manifest.json"
            try:
                meta = json.loads(client.get_object(Bucket=cfg.s3_bucket, Key=meta_key)["Body"].read())
                head = client.head_object(Bucket=cfg.s3_bucket, Key=key)
                if (meta["circuit"] != identity or meta["representation"] != mode
                    or meta["bytes"] != head["ContentLength"] or meta["etag"] != head["ETag"]):
                    raise RuntimeError(f"Incompatible benchmark object {key}")
            except ClientError as exc:
                if exc.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                    raise
                # Never overwrite an uncommitted existing remote object.
                try:
                    client.head_object(Bucket=cfg.s3_bucket, Key=key)
                except ClientError as missing:
                    if missing.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                        raise
                else:
                    raise RuntimeError(f"Uncommitted S3 object {key}; inspect before retrying")
                print(f"Preparing {identity[:12]} {mode}", flush=True)
                pk = base / "keys" / identity / mode / "pk.key"
                if not pk.exists():
                    launch(identity, mode, "prepare", out / f"prepare_{identity}_{mode}", {})
                client.upload_file(str(pk), cfg.s3_bucket, key)
                head = client.head_object(Bucket=cfg.s3_bucket, Key=key)
                meta = dict(circuit=identity, representation=mode, bytes=pk.stat().st_size,
                            sha256=digest(pk), etag=head["ETag"])
                client.put_object(Bucket=cfg.s3_bucket, Key=meta_key, Body=json.dumps(meta).encode())
            inventory[(identity, mode)] = meta
            # Benchmark namespace only; no serving cache changes.
            local_pk = base / "keys" / identity / mode / "pk.key"
            local_pk.unlink(missing_ok=True)
    with (out / "storage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["workload", "representation", "unique_keys", "size_bytes", "size_gib"])
        writer.writeheader()
        for mode in MODES:
            size = sum(inventory[(i, mode)]["bytes"] for i in manifest)
            writer.writerow(dict(workload=a.workload, representation=mode, unique_keys=len(manifest), size_bytes=size, size_gib=size/2**30))
    if a.prepare_only:
        return

    conditions = [(mode, None, rep) for mode in MODES for rep in range(1, repeats+1)]
    rng = random.Random(int(cfg.seed))
    rng.shuffle(conditions)
    rows = []
    totals = []
    def write_csv(path, data):
        fields = sorted(set().union(*(r.keys() for r in data)))
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    for mode, bw, rep in conditions:
        label = f"{mode}_{bw if bw is not None else 'unrestricted'}_{rep}"
        print(f"Measuring {a.workload} {label}", flush=True)
        ids = list(manifest)
        rng.shuffle(ids)
        group = []
        for identity in ids:
            trial = out / label / identity
            try:
                launch(identity, mode, "measure", trial, {"bandwidth_mib_s": bw}, rep)
                row = json.loads((trial / "result.json").read_text())
                if row["size_bytes"] != inventory[(identity, mode)]["bytes"]:
                    raise RuntimeError("Downloaded key size mismatch")
                row["loading_s"] = row["acquisition_s"]
                row["materialization_other_s"] = row["materialize_s"] - row["deserialize_s"] - row["reconstruct_s"]
                row["status"] = "completed"
            except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as exc:
                row = dict(status="failed", error=str(exc))
            row.update(workload=a.workload, circuit=identity, representation=mode,
                       bandwidth_mib_s=bw if bw is not None else "unrestricted", repetition=rep,
                       partition_count=len(manifest[identity]["partitions"]))
            rows.append(row)
            group.append(row)
            write_csv(out / "key_measurements.csv", rows)
        total = dict(workload=a.workload, representation=mode, bandwidth_mib_s=bw if bw is not None else "unrestricted",
                     repetition=rep, aggregation="sum_unique_keys", partition_count=sum(len(manifest[i]["partitions"]) for i in ids), unique_keys=len(ids), completed_keys=sum(r["status"]=="completed" for r in group))
        total["status"] = "completed" if total["completed_keys"] == len(ids) else "failed"
        if total["status"] == "completed":
            for field in ("size_bytes", "size_gib", "transfer_s", "deserialize_s", "reconstruct_s", "materialize_s", "acquisition_s", "loading_s", "materialization_other_s"):
                total[field] = sum(r[field] for r in group)
            total["download_mib_s"] = total["size_bytes"]/2**20/total["transfer_s"]
            total["peak_rss_gib"] = max(r["peak_rss_gib"] for r in group)
        totals.append(total)
        write_csv(out / "summary.csv", totals)
        # Aggregate complete model-level repetitions, not individual key samples.
        statistics_rows = []
        for representation in MODES:
            selected = [r for r in totals if r["representation"] == representation]
            complete = [r for r in selected if r["status"] == "completed"]
            stat = dict(workload=a.workload, representation=representation,
                        aggregation="sum_unique_keys", unique_keys=len(manifest),
                        partition_count=sum(len(m["partitions"]) for m in manifest.values()),
                        expected_repeats=repeats, attempted_repeats=len(selected),
                        completed_repeats=len(complete),
                        status="completed" if len(complete) == repeats else "incomplete")
            # Avoid success-only averages when any requested repetition is missing.
            if stat["status"] == "completed":
                for field in ("size_bytes", "size_gib", "transfer_s", "deserialize_s",
                              "reconstruct_s", "materialization_other_s", "materialize_s",
                              "loading_s", "download_mib_s", "peak_rss_gib"):
                    values = [r[field] for r in complete]
                    stat[field + "_mean"] = statistics.mean(values)
                    stat[field + "_std"] = statistics.stdev(values) if len(values) > 1 else None
            statistics_rows.append(stat)
        write_csv(out / "model_statistics.csv", statistics_rows)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
