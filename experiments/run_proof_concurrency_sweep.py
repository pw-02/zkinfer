#!/usr/bin/env python3
"""Profile compatible warm jobs, then compare fixed and dynamic concurrency."""
import argparse
import csv
import math
import json
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil
from omegaconf import OmegaConf
from experiments.scripts.launcher_config import load_config


def completed_report(run_dir):
    with (run_dir / "burst_report.csv").open() as f:
        report = next(csv.DictReader(f))
    if report["burst_status"] != "completed":
        raise ValueError(f"Incomplete burst: {run_dir}")
    return report


def recover_case(log_path):
    if not log_path.exists():
        return None
    for line in reversed(log_path.read_text(errors="replace").splitlines()):
        if line.startswith("Run directory: "):
            run_dir = Path(line.split(": ", 1)[1].strip())
            try:
                return run_dir, completed_report(run_dir)
            except (OSError, ValueError, KeyError, StopIteration):
                return None
    return None


def run_case(root, label, cfg, timeout, resume=False):
    path = root / (label + ".yaml")
    log_path = path.with_suffix(".log")
    if resume and path.exists():
        old = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        new = OmegaConf.to_container(cfg, resolve=True)
        if old != new:
            raise RuntimeError(f"Configuration changed for {label}; resume with original arguments")
        recovered = recover_case(log_path)
        if recovered is not None:
            print(f"Reusing {label}: {recovered[0]}", flush=True)
            return recovered
    if log_path.exists():
        archive = log_path.with_name(f"{log_path.stem}.{datetime.now():%Y%m%d_%H%M%S_%f}.log")
        log_path.rename(archive)
    OmegaConf.save(cfg, path, resolve=True)
    run_dir = None
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.run_local_exp",
             "--config", str(path), "--timeout", str(timeout)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                if line.startswith("Run directory: "):
                    run_dir = Path(line.strip().split(": ", 1)[1])
            code = proc.wait()
        except KeyboardInterrupt:
            if proc.poll() is None:
                # Let the launcher execute its own cleanup handlers.
                if sys.platform == "win32":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=30)
            raise
    if code or run_dir is None:
        raise RuntimeError(f"Failed {label}; inspect {path.with_suffix('.log')}")
    return run_dir, completed_report(run_dir)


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


def cached_peak(cfg):
    """Read the exact workload's warm profiles without running any proofs."""
    import hashlib
    import logging
    from types import SimpleNamespace
    from experiments.run_local_exp import load_workload_cfg
    from zkinfer.runtime.request_builder import RequestBuilder, EZKL_SETUP_IDENTITY
    from zkinfer.runtime.resource_profiles import get_profile_estimates, max_stage_memory_gb
    from zkinfer.backends.ezkl.preparation import (
        PREPARATION_VERSION, partition_specs, dependency_order, validate_settings,
    )
    from zkinfer.storage.shared_store import SharedStorage
    from zkinfer.storage.partition_cache import metadata, matches

    workload = load_workload_cfg(cfg.workload)
    request = SimpleNamespace(
        request_id="profile-preflight", name=workload.name,
        onnx_model_path=workload.onnx_file, input_data_path=workload.input_file,
        split_mode="fixed" if cfg.partitioning.enabled else "none",
        ops_per_chunk=int(cfg.partitioning.size),
        simplify_model=bool(cfg.partitioning.simplify),
        input_shapes=workload.get("input_shapes"), preparation_metrics={},
    )
    builder = RequestBuilder(logging.getLogger(__name__), witness_preparation="upfront")
    parts = list(builder._load_or_split_model(request))
    if not parts:
        raise ValueError("No expected partitions")
    by_name = {part.name: part for part in parts}
    specs = {part.name: partition_specs(part) for part in parts}
    order, producers = dependency_order(specs)
    cache = Path(str(cfg.cache.path)).resolve()
    profiles = Path(str(cfg.resource_model.get("path") or cache)).resolve()
    store = SharedStorage("filesystem", str(cache), str(cache))
    threads = cfg.resources.prover_threads
    thread_label = "rayon-auto" if threads is None else f"rayon-{threads}"
    scales, peaks = {}, []
    for name in order:
        part = by_name[name]
        model = part.model.SerializeToString()
        label = ("monolithic" if request.split_mode == "none" else
                 "_".join(dict.fromkeys(n.op_type.lower() for n in part.model.graph.node)) or "partition")
        namespace = store.partition_path(
            Path(request.onnx_model_path).stem, part.parent_hash, model, label,
            split_mode=request.split_mode, ops_per_chunk=request.ops_per_chunk,
            simplify_model=request.simplify_model, bind=False,
        )
        directory = cache / namespace
        circuit = metadata(directory).get("circuit", {})
        hashes = circuit.get("sha256", {})
        inputs, outputs = specs[name]
        incoming = {scales[spec.name] for spec in inputs if spec.name in producers}
        candidate = next(iter(incoming)) if len(incoming) == 1 else None
        if incoming and (candidate is None or candidate > cfg.partitioning.max_propagated_scale):
            if not cfg.partitioning.allow_boundary_rescale:
                raise ValueError(f"Cannot propagate scales for {name}")
            candidate = None
        expected = dict(version=PREPARATION_VERSION, model=hashlib.sha256(model).hexdigest(),
                        candidate_scale=candidate, visibility=["public", "public", "fixed"])
        identity = circuit.get("identity", {})
        if (any(k not in identity or identity[k] != v for k, v in expected.items())
                or set(hashes) != {"settings.json", "network.compiled"}
                or not matches(directory, hashes)):
            raise RuntimeError(f"Missing or incompatible cached circuit: {directory}; run without --skip-profiling")
        settings = json.loads((directory / "settings.json").read_text())
        _, output_scales = validate_settings(settings, len(inputs), len(outputs))
        scales.update((spec.name, scale) for spec, scale in zip(outputs, output_scales))
        setup_key = store.setup_key_for_model(model, {
            **EZKL_SETUP_IDENTITY, "prepared_version": PREPARATION_VERSION,
            "settings_sha256": hashes["settings.json"], "compiled_sha256": hashes["network.compiled"],
        })
        path = profiles / namespace / thread_label / "resource_profile.json"
        if not path.is_file():
            raise RuntimeError(f"Missing resource profile: {path}; run without --skip-profiling")
        profile = json.loads(path.read_text())
        duration = float(get_profile_estimates(profile).get("job_runtime_s") or 0)
        peak = max_stage_memory_gb(profile)
        if (profile.get("setup_key") != setup_key or not math.isfinite(duration)
                or duration <= 0 or not math.isfinite(peak) or peak <= 0):
            raise RuntimeError(f"Incompatible resource profile: {path}; run without --skip-profiling")
        # Keep the fixed-cap bound at least as conservative as the observed RSS.
        samples = [float(profile.get("max_process_memory(GB)") or 0)]
        samples.extend(float(o.get("peak_memory_gb") or 0)
                       for o in profile.get("_resource_history", {}).get("observations", []))
        peaks.append(max(peak, *samples))
    print(f"{cfg.workload}: reusing profiles for {len(parts)} proof jobs", flush=True)
    return max(peaks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/config/scheduling_eval.yaml")
    p.add_argument("--workloads", nargs="+", default=["nano_gpt_2_layers_32_embd", "resnet20_cifar100"])
    p.add_argument("--caps", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--profile-repeats", type=int, default=1)
    p.add_argument("--timeout", type=float, default=21600)
    p.add_argument("--skip-profiling", action="store_true", help="Reuse compatible local profiles; skip warm-up and profiling")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", type=Path, help="Resume an existing sweep directory")
    a = p.parse_args()
    if min(a.repeats, a.profile_repeats, *a.caps) < 1 or a.timeout <= 0:
        p.error("Positive settings required")
    root = a.resume or (Path("experiments/sweeps") / datetime.now().strftime("proof_concurrency_%Y%m%d_%H%M%S_%f"))
    if a.resume and not root.is_dir():
        p.error(f"Resume directory does not exist: {root}")
    plan = dict(config=str(Path(a.config)), workloads=a.workloads, caps=a.caps,
                repeats=a.repeats, profile_repeats=a.profile_repeats)
    if a.skip_profiling:
        plan["skip_profiling"] = True
    plan_path = root / "sweep_plan.json"
    if a.resume and plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            p.error("Resume requires the original sweep arguments")
    elif a.resume:
        print("Legacy sweep: use the original arguments; existing case configs will be checked.", flush=True)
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
        phase = "reuse cached profiles" if a.skip_profiling else f"warm-up + {a.profile_repeats} profile runs"
        print(f"{workload}: {phase}; fixed {a.caps} and dynamic; {budget} GiB")
    if a.dry_run:
        return
    root.mkdir(parents=True, exist_ok=bool(a.resume))
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    commit_path = root / "git_commit.txt"
    if not commit_path.exists():
        commit_path.write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    summary = root / "summary.csv"
    previous = {}
    if summary.exists():
        with summary.open(newline="") as f:
            for row in csv.DictReader(f):
                key = (row["workload"], row["policy"], int(row["repetition"]))
                if key in previous:
                    raise RuntimeError(f"Duplicate summary entry: {key}")
                previous[key] = row
    for workload, base, budget in configs:
        if a.skip_profiling:
            peak = cached_peak(base)
        else:
            profile = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
            profile.requests.concurrency = 1
            profile.scheduling.policy = "fifo"
            profile.scheduling.max_jobs_per_prover = 1
            profile.scheduling.memory_admission = "disabled"
            profile.scheduling.memory_budget_gib = None
            profile.resource_model.use_history = False
            profile.resource_model.update_history = False
            run_case(root, workload + "_warmup", profile, a.timeout, resume=bool(a.resume))
            profile.resource_model.update_history = True
            peaks = []
            for rep in range(1, a.profile_repeats + 1):
                run_dir, _ = run_case(root, f"{workload}_profile_{rep}", profile, a.timeout, resume=bool(a.resume))
                peaks.append(warm_peak(run_dir, 1))
            peak = max(peaks)
        print(f"{workload}: profiled peak bound {peak:.3f} GiB", flush=True)
        if peak > budget:
            raise RuntimeError(f"{workload}: individual job exceeds memory budget")
        for cap in [*a.caps, None]:
            label = "dynamic" if cap is None else f"fixed_{cap}"
            for rep in range(1, a.repeats + 1):
                row = dict(workload=workload, policy=label, repetition=rep,
                           memory_budget_gib=budget, profiled_max_peak_gib=peak,
                           status="infeasible_profile_bound", run_dir="",
                           mean_latency_s="", throughput_req_h="")
                key = (workload, label, rep)
                if key in previous:
                    saved = previous[key]
                    if (not math.isclose(float(saved["profiled_max_peak_gib"]), peak)
                            or not math.isclose(float(saved["memory_budget_gib"]), budget)):
                        raise RuntimeError(f"Profile or budget changed for {key}")
                    if saved["status"] == "completed":
                        completed_report(Path(saved["run_dir"]))
                        print(f"Skipping completed {key}", flush=True)
                        continue
                    if saved["status"] == "infeasible_profile_bound" and cap is not None and cap * peak > budget:
                        print(f"Skipping infeasible {key}", flush=True)
                        continue
                    raise RuntimeError(f"Unexpected existing summary entry for {key}: {saved['status']}")
                if cap is None or cap * peak <= budget:
                    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
                    cfg.scheduling.policy = "peak_lpt"
                    cfg.scheduling.max_jobs_per_prover = cap
                    cfg.scheduling.memory_admission = "whole_job" if cap is None else "disabled"
                    cfg.resource_model.use_history = True
                    cfg.resource_model.update_history = False
                    run_dir, report = run_case(root, f"{workload}_{label}_{rep}", cfg, a.timeout, resume=bool(a.resume))
                    warm_peak(run_dir, int(cfg.requests.concurrency))
                    row.update(status="completed", run_dir=str(run_dir),
                               mean_latency_s=report["mean_proof_delivery_latency(s)"],
                               throughput_req_h=60 * float(report["throughput(requests/min)"]))
                with (root / "summary.csv").open("a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
    print(f"Summary: {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
