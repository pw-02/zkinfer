"""Recommend a fixed prover cap from completed isolated profiling runs."""
import argparse
import csv
import math
from pathlib import Path

from omegaconf import OmegaConf


PEAK_FIELD = "max_process_memory(GB)"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_profile(run):
    run = Path(run)
    cfg = OmegaConf.load(run / "config.yaml")
    from experiments.scripts.launcher_config import prover_cap
    if prover_cap(cfg.scheduling) != 1:
        raise ValueError(f"{run}: profiling must use one job per prover")
    requests = sorted(p for p in (run / "requests").iterdir() if p.is_dir())
    if not requests:
        raise ValueError(f"{run}: no request directories")
    peaks = []
    for request in requests:
        reports = request / "reports"
        report = rows(reports / "request_report.csv")
        if len(report) != 1 or report[0]["request_status"].lower() != "completed":
            raise ValueError(f"{request}: expected one successful request report")
        jobs = rows(reports / "job_report.csv")
        if (not jobs or len(jobs) != int(report[0]["num_proof_jobs"])
                or len({job["job_id"] for job in jobs}) != len(jobs)):
            raise ValueError(f"{request}: incomplete or duplicate job reports")
        for job in jobs:
            if job["job_status"].upper() != "COMPLETED":
                raise ValueError(f"{request}: unsuccessful job")
            try:
                peak = float(job[PEAK_FIELD])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{request}: missing RSS for {job['job_id']}") from None
            if not math.isfinite(peak) or peak <= 0:
                raise ValueError(f"{request}: invalid RSS for {job['job_id']}")
            peaks.append((peak, job["job_id"], str(run)))
        failed = reports / "failed_attempt_report.csv"
        if failed.is_file() and rows(failed):
            raise ValueError(f"{request}: failed attempts make this profile unsuitable")
    signature = (
        str(cfg.get("workload", cfg.get("suite", {}).get("workloads", ["unknown"])[0])),
        OmegaConf.to_container(cfg.partitioning, resolve=True),
        str(cfg.proving.key_representation),
        cfg.get("resources", {}).get("prover_threads"),
        cfg.proving.get("evict_pk_page_cache", False),
    )
    return cfg, signature, peaks


def estimate(runs, memory_gib, reserve_gib=None, margin=0.1):
    if not math.isfinite(memory_gib) or memory_gib <= 0:
        raise ValueError("memory-gib must be positive and finite")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be non-negative and finite")
    profiles = [read_profile(run) for run in runs]
    cfg, signature, _ = profiles[0]
    if any(sig != signature for _, sig, _ in profiles):
        raise ValueError("Profiles must match workload, partitioning, key representation, prover threads and page-cache policy")
    if reserve_gib is None:
        reserve_gib = float(cfg.scheduling.memory_reserve_gib)
        if any(float(c.scheduling.memory_reserve_gib) != reserve_gib for c, _, _ in profiles):
            raise ValueError("Profiles use different reserves; specify --reserve-gib")
    if not math.isfinite(reserve_gib) or not 0 <= reserve_gib < memory_gib:
        raise ValueError("reserve-gib must be non-negative and below memory-gib")
    peaks = [item for _, _, values in profiles for item in values]
    peak, job, run = max(peaks)
    adjusted = peak * (1 + margin)
    cap = math.floor((memory_gib - reserve_gib) / adjusted)
    return dict(workload=signature[0], partitioning=signature[1], representation=signature[2],
                count=len(peaks), peak=peak, job=job, run=run, memory=memory_gib,
                reserve=reserve_gib, margin=margin, adjusted=adjusted, cap=cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True,
                        help="One or more matching completed profiling run directories")
    parser.add_argument("--memory-gib", type=float, required=True,
                        help="Actual usable total RAM of the smallest prover")
    parser.add_argument("--reserve-gib", type=float, help="Defaults to the recorded scheduling reserve")
    parser.add_argument("--margin", type=float, default=0.1, help="Fractional RSS margin (default 0.1)")
    args = parser.parse_args()
    try:
        result = estimate(args.run, args.memory_gib, args.reserve_gib, args.margin)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    partition = result["partitioning"]
    print(f"Workload: {result['workload']}")
    print(f"Partition size: {partition['size'] if partition['enabled'] else 'monolithic'}")
    print(f"Key representation: {result['representation']}")
    print(f"Successful profiled jobs: {result['count']}")
    print(f"Prover memory: {result['memory']:.2f} GiB")
    print(f"Reserved memory: {result['reserve']:.2f} GiB")
    print(f"Maximum sampled process-tree RSS: {result['peak']:.3f} GiB")
    print(f"Peak source: {result['run']} / {result['job']}")
    print(f"Adjusted peak ({result['margin']:.0%} margin): {result['adjusted']:.3f} GiB")
    print("Estimate only: sampled RSS can miss peaks and excludes supervisor/transfer overhead.")
    if result["cap"] < 1:
        parser.exit(2, "No feasible static cap under the selected memory budget.\n")
    print("\nRecommended static configuration:")
    print(f"scheduling:\n  max_jobs_per_prover: {result['cap']}\n  memory_admission: disabled")
    print("Check CPU contention and validate the cap under load; keep it fixed across request concurrency.")


if __name__ == "__main__":
    main()



'''
python -m experiments.scripts.estimate_concurrency \
    --run experiments/runs/2026-12-02_01-13-00_mobilenetv1_cifar10_p1_c1_* \
    --memory-gib 64 \
    --margin 0
'''

# Yes. \\(M\_{\text{node}}\\) is the **total physical RAM of a single prover instance**, not the combined memory of your four provers.

# The parameters are:

# | Parameter                  | Meaning                                                  |
# | -------------------------- | -------------------------------------------------------- |
# | \\(M\_{\text{node}}\\)     | Total RAM per prover                                     |
# | \\(8\\)                    | Reserved memory per prover (GiB)                         |
# | \\(M\_{\text{peak,max}}\\) | Largest observed peak memory of any individual proof job |
# | \\(C\_{\text{static}}\\)   | Maximum concurrent jobs per prover                       |

# For example, suppose each of your four provers has 64 GiB RAM and the largest proof job requires 18 GiB.

# \\[ C\_{\text{static}}= \left\lfloor\frac{64-8}{18}\right\rfloor=3 \\]

# You would configure:

# ```
# scheduling:
#   max_jobs_per_prover: 3
#   memory_admission: disabled
#   memory_reserve_gib: 8
# ```

# Across your four provers, this allows up to **12 simultaneous proof jobs**.

# To obtain the actual memory capacity, run this on any prover:

# ```
# free -h
# ```

# Or, for a more precise value in GiB:

# ```
# awk '/MemTotal/ {printf "%.3f GiB\n", $2/1048576}' /proc/meminfo
# ```

# Use that value for `--memory-gib` in the estimator, assuming all four provers are identical.

# Remember that this is a memory-based concurrency estimate, not a guarantee of optimal performance or OOM prevention.