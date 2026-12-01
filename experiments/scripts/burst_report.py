"""Aggregate coordinator-clock measurements for a finite inference burst."""
import csv
from datetime import datetime
import statistics
import math
from pathlib import Path


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_burst_report(root, cfg, outcomes, errors, num_nodes):
    root = Path(root)
    starts, deliveries, verified, latencies, verified_latencies = [], [], [], [], []
    for rid, status in outcomes.items():
        reports = root / "requests" / rid / "reports"
        rows = read_rows(reports / "request_report.csv")
        if not rows or not rows[-1].get("created_time"):
            continue
        request = rows[-1]
        start = datetime.fromisoformat(request["created_time"])
        starts.append(start)
        if status != "completed":
            continue
        jobs = read_rows(reports / "job_report.csv")
        times = [datetime.fromisoformat(row["completed_time"]) for row in jobs
                 if row["job_status"].upper() == "COMPLETED" and row["completed_time"]]
        if not times or len(times) != int(request["num_proof_jobs"]):
            raise ValueError(f"Incomplete successful job timing report for {rid}")
        delivery = max(times)
        finish = datetime.fromisoformat(request["completed_time"])
        deliveries.append(delivery)
        verified.append(finish)
        latencies.append((delivery - start).total_seconds())
        verified_latencies.append((finish - start).total_seconds())
    complete = (len(outcomes) == cfg.requests.concurrency and not errors
                and len(latencies) == len(outcomes))
    elapsed = (max(deliveries) - min(starts)).total_seconds() if complete and starts else None
    verified_elapsed = (max(verified) - min(starts)).total_seconds() if complete and starts else None
    row = {
        "request_concurrency": cfg.requests.concurrency,
        "num_provers": num_nodes,
        "max_jobs_per_prover": cfg.scheduling.max_concurrent_jobs,
        "memory_admission": cfg.scheduling.memory_admission,
        "scheduler": cfg.scheduling.policy,
        "key_representation": cfg.proving.key_representation,
        "verification_enabled": getattr(getattr(cfg, "verification", None), "enabled", True),
        "accepted_requests": len(outcomes),
        "completed_requests": sum(s == "completed" for s in outcomes.values()),
        "unsuccessful_requests": sum(s != "completed" for s in outcomes.values()),
        "submission_failures": len(errors),
        "submission_errors": "; ".join(errors),
        "burst_status": "completed" if complete else "incomplete",
        "proof_delivery_makespan(s)": elapsed,
        "throughput(requests/min)": 60 * len(latencies) / elapsed if elapsed and elapsed > 0 else None,
        "mean_proof_delivery_latency(s)": statistics.mean(latencies) if latencies else None,
        "p95_proof_delivery_latency(s)": sorted(latencies)[math.ceil(.95 * len(latencies)) - 1] if latencies else None,
        "verification_inclusive_makespan(s)": verified_elapsed,
        "mean_verification_inclusive_latency(s)": statistics.mean(verified_latencies) if verified_latencies else None,
    }
    with (root / "burst_report.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return row
