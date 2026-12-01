"""Aggregate S3 payload transfers into one request-local CSV."""
from __future__ import annotations
import csv
from pathlib import Path
from zkinfer.profiling.transfer_metrics import CATEGORIES

def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

def read_job_report(job_report_csv):
    path = Path(job_report_csv)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

def aggregate_transfer_overhead(rows, coordinator_transfers=None, failed_attempts=()):
    rows = list(rows)
    attempts = rows + list(failed_attempts)
    coordinator = coordinator_transfers or {}
    report = {"num_jobs": len(rows)}
    def total(key):
        return sum(_to_float(row.get("transfer_payload_" + key)) for row in attempts) + _to_float(coordinator.get(key))
    for direction in ("download", "upload"):
        for kind in CATEGORIES:
            report[f"{kind}_{direction}_mib"] = total(f"{kind}_{direction}_bytes") / (1024**2)
        report[f"total_{direction}_mib"] = sum(report[f"{kind}_{direction}_mib"] for kind in CATEGORIES)
        report[f"{direction}_time(s)"] = total(f"{direction}_time(s)")
    report["transfer_service_time(s)"] = report["download_time(s)"] + report["upload_time(s)"]
    return report

def write_transfer_overhead_report(out_dir, coordinator_transfers=None):
    directory = Path(out_dir)
    report = aggregate_transfer_overhead(read_job_report(directory / "job_report.csv"),
        coordinator_transfers, read_job_report(directory / "failed_attempt_report.csv"))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "transfer_overhead_report.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(report))
        writer.writeheader()
        writer.writerow(report)
    return report
