import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from experiments.scripts.burst_report import write_burst_report


class BurstReportTests(unittest.TestCase):
    def test_coordinator_clock_and_incomplete_burst(self):
        cfg = SimpleNamespace(requests=SimpleNamespace(concurrency=2),
                              scheduling=SimpleNamespace(max_concurrent_jobs=1, memory_admission="disabled", policy="fifo"),
                              proving=SimpleNamespace(key_representation="full"))
        with tempfile.TemporaryDirectory() as tmp:
            for rid, created, delivered, verified in [("a", 0, 10, 11), ("b", 1, 20, 22)]:
                path = Path(tmp) / "requests" / rid / "reports"
                path.mkdir(parents=True)
                def stamp(second):
                    return f"2026-12-01T12:00:{second:02d}+00:00"
                for name, row in [
                    ("request_report.csv", dict(created_time=stamp(created), completed_time=stamp(verified), num_proof_jobs=1)),
                    ("job_report.csv", dict(job_status="COMPLETED", completed_time=stamp(delivered))),
                ]:
                    with (path / name).open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                        writer.writerow(row)
            row = write_burst_report(tmp, cfg, {"a": "completed", "b": "completed"}, [], 4)
            self.assertEqual(row["proof_delivery_makespan(s)"], 20)
            self.assertEqual(row["throughput(requests/min)"], 6)
            self.assertEqual(row["mean_proof_delivery_latency(s)"], 14.5)
            self.assertEqual(row["verification_inclusive_makespan(s)"], 22)
            row = write_burst_report(tmp, cfg, {"a": "completed", "b": "failed"}, [], 4)
            self.assertEqual(row["burst_status"], "incomplete")
            self.assertIsNone(row["throughput(requests/min)"])
