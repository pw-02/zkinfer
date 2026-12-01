import csv
import tempfile
import unittest
from pathlib import Path
from omegaconf import OmegaConf
from experiments.scripts.estimate_concurrency import estimate


class EstimateConcurrencyTests(unittest.TestCase):
    def test_profile_and_missing_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            OmegaConf.save(OmegaConf.create({
                "workload": "test", "partitioning": {"enabled": True, "size": 1},
                "proving": {"key_representation": "full"},
                "scheduling": {"max_concurrent_jobs": 1, "memory_reserve_gib": 8}
            }), run / "config.yaml")
            reports = run / "requests" / "req_a" / "reports"
            reports.mkdir(parents=True)
            def write(name, data):
                with (reports / name).open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
            write("request_report.csv", [{"request_status": "completed", "num_proof_jobs": 2}])
            jobs = [{"job_status": "COMPLETED", "job_id": "a", "max_process_memory(GB)": 20},
                    {"job_status": "COMPLETED", "job_id": "b", "max_process_memory(GB)": 5}]
            write("job_report.csv", jobs)
            result = estimate([run], 64)
            self.assertEqual(result["cap"], 2)
            self.assertEqual(result["peak"], 20)
            self.assertEqual(estimate([run], 24)["cap"], 0)
            jobs[1]["max_process_memory(GB)"] = ""
            write("job_report.csv", jobs)
            with self.assertRaisesRegex(ValueError, "missing RSS"):
                estimate([run], 64)
