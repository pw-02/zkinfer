import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from omegaconf import OmegaConf
from experiments.scripts.remote_worker import RemoteWorker

class WorkerSyncTests(unittest.TestCase):
    def test_sync_and_check_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            for sync in (True, False):
                worker = RemoteWorker("worker", "10.0.0.2",
                    OmegaConf.create({"user": "ubuntu", "sync_repo": sync}),
                    Path(tmp), "pilot", "config.yaml", "distributed.yaml",
                    None, logging.getLogger(__name__), None)
                with patch("experiments.scripts.remote_worker.subprocess.run") as run:
                    worker.check("a" * 40)
                self.assertEqual(run.call_count, 2 if sync else 1)
                commands = " ".join(call.args[0][-1] for call in run.call_args_list)
                self.assertEqual("git checkout --detach --force" in commands, sync)
                self.assertEqual("git fetch origin" in commands, sync)
                self.assertNotIn("git clean", commands)
                self.assertIn("git rev-parse HEAD", commands)
