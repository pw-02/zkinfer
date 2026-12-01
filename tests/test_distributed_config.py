import tempfile
import unittest
from pathlib import Path

from omegaconf import OmegaConf
from experiments.scripts.distributed_config import load_distributed_config
from experiments.scripts.launcher_config import CONFIG_DIR

class DistributedConfigTests(unittest.TestCase):
    def test_roles_share_s3_prefix_and_experiment_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            topology = Path(tmp) / "distributed.yaml"
            OmegaConf.save(OmegaConf.create({
                "coordinator": {"host": "10.0.1.100", "port": 50051},
                "nodes": [{"node_id": "prover-1", "host": "10.0.1.101"}],
                "storage": {"backend": "s3", "s3_bucket": "test-bucket", "s3_prefix": ""},
            }), topology)
            def load(role, node=None):
                return load_distributed_config(CONFIG_DIR / "config.yaml", topology,
                    run_id="pilot-01", role=role, node_id=node)[1]
            coordinator = load("coordinator")
            worker = load("worker", "prover-1")
            submit = load("submit")
            self.assertEqual(coordinator.coordinator.host, "0.0.0.0")
            self.assertEqual(worker.coordinator.host, "10.0.1.100")
            self.assertEqual(submit.coordinator.host, "10.0.1.100")
            self.assertEqual(worker.node.node_id, "prover-1")
            self.assertEqual(worker.storage.request_path, "storage/requests/pilot-01")
            self.assertEqual(worker.storage.request_path, coordinator.storage.request_path)
            self.assertEqual(worker.cache.path, coordinator.cache.path)
            self.assertEqual(worker.proving.key_representation, coordinator.proving.key_representation)
            with self.assertRaises(ValueError):
                load("worker", "unknown")
            with self.assertRaises(ValueError):
                load_distributed_config(CONFIG_DIR / "config.yaml", topology,
                    run_id="../bad")
