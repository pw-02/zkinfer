import json
import logging
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.scripts.worker_readiness import ready_nodes, wait_for_workers


class WorkerReadinessTests(unittest.TestCase):
    def test_readiness_tracks_expected_live_polling_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state.sqlite3"
            self.assertEqual(ready_nodes(db), set())
            with sqlite3.connect(db) as conn:
                conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, event_type TEXT, payload_json TEXT)")
                for event, node in [("node_ready", "prover-1"), ("node_ready", "other"),
                                    ("node_ready", "prover-2"), ("node_unready", "prover-2")]:
                    conn.execute("INSERT INTO events(event_type,payload_json) VALUES (?,?)",
                                 (event, json.dumps({"node_id": node})))
            self.assertEqual(ready_nodes(db), {"prover-1", "other"})
            group = SimpleNamespace(processes=[SimpleNamespace(name="coordinator", returncode=lambda: None)])
            logger = logging.getLogger(__name__)
            with self.assertRaisesRegex(TimeoutError, "prover-2"):
                wait_for_workers(db, ["prover-1", "prover-2"], group, logger, timeout=.01)
            with sqlite3.connect(db) as conn:
                conn.execute("INSERT INTO events(event_type,payload_json) VALUES (?,?)",
                             ("node_ready", json.dumps({"node_id": "prover-2"})))
            wait_for_workers(db, ["prover-1", "prover-2"], group, logger, timeout=1)
            group.processes[0].returncode = lambda: 0
            with self.assertRaisesRegex(RuntimeError, "exited"):
                wait_for_workers(db, ["prover-1"], group, logger, timeout=1)
