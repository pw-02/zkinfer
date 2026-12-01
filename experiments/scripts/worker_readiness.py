"""Wait for scheduler-side worker readiness in the fresh run's state database."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time


def ready_nodes(db_path):
    path = Path(db_path)
    if not path.is_file():
        return set()
    # Read only: the launcher must never initialize or mutate coordinator state.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
        events = conn.execute(
            "SELECT event_type, payload_json FROM events "
            "WHERE event_type IN ('node_ready', 'node_unready') ORDER BY id"
        ).fetchall()
    ready = set()
    for kind, payload in events:
        node = json.loads(payload)["node_id"]
        if kind == "node_ready":
            ready.add(node)
        else:
            ready.discard(node)
    return ready


def wait_for_workers(db_path, nodes, group, logger, timeout=120):
    expected = set(nodes)
    deadline = time.monotonic() + timeout
    previous = None
    logger.info("Waiting for %d prover nodes to become ready", len(expected))
    while True:
        for process in group.processes:
            code = process.returncode()
            if code is not None:
                raise RuntimeError(f"{process.name} exited before workers were ready (code {code})")
        ready = ready_nodes(db_path) & expected
        if ready != previous:
            for node in sorted(ready - (previous or set())):
                logger.info("Prover %s | ready", node)
            logger.info("Provers ready: %d/%d", len(ready), len(expected))
            previous = ready
        if ready == expected:
            logger.info("All %d prover nodes ready | submitting workload", len(expected))
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Provers not ready: " + ", ".join(sorted(expected - ready)))
        time.sleep(min(.25, remaining))
