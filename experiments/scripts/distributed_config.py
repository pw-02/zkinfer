"""Build per-host runtime configs from one experiment and one topology."""
from pathlib import Path
import re

from omegaconf import OmegaConf

from experiments.scripts.launcher_config import load_config, configure_run_paths

DEFAULT_TOPOLOGY = "experiments/config/distributed.yaml"
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

def valid_component(value, label):
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value

def _host(value, label):
    if not isinstance(value, str) or not _COMPONENT.fullmatch(value) or value in ("localhost", "0.0.0.0", "127.0.0.1", ".", ".."):
        raise ValueError(f"Set {label} to a private host address or DNS name")
    return value

def load_distributed_config(experiment_path, topology_path=DEFAULT_TOPOLOGY, *,
                            run_id, workload=None, role="coordinator", node_id=None):
    valid_component(run_id, "run ID")
    user, cfg = load_config(experiment_path, workload=workload)
    topology = OmegaConf.load(topology_path)
    allowed = {"coordinator", "nodes", "storage", "ssh"}
    if set(topology) - allowed:
        raise ValueError("distributed.yaml contains only coordinator, nodes, storage and ssh")
    if type(topology.get("ssh", {}).get("sync_repo", True)) is not bool:
        raise ValueError("ssh.sync_repo must be a boolean")
    coordinator = topology.coordinator
    if set(coordinator) - {"host", "port"}:
        raise ValueError("Unknown coordinator topology setting")
    host = _host(coordinator.host, "coordinator.host")
    port = coordinator.get("port", 50051)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("coordinator.port must be between 1 and 65535")
    nodes = {}
    hosts = {host}
    for node in topology.nodes:
        if set(node) != {"node_id", "host"}:
            raise ValueError("Each node requires node_id and host")
        name = valid_component(node.node_id, "node ID")
        address = _host(node.host, f"nodes.{name}.host")
        if name in nodes or address in hosts:
            raise ValueError("Duplicate node ID or host; use one supervisor per machine")
        nodes[name] = address
        hosts.add(address)
    if not nodes:
        raise ValueError("At least one prover node is required")
    if set(topology.storage) - {"backend", "s3_bucket", "s3_prefix"}:
        raise ValueError("Unknown distributed storage setting")
    cfg.storage = OmegaConf.merge(cfg.storage, topology.storage)
    if cfg.storage.backend != "s3" or not cfg.storage.s3_bucket:
        raise ValueError("Distributed execution requires S3 storage and a bucket")
    if role not in ("coordinator", "worker", "submit", "collect", "run"):
        raise ValueError(f"Unknown role: {role}")
    if role == "worker":
        if node_id not in nodes:
            raise ValueError(f"Choose --node from: {', '.join(nodes)}")
        cfg.node.node_id = node_id
    elif node_id is not None:
        raise ValueError("--node is only valid for worker role")
    cfg.coordinator.host = "0.0.0.0" if role in ("coordinator", "run") else host
    cfg.coordinator.port = port
    root = Path("experiments/runs") / run_id
    configure_run_paths(cfg, user, root)
    # A run ID, not an absolute host path, defines shared request storage.
    # Reusable cache paths are deliberately independent of the run.
    return user, cfg, topology, nodes
