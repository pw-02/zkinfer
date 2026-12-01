"""Resolve evaluation profiles without changing development configs."""
from pathlib import Path
import re
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("ezkl", "ezkl_parallel", "zkcomposer", "zkserve")
BLOCKERS = {
    "zkcomposer": "Explicit block partitioning and offline selection not implemented",
    "zkserve": "Memory admission, profile availability and verification pipeline require validation",
}

def named(directory, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"Invalid config name: {name}")
    return OmegaConf.load(directory / f"{name}.yaml")

def resolve(system, workload, tuning=None, overrides=()):
    if system not in SYSTEMS:
        raise ValueError(f"Unknown system: {system}")
    defaults = OmegaConf.load(ROOT / "config/defaults.yaml")
    profile = named(ROOT / "config/systems", system)
    cfg = OmegaConf.merge(defaults, profile, {"workload": workload}, tuning or {},
                          OmegaConf.from_dotlist(list(overrides)))
    from experiments.scripts.launcher_config import _validate
    _validate(cfg)
    return cfg
