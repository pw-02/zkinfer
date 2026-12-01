"""Expand campaign matrices and persist resolved configuration snapshots."""
from itertools import product
from .config import ROOT, BLOCKERS, named, resolve
from omegaconf import OmegaConf

def plan(campaign, systems=None, workloads=None, nodes=None, bursts=None,
         repeats=None, overrides=()):
    c = named(ROOT / "campaigns", campaign)
    systems = systems or c.systems
    workloads = workloads or c.workloads
    nodes = nodes or c.nodes
    repetitions = c.repeats if repeats is None else repeats
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repeats must be positive")
    for system, workload, n in product(systems, workloads, nodes):
        if type(n) is not int or n < 1:
            raise ValueError("nodes must be positive")
        tuned = c.get("tuning", {}).get(system, {}).get(workload, {})
        cfg = resolve(system, workload, tuned, overrides)
        cases = [("fixed", b) for b in (bursts or c.bursts)]
        if bursts is None and c.get("scaled_requests_per_node"):
            cases.append(("scaled", n * c.scaled_requests_per_node))
        for mode, burst in cases:
            if type(burst) is not int or burst < 1:
                raise ValueError("burst must be positive")
            for trial in range(1, repetitions + 1):
                yield dict(campaign=campaign, system=system, workload=workload,
                           nodes=n, burst=burst, trial=trial, mode=mode,
                           blocker=BLOCKERS.get(system),
                           tuning_status="configured" if tuned else "provisional",
                           config=OmegaConf.to_container(cfg, resolve=True))
