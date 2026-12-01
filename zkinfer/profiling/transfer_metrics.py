"""Request/job scoped measurements of successful S3 payload operations."""
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("transfer_metrics", default=None)
CATEGORIES = ("model", "input", "circuit", "witness", "key", "output", "other")

@contextmanager
def capture():
    counters = {}
    token = _active.set(counters)
    try:
        yield counters
    finally:
        _active.reset(token)

def category(key):
    parts = key.split("/")
    name = parts[-1].split("--")[-1]
    if "proofs" in parts:
        return "output"
    if name.endswith(".onnx"):
        return "model"
    if name in ("settings.json", "network.compiled"):
        return "circuit"
    if name == "witness.json":
        return "witness"
    if name in ("pk.json", "vk.json"):
        return "key"
    if "inputs" in parts:
        return "input"
    return "other"

def record(direction, key, size, elapsed):
    counters = _active.get()
    if counters is None:
        return
    kind = category(key)
    for metric, value in ((f"{kind}_{direction}_bytes", size),
                          (f"{direction}_time(s)", elapsed)):
        counters[metric] = counters.get(metric, 0) + value

def flatten(counters):
    return {"transfer_payload_" + key: value for key, value in counters.items()}
