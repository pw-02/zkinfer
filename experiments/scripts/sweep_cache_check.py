"""Read-only preflight for the exact workload's remote prepared circuit/key bundles."""
import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace

from experiments.run_local_exp import load_workload_cfg
from zkinfer.backends.ezkl.preparation import (
    PREPARATION_VERSION, partition_specs, dependency_order, validate_settings,
)
from zkinfer.runtime.request_builder import RequestBuilder, EZKL_SETUP_IDENTITY
from zkinfer.runtime.node.artifact_transfer import remote_key_prefix
from zkinfer.storage import s3
from zkinfer.storage.remote_cache import read_metadata
from zkinfer.storage.shared_store import SharedStorage
from zkinfer.storage.shared_srs import MANIFEST, validate_manifest


def inspect_cache(cfg):
    import json
    import re

    workload = load_workload_cfg(cfg.workload)
    request = SimpleNamespace(
        request_id="cache-preflight", name=workload.name,
        onnx_model_path=workload.onnx_file, input_data_path=workload.input_file,
        split_mode="fixed" if cfg.partitioning.enabled else "none",
        ops_per_chunk=int(cfg.partitioning.size),
        simplify_model=bool(cfg.partitioning.simplify),
        input_shapes=workload.get("input_shapes"), preparation_metrics={},
    )
    builder = RequestBuilder(logging.getLogger(__name__), witness_preparation="upfront")
    partitions = list(builder._load_or_split_model(request))
    if not partitions:
        raise ValueError("No expected partitions")
    by_name = {p.name: p for p in partitions}
    specs = {p.name: partition_specs(p) for p in partitions}
    order, producers = dependency_order(specs)
    root = "/".join(p.strip("/") for p in
                    (str(cfg.storage.s3_prefix), str(cfg.cache.path)) if p.strip("/"))
    bucket = str(cfg.storage.s3_bucket)
    storage = SharedStorage("s3", root, "", bucket)
    canonical = validate_manifest(s3.get_json(bucket, MANIFEST))
    representation = str(cfg.proving.key_representation)
    scales = {}
    ready = 0
    def valid_hashes(hashes, names):
        return set(hashes) == set(names) and all(
            isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v)
            for v in hashes.values())
    def object_name(prefix, info, name):
        return info.get("objects", {}).get(name, prefix + "/" + name)
    def present(prefix, info, names):
        return all(s3.exists(bucket, object_name(prefix, info, n)) for n in names)

    for name in order:
        part = by_name[name]
        model = part.model.SerializeToString()
        digest = hashlib.sha256(model).hexdigest()
        label = "monolithic" if request.split_mode == "none" else "_".join(
            dict.fromkeys(n.op_type.lower() for n in part.model.graph.node)) or "partition"
        namespace = storage.partition_path(Path(request.onnx_model_path).stem,
            part.parent_hash, model, label, split_mode=request.split_mode,
            ops_per_chunk=request.ops_per_chunk, simplify_model=request.simplify_model, bind=False)
        prefix = root + "/" + namespace
        circuit = read_metadata(bucket, prefix).get("circuit", {})
        hashes = circuit.get("sha256", {})
        identity = circuit.get("identity", {})
        inputs, outputs = specs[name]
        upstream = [s.name for s in inputs if s.name in producers]
        if not circuit or any(t not in scales for t in upstream):
            continue
        incoming = {scales[t] for t in upstream}
        candidate = next(iter(incoming)) if len(incoming) == 1 else None
        if incoming and (candidate is None or candidate > cfg.partitioning.max_propagated_scale):
            if not cfg.partitioning.allow_boundary_rescale:
                raise ValueError(f"Cannot propagate incoming scales for {name}")
            candidate = None
        expected = {"version": PREPARATION_VERSION, "model": digest,
                    "candidate_scale": candidate, "visibility": ["public", "public", "fixed"]}
        if any(k not in identity or identity[k] != v for k, v in expected.items()):
            continue
        if not valid_hashes(hashes, ("settings.json", "network.compiled")):
            raise RuntimeError(f"Invalid committed circuit metadata: {prefix}")
        if not present(prefix, circuit, hashes):
            raise RuntimeError(f"Committed circuit missing files: {prefix}")
        raw = s3.get_bytes(bucket, object_name(prefix, circuit, "settings.json"))
        if hashlib.sha256(raw).hexdigest() != hashes["settings.json"]:
            raise RuntimeError(f"Committed settings hash mismatch: {prefix}")
        settings = json.loads(raw)
        _, output_scales = validate_settings(settings, len(inputs), len(outputs))
        scales.update((spec.name, scale) for spec, scale in zip(outputs, output_scales))
        run = settings["run_args"]
        filename = ("ipa" if str(run.get("commitment", "KZG")).lower() == "ipa"
                    else "kzg") + str(run["logrows"]) + ".srs"
        if filename not in canonical:
            raise RuntimeError(f"Canonical SRS missing {filename}")
        srs_digest = canonical[filename]
        setup_key = storage.setup_key_for_model(model, {
            **EZKL_SETUP_IDENTITY, "prepared_version": PREPARATION_VERSION,
            "settings_sha256": hashes["settings.json"], "compiled_sha256": hashes["network.compiled"],
        })
        ref = storage.setup_ref(setup_key, partition_path=namespace)
        key_prefix = remote_key_prefix(ref, representation, srs_digest)
        keys = read_metadata(bucket, key_prefix).get("keys", {})
        if not keys:
            continue
        if (keys.get("setup_key") != setup_key or keys.get("representation") != representation
                or keys.get("srs_sha256") != srs_digest or keys.get("circuit_sha256") != hashes
                or not valid_hashes(keys.get("sha256", {}), ("pk.json", "vk.json"))):
            raise RuntimeError(f"Incompatible committed key bundle: {key_prefix}")
        if not present(key_prefix, keys, ("pk.json", "vk.json")):
            raise RuntimeError(f"Committed key bundle missing files: {key_prefix}")
        ready += 1
    return ready, len(partitions)
