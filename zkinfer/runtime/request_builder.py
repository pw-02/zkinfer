import logging
import hashlib
import os
import time
import tempfile
from pathlib import Path
from dataclasses import asdict
from typing import Any, Callable, Dict, List

from zkinfer.config.runtime import SetupStoreConfig
from zkinfer.runtime.data_plane import ArtifactRef
from zkinfer.runtime.models import ProofJob
from zkinfer.runtime.resource_profiles import get_profile_estimates, max_stage_memory_gb
from zkinfer.storage.shared_store import SharedStorage
from zkinfer.storage.io import exists, load_json


# Captures setup-affecting choices currently hard-coded by EZKLProofStages.
# Bump setup_identity_version whenever those semantics or the custom EZKL setup
# implementation change in a way that can alter settings, compiled circuits,
# PKs, or VKs.
EZKL_SETUP_IDENTITY = {
    "setup_identity_version": 2,
    "backend": "ezkl-upstream-v23",
    "settings_generation": "gen_settings_then_calibrate_with_fallback",
    "calibration_target": "resources",
    "proof_type": "single",
    "disable_selector_compression": False,
}


class RequestBuilder:
    """Materialize one inference request into independently executable proof jobs."""

    def __init__(
        self, logger: logging.Logger, witness_preparation: str = "independent",
        max_propagated_scale: int = 16, allow_boundary_rescale: bool = True,
        preparation_cache_enabled: bool | None = None,
        prover_threads: int | None = None,
    ):
        self.logger = logger
        self.witness_preparation = witness_preparation
        self.max_propagated_scale = max_propagated_scale
        self.allow_boundary_rescale = allow_boundary_rescale
        self.preparation_cache_enabled = preparation_cache_enabled
        self.prover_threads = prover_threads

    def build_jobs(
        self,
        request,
        shared_storage: SharedStorage,
        setup_store: SetupStoreConfig,
        max_retries: int,
        transfer_only: bool = False,
        *,
        on_job_ready: Callable[[ProofJob], None] | None = None,
        on_plan: Callable[[int], None] | None = None,
        on_resources=None,
    ) -> List[ProofJob]:
        from zkinfer.profiling.transfer_metrics import capture
        with capture() as transfers:
            try:
                return self._build_jobs_with_workspace(request, shared_storage, setup_store, max_retries,
                    transfer_only, on_job_ready=on_job_ready, on_plan=on_plan, on_resources=on_resources)
            finally:
                request.preparation_metrics["s3_transfers"] = dict(transfers)

    def _build_jobs_with_workspace(self, request, shared_storage, setup_store, max_retries,
                                    transfer_only=False, *, on_job_ready=None, on_plan=None, on_resources=None):
        if getattr(shared_storage, "backend", "filesystem") == "s3":
            # All request-local preparation files can be removed after the
            # descriptors have been published. They never back filesystem refs.
            with tempfile.TemporaryDirectory(prefix=".prepare-", dir=request.run_dir) as workspace:
                return self._build_jobs(request, shared_storage, setup_store, max_retries,
                                        transfer_only, on_job_ready=on_job_ready,
                                        on_plan=on_plan, on_resources=on_resources, workspace=Path(workspace))
        return self._build_jobs(request, shared_storage, setup_store, max_retries,
                                transfer_only, on_job_ready=on_job_ready, on_plan=on_plan, on_resources=on_resources)

    def _build_jobs(self, request, shared_storage, setup_store, max_retries,
                    transfer_only=False, *, on_job_ready=None, on_plan=None, on_resources=None, workspace=None):
        # transfer_only is retained only for compatibility with historical tests
        # and stored runtime state. New configuration cannot enable it.
        materialized_partitions = list(self._load_or_split_model(request))
        if not materialized_partitions:
            raise ValueError("Request contains no partitions")
        if on_plan is not None:
            on_plan(len(materialized_partitions))
        jobs: List[ProofJob] = []
        total_model_store_time = 0.0
        total_input_store_time = 0.0

        cache_enabled = (setup_store.enabled if self.preparation_cache_enabled is None
                         else self.preparation_cache_enabled)
        remote = getattr(shared_storage, "backend", "filesystem") == "s3"
        if remote:
            from zkinfer.storage.remote_cache import local_prefix, restore_group, publish_bundle, local_group
            from zkinfer.storage import s3
            from zkinfer.storage.partition_cache import metadata
            from zkinfer.storage.shared_store import sha256_file
            local_cache = setup_store.local_cache_path
            persist = setup_store.persist_downloads
            circuit_roots = {}
            if not local_cache:
                raise ValueError("S3 preparation requires a local cache path")
        circuit_sources = {}
        model_refs = {}
        namespaces = {}

        def partition_path(partition):
            if partition.name in namespaces:
                return namespaces[partition.name]
            model_bytes = partition.model.SerializeToString()
            nodes = getattr(getattr(partition.model, "graph", None), "node", ())
            label = "monolithic" if request.split_mode == "none" else "_".join(
                dict.fromkeys(node.op_type.lower() for node in nodes)
            ) or "partition"
            args = (Path(request.onnx_model_path).stem, partition.parent_hash, model_bytes, label)
            namespace = shared_storage.partition_path(
                *args, split_mode=request.split_mode,
                ops_per_chunk=request.ops_per_chunk,
                simplify_model=getattr(request, "simplify_model", False),
                bind=not (self.witness_preparation == "upfront" and not (cache_enabled or setup_store.enabled)),
            )
            namespaces[partition.name] = namespace
            return namespace

        def model_path_for_partition(partition, directory):
            nonlocal total_model_store_time
            started = time.perf_counter()
            model_bytes = partition.model.SerializeToString()
            if remote:
                if cache_enabled or setup_store.enabled:
                    namespace = partition_path(partition)
                    candidate = Path(local_cache) / namespace / "model.onnx"
                    if not persist:
                        if candidate.is_file() and sha256_file(candidate) == hashlib.sha256(model_bytes).hexdigest():
                            local_model = candidate
                        else:
                            local_model = Path(directory) / "model.onnx"
                            local_model.write_bytes(model_bytes)
                        ref = shared_storage.put_model(model_bytes, partition_path=namespace)
                        model_refs[partition.name] = ref
                        total_model_store_time += time.perf_counter() - started
                        return str(local_model)
                    local_store = SharedStorage("filesystem", local_cache, str(Path(directory) / "requests"))
                    nodes = getattr(getattr(partition.model, "graph", None), "node", ())
                    label = "monolithic" if request.split_mode == "none" else "_".join(dict.fromkeys(node.op_type.lower() for node in nodes)) or "partition"
                    local_store.partition_path(Path(request.onnx_model_path).stem, partition.parent_hash, model_bytes, label,
                        split_mode=request.split_mode, ops_per_chunk=request.ops_per_chunk, simplify_model=getattr(request, "simplify_model", False))
                    local_model = Path(local_store.put_model(model_bytes, partition_path=namespace).uri)
                    ref = shared_storage.put_model(model_bytes, partition_path=namespace)
                else:
                    local_model = Path(directory) / "model.onnx"
                    local_model.write_bytes(model_bytes)
                    ref = shared_storage._put_bytes(model_bytes, os.path.join(shared_storage.requests_root, request.request_id, "models", partition.name + ".onnx"), validate_existing=True)
                model_refs[partition.name] = ref
                total_model_store_time += time.perf_counter() - started
                return str(local_model)
            if cache_enabled or setup_store.enabled:
                ref = shared_storage.put_model(model_bytes, partition_path=partition_path(partition))
            else:
                uri = str(directory / "model.onnx")
                ref = shared_storage._put_bytes(model_bytes, uri, validate_existing=True)
            model_refs[partition.name] = ref
            total_model_store_time += time.perf_counter() - started
            return ref.uri

        def profile_path(partition):
            root = setup_store.resource_profiles_root_dir or setup_store.root_dir
            filename = "resource_profile.json" if setup_store.enabled else "cold_resource_profile.json"
            threads = "rayon-auto" if self.prover_threads is None else f"rayon-{self.prover_threads}"
            return os.path.join(root, partition_path(partition), threads, filename)

        if on_resources is not None:
            resources = {}
            for partition in materialized_partitions:
                profile = self._load_resource_profile(partition.name, profile_path(partition), setup_store)
                duration = float(get_profile_estimates(profile).get("job_runtime_s") or 0.0)
                peak = max_stage_memory_gb(profile)
                if duration <= 0 or peak <= 0:
                    raise ValueError(f"Missing planned resource profile for {partition.name}")
                resources[partition.name] = [duration, peak]
            on_resources(resources)

        def materialize_job(index, partition, prepared_part=None):
            nonlocal total_model_store_time, total_input_store_time
            model_write_time = 0.0
            identity = dict(EZKL_SETUP_IDENTITY)
            if prepared_part is not None:
                identity.update(prepared_part.artifact_identity())
            if transfer_only:
                model_ref = ArtifactRef.empty()
                setup_key = partition.sub_hash
                setup_ref = ArtifactRef.empty()
            else:
                model_bytes = partition.model.SerializeToString()
                setup_key = shared_storage.setup_key_for_model(
                    model_bytes,
                    identity,
                )
                started = time.perf_counter()
                namespace = partition_path(partition)
                model_ref = model_refs.get(partition.name)
                if model_ref is None:
                    model_ref = shared_storage.put_model(model_bytes, setup_key=setup_key, partition_path=namespace)
                setup_ref = shared_storage.setup_ref(setup_key, partition_path=namespace)
                model_write_time = time.perf_counter() - started
                total_model_store_time += model_write_time

            # Scheduling history is reusable even when circuit/PK/VK reuse is off.
            # Keep forced-cold observations separate from reuse-enabled history.
            resource_profile_path = None
            update_history = getattr(setup_store, "resource_profiles_update_history", None)
            if update_history is None:
                update_history = setup_store.resource_profiles_enabled
            if (setup_store.resource_profiles_enabled or update_history) and not transfer_only:
                profile_root = setup_store.resource_profiles_root_dir or setup_store.root_dir
                filename = "resource_profile.json" if setup_store.enabled else "cold_resource_profile.json"
                thread_label = "rayon-auto" if self.prover_threads is None else f"rayon-{self.prover_threads}"
                resource_profile_path = os.path.join(profile_root, namespace, thread_label, filename)
            profiling_data = (
                self._load_resource_profile(partition.name, resource_profile_path, setup_store)
                if resource_profile_path and setup_store.resource_profiles_enabled else {}
            )
            if profiling_data and profiling_data.get("setup_key") != setup_key:
                profiling_data = {}
            profile_estimates = get_profile_estimates(profiling_data)
            predicted_duration_s = float(profile_estimates.get("job_runtime_s") or 0.0)
            predicted_peak_memory_gb = max_stage_memory_gb(profiling_data)
            partition_id = f"{index:05d}_{setup_key[:16]}"
            output_prefix_ref = shared_storage.proof_prefix(request.request_id, partition_id)

            started = time.perf_counter()
            input_data = partition.input_data
            if prepared_part is not None:
                from zkinfer.backends.ezkl.preparation import PREPARED_INPUT_KIND, file_digest

                def artifact(path, digest=None):
                    if remote:
                        digest = digest or file_digest(path)
                        prefix = os.path.join(shared_storage.setup_root, namespace)
                        uri = None
                        if cache_enabled and path.name in ("settings.json", "network.compiled"):
                            from zkinfer.storage.remote_cache import read_metadata
                            entry = read_metadata(shared_storage.s3_bucket, prefix).get("circuit", {})
                            if entry.get("sha256", {}).get(path.name) == digest:
                                uri = entry.get("objects", {}).get(path.name, prefix + "/" + path.name)
                        if uri is None:
                            uri = os.path.join(shared_storage.requests_root, request.request_id, "prepared", partition_id, path.name)
                            if not s3.exists(shared_storage.s3_bucket, uri):
                                s3.upload_file(str(path), shared_storage.s3_bucket, uri)
                        return ArtifactRef("s3", uri, s3_bucket=shared_storage.s3_bucket, sha256=digest, size_bytes=path.stat().st_size).to_dict()
                    return ArtifactRef(
                        "filesystem", str(path.resolve()),
                        sha256=digest or file_digest(path), size_bytes=path.stat().st_size,
                    ).to_dict()

                input_data = {
                    "kind": PREPARED_INPUT_KIND,
                    "circuit_cache_enabled": cache_enabled,
                    "request_id": request.request_id,
                    "partition_name": partition.name,
                    "setup_key": setup_key,
                    "settings": artifact(prepared_part.settings_path, identity["settings_sha256"]),
                    "compiled": artifact(prepared_part.compiled_path, identity["compiled_sha256"]),
                    "witness": artifact(prepared_part.witness_path),
                    "input_specs": [asdict(spec) for spec in prepared_part.input_specs],
                    "output_specs": [asdict(spec) for spec in prepared_part.output_specs],
                }
            if prepared_part is not None:
                source = circuit_sources.get(partition.name, "local")
                status = ("hit (" + ("S3" if source == "remote" else "local") + ")") if prepared_part.metrics.get("setup_cache_hit") else ("miss" if cache_enabled else "disabled")
                logging.getLogger("zkinfer.preparation.progress").info("Partition %s | Circuit cache %s", partition.name, status)
            input_ref = shared_storage.put_input(
                request.request_id,
                partition_id + (".prepared" if prepared_part is not None else ""),
                input_data,
            )
            input_write_time = time.perf_counter() - started
            total_input_store_time += input_write_time

            job = ProofJob(
                inference_request_name=request.name,
                model_name=partition.name,
                inference_request_id=request.request_id,
                model_ref=model_ref,
                input_ref=input_ref,
                setup_cache_ref=setup_ref,
                output_prefix_ref=output_prefix_ref,
                profiling_file_path=resource_profile_path,
                model_write_time=model_write_time,
                input_write_time=input_write_time,
                profiling_data=profiling_data,
                cache_metrics={
                    "circuit_cache_enabled": cache_enabled,
                    "circuit_local_hit": bool(prepared_part.metrics.get("setup_cache_hit")) and circuit_sources.get(partition.name, "local") == "local" if prepared_part is not None else None,
                    "circuit_remote_hit": bool(prepared_part.metrics.get("setup_cache_hit")) and circuit_sources.get(partition.name) == "remote" if prepared_part is not None else None,
                },
                predicted_duration_s=predicted_duration_s,
                predicted_peak_memory_gb=predicted_peak_memory_gb,
                artifact_key=setup_key,
                max_retries=max_retries,
                parent_model_hash=partition.parent_hash,
                model_hash=partition.sub_hash,
            )
            jobs.append(job)
            if on_job_ready is not None:
                on_job_ready(job)

        prepared = {}
        request.preparation_metrics["preparation_cache_enabled"] = cache_enabled
        request.preparation_metrics["preparation_dispatch"] = "streaming" if on_job_ready else "batch"
        request.preparation_metrics["witness_preparation_mode"] = self.witness_preparation
        if self.witness_preparation == "upfront":
            if transfer_only:
                raise ValueError("Upfront preparation requires proving storage")
            from zkinfer.backends.ezkl.preparation import prepare_partitions
            import resource
            started = time.perf_counter()
            publication_s = 0.0
            by_name = {part.name: (index, part) for index, part in enumerate(materialized_partitions)}

            def circuit_root(partition):
                if not remote:
                    return Path(shared_storage.setup_root) / partition_path(partition)
                prefix = os.path.join(shared_storage.setup_root, partition_path(partition))
                root = local_prefix(local_cache, shared_storage.setup_root, prefix)
                compatible = lambda entry: set(entry.get("sha256", {})) == {"settings.json", "network.compiled"}
                if local_group(root, "circuit", compatible):
                    circuit_sources[partition.name] = "local"
                else:
                    if not persist or metadata(root).get("circuit"):
                        root = workspace / "circuits" / partition_path(partition)
                    entry, _ = restore_group(shared_storage.s3_bucket, prefix, root, "circuit", compatible)
                    circuit_sources[partition.name] = "remote" if entry else "miss"
                circuit_roots[partition.name] = root
                return root

            def persist_circuit(partition, part):
                if remote and cache_enabled:
                    prefix = os.path.join(shared_storage.setup_root, partition_path(partition))
                    root = circuit_roots[partition.name]
                    info = metadata(root)
                    if info.get("circuit"):
                        publish_bundle(shared_storage.s3_bucket, prefix, info, "circuit",
                                       {name: root / name for name in ("settings.json", "network.compiled")})

            def publish_prepared(part):
                nonlocal publication_s
                index, partition = by_name[part.name]
                publish_started = time.perf_counter()
                persist_circuit(partition, part)
                materialize_job(index, partition, part)
                publication_s += time.perf_counter() - publish_started

            prepared = prepare_partitions(
                materialized_partitions,
                (workspace / "prepared" if remote else Path(shared_storage.requests_root) / request.request_id / "prepared"),
                cache_root=(Path((local_cache if persist else workspace / "circuits") if remote else shared_storage.setup_root) if cache_enabled else None),
                cache_root_for_partition=circuit_root if cache_enabled else None,
                model_path_for_partition=model_path_for_partition,
                max_propagated_scale=self.max_propagated_scale,
                allow_rescale=self.allow_boundary_rescale,
                on_prepared=publish_prepared if on_job_ready else None,
            )
            metrics = request.preparation_metrics
            metrics["preparation_wall_time(s)"] = time.perf_counter() - started
            metrics["upfront_preparation_time(s)"] = max(0.0, metrics["preparation_wall_time(s)"] - publication_s)
            # Linux RSS high-water mark of the isolated preparation process.
            metrics["preparation_process_max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            for field in ("setup_time_s", "calibration_time_s", "compilation_time_s", "witness_time_s",
                          "witness_bytes", "compiled_bytes", "rescaled_inputs", "setup_cache_hit"):
                metrics[f"upfront_{field}"] = sum(part.metrics[field] for part in prepared.values())
            metrics["upfront_partition_count"] = len(prepared)
            if request.reports_dir:
                from zkinfer.backends.ezkl.preparation import write_json
                write_json(Path(request.reports_dir) / "witness_preparation.json",
                           {name: part.metrics for name, part in prepared.items()})

        if not (self.witness_preparation == "upfront" and on_job_ready is not None):
            for index, partition in enumerate(materialized_partitions):
                if remote and partition.name in prepared:
                    persist_circuit(partition, prepared[partition.name])
                materialize_job(index, partition, prepared.get(partition.name))

        request.preparation_metrics["artifact_model_store_time(s)"] = total_model_store_time
        request.preparation_metrics["artifact_input_store_time(s)"] = total_input_store_time
        request.preparation_metrics["input_upload_wall_time(s)"] = total_input_store_time
        request.preparation_metrics["input_upload_service_time(s)"] = total_input_store_time
        request.preparation_metrics["input_upload_workers"] = 1

        self.logger.info(
            "Materialized %d jobs into setup/request storage in %.3fs model + %.3fs input",
            len(jobs),
            total_model_store_time,
            total_input_store_time,
        )
        return jobs

    def _load_or_split_model(self, request):
        # Model execution is needed only for request preparation, not for
        # coordinator recovery, result handling, or control-plane tests.
        from zkinfer.graph.onnx_splitter import split_onnx_model_with_inputs

        split_mode = (request.split_mode or "none").lower()
        self.logger.info(
            "Preparing request %s using split_mode=%s operators_per_partition=%s simplify_model=%s",
            request.request_id,
            split_mode,
            request.ops_per_chunk,
            getattr(request, "simplify_model", False),
        )
        return split_onnx_model_with_inputs(
            model_path=request.onnx_model_path,
            input_data_path=request.input_data_path,
            split_mode=split_mode,
            split_group_size=request.ops_per_chunk,
            simplify_model=getattr(request, "simplify_model", False),
            simplified_model_path=getattr(request, "simplified_model_path", None),
            input_shapes=getattr(request, "input_shapes", None),
            model_name=request.name,
            metrics=request.preparation_metrics,
            **({"strict_boundaries": True} if self.witness_preparation == "upfront" else {}),
        )

    def _load_resource_profile(
        self,
        model_name: str,
        resource_profile_path: str,
        setup_store: SetupStoreConfig,
    ) -> Dict[str, Any]:
        if not exists(
            resource_profile_path,
            storage_type=setup_store.backend,
            s3_bucket=setup_store.s3_bucket,
        ):
            self.logger.info(
                "Resource profile not found for %s at %s; using conservative defaults",
                model_name,
                resource_profile_path,
            )
            return {}
        return load_json(
            resource_profile_path,
            storage_type=setup_store.backend,
            s3_bucket=setup_store.s3_bucket,
        )
