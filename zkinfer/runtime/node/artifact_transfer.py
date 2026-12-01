"""Resolve immutable filesystem artifacts without copying them."""
from pathlib import Path
import logging
import time

from zkinfer.storage import s3
from zkinfer.storage.partition_cache import (
    checked_digest, matches, metadata, partition_lock, publish_group,
)


def representation_root(root, representation):
    if representation not in ("full", "reduced", "compact"):
        raise ValueError("Invalid proving-key representation")
    return Path(root) / representation


def remote_key_prefix(ref, representation, srs_digest):
    """Reuse compatible legacy slots; isolate keys for different SRS bytes."""
    from zkinfer.storage.remote_cache import read_metadata
    prefix = str(representation_root(ref.uri, representation))
    entry = read_metadata(ref.s3_bucket, prefix).get("keys", {})
    if entry and srs_digest and entry.get("srs_sha256") != srs_digest:
        if len(srs_digest) != 64 or any(c not in "0123456789abcdef" for c in srs_digest):
            raise ValueError("Invalid SRS SHA-256")
        return f"{prefix}/srs-{srs_digest}"
    return prefix


class ArtifactTransfer:
    SETUP_FILES = ("settings.json", "network.compiled", "pk.json", "vk.json")
    KEY_FILES = ("pk.json", "vk.json")

    def __init__(self, workspace, local_cache=None, remote_root=None, persist_downloads=False):
        self.workspace = Path(workspace)
        self.local_cache = local_cache
        self.remote_root = remote_root
        self.persist_downloads = persist_downloads

    def materialize(self, ref, filename, reusable=False):
        if ref.is_empty:
            raise ValueError("Cannot materialize empty artifact")
        started = time.perf_counter()
        if ref.backend == "filesystem":
            path = Path(ref.uri)
            copied = 0
        elif ref.backend == "s3":
            path = None
            if reusable and self.local_cache and self.remote_root and ref.sha256:
                from zkinfer.storage.remote_cache import fetch_file, local_prefix, restore_group, local_group
                if ref.uri.startswith(self.remote_root.rstrip("/") + "/"):
                    candidate = local_prefix(self.local_cache, self.remote_root, ref.uri)
                    if candidate.name in ("settings.json", "network.compiled"):
                        prefix = str(Path(ref.uri).parent)
                        compatible = lambda info: (info.get("sha256", {}).get(candidate.name) == ref.sha256
                            and set(info.get("sha256", {})) == {"settings.json", "network.compiled"})
                        if local_group(candidate.parent, "circuit", compatible):
                            path, copied = candidate, 0
                        elif self.persist_downloads:
                            entry, copied = restore_group(ref.s3_bucket, prefix, candidate.parent, "circuit", compatible)
                            if entry:
                                path = candidate
                    elif candidate.name == "model.onnx":
                        if candidate.is_file() and checked_digest(candidate) == ref.sha256:
                            path, copied = candidate, 0
                        elif self.persist_downloads:
                            with partition_lock(candidate.parent):
                                if not candidate.exists() or checked_digest(candidate) == ref.sha256:
                                    copied = fetch_file(ref.s3_bucket, ref.uri, candidate, ref.sha256)
                                    path = candidate
            if path is None:
                self.workspace.mkdir(parents=True, exist_ok=True)
                path = self.workspace / filename
                s3.download_file(ref.s3_bucket, ref.uri, str(path))
                copied = path.stat().st_size
        else:
            raise ValueError(f"Unsupported backend: {ref.backend}")
        size = path.stat().st_size
        if ref.sha256 and checked_digest(path) != ref.sha256:
            raise ValueError(f"Artifact hash mismatch: {ref.uri}")
        return str(path), {
            "uri": ref.uri, "backend": ref.backend, "bytes_downloaded": copied,
            "bytes_referenced": size if ref.backend == "filesystem" else 0,
            "materialize_time(s)": time.perf_counter() - started,
            "local_path": str(path),
        }

    def restore_setup(self, ref, setup_key, directory, prepared, srs_digest=None, representation="full"):
        started = time.perf_counter()
        files = self.KEY_FILES if prepared else self.SETUP_FILES
        metrics = {"setup_key": setup_key, "shared_setup_uri": ref.uri,
                   "files": {}, "paths": {}, "bytes_downloaded": 0, "bytes_referenced": 0,
                   "local_hit": False, "remote_hit": False}
        if not ref.is_empty and ref.backend == "filesystem":
            with partition_lock(ref.uri) as root:
                root = representation_root(root, representation)
                info = metadata(root).get("keys", {})
                hashes = info.get("sha256", {})
                if (info.get("setup_key") == setup_key
                        and info.get("representation") == representation
                        and info.get("srs_sha256") == srs_digest
                        and set(hashes) == set(files) and matches(root, hashes)):
                    metrics["local_hit"] = True
                    for name in files:
                        path = root / name
                        metrics["paths"][name] = str(path)
                        size = path.stat().st_size
                        metrics["bytes_referenced"] += size
                        metrics["files"][name] = {"bytes": size, "source": "shared_filesystem"}
        elif not ref.is_empty and ref.backend == "s3":
            from zkinfer.storage.remote_cache import local_prefix, restore_group, local_group
            prefix = remote_key_prefix(ref, representation, srs_digest)
            root = local_prefix(self.local_cache, self.remote_root, prefix)
            compatible = lambda info: (info.get("setup_key") == setup_key and info.get("representation") == representation
                and info.get("srs_sha256") == srs_digest and set(info.get("sha256", {})) == set(files))
            entry = local_group(root, "keys", compatible)
            local_hit = entry is not None
            count = 0
            if not local_hit:
                if not self.persist_downloads or metadata(root).get("keys"):
                    root = self.workspace / "keys" / representation
                entry, count = restore_group(ref.s3_bucket, prefix, root, "keys", compatible)
            if entry:
                metrics["bytes_downloaded"] = count
                metrics["local_hit"] = local_hit
                metrics["remote_hit"] = not local_hit
                if local_hit:
                    from zkinfer.storage.remote_cache import publish_bundle
                    uploaded, _ = publish_bundle(ref.s3_bucket, prefix, {"keys": entry}, "keys",
                                                  {name: root / name for name in files})
                    metrics["bytes_uploaded"] = uploaded
                for name in files:
                    path = root / name
                    metrics["paths"][name] = str(path)
                    metrics["files"][name] = {"bytes": path.stat().st_size, "source": "local" if local_hit else "s3"}
        metrics["restore_time(s)"] = time.perf_counter() - started
        return metrics

    def publish_setup(self, ref, setup_key, directory, prepared, srs_digest=None, circuit_hashes=None, representation="full"):
        started = time.perf_counter()
        count = 0
        if not ref.is_empty and ref.backend == "filesystem":
            with partition_lock(ref.uri) as root:
                canonical = metadata(root).get("circuit", {}).get("sha256", {})
                root = representation_root(root, representation)
                root.mkdir(parents=True, exist_ok=True)
                info = metadata(root)
                if "keys" in info:
                    logging.getLogger(__name__).info("Key cache publication skipped: committed keys exist at %s", root)
                elif prepared and (not circuit_hashes or set(circuit_hashes) != {"settings.json", "network.compiled"}):
                    logging.getLogger(__name__).warning("Key cache publication skipped: missing prepared circuit hashes at %s", root)
                elif not prepared and canonical:
                    logging.getLogger(__name__).warning("Legacy key bundle cannot replace committed circuit at %s", root)
                else:
                    files = self.KEY_FILES if prepared else self.SETUP_FILES
                    sources = {name: Path(directory) / name for name in files}
                    hashes = {name: checked_digest(path) for name, path in sources.items()}
                    count = sum(path.stat().st_size for path in sources.values())
                    publish_group(root, info, "keys",
                                  {"setup_key": setup_key, "representation": representation, "sha256": hashes,
                                   "srs_sha256": srs_digest, "circuit_sha256": circuit_hashes}, sources)
        elif not ref.is_empty and ref.backend == "s3":
            from zkinfer.storage.remote_cache import local_prefix, publish_bundle
            if not prepared or not circuit_hashes or not srs_digest:
                raise ValueError("Remote key publication requires bound prepared circuit and SRS")
            prefix = remote_key_prefix(ref, representation, srs_digest)
            files = self.KEY_FILES
            sources = {name: Path(directory) / name for name in files}
            entry = {"setup_key": setup_key, "representation": representation,
                     "sha256": {name: checked_digest(path) for name, path in sources.items()},
                     "srs_sha256": srs_digest, "circuit_sha256": circuit_hashes}
            count, committed = publish_bundle(ref.s3_bucket, prefix, {"keys": entry}, "keys", sources)
            if committed and self.persist_downloads:
                root = local_prefix(self.local_cache, self.remote_root, prefix)
                with partition_lock(root) as root:
                    info = metadata(root)
                    publish_group(root, info, "keys", entry, sources)
            return {"bytes_uploaded": count, "bytes_published": count if committed else 0,
                    "publish_time(s)": time.perf_counter() - started}
        return {"bytes_uploaded": 0, "bytes_published": count,
                "publish_time(s)": time.perf_counter() - started}
