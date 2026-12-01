"""S3 materialization with digest checks and immutable commit markers.

New bundles publish files at unique object keys, then conditionally create
metadata.json. Existing uploaded filesystem bundles use their original names.
"""
import json
import os
import tempfile
import uuid
from pathlib import Path
from zkinfer.storage import s3
from zkinfer.storage.partition_cache import checked_digest, partition_lock, metadata, matches, save_metadata

def fetch_file(bucket, key, destination, digest):
    if not digest:
        raise ValueError("Remote artifact lacks digest")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and checked_digest(destination) == digest:
        return 0
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=".download-")
    os.close(fd)
    try:
        s3.download_file(bucket, key, name)
        if checked_digest(name) != digest:
            raise ValueError(f"Remote artifact hash mismatch: {key}")
        size = Path(name).stat().st_size
        os.chmod(name, 0o444)
        os.replace(name, destination)
        return size
    finally:
        Path(name).unlink(missing_ok=True)

def read_metadata(bucket, prefix):
    key = prefix.rstrip("/") + "/metadata.json"
    return s3.get_json(bucket, key) if s3.exists(bucket, key) else {}

def restore_group(bucket, prefix, local_root, group, expected=None):
    """Restore one committed group; caller owns no locks."""
    with partition_lock(local_root) as root:
        local = metadata(root)
        entry = local.get(group, {})
        def compatible(entry):
            return bool(entry) and (expected is None or expected(entry))
        if compatible(entry) and matches(root, entry.get("sha256", {})):
            return entry, 0
        remote = read_metadata(bucket, prefix)
        entry = remote.get(group, {})
        if not compatible(entry):
            return None, 0
        hashes = entry.get("sha256", {})
        if not hashes or any(name not in ("settings.json","network.compiled","pk.json","vk.json") for name in hashes):
            raise ValueError("Invalid remote bundle metadata")
        count = 0
        for name, digest in hashes.items():
            key = entry.get("objects", {}).get(name, prefix.rstrip("/") + "/" + name)
            count += fetch_file(bucket, key, root / name, digest)
        local[group] = entry
        save_metadata(root, local)
        return entry, count

def publish_bundle(bucket, prefix, info, group, sources):
    """Publish complete bundle with a single conditional metadata commit."""
    if read_metadata(bucket, prefix).get(group):
        return 0, False
    entry = dict(info[group])
    token = uuid.uuid4().hex
    objects = {}
    count = 0
    for name, source in sources.items():
        source = Path(source)
        if checked_digest(source) != entry["sha256"][name]:
            raise ValueError("Local bundle changed before publication")
        key = f"{prefix.rstrip('/')}/.objects/{token}/{name}"
        s3.upload_file(str(source), bucket, key)
        count += source.stat().st_size
        objects[name] = key
    entry["objects"] = objects
    committed = s3.put_bytes_once(json.dumps({group: entry}, sort_keys=True).encode(),
                                  bucket, prefix.rstrip("/") + "/metadata.json")
    if not committed:
        for key in objects.values():
            s3.delete_file(bucket, key)
    return count, committed

def local_prefix(cache_root, bucket, prefix):
    parts = Path(prefix).parts
    if not bucket or Path(bucket).name != bucket or bucket in (".", "..") or not parts or any(p in ("..", ".", "/") for p in parts):
        raise ValueError("Invalid remote cache prefix")
    return Path(cache_root) / bucket / Path(*parts)
