"""Mirror the normal partition cache on S3; metadata commits complete groups."""
import json
import os
import tempfile
import time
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

def local_group(root, group, expected=None):
    """Read a complete immutable local group without creating directories."""
    root = Path(root)
    entry = metadata(root).get(group, {})
    if entry and (expected is None or expected(entry)) and matches(root, entry.get("sha256", {})):
        return entry
    return None


def restore_group(bucket, prefix, local_root, group, expected=None):
    """Restore one committed group; caller owns no locks."""
    with partition_lock(local_root) as root:
        local = metadata(root)
        entry = local.get(group, {})
        def compatible(entry):
            return bool(entry) and (expected is None or expected(entry))
        if compatible(entry) and matches(root, entry.get("sha256", {})):
            return entry, 0
        if entry and not compatible(entry):
            return None, 0  # Never overwrite a committed local slot.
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
        entry = dict(entry)
        entry.pop("objects", None)  # Local metadata describes canonical local files.
        local[group] = entry
        save_metadata(root, local)
        return entry, count

def publish_bundle(bucket, prefix, info, group, sources):
    """Serialize publishers with a temporary S3 lock; commit metadata last.

    A crashed publisher may leave a lock. Remove it only after confirming
    the publisher is stopped. Incomplete files are never treated as a hit.
    """
    prefix = prefix.rstrip("/")
    lock = prefix + "/.publish-lock"
    entry = dict(info[group])
    entry.pop("objects", None)
    deadline = time.monotonic() + 120
    while True:
        if read_metadata(bucket, prefix).get(group):
            return 0, False
        if s3.put_bytes_once(b"publication in progress", bucket, lock):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"S3 cache publication lock busy: {lock}")
        time.sleep(1)
    try:
        remote = read_metadata(bucket, prefix)
        if remote.get(group):
            return 0, False
        if remote:
            raise ValueError(f"Unexpected existing metadata at {prefix}")
        count = 0
        for name, source in sources.items():
            source = Path(source)
            if checked_digest(source) != entry["sha256"][name]:
                raise ValueError("Local bundle changed before publication")
            s3.upload_file(str(source), bucket, prefix + "/" + name)
            count += source.stat().st_size
        committed = s3.put_bytes_once(json.dumps({group: entry}, sort_keys=True).encode(),
                                      bucket, prefix + "/metadata.json")
        if not committed:
            raise RuntimeError(f"Concurrent metadata publication at {prefix}")
        return count, True
    finally:
        s3.delete_file(bucket, lock)

def local_prefix(cache_root, remote_root, prefix):
    """Map S3 cache keys to the same relative path in cache.path."""
    base = Path(remote_root)
    path = Path(prefix)
    if path.is_absolute() or ".." in path.parts or base.is_absolute() or ".." in base.parts:
        raise ValueError("Invalid remote cache prefix")
    return Path(cache_root) / path.relative_to(base)
