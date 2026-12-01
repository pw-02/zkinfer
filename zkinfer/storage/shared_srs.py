"""Persistent, digest-addressed SRS files for distributed research runs."""
import re
import logging
from pathlib import Path

from zkinfer.storage import s3
from zkinfer.storage.partition_cache import checked_digest, partition_lock
from zkinfer.storage.remote_cache import fetch_file, read_metadata

LOG = logging.getLogger(__name__)


def object_key(digest, filename):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid SRS SHA-256")
    if not re.fullmatch(r"(?:kzg|ipa)[0-9]+\.srs", filename):
        raise ValueError("Invalid SRS filename")
    return f"srs/by-sha256/{digest}/{filename}"


def resolve_srs(bucket, root, filename, digest):
    key = object_key(digest, filename)
    root = Path(root).expanduser().resolve()
    dest = root / "by-sha256" / digest / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    with partition_lock(dest.parent):
        if dest.is_file() and checked_digest(dest) == digest:
            return dest
        original = root / filename
        if original.is_file() and checked_digest(original) == digest:
            return original
        LOG.info("Downloading required SRS %s", key)
        fetch_file(bucket, key, dest, digest)
        return dest


def publish_srs(bucket, path):
    path = Path(path)
    digest = checked_digest(path)
    key = object_key(digest, path.name)
    if not s3.exists(bucket, key):
        LOG.info("Publishing SRS %s", key)
        s3.upload_file(str(path), bucket, key)
    return digest


def seed_backups(bucket, root):
    """Import saved SRS variants once, without touching the proving-key cache."""
    root = Path(root).expanduser()
    for path in sorted(root.rglob("*.srs")):
        publish_srs(bucket, path)


def cached_srs(ref, representation, setup_key, filename, root, circuit_hashes):
    from zkinfer.runtime.node.artifact_transfer import representation_root
    entry = read_metadata(ref.s3_bucket, str(representation_root(ref.uri, representation))).get("keys", {})
    if (entry.get("setup_key") != setup_key
            or entry.get("representation") != representation
            or entry.get("circuit_sha256") != circuit_hashes
            or set(entry.get("sha256", {})) != {"pk.json", "vk.json"}):
        return None
    digest = entry.get("srs_sha256")
    if not digest:
        return None
    # Fail clearly rather than silently regenerating an otherwise reusable key.
    return resolve_srs(ref.s3_bucket, root, filename, digest)


def verification_srs(bundle, root, filename):
    digest = bundle.manifest.get("srs_sha256")
    bucket = bundle.manifest.get("srs_bucket")
    if digest and bucket:
        return resolve_srs(bucket, root, filename, digest)
    root = Path(root)
    return root if root.is_file() else root / filename
