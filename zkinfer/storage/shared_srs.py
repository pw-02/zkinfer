"""One immutable shared SRS set for distributed experiments.

Checksums ensure identical bytes, not trusted-setup provenance.
Only an operator-approved set should be initialized.
"""
import argparse
import json
import logging
import re
from pathlib import Path

from zkinfer.storage import s3
from zkinfer.storage.partition_cache import checked_digest, partition_lock
from zkinfer.storage.remote_cache import fetch_file

MANIFEST = "srs/canonical/manifest.json"
LOCAL_MANIFEST = ".shared-srs-manifest.json"
LOG = logging.getLogger(__name__)


def validate_manifest(entries):
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Empty or invalid canonical SRS manifest")
    for name, digest in entries.items():
        if not re.fullmatch(r"(?:kzg|ipa)[0-9]+\.srs", name):
            raise ValueError(f"Invalid SRS filename: {name}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid SRS digest: {name}")
    return entries


def object_key(name, digest):
    return f"srs/canonical/by-sha256/{digest}/{name}"


def initialize_srs(bucket, source):
    """Publish a chosen set once; never replace the committed manifest."""
    source = Path(source).expanduser()
    paths = sorted(source.glob("*.srs"))
    entries = validate_manifest({p.name: checked_digest(p) for p in paths if p.is_file()})
    if s3.exists(bucket, MANIFEST):
        if s3.get_json(bucket, MANIFEST) != entries:
            raise ValueError("Canonical SRS already initialized with a different set")
        return
    for name, digest in entries.items():
        key = object_key(name, digest)
        if not s3.exists(bucket, key):
            s3.upload_file(str(source / name), bucket, key)
    body = json.dumps(entries, sort_keys=True).encode()
    if not s3.put_bytes_once(body, bucket, MANIFEST):
        if s3.get_json(bucket, MANIFEST) != entries:
            raise ValueError("Concurrent initialization selected another SRS set")
    LOG.info("Canonical SRS initialized: %s files", len(entries))


def sync_srs(bucket, root):
    """Check local files and atomically replace only missing or mismatched SRS."""
    root = Path(root).expanduser().resolve()
    if not s3.exists(bucket, MANIFEST):
        raise RuntimeError("Canonical SRS not initialized; run shared_srs init first")
    entries = validate_manifest(s3.get_json(bucket, MANIFEST))
    with partition_lock(root):
        for name, digest in sorted(entries.items()):
            dest = root / name
            if dest.is_file() and checked_digest(dest) == digest:
                continue
            LOG.info("Downloading canonical SRS: %s", name)
            fetch_file(bucket, object_key(name, digest), dest, digest)
        import os
        import tempfile
        fd, tmp = tempfile.mkstemp(dir=root, prefix=".srs-manifest-")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(entries, stream, sort_keys=True)
            os.replace(tmp, root / LOCAL_MANIFEST)
        finally:
            Path(tmp).unlink(missing_ok=True)
    LOG.info("Canonical SRS ready: %s files", len(entries))


def require_srs(path):
    """Never silently generate independent SRS in a distributed run."""
    path = Path(path)
    entries = validate_manifest(json.loads((path.parent / LOCAL_MANIFEST).read_text()))
    digest = entries.get(path.name)
    if not digest or not path.is_file() or checked_digest(path) != digest:
        raise RuntimeError(f"Missing or incompatible canonical SRS: {path}; provision the required size centrally")


def initialize_public_srs(bucket, sizes):
    """Download EZKL public KZG parameters centrally, not independently."""
    import asyncio
    import inspect
    import tempfile
    import ezkl

    if s3.exists(bucket, MANIFEST):
        entries = validate_manifest(s3.get_json(bucket, MANIFEST))
        if all(f"kzg{k}.srs" in entries for k in sizes):
            LOG.info("Canonical SRS already initialized")
            return
        raise ValueError("Existing canonical manifest does not cover requested sizes")
    with tempfile.TemporaryDirectory(prefix="canonical-srs-") as tmp:
        for k in sizes:
            path = Path(tmp) / f"kzg{k}.srs"
            LOG.info("Retrieving EZKL public SRS: %s", path.name)
            async def download():
                result = ezkl.get_srs(logrows=k, srs_path=str(path))
                return await result if inspect.isawaitable(result) else result

            result = asyncio.run(download())
            if result is False or not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Public SRS unavailable: {path.name}")
        initialize_srs(bucket, tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "sync", "init-public"))
    parser.add_argument("bucket")
    parser.add_argument("directory", nargs="?")
    parser.add_argument("--min-logrows", type=int, default=15)
    parser.add_argument("--max-logrows", type=int, default=23)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.action == "init-public":
        if not 1 <= args.min_logrows <= args.max_logrows <= 30:
            parser.error("Invalid logrows range")
        initialize_public_srs(args.bucket, range(args.min_logrows, args.max_logrows + 1))
    else:
        if not args.directory:
            parser.error("directory is required for init and sync")
        (initialize_srs if args.action == "init" else sync_srs)(args.bucket, args.directory)


if __name__ == "__main__":
    main()
