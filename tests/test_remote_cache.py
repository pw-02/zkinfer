import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zkinfer.storage.remote_cache import restore_group
from zkinfer.runtime.node.artifact_transfer import ArtifactTransfer
from zkinfer.runtime.data_plane import ArtifactRef

class RemoteCacheTests(unittest.TestCase):
    def test_uploaded_compact_bundle_restores_then_hits_local_cache(self):
        files = {"pk.json": b"pk", "vk.json": b"vk"}
        entry = {"setup_key": "setup", "representation": "compact",
                 "srs_sha256": "srs", "sha256": {
                     n: hashlib.sha256(v).hexdigest() for n,v in files.items()}}
        def download(bucket, key, path):
            Path(path).write_bytes(files[key.rsplit("/",1)[-1]])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.read_metadata", side_effect=lambda bucket, prefix: {"keys": entry} if prefix.endswith("/compact") else {}
        ), patch("zkinfer.storage.remote_cache.s3.download_file", side_effect=download) as dl:
            transfer = ArtifactTransfer(Path(tmp)/"work", Path(tmp)/"cache", "storage/cache")
            ref = ArtifactRef("s3", "storage/cache/part", s3_bucket="bucket")
            first = transfer.restore_setup(ref, "setup", tmp, True, "srs", "compact")
            self.assertEqual(first["bytes_downloaded"], 4)
            second = transfer.restore_setup(ref, "setup", tmp, True, "srs", "compact")
            self.assertEqual(second["bytes_downloaded"], 0)
            self.assertEqual(dl.call_count, 2)
            self.assertEqual(Path(second["paths"]["pk.json"]), Path(tmp)/"cache"/"part"/"compact"/"pk.json")
            self.assertFalse(transfer.restore_setup(ref, "setup", tmp, True, "srs", "full")["paths"])

    def test_corrupt_download_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.read_metadata",
            return_value={"keys": {"sha256": {"pk.json": "wrong"}}}
        ), patch("zkinfer.storage.remote_cache.s3.download_file",
                 side_effect=lambda b,k,p: Path(p).write_bytes(b"bad")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                restore_group("bucket", "prefix", tmp, "keys")
            self.assertFalse((Path(tmp)/"metadata.json").exists())
