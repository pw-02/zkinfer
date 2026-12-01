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
            transfer = ArtifactTransfer(Path(tmp)/"work", Path(tmp)/"cache", "storage/cache", persist_downloads=True)
            ref = ArtifactRef("s3", "storage/cache/part", s3_bucket="bucket")
            first = transfer.restore_setup(ref, "setup", tmp, True, "srs", "compact")
            self.assertEqual(first["bytes_downloaded"], 4)
            second = transfer.restore_setup(ref, "setup", tmp, True, "srs", "compact")
            self.assertEqual(second["bytes_downloaded"], 0)
            self.assertEqual(dl.call_count, 2)
            self.assertEqual(Path(second["paths"]["pk.json"]), Path(tmp)/"cache"/"part"/"compact"/"pk.json")
            self.assertFalse(transfer.restore_setup(ref, "setup", tmp, True, "srs", "full")["paths"])

    def test_nonpersistent_downloads_are_job_private(self):
        files = {"pk.json": b"pk", "vk.json": b"vk"}
        entry = {"setup_key": "setup", "representation": "compact",
                 "srs_sha256": "srs", "sha256": {
                     n: hashlib.sha256(v).hexdigest() for n,v in files.items()}}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.read_metadata", return_value={"keys": entry}
        ), patch("zkinfer.storage.remote_cache.s3.download_file",
                 side_effect=lambda b,k,p: Path(p).write_bytes(files[k.rsplit("/",1)[-1]])) as dl:
            cache = Path(tmp)/"cache"
            ref = ArtifactRef("s3", "storage/cache/part", s3_bucket="bucket")
            for i in range(2):
                with tempfile.TemporaryDirectory(dir=tmp) as job:
                    transfer = ArtifactTransfer(job, cache, "storage/cache")
                    result = transfer.restore_setup(ref, "setup", job, True, "srs", "compact")
                    self.assertEqual(result["bytes_downloaded"], 4)
                    self.assertTrue(Path(result["paths"]["pk.json"]).is_relative_to(job))
                self.assertFalse(Path(result["paths"]["pk.json"]).exists())
            self.assertFalse(cache.exists())
            self.assertEqual(dl.call_count, 4)

    def test_nonpersistent_publication_does_not_populate_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.publish_bundle", return_value=(4, True)
        ):
            cache = Path(tmp)/"cache"
            transfer = ArtifactTransfer(Path(tmp)/"work", cache, "storage/cache")
            source = Path(tmp)/"setup"
            source.mkdir()
            for name in ("pk.json", "vk.json"):
                (source/name).write_bytes(b"ok")
            ref = ArtifactRef("s3", "storage/cache/part", s3_bucket="bucket")
            result = transfer.publish_setup(ref, "setup", source, True, "srs",
                {"settings.json": "settings", "network.compiled": "compiled"}, "compact")
            self.assertEqual(result["bytes_uploaded"], 4)
            self.assertFalse(cache.exists())
            self.assertTrue((source/"pk.json").exists())

    def test_incompatible_srs_uses_separate_remote_slot(self):
        from zkinfer.runtime.node.artifact_transfer import remote_key_prefix
        digest = "a" * 64
        ref = ArtifactRef("s3", "storage/cache/part", s3_bucket="bucket")
        files = {"pk.json": b"pk", "vk.json": b"vk"}
        old = {"srs_sha256": "b" * 64}
        entry = {"setup_key": "setup", "representation": "full",
                 "srs_sha256": digest, "sha256": {
                     n: hashlib.sha256(v).hexdigest() for n, v in files.items()}}
        prefix = "storage/cache/part/full"
        def read(bucket, key):
            return {"keys": old} if key == prefix else {"keys": entry}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.read_metadata", side_effect=read
        ), patch("zkinfer.storage.remote_cache.s3.download_file",
                 side_effect=lambda b,k,p: Path(p).write_bytes(files[k.rsplit("/",1)[-1]])) as dl:
            self.assertEqual(remote_key_prefix(ref, "full", digest), prefix + "/srs-" + digest)
            transfer = ArtifactTransfer(Path(tmp)/"work", Path(tmp)/"cache", "storage/cache")
            result = transfer.restore_setup(ref, "setup", tmp, True, digest, "full")
            self.assertTrue(result["remote_hit"])
            self.assertTrue(all("/srs-" + digest + "/" in call.args[1] for call in dl.call_args_list))
            with patch("zkinfer.storage.remote_cache.publish_bundle", return_value=(4, True)) as publish:
                source = Path(tmp)/"source"
                source.mkdir()
                for name, value in files.items():
                    (source/name).write_bytes(value)
                transfer.publish_setup(ref, "setup", source, True, digest,
                                       {"settings.json":"s", "network.compiled":"c"}, "full")
                self.assertEqual(publish.call_args.args[1], prefix + "/srs-" + digest)

    def test_corrupt_download_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "zkinfer.storage.remote_cache.read_metadata",
            return_value={"keys": {"sha256": {"pk.json": "wrong"}}}
        ), patch("zkinfer.storage.remote_cache.s3.download_file",
                 side_effect=lambda b,k,p: Path(p).write_bytes(b"bad")):
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                restore_group("bucket", "prefix", tmp, "keys")
            self.assertFalse((Path(tmp)/"metadata.json").exists())
