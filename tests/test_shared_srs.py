import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zkinfer.storage.shared_srs import sync_srs, require_srs


class SharedSRSTests(unittest.TestCase):
    def test_sync_only_downloads_mismatches(self):
        data = b"canonical"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kzg15.srs").write_bytes(b"wrong")
            (root / "kzg16.srs").write_bytes(data)
            with patch("zkinfer.storage.shared_srs.s3.exists", return_value=True), patch(
                "zkinfer.storage.shared_srs.s3.get_json",
                return_value={"kzg15.srs": digest, "kzg16.srs": digest}
            ), patch("zkinfer.storage.remote_cache.s3.download_file",
                     side_effect=lambda b, k, p: Path(p).write_bytes(data)) as dl:
                sync_srs("bucket", root)
                sync_srs("bucket", root)
                self.assertEqual(dl.call_count, 1)
                require_srs(root / "kzg15.srs")
                (root / "kzg17.srs").write_bytes(data)
                with self.assertRaises(RuntimeError):
                    require_srs(root / "kzg17.srs")
