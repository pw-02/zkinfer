import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zkinfer.storage.shared_srs import resolve_srs, object_key


class SharedSRSTests(unittest.TestCase):
    def test_download_once_and_keep_variants_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kzg15.srs").write_bytes(b"other")
            data = b"matching"
            digest = hashlib.sha256(data).hexdigest()
            with patch("zkinfer.storage.remote_cache.s3.download_file",
                       side_effect=lambda b, k, p: Path(p).write_bytes(data)) as download:
                first = resolve_srs("bucket", root, "kzg15.srs", digest)
                second = resolve_srs("bucket", root, "kzg15.srs", digest)
                self.assertEqual(first, second)
                self.assertEqual(first.read_bytes(), data)
                self.assertEqual(download.call_count, 1)
                self.assertEqual((root / "kzg15.srs").read_bytes(), b"other")

    def test_invalid_digest_rejected(self):
        with self.assertRaises(ValueError):
            object_key("../bad", "kzg15.srs")
