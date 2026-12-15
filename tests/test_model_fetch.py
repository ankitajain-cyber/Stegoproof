"""Tests for downloading and SHA-256 verifying production model files."""

import functools
import hashlib
import http.server
import json
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stegoproof.model_fetch import URL_ENV_VAR, ensure_model_files  # noqa: E402

PAYLOAD = b"fake checkpoint bytes" * 1000
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass


class ModelFetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._serve_dir = tempfile.TemporaryDirectory()
        Path(cls._serve_dir.name, "model.pt").write_bytes(PAYLOAD)
        handler = functools.partial(_QuietHandler, directory=cls._serve_dir.name)
        cls._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls._server.serve_forever, daemon=True).start()
        cls.base_url = f"http://127.0.0.1:{cls._server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls._server.shutdown()
        cls._server.server_close()
        cls._serve_dir.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.dest = self.work / "models"
        self.manifest = self.work / "model_manifest.json"

    def tearDown(self):
        self._tmp.cleanup()

    def _write_manifest(self, files, url=None):
        self.manifest.write_text(
            json.dumps({"release_url": self.base_url if url is None else url, "files": files}),
            encoding="utf-8",
        )

    def test_downloads_and_verifies(self):
        self._write_manifest({"model.pt": PAYLOAD_SHA})
        [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "downloaded")
        self.assertEqual((self.dest / "model.pt").read_bytes(), PAYLOAD)

    def test_second_run_verifies_existing_file(self):
        self._write_manifest({"model.pt": PAYLOAD_SHA})
        ensure_model_files(self.dest, self.manifest)
        [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "verified")

    def test_rejects_download_with_wrong_digest(self):
        self._write_manifest({"model.pt": "0" * 64})
        [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "failed")
        self.assertIn("SHA-256 mismatch", res["detail"])
        self.assertEqual(list(self.dest.iterdir()), [], "rejected download must leave no file behind")

    def test_reports_local_copy_that_differs(self):
        self._write_manifest({"model.pt": PAYLOAD_SHA})
        self.dest.mkdir()
        (self.dest / "model.pt").write_bytes(b"retrained locally")
        [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "mismatch")
        self.assertEqual((self.dest / "model.pt").read_bytes(), b"retrained locally")

    def test_missing_asset_reported_not_raised(self):
        self._write_manifest({"absent.pt": PAYLOAD_SHA})
        [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "failed")
        self.assertFalse((self.dest / "absent.pt").exists())

    def test_empty_or_missing_manifest_does_nothing(self):
        self._write_manifest({})
        self.assertEqual(ensure_model_files(self.dest, self.manifest), [])
        self.assertEqual(ensure_model_files(self.dest, self.work / "nope.json"), [])

    def test_env_var_overrides_release_url(self):
        self._write_manifest({"model.pt": PAYLOAD_SHA}, url="http://127.0.0.1:9/unused")
        with unittest.mock.patch.dict("os.environ", {URL_ENV_VAR: self.base_url}):
            [res] = ensure_model_files(self.dest, self.manifest)
        self.assertEqual(res["status"], "downloaded")


if __name__ == "__main__":
    unittest.main()
