import contextlib
import hashlib
import http.server
import io
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import launcher

DATA = bytes(range(256)) * 20000
SHA = hashlib.sha256(DATA).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    drop_after = 0
    use_range = True
    requests = []

    def do_GET(self):
        header = self.headers.get("Range")
        Handler.requests.append(header)
        if self.path == "/missing":
            self.send_error(404)
            return
        start = int(re.match(r"bytes=(\d+)-", header)[1]) if header and self.use_range else 0
        body = DATA[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Handler.drop_after:
            body, Handler.drop_after = body[:Handler.drop_after], 0
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/model"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "model.safetensors"
        self.part = Path(tmp.name) / "model.safetensors.part"
        Handler.requests, Handler.drop_after, Handler.use_range = [], 0, True
        for p in (patch.object(launcher.time, "sleep"), contextlib.redirect_stdout(io.StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def get(self, url=None, sha=SHA):
        launcher.download(url or self.url, self.target, len(DATA), sha)

    def test_continues_after_a_dropped_connection(self):
        Handler.drop_after = 2_000_000
        self.get()
        self.assertEqual(self.target.read_bytes(), DATA)
        self.assertEqual(len(Handler.requests), 2)
        self.assertRegex(Handler.requests[1], r"bytes=[1-9]\d*-")
        self.assertFalse(self.part.exists())

    def test_resumes_a_partial_file_from_an_earlier_run(self):
        self.part.write_bytes(DATA[:3_000_000])
        self.get()
        self.assertEqual(Handler.requests, ["bytes=3000000-"])
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_restarts_when_the_server_ignores_range(self):
        Handler.use_range = False
        self.part.write_bytes(DATA[:3_000_000])
        self.get()
        self.assertEqual(self.target.read_bytes(), DATA)

    def test_wrong_hash_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            self.get(sha="0" * 64)
        self.assertFalse(self.target.exists() or self.part.exists())

    def test_refused_download_does_not_retry(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            self.get(self.url.replace("/model", "/missing"))
        self.assertEqual(len(Handler.requests), 1)

    def test_disk_full_is_reported_before_downloading(self):
        with patch.object(launcher.shutil, "disk_usage") as usage:
            usage.return_value.free = 1000
            with self.assertRaisesRegex(RuntimeError, "disk space"):
                self.get()
        self.assertEqual(Handler.requests, [])


class TestChecks(unittest.TestCase):
    def output_for(self, smi):
        out = io.StringIO()
        with patch.object(launcher.subprocess, "run", **smi), contextlib.redirect_stdout(out):
            launcher.check_gpu()
        return out.getvalue()

    def test_gpu_messages(self):
        def reply(text, capability):
            def run(command, **kwargs):
                if "compute_cap" not in command[1]:
                    return unittest.mock.Mock(stdout=text)
                if capability is None:
                    raise launcher.subprocess.CalledProcessError(2, command)
                return unittest.mock.Mock(stdout=capability)
            return {"side_effect": run}

        self.assertNotIn("WARNING", self.output_for(reply("NVIDIA GeForce RTX 5070 Ti, 621.47, 16303\n", "12.0\n")))
        self.assertNotIn("WARNING", self.output_for(reply("NVIDIA GeForce RTX 5070 Ti, 621.47, 16303\n", None)))
        self.assertIn("Driver 552 is too old", self.output_for(reply("NVIDIA GeForce RTX 3060, 552.12, 12288\n", "8.6")))
        self.assertIn("12 GB recommended", self.output_for(reply("NVIDIA GeForce GTX 1650, 581.1, 4096\n", "7.5")))
        self.assertIn("GPU is too old", self.output_for(reply("NVIDIA GeForce GTX 1080 Ti, 581.1, 11264\n", "6.1")))
        low = self.output_for(reply("NVIDIA GeForce RTX 4060, 581.1, 8188\n", "8.9"))
        self.assertIn("Low VRAM mode", low)
        self.assertNotIn("WARNING", low)
        self.assertIn("No NVIDIA GPU", self.output_for({"side_effect": FileNotFoundError()}))

    def test_extension_is_offered_only_when_missing_or_old(self):
        for bundled, installed, asked in (((1, 1, 0), (), True), ((1, 1, 0), (1, 0, 5), True),
                                          ((1, 1, 0), (1, 1, 0), False), ((), (), False)):
            with patch.object(launcher, "bundled_extension_version", return_value=bundled), \
                    patch.object(launcher, "_extension_version", return_value=installed), \
                    patch.object(launcher, "ask", return_value="n") as ask, \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.offer_extension()
            self.assertEqual(ask.called, asked, (bundled, installed))

    def test_low_vram_limit_matches_the_server(self):
        from src.models_manager import ModelManager
        self.assertEqual((launcher.RECOMMENDED_VRAM_GB - 0.5) * 1024**3, ModelManager._LOW_VRAM_BYTES)


if __name__ == "__main__":
    unittest.main()
