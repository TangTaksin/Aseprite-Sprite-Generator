import threading
import time
import unittest
from unittest.mock import patch
from PIL import Image

import src.api_server as api
from src.api_server import app, sprite_pipeline
from src.sprite_pipeline import GeneratedSpriteResult


class TestApiServer(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        saver = patch.object(api, "save_last_used")
        self.save_last_used = saver.start()
        self.addCleanup(saver.stop)

    def test_health_check(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("device", data)
        self.assertIn("vram_used_gb", data)
        self.assertIn("vram_total_gb", data)
        self.assertIn("version", data)

    def test_bootstrap_endpoint(self):
        with patch.object(api, "available_models", return_value=["pony_a.safetensors"]), \
                patch.object(api, "available_loras", return_value=["None", "pony_style.safetensors"]), \
                patch.object(api, "default_model", return_value="pony_a.safetensors"), \
                patch.object(api, "default_lora", return_value="None"):
            data = self.client.get("/bootstrap").get_json()
        self.assertEqual(data["models"], ["[SDXL] pony_a.safetensors"])
        self.assertEqual(data["loras"], ["None", "[SDXL] pony_style.safetensors"])
        self.assertEqual(data["model_families"], {"[SDXL] pony_a.safetensors": "Pony"})
        self.assertEqual(data["lora_families"], {"[SDXL] pony_style.safetensors": "Pony"})
        self.assertEqual((data["default_model"], data["default_lora"]), ("[SDXL] pony_a.safetensors", "None"))
        self.assertTrue(data["launcher"].endswith("Start Server.bat"))
        self.assertFalse(data["loading"])

    def test_bootstrap_without_any_model(self):
        with patch.object(api, "available_models", return_value=[]), patch.object(api, "default_model", return_value=None):
            data = self.client.get("/bootstrap").get_json()
        self.assertEqual((data["models"], data["default_model"], data["default_lora"]), ([], None, "None"))

    def test_cancel_while_waiting_for_preload(self):
        """Cancelling while waiting for a model to load must not start generation afterwards."""
        replies = []
        with patch.object(sprite_pipeline, "render_sprite") as render:
            with api.server_lock:
                worker = threading.Thread(
                    target=lambda: replies.append(app.test_client().post("/generate", json={"prompt": "x"}).get_json())
                )
                worker.start()
                deadline = time.monotonic() + 5
                while not api.pending_cancel_events and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.client.post("/cancel")
            worker.join(5)
        self.assertTrue(replies[0]["cancelled"])
        render.assert_not_called()
        self.assertEqual(api.pending_cancel_events, [])

    def test_idle_release(self):
        with patch.object(sprite_pipeline, "release_gpu") as release, \
                patch.object(api.model_manager, "model_loaded", True):
            with patch.object(api, "last_activity", time.monotonic()):
                self.assertFalse(api._release_gpu_if_idle())
            with patch.object(api, "last_activity", time.monotonic() - api.IDLE_RELEASE_SECONDS - 1):
                with api.server_lock:
                    self.assertFalse(api._release_gpu_if_idle())
                release.assert_not_called()
                self.assertTrue(api._release_gpu_if_idle())
            release.assert_called_once()
        self.assertFalse(api.server_lock.locked())

    def test_failed_preload_does_not_block_the_server(self):
        api.preload_done.clear()
        with patch.object(api, "load_last_used", side_effect=RuntimeError("boom")), \
                patch.object(sprite_pipeline.image_processor, "download_segmentation_model"):
            api._preload_last_model()
        self.assertTrue(api.preload_done.is_set())
        self.assertFalse(api.server_lock.locked())

    def test_no_cross_origin_access(self):
        response = self.client.get("/bootstrap", headers={"Origin": "https://example.com"})
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_cancel_endpoint_no_active_task(self):
        response = self.client.post("/cancel")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("No active task running", data["message"])

    def test_cancel_endpoint_with_active_task(self):
        cancel_ev = threading.Event()
        api.pending_cancel_events.append(cancel_ev)

        try:
            response = self.client.post("/cancel")
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertTrue(data["success"])
            self.assertTrue(cancel_ev.is_set())
            self.assertIn("Cancellation requested", data["message"])
        finally:
            api.pending_cancel_events.clear()

    def test_generate_missing_prompt(self):
        response = self.client.post("/generate", json={})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertIn("Prompt is required", data["error"])

    def test_generate_incompatible_architecture(self):
        payload = {
            "prompt": "pixel hero",
            "model_name": "[SDXL] stabilityai/stable-diffusion-xl-base-1.0",
            "lora_model": "[SD1.5] sd15_classic_lora.safetensors",
        }
        response = self.client.post("/generate", json=payload)
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertIn("incompatible", data["error"].lower())

    def test_generate_successful_mock(self):
        dummy_result = GeneratedSpriteResult(
            image=Image.new("RGBA", (64, 64)),
            base64_data="dummy_base64_data",
            width=64,
            height=64,
            seed=42,
            prompt="pixel knight",
            generation_time=1.23,
        )

        with patch.object(sprite_pipeline, "render_sprite", return_value=dummy_result) as mock_render:
            payload = {
                "prompt": "pixel knight",
                "pixel_width": 64,
                "pixel_height": 64,
                "remove_background": True,
            }
            response = self.client.post("/generate", json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertTrue(data["success"])
            self.assertEqual(data["image"]["base64"], "dummy_base64_data")
            self.assertEqual(data["image"]["width"], 64)
            self.assertEqual(data["seed"], 42)
            self.assertEqual(data["warnings"], [])
            mock_render.assert_called_once()
            self.save_last_used.assert_called_once()

    def test_generate_cancelled_by_user(self):
        with patch.object(
            sprite_pipeline,
            "render_sprite",
            side_effect=InterruptedError("Generation cancelled by user"),
        ):
            payload = {"prompt": "pixel knight"}
            response = self.client.post("/generate", json=payload)
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertFalse(data["success"])
            self.assertTrue(data["cancelled"])
            self.assertIn("cancelled", data["error"].lower())


if __name__ == "__main__":
    unittest.main()
