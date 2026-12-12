import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image

from src.api_server import _list_files_in_dir, app, sprite_pipeline
from src.sprite_pipeline import GeneratedSpriteResult


class TestApiServer(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_list_files_in_dir_recursive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create root file
            root_file = os.path.join(tmpdir, "root_model.safetensors")
            with open(root_file, "w") as f:
                f.write("test")

            # Create subfolder and nested file
            sub_dir = os.path.join(tmpdir, "sdxl", "anime")
            os.makedirs(sub_dir, exist_ok=True)
            nested_file = os.path.join(sub_dir, "nested_model.safetensors")
            with open(nested_file, "w") as f:
                f.write("test")

            # Non-matching extension
            other_file = os.path.join(sub_dir, "readme.txt")
            with open(other_file, "w") as f:
                f.write("test")

            files = _list_files_in_dir(tmpdir, (".safetensors", ".ckpt"))
            self.assertEqual(len(files), 2)
            self.assertIn("root_model.safetensors", files)
            self.assertIn("sdxl/anime/nested_model.safetensors", files)

    def test_health_check(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("device", data)
        self.assertIn("vram_used_gb", data)
        self.assertIn("vram_total_gb", data)
        self.assertIn("version", data)

    def test_list_models(self):
        response = self.client.get("/models")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("models", data)
        models = data["models"]
        self.assertTrue(any("[SDXL]" in m for m in models))
        self.assertTrue(any("[SD1.5]" in m for m in models))

    def test_list_loras(self):
        response = self.client.get("/loras")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("loras", data)
        loras = data["loras"]
        self.assertIn("None", loras)
        self.assertTrue(any("[SDXL]" in l for l in loras))

    def test_bootstrap_endpoint(self):
        response = self.client.get("/bootstrap")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertIn("version", data)
        self.assertIn("models", data)
        self.assertIn("loras", data)
        self.assertTrue(any("[SDXL]" in m for m in data["models"]))
        self.assertIn("None", data["loras"])

    def test_cancel_endpoint_no_active_task(self):
        response = self.client.post("/cancel")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("No active task running", data["message"])

    def test_cancel_endpoint_with_active_task(self):
        import src.api_server as api_module

        cancel_ev = threading.Event()
        api_module.active_cancel_event = cancel_ev

        try:
            response = self.client.post("/cancel")
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertTrue(data["success"])
            self.assertTrue(cancel_ev.is_set())
            self.assertIn("Cancellation requested", data["message"])
        finally:
            api_module.active_cancel_event = None

    def test_offload_segmentation(self):
        with patch.object(sprite_pipeline.image_processor, "offload_segmentation_model") as mock_offload:
            response = self.client.post("/offload_segmentation")
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertTrue(data["success"])
            mock_offload.assert_called_once()

    def test_load_model_missing_param(self):
        response = self.client.post("/load_model", json={})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertIn("ไม่ได้ระบุ model_name", data["error"])

    def test_load_model_success_with_tags(self):
        with patch.object(sprite_pipeline.model_manager, "load_model", return_value=True) as mock_load:
            response = self.client.post(
                "/load_model",
                json={"model_name": "[SDXL] custom/model.safetensors"},
            )
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertTrue(data["success"])
            # Tag must be stripped before passing to backend
            mock_load.assert_called_once_with("custom/model.safetensors")
            self.assertEqual(data["model"], "custom/model.safetensors")

    def test_load_model_failure(self):
        with patch.object(sprite_pipeline.model_manager, "load_model", return_value=False):
            response = self.client.post(
                "/load_model",
                json={"model_name": "broken_model.safetensors"},
            )
            self.assertEqual(response.status_code, 500)
            data = response.get_json()
            self.assertFalse(data["success"])

    def test_generate_missing_prompt(self):
        response = self.client.post("/generate", json={})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])
        self.assertIn("ไม่ได้ระบุ Prompt", data["error"])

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
            mock_render.assert_called_once()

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
            self.assertIn("ถูกยกเลิก", data["error"])


if __name__ == "__main__":
    unittest.main()
