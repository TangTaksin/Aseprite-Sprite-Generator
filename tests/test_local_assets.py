import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import src.local_assets as assets
import src.model_inspector as model_inspector
from src.sprite_pipeline import SpriteGenerationSpec, SpritePipeline


class TestLocalAssets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "loras", "hub"):
            (self.root / name).mkdir()
        for attr, value in (
            ("MODELS_DIR", str(self.root / "models")),
            ("LORAS_DIR", str(self.root / "loras")),
            ("HF_HUB_CACHE", str(self.root / "hub")),
            ("STATE_PATH", str(self.root / "last_model.json")),
        ):
            for module in (assets, model_inspector):
                if hasattr(module, attr):
                    p = patch.object(module, attr, value)
                    p.start()
                    self.addCleanup(p.stop)

    def touch(self, path, data=b"x"):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def test_list_files_is_recursive_and_filtered(self):
        self.touch("models/b.safetensors")
        self.touch("models/sub/a.ckpt")
        self.touch("models/partial.safetensors.part")
        self.assertEqual(
            assets.list_files(assets.MODELS_DIR, assets.MODEL_EXTENSIONS), ["b.safetensors", "sub/a.ckpt"]
        )

    def test_hub_models_need_weights_not_just_config(self):
        repo = "hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/abc/"
        self.touch(repo + "model_index.json")
        self.assertEqual(assets.available_models(), [])
        self.touch(repo + "unet/diffusion_pytorch_model.safetensors")
        self.assertEqual(assets.available_models(), ["stabilityai/stable-diffusion-xl-base-1.0"])

    def test_nothing_installed(self):
        self.assertEqual(assets.available_loras(), ["None"])
        self.assertIsNone(assets.default_model())
        self.assertIsNone(assets.load_last_used()["model"])

    def test_default_pair_is_found_by_content_not_name(self):
        self.touch("models/aaa.safetensors")
        self.touch("models/renamed.safetensors", b"pony")
        lora = self.touch("loras/my lora.safetensors", b"shirosu")
        with patch.object(assets, "RECOMMENDED_MODEL_BYTES", 4), \
                patch.object(assets, "get_model_family", return_value="Pony"), \
                patch.object(assets, "_RECOMMENDED_LORA_MB", 0), \
                patch.object(assets, "RECOMMENDED_LORA_SHA256", hashlib.sha256(lora.read_bytes()).hexdigest()):
            self.assertEqual(assets.default_model(), "renamed.safetensors")
            self.assertEqual(assets.default_lora("renamed.safetensors"), "my lora.safetensors")
            self.assertEqual(assets.load_last_used()["lora"], "my lora.safetensors")

    def test_last_used_round_trip_and_missing_files(self):
        self.touch("models/m.safetensors")
        lora = self.touch("loras/l.safetensors")
        assets.save_last_used("m.safetensors", "l.safetensors", 0.7)
        self.assertEqual(
            assets.load_last_used(), {"model": "m.safetensors", "lora": "l.safetensors", "lora_strength": 0.7}
        )
        lora.unlink()
        self.assertIsNone(assets.load_last_used()["lora"])

        Path(assets.STATE_PATH).write_text("{broken", encoding="utf-8")
        with self.assertLogs(assets.log, "WARNING"):
            self.assertEqual(assets.load_last_used()["model"], "m.safetensors")

    def test_local_first_only_goes_online_when_needed(self):
        loader = MagicMock(return_value="ok")
        self.assertEqual(assets.local_first(loader, "repo"), "ok")
        loader.assert_called_once_with("repo", local_files_only=True)

        loader = MagicMock(side_effect=[OSError("not cached"), "downloaded"])
        self.assertEqual(assets.local_first(loader, "repo", revision="r"), "downloaded")
        loader.assert_called_with("repo", local_files_only=False, revision="r")

    def test_missing_files_fail_early_with_a_clear_message(self):
        manager = MagicMock(current_model=None, device="cpu", default_settings={})
        pipeline = SpritePipeline(model_manager=manager, image_processor=MagicMock())
        with self.assertRaisesRegex(ValueError, "No model found"):
            pipeline.render_sprite(SpriteGenerationSpec(prompt="x"))
        with self.assertRaisesRegex(ValueError, "Model not found: gone_xl"):
            pipeline.render_sprite(SpriteGenerationSpec(prompt="x", model_name="gone_xl.safetensors"))
        self.touch("models/here_xl.safetensors")
        with self.assertRaisesRegex(ValueError, "LoRA not found: gone_xl"):
            pipeline.render_sprite(
                SpriteGenerationSpec(prompt="x", model_name="here_xl.safetensors", lora_model="gone_xl.safetensors")
            )
        manager.load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
