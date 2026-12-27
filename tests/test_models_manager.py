import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import torch

from src.models_manager import ModelManager
from src.prompt_encoder import PromptEncoder


class TestModelManager(unittest.TestCase):
    def test_compute_dtype_respects_device(self):
        mm = ModelManager()
        mm.device = "cpu"
        self.assertEqual(mm._compute_dtype, torch.float32)

        mm.device = "cuda"
        mm.use_bf16 = True
        self.assertEqual(mm._compute_dtype, torch.bfloat16)

        mm.use_bf16 = False
        self.assertEqual(mm._compute_dtype, torch.float16)

    def test_apply_scheduler_variants(self):
        mm = ModelManager()
        base_config = {"num_train_timesteps": 1000}

        pipe = MagicMock()
        pipe.scheduler.config = base_config
        with patch("src.models_manager.LCMScheduler.from_config", return_value="lcm") as mock_lcm:
            mm._apply_scheduler(pipe, "my_lcm_model")
            mock_lcm.assert_called_once_with(base_config)
            self.assertEqual(pipe.scheduler, "lcm")

        pipe = MagicMock()
        pipe.scheduler.config = base_config
        with patch("src.models_manager.EulerDiscreteScheduler.from_config", return_value="euler") as mock_euler:
            mm._apply_scheduler(pipe, "sdxl-turbo-v1")
            mock_euler.assert_called_once_with(base_config, timestep_spacing="trailing")
            self.assertEqual(pipe.scheduler, "euler")

        pipe = MagicMock()
        pipe.scheduler.config = base_config
        with patch("src.models_manager.DPMSolverMultistepScheduler.from_config", return_value="dpm") as mock_dpm:
            mm._apply_scheduler(pipe, "standard-sdxl-base")
            mock_dpm.assert_called_once_with(
                base_config, algorithm_type="dpmsolver++", use_karras_sigmas=True
            )
            self.assertEqual(pipe.scheduler, "dpm")

        pipe = MagicMock()
        pipe.scheduler = "base_sched"
        mm._apply_scheduler(pipe, "pixel-art-xl.safetensors", fallback_to_default=False)
        self.assertEqual(pipe.scheduler, "base_sched")

    def test_auto_tune_distilled(self):
        mm = ModelManager()
        mm.current_model = "stabilityai/stable-diffusion-xl-base-1.0"
        params = {"num_inference_steps": 25, "guidance_scale": 7.5}
        mm._auto_tune_distilled(params, "sdxl_lightning_4step.safetensors")
        self.assertEqual(params["num_inference_steps"], 8)
        self.assertEqual(params["guidance_scale"], 1.5)

        params2 = {"num_inference_steps": 20, "guidance_scale": 7.0}
        mm._auto_tune_distilled(params2, "normal_pixel_lora.safetensors")
        self.assertEqual(params2["num_inference_steps"], 20)
        self.assertEqual(params2["guidance_scale"], 7.0)

    def test_prepare_seed(self):
        mm = ModelManager()
        mm.device = "cpu"
        gen_fixed, seed_fixed = mm._prepare_seed("12345")
        self.assertEqual(seed_fixed, 12345)
        self.assertIsInstance(gen_fixed, torch.Generator)

        _, seed_rand = mm._prepare_seed(-1)
        self.assertGreaterEqual(seed_rand, 0)
        self.assertLess(seed_rand, 2**32)

    def test_cache_eviction_and_offload_clears_prompt_cache(self):
        mm = ModelManager()
        mm.device = "cpu"
        gb = 1024**3
        ram = SimpleNamespace(total=32 * gb, available=20 * gb)
        ram_patch = patch("src.models_manager.psutil.virtual_memory", return_value=ram)
        ram_patch.start()
        self.addCleanup(ram_patch.stop)
        for name in ("m1", "m2", "m3"):
            mm._add_to_cache(name, MagicMock())
        self.assertEqual(list(mm.model_cache), ["m1", "m2", "m3"])
        ram.available = 5 * gb
        mm._add_to_cache("m4", MagicMock())
        self.assertEqual(list(mm.model_cache), ["m4"])
        ram.available = 1 * gb
        mm._add_to_cache("m5", MagicMock())
        self.assertEqual(list(mm.model_cache), [])
        ram.available = 20 * gb

        PromptEncoder._cache[(1, "a", "b", True, "cpu")] = {"prompt_embeds": torch.zeros(1)}
        mm.pipeline = MagicMock()
        mm.current_model = "m4"
        mm.model_loaded = True
        mm._offload_current_pipeline()
        self.assertEqual(len(PromptEncoder._cache), 0)
        self.assertFalse(mm.model_loaded)
        self.assertIn("m4", mm.model_cache)

    def low_vram_manager(self):
        class Part(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.moves = []

            def to(self, device=None, **kwargs):
                self.moves.append(device)
                return self

        parts = {name: Part() for name in ("text_encoder", "text_encoder_2", "unet", "vae")}
        mm = ModelManager()
        mm.device, mm.low_vram = "cuda", True
        mm.pipeline = SimpleNamespace(components=dict(parts), **parts)
        PromptEncoder.clear_cache()
        self.addCleanup(PromptEncoder.clear_cache)
        return mm, parts

    def test_low_vram_keeps_text_encoders_in_ram(self):
        mm, parts = self.low_vram_manager()
        mm._place_on_gpu(mm.pipeline)
        self.assertEqual({n: p.moves for n, p in parts.items()}, {
            "text_encoder": ["cpu"], "text_encoder_2": ["cpu"], "unet": ["cuda"], "vae": ["cuda"],
        })
        with patch.object(PromptEncoder, "_encode_sdxl", return_value={"prompt_embeds": 1}) as encode:
            mm._encode_prompt("a", "b", True)
            mm._encode_prompt("a", "b", True)
        encode.assert_called_once()
        self.assertEqual(parts["text_encoder_2"].moves, ["cpu", "cuda", "cpu"])
        mm.make_room_for_segmentation()
        self.assertEqual(parts["unet"].moves, ["cuda", "cpu"])

    def test_low_vram_detaches_text_encoders_only_while_generating(self):
        mm, parts = self.low_vram_manager()
        with self.assertRaises(InterruptedError):
            with mm._text_encoders_detached():
                self.assertIsNone(mm.pipeline.text_encoder)
                raise InterruptedError
        self.assertIs(mm.pipeline.text_encoder, parts["text_encoder"])
        self.assertIs(mm.pipeline.text_encoder_2, parts["text_encoder_2"])

    def test_normal_mode_does_not_move_anything_for_segmentation(self):
        mm, parts = self.low_vram_manager()
        mm.low_vram = False
        mm.make_room_for_segmentation()
        self.assertEqual(parts["unet"].moves, [])


if __name__ == "__main__":
    unittest.main()
