import unittest

from src.model_inspector import (
    clean_arch_tag,
    is_sdxl_lora,
    is_sdxl_model,
    tag_lora_name,
    tag_model_name,
)


class TestModelInspector(unittest.TestCase):
    def test_is_sdxl_model_true_cases(self):
        sdxl_names = [
            "stabilityai/stable-diffusion-xl-base-1.0",
            "ponyDiffusionV6XL_v6StartWithThisOne.safetensors",
            "illustriousPencilXL_v320.safetensors",
            "konanmixNoobaiXL_v10.safetensors",
            "plantMilkModelSuite_walnut.safetensors",
            "hyphoria_v002_2.safetensors",
            "noobai_vpred.safetensors",
            "my_custom_xl_model.ckpt",
        ]
        for name in sdxl_names:
            with self.subTest(name=name):
                self.assertTrue(is_sdxl_model(name))

    def test_is_sdxl_model_false_cases(self):
        sd15_names = [
            "runwayml/stable-diffusion-v1-5",
            "v1-5-pruned-emaonly.safetensors",
            "dreamshaper_8.safetensors",
            "excel_spreadsheet_generator.ckpt",
            "",
            None,
        ]
        for name in sd15_names:
            with self.subTest(name=name):
                self.assertFalse(is_sdxl_model(name))

    def test_is_sdxl_lora_true_cases(self):
        sdxl_loras = [
            "nerijs/pixel-art-xl",
            "ntc-ai/SDXL-LoRA-slider.pixel-art",
            "Pony_Mpixel_cha2.safetensors",
            "Pony_shirosu0011.safetensors",
            "ElinSpriteNoobLocon_byKonan.safetensors",
            "ChibiPixelArt_XLPD.safetensors",
        ]
        for lora in sdxl_loras:
            with self.subTest(lora=lora):
                self.assertTrue(is_sdxl_lora(lora))

    def test_is_sdxl_lora_false_cases(self):
        sd15_loras = [
            "pixel-art-v15.safetensors",
            "koreanDollLikeness_v15.safetensors",
            "excel_data_helper",
            "None",
            "",
            None,
        ]
        for lora in sd15_loras:
            with self.subTest(lora=lora):
                self.assertFalse(is_sdxl_lora(lora))

    def test_clean_arch_tag(self):
        self.assertEqual(clean_arch_tag("[SDXL] stabilityai/model"), "stabilityai/model")
        self.assertEqual(clean_arch_tag("[SD1.5] runwayml/model"), "runwayml/model")
        self.assertEqual(clean_arch_tag("normal_model.safetensors"), "normal_model.safetensors")
        self.assertEqual(clean_arch_tag(""), "")
        self.assertEqual(clean_arch_tag(None), "")
        self.assertEqual(clean_arch_tag(12345), "12345")

    def test_safetensors_metadata_caching(self):
        import json
        import os
        import struct
        import tempfile
        import src.model_inspector as mi

        mi._inspect_safetensors_is_sdxl.cache_clear()
        hdr = json.dumps({
            "__metadata__": {"modelspec.architecture": "stable-diffusion-xl-v1-base"}
        }).encode("utf-8")
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            tmp.write(struct.pack("<Q", len(hdr)) + hdr)
            tmp_path = tmp.name

        try:
            self.assertTrue(mi._is_sdxl_by_safetensors(tmp_path, "LoRA", "test.safetensors"))
            self.assertTrue(mi._is_sdxl_by_safetensors(tmp_path, "LoRA", "test.safetensors"))
            info = mi._inspect_safetensors_is_sdxl.cache_info()
            self.assertEqual(info.misses, 1)
            self.assertEqual(info.hits, 1)
        finally:
            os.remove(tmp_path)

    def test_v_prediction_detection(self):
        import json
        import os
        import struct
        import tempfile
        from unittest.mock import patch
        import src.model_inspector as mi

        cases = {
            "marker": ({"v_pred": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}}, True),
            "metadata": ({"__metadata__": {"modelspec.predict_key": "v"}}, True),
            "epsilon": ({"__metadata__": {"modelspec.predict_key": "epsilon"}}, False),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(mi, "MODELS_DIR", tmp):
            for name, (header, expected) in cases.items():
                raw = json.dumps(header).encode("utf-8")
                with open(os.path.join(tmp, f"{name}.safetensors"), "wb") as f:
                    f.write(struct.pack("<Q", len(raw)) + raw)
                with self.subTest(name=name):
                    self.assertEqual(mi.is_v_prediction_model(f"{name}.safetensors"), expected)
            self.assertFalse(mi.is_v_prediction_model("missing.safetensors"))
            self.assertFalse(mi.is_v_prediction_model(None))

    def test_lora_family(self):
        import json
        import os
        import struct
        import tempfile
        from unittest.mock import patch
        import src.model_inspector as mi

        illustrious_hash = "3e15ba00387db678ab4a099f75771c4f5ac67fda9e7100a01d263eaf30145aa9"
        cases = {
            "[SDXL] pony_named": ({"ss_sd_model_name": "illustriousXL_v01.safetensors"}, "Illustrious"),
            "[SDXL] by_hash": ({"ss_sd_model_name": "889818.safetensors", "ss_new_sd_model_hash": illustrious_hash}, "Illustrious"),
            "[SDXL] a": ({"ss_sd_model_name": "noobaiXL.safetensors"}, "NoobAI"),
            "[SDXL] Pony_b": ({}, "Pony"),
            "[SDXL] c": ({}, "SDXL"),
            "[SD1.5] d": ({}, "SD1.5"),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(mi, "LORAS_DIR", tmp):
            for tagged, (metadata, expected) in cases.items():
                raw = json.dumps({"__metadata__": metadata}).encode("utf-8")
                with open(os.path.join(tmp, f"{clean_arch_tag(tagged)}.safetensors"), "wb") as f:
                    f.write(struct.pack("<Q", len(raw)) + raw)
                with self.subTest(name=tagged):
                    self.assertEqual(mi.get_lora_family(f"{tagged}.safetensors"), expected)

    def test_model_family_uses_weights_over_name(self):
        import os
        import tempfile
        from unittest.mock import patch
        import torch
        from safetensors.torch import save_file
        import src.model_inspector as mi

        pony = torch.tensor(mi._family_signatures()["Pony"]).reshape(16, 16)
        illustrious = torch.tensor(mi._family_signatures()["Illustrious"]).reshape(16, 16)
        cases = {
            "mystery_xl": (pony * 1.03, "Pony"),
            "noob_mix_xl": (illustrious, "NoobAI"),
            "pony_named_xl": (illustrious, "Illustrious"),
            "unrelated_xl": (torch.zeros(16, 16), "SDXL"),
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(mi, "MODELS_DIR", tmp):
            for name, (block, expected) in cases.items():
                weight = torch.zeros(20, 20)
                weight[:16, :16] = block
                save_file({mi._SIGNATURE_KEY: weight}, os.path.join(tmp, f"{name}.safetensors"))
                with self.subTest(name=name):
                    self.assertEqual(mi.get_model_family(f"{name}.safetensors"), expected)
        self.assertEqual(mi.get_model_family("runwayml/stable-diffusion-v1-5"), "SD1.5")
        self.assertEqual(mi.get_model_family("stabilityai/stable-diffusion-xl-base-1.0"), "SDXL")

    def test_tag_model_name(self):
        self.assertEqual(tag_model_name("stabilityai/stable-diffusion-xl-base-1.0"), "[SDXL] stabilityai/stable-diffusion-xl-base-1.0")
        self.assertEqual(tag_model_name("runwayml/stable-diffusion-v1-5"), "[SD1.5] runwayml/stable-diffusion-v1-5")
        self.assertEqual(tag_model_name("[SDXL] already_tagged"), "[SDXL] already_tagged")

    def test_tag_lora_name(self):
        self.assertEqual(tag_lora_name("None"), "None")
        self.assertEqual(tag_lora_name(""), "None")
        self.assertEqual(tag_lora_name("nerijs/pixel-art-xl"), "[SDXL] nerijs/pixel-art-xl")
        self.assertEqual(tag_lora_name("pixel-art-v15.safetensors"), "[SD1.5] pixel-art-v15.safetensors")

    def test_tagged_name_compatibility_check(self):
        self.assertTrue(is_sdxl_model("[SDXL] arbitrary_name"))
        self.assertFalse(is_sdxl_model("[SD1.5] pony_but_tagged_as_sd15"))
        self.assertTrue(is_sdxl_lora("[SDXL] my_lora"))
        self.assertFalse(is_sdxl_lora("[SD1.5] my_lora_xl"))


if __name__ == "__main__":
    unittest.main()
