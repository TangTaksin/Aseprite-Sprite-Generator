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
            "excel_spreadsheet_generator.ckpt",  # "excel" should not trigger "xl"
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
            "Huttaburger-illus_Fp.safetensors",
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
