"""Sprite Pipeline Module — The Deep Generation Engine.

Deep module encapsulating the complete sprite generation lifecycle:
1. Model & LoRA compatibility verification
2. Checkpoint loading & VRAM caching
3. Stable Diffusion generation with optional step cancellation
4. BiRefNet background segmentation with guaranteed automatic VRAM offload
5. Color quantization and Sprite Fusion pixel grid snapping
6. Base64 encoding for transmission

All complexity lives behind a single unified interface: `render_sprite(spec)`.
"""

import logging
import time
from dataclasses import dataclass
from threading import Event
from typing import Any, Dict, Optional

from PIL import Image
import torch

from src.image_processing import ImageProcessor
from src.model_inspector import (
    DEFAULT_SDXL_MODEL,
    clean_arch_tag,
    is_sdxl_lora,
    is_sdxl_model,
)
from src.models_manager import ModelManager

log = logging.getLogger(__name__)


def _opt_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    return int(val) if val is not None else default


def _opt_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    return float(val) if val is not None else default


@dataclass
class SpriteGenerationSpec:
    """ข้อมูลข้อกำหนดการสร้างภาพสไปรต์ (Generation Specification)"""

    prompt: str
    negative_prompt: Optional[str] = None
    model_name: Optional[str] = None
    lora_model: Optional[str] = None
    lora_strength: float = 1.0
    steps: Optional[int] = None
    guidance_scale: Optional[float] = None
    seed: int = -1
    width: int = 1024
    height: int = 1024
    pixel_width: int = 64
    pixel_height: int = 64
    colors: int = 16
    remove_background: bool = False
    remove_background_threshold: float = 0.5
    pixel_snapping: bool = False
    pixel_size_override: float = 0.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any], defaults: Optional[Dict[str, Any]] = None) -> "SpriteGenerationSpec":
        """สร้าง Spec จาก Dictionary ของ HTTP Request Data"""
        defaults = defaults or {}
        seed_val = _opt_int(data.get("seed"), -1)
        return cls(
            prompt=data.get("prompt", ""),
            negative_prompt=data.get("negative_prompt", defaults.get("negative_prompt")),
            model_name=data.get("model_name"),
            lora_model=data.get("lora_model"),
            lora_strength=float(data.get("lora_strength", 1.0)),
            steps=_opt_int(data.get("steps"), defaults.get("num_inference_steps")),
            guidance_scale=_opt_float(data.get("guidance_scale"), defaults.get("guidance_scale")),
            seed=seed_val if seed_val is not None else -1,
            width=int(data.get("width", 1024)),
            height=int(data.get("height", 1024)),
            pixel_width=int(data.get("pixel_width", 64)),
            pixel_height=int(data.get("pixel_height", 64)),
            colors=int(data.get("colors", 16)),
            remove_background=bool(data.get("remove_background", False)),
            remove_background_threshold=float(data.get("remove_background_threshold", 0.5)),
            pixel_snapping=bool(data.get("pixel_snapping", False)),
            pixel_size_override=float(data.get("pixel_size", 0.0)),
        )


@dataclass
class GeneratedSpriteResult:
    """ผลลัพธ์ของภาพสไปรต์ที่ผ่านกระบวนการสร้างและแปรรูปสมบูรณ์แล้ว"""

    image: Image.Image
    base64_data: str
    width: int
    height: int
    seed: int
    prompt: str
    generation_time: float


class SpritePipeline:
    """The Deep Generation Engine Module.

    รวบรวมและควบคุมการทำงานร่วมกันระหว่าง ModelManager และ ImageProcessor
    ภายใต้ Seam ที่ปิดสนิท รับประกันความปลอดภัยของ VRAM 100%
    """

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
        image_processor: Optional[ImageProcessor] = None,
    ) -> None:
        self.model_manager = model_manager or ModelManager()
        self.image_processor = image_processor or ImageProcessor(device=self.model_manager.device)

    @property
    def device(self) -> str:
        return self.model_manager.device

    @property
    def default_model(self) -> Optional[str]:
        return self.model_manager.default_model

    @default_model.setter
    def default_model(self, model: Optional[str]) -> None:
        self.model_manager.default_model = model

    @property
    def offline_mode(self) -> bool:
        return self.model_manager.offline_mode

    @offline_mode.setter
    def offline_mode(self, offline: bool) -> None:
        self.model_manager.offline_mode = offline
        self.image_processor.offline_mode = offline

    def validate_compatibility(self, model_name: Optional[str], lora_name: Optional[str]) -> Optional[str]:
        """ตรวจสอบความเข้ากันได้ของสถาปัตยกรรม Model และ LoRA (SD 1.5 vs SDXL)"""
        if not lora_name:
            return None
        clean_lora = clean_arch_tag(lora_name)
        if clean_lora.lower() in ("none", ""):
            return None
        if not model_name:
            model_name = self.model_manager.current_model or self.model_manager.default_model or ""
        clean_model = clean_arch_tag(model_name)

        is_model_sdxl = is_sdxl_model(clean_model)
        is_lora_sdxl = is_sdxl_lora(clean_lora)
        if is_model_sdxl != is_lora_sdxl:
            return "Model and LoRA incompatible! Please match versions (SD 1.5 / SDXL)."
        return None

    def render_sprite(
        self,
        spec: SpriteGenerationSpec,
        cancel_event: Optional[Event] = None,
    ) -> GeneratedSpriteResult:
        """ขับเคลื่อนกระบวนการสร้าง Pixel Art Sprite ครบวงจร

        Parameters:
            spec: ข้อมูลความต้องการในการสร้างภาพ
            cancel_event: ตัวส่งสัญญาณขอยกเลิกงานระหว่างรัน Diffusion Steps

        Returns:
            GeneratedSpriteResult พร้อมข้อมูลและภาพ Base64
        """
        if not spec.prompt or not spec.prompt.strip():
            raise ValueError("ไม่ได้ระบุ Prompt")

        start_time = time.time()

        # 1. จัดเตรียมโมเดลหลัก และ LoRA (ลบแท็ก [SDXL] / [SD1.5])
        raw_model = (
            spec.model_name
            or self.model_manager.current_model
            or self.model_manager.default_model
            or DEFAULT_SDXL_MODEL
        )
        requested_model = clean_arch_tag(raw_model)
        clean_lora = clean_arch_tag(spec.lora_model) if spec.lora_model else None
        if clean_lora and clean_lora.lower() == "none":
            clean_lora = None

        # 2. ตรวจสอบความเข้ากันได้
        compat_error = self.validate_compatibility(requested_model, clean_lora)
        if compat_error:
            raise ValueError(compat_error)

        # 3. โหลดโมเดลขึ้น VRAM (พร้อม CPU Cache)
        if not self.model_manager.load_model(requested_model):
            raise RuntimeError(f"Failed to load model: {requested_model}")

        # 4. สร้างภาพดิบด้วย Diffusion Pipeline
        defaults = self.model_manager.default_settings
        kwargs: Dict[str, Any] = {
            "lora_model": clean_lora,
            "lora_strength": spec.lora_strength,
            "num_inference_steps": spec.steps if spec.steps is not None else defaults.get("num_inference_steps", 16),
            "guidance_scale": spec.guidance_scale if spec.guidance_scale is not None else defaults.get("guidance_scale", 7.5),
            "seed": spec.seed,
            "negative_prompt": spec.negative_prompt or defaults.get("negative_prompt", ""),
            "width": spec.width,
            "height": spec.height,
        }

        log.info("SpritePipeline: Generating raw image with model '%s'...", requested_model)
        raw_image, used_seed = self.model_manager.generate_image(
            prompt=spec.prompt,
            cancel_event=cancel_event,
            **kwargs,
        )

        # ตรวจสอบการยกเลิกหลังจบรอบ diffusion
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Generation cancelled by user")

        # 5. ลบพื้นหลัง (BiRefNet) พร้อม Smart VRAM Residency (ไม่ต้องโยกไปมาถ้า VRAM พอ)
        image = raw_image
        if spec.remove_background:
            log.info("SpritePipeline: Removing background (threshold=%.2f)...", spec.remove_background_threshold)
            image = self.image_processor.remove_background(
                image,
                threshold=spec.remove_background_threshold,
                auto_offload=None,
            )

        # 6. แปลงเป็น Pixel Art ด้วย Color Quantization และ Pixel Snapping
        log.info(
            "SpritePipeline: Converting to Pixel Art (%dx%d, %d colors, snapping=%s)...",
            spec.pixel_width,
            spec.pixel_height,
            spec.colors,
            spec.pixel_snapping,
        )
        pixel_image = self.image_processor.process_for_pixel_art(
            image,
            target_size=(spec.pixel_width, spec.pixel_height),
            colors=spec.colors,
            pixel_snapping=spec.pixel_snapping,
            pixel_size_override=spec.pixel_size_override,
        )

        # 7. เข้ารหัส Base64 สำหรับส่งกลับ
        img_base64 = self.image_processor.image_to_base64(pixel_image)
        generation_time = time.time() - start_time
        log.info("SpritePipeline: Complete in %.2fs", generation_time)

        # 8. VRAM Hygiene: ล้างแคชเฉพาะกรณี VRAM เหลือน้อยกว่า 15% เพื่อเลี่ยง Hard CUDA Device Sync ใน Hot Loop
        if torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                if free_b / total_b < 0.15:
                    torch.cuda.empty_cache()
            except Exception:
                pass

        return GeneratedSpriteResult(
            image=pixel_image,
            base64_data=img_base64,
            width=spec.pixel_width,
            height=spec.pixel_height,
            seed=used_seed,
            prompt=spec.prompt,
            generation_time=generation_time,
        )
