"""Sprite Pipeline Module — The Deep Generation Engine.

Deep module encapsulating the complete sprite generation lifecycle:
1. Model & LoRA compatibility verification
2. Checkpoint loading & VRAM caching
3. Stable Diffusion generation with optional step cancellation
4. BiRefNet background segmentation with guaranteed automatic VRAM offload
5. Dominant-color downscaling and palette reduction
6. Base64 encoding for transmission

All complexity lives behind a single unified interface: `render_sprite(spec)`.
"""

import logging
import time
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Dict, List, Optional

from PIL import Image
import torch

from src.image_processing import ImageProcessor
from src.local_assets import is_lora_available, is_model_available
from src.model_inspector import (
    clean_arch_tag,
    is_sdxl_lora,
    is_sdxl_model,
)
from src.models_manager import ModelManager
from src.sprite_cleanup import check_sprite, remove_stray_pixels

log = logging.getLogger(__name__)


def _opt_int(val: Any) -> Optional[int]:
    return int(val) if val is not None else None


def _opt_float(val: Any) -> Optional[float]:
    return float(val) if val is not None else None


@dataclass
class SpriteGenerationSpec:
    """Specification for sprite generation requests."""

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
    fast_cfg: bool = False
    palette: Optional[List[List[int]]] = None
    remove_stray_pixels: bool = False

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SpriteGenerationSpec":
        """Create a spec from an HTTP request dictionary."""
        return cls(
            prompt=data.get("prompt", ""),
            negative_prompt=data.get("negative_prompt"),
            model_name=data.get("model_name"),
            lora_model=data.get("lora_model"),
            lora_strength=float(data.get("lora_strength", 1.0)),
            steps=_opt_int(data.get("steps")),
            guidance_scale=_opt_float(data.get("guidance_scale")),
            seed=int(data["seed"]) if data.get("seed") is not None else -1,
            width=int(data.get("width", 1024)),
            height=int(data.get("height", 1024)),
            pixel_width=int(data.get("pixel_width", 64)),
            pixel_height=int(data.get("pixel_height", 64)),
            colors=int(data.get("colors", 16)),
            remove_background=bool(data.get("remove_background", False)),
            remove_background_threshold=float(data.get("remove_background_threshold", 0.5)),
            fast_cfg=bool(data.get("fast_cfg", False)),
            palette=data.get("palette"),
            remove_stray_pixels=bool(data.get("remove_stray_pixels", False)),
        )

    def validate(self) -> None:
        """Reject invalid parameters before loading the model instead of failing after diffusion."""
        if not self.prompt or not self.prompt.strip():
            raise ValueError("Prompt is required")
        if not 2 <= self.colors <= 256:
            raise ValueError("Color count must be between 2 and 256")
        if self.palette is not None and not self._is_valid_palette(self.palette):
            raise ValueError("Palette must be a list of 1 to 256 [r, g, b] colors")
        if self.pixel_width < 1 or self.pixel_height < 1:
            raise ValueError("Sprite dimensions must be greater than 0")
        if min(self.width, self.height) < 8 or self.width % 8 or self.height % 8:
            raise ValueError("Image dimensions must be positive multiples of 8")

    @staticmethod
    def _is_valid_palette(palette: Any) -> bool:
        return isinstance(palette, list) and 1 <= len(palette) <= 256 and all(
            isinstance(color, list) and len(color) == 3
            and all(type(channel) is int and 0 <= channel <= 255 for channel in color)
            for color in palette
        )


@dataclass
class GeneratedSpriteResult:
    """Completed sprite generation and post-processing result."""

    image: Image.Image
    base64_data: str
    width: int
    height: int
    seed: int
    prompt: str
    generation_time: float
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, Any] = field(default_factory=dict)


class SpritePipeline:
    """The Deep Generation Engine Module.

    Coordinates ModelManager and ImageProcessor behind a clean seam
    to guarantee safe VRAM lifecycle management.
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

    def release_gpu(self) -> None:
        """Release all VRAM when idle."""
        self.model_manager.release_gpu()
        self.image_processor.offload_segmentation_model()

    @staticmethod
    def validate_compatibility(model_name: str, lora_name: Optional[str]) -> None:
        """Reject a LoRA whose architecture does not match the model (SD 1.5 vs SDXL)."""
        if lora_name and is_sdxl_model(model_name) != is_sdxl_lora(lora_name):
            raise ValueError("Model and LoRA incompatible! Please match versions (SD 1.5 / SDXL).")

    def render_sprite(
        self,
        spec: SpriteGenerationSpec,
        cancel_event: Optional[Event] = None,
    ) -> GeneratedSpriteResult:
        """Run the end-to-end pixel art sprite generation pipeline.

        Parameters:
            spec: Generation parameters and post-processing options.
            cancel_event: Event signaled to cancel during diffusion steps.

        Returns:
            GeneratedSpriteResult with metadata and Base64-encoded image.
        """
        spec.validate()

        start_time = time.time()

        raw_model = spec.model_name or self.model_manager.current_model
        if not raw_model:
            raise ValueError("No model found. Put a checkpoint (.safetensors) in the models folder.")
        requested_model = clean_arch_tag(raw_model)
        clean_lora = clean_arch_tag(spec.lora_model) if spec.lora_model else None
        if clean_lora and clean_lora.lower() == "none":
            clean_lora = None

        self.validate_compatibility(requested_model, clean_lora)
        if not is_model_available(requested_model):
            raise ValueError(f"Model not found: {requested_model}. Put the file in the models folder or pick another model.")
        if clean_lora and not is_lora_available(clean_lora):
            raise ValueError(f"LoRA not found: {clean_lora}. Put the file in the loras folder or pick another LoRA.")

        if not self.model_manager.load_model(requested_model):
            raise RuntimeError(f"Failed to load model: {requested_model}")

        kwargs: Dict[str, Any] = {
            "lora_model": clean_lora,
            "lora_strength": spec.lora_strength,
            "seed": spec.seed,
            "width": spec.width,
            "height": spec.height,
            "fast_cfg": spec.fast_cfg,
        }
        overrides = {
            "num_inference_steps": spec.steps,
            "guidance_scale": spec.guidance_scale,
            "negative_prompt": spec.negative_prompt or None,
        }
        kwargs.update({name: value for name, value in overrides.items() if value is not None})

        log.info("SpritePipeline: Generating raw image with model '%s'...", requested_model)
        raw_image, used_seed = self.model_manager.generate_image(
            prompt=spec.prompt,
            cancel_event=cancel_event,
            **kwargs,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Generation cancelled by user")

        image = raw_image
        warnings: List[str] = []
        background_removed = False
        if spec.remove_background:
            log.info("SpritePipeline: Removing background (threshold=%.2f)...", spec.remove_background_threshold)
            self.model_manager.make_room_for_segmentation()
            try:
                image = self.image_processor.remove_background(
                    image,
                    threshold=spec.remove_background_threshold,
                    keep_on_gpu=not self.model_manager.low_vram,
                )
                background_removed = True
            except Exception as e:
                log.error("Background removal failed: %s", e, exc_info=True)
                warnings.append(f"Background removal failed: {e}")

        log.info(
            "SpritePipeline: Converting to Pixel Art (%dx%d, %d colors%s)...",
            spec.pixel_width,
            spec.pixel_height,
            len(spec.palette) if spec.palette else spec.colors,
            ", locked palette" if spec.palette else "",
        )
        pixel_image = self.image_processor.process_for_pixel_art(
            image,
            target_size=(spec.pixel_width, spec.pixel_height),
            colors=spec.colors,
            palette=spec.palette,
        )

        removed_pixels = 0
        if spec.remove_stray_pixels:
            pixel_image, removed_pixels = remove_stray_pixels(pixel_image)
        checks, problems = check_sprite(pixel_image, spec.colors, spec.palette, background_removed)
        checks["removed_pixels"] = removed_pixels
        warnings.extend(problems)
        log.info("SpritePipeline: Checks %s", checks)

        img_base64 = self.image_processor.image_to_base64(pixel_image)
        generation_time = time.time() - start_time
        log.info("SpritePipeline: Complete in %.2fs", generation_time)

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
            warnings=warnings,
            checks=checks,
        )
