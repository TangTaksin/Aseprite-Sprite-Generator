import base64
import gc
import logging
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageSegmentation

from src.local_assets import hub_has_weights, local_first
from src.pixelizer import pixelize

log = logging.getLogger(__name__)

BIREFNET_REPO = "zhengpeng7/BiRefNet"
BIREFNET_REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"


class ImageProcessor:
    """Processes images: background removal (BiRefNet) and pixel art color quantization."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.segmentation_model: Optional[Any] = None
        self.segmentation_processor: Optional[Any] = None

    def load_segmentation_model(self) -> bool:
        """Loads the BiRefNet model for background removal (Load Once, Keep Resident)."""
        if self.segmentation_model and self.segmentation_processor:
            model_device = next(self.segmentation_model.parameters()).device
            if model_device != torch.device(self.device):
                self.segmentation_model.to(self.device)
            return True

        log.info("Loading BiRefNet for background removal (will keep resident in memory)...")
        try:
            self.segmentation_processor = transforms.Compose(
                [
                    transforms.Resize((1024, 1024), interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

            self.segmentation_model = local_first(
                AutoModelForImageSegmentation.from_pretrained,
                BIREFNET_REPO,
                revision=BIREFNET_REVISION,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )

            if self.segmentation_model is None:
                raise RuntimeError("Failed to initialize segmentation_model")

            self.segmentation_model.to(self.device)
            self.segmentation_model.eval()

            if self.device == "cuda":
                try:
                    self.segmentation_model.to(memory_format=torch.channels_last)
                except Exception as e:
                    log.warning("Could not set memory format to channels_last: %s", e)

            log.info("BiRefNet loaded successfully and will remain resident in memory")
            return True

        except Exception as e:
            log.error("Error loading BiRefNet: %s", e)
            return False

    @staticmethod
    def download_segmentation_model() -> None:
        """Preload BiRefNet weights so the first background removal does not time out downloading."""
        if not hub_has_weights(BIREFNET_REPO, revision=BIREFNET_REVISION):
            log.info("Downloading the background removal model (first time only)...")
            snapshot_download(
                BIREFNET_REPO, revision=BIREFNET_REVISION, allow_patterns=["*.json", "*.py", "*.safetensors"]
            )

    def offload_segmentation_model(self) -> None:
        """Move BiRefNet to CPU to free VRAM after use"""
        if self.segmentation_model is not None:
            log.info("Offloading BiRefNet to CPU...")
            self.segmentation_model.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
            log.info("BiRefNet offloaded to CPU")

    def remove_background(
        self,
        pil_image: Image.Image,
        threshold: float = 0.5,
        keep_on_gpu: bool = True,
    ) -> Image.Image:
        """Removes the background of the image using BiRefNet.

        With `keep_on_gpu`, BiRefNet stays on the GPU while more than 2.5 GB is free, which saves
        200-350ms of CPU-GPU transfer overhead per sprite generation.
        """
        auto_offload = True
        if keep_on_gpu and torch.cuda.is_available():
            try:
                free_b, _ = torch.cuda.mem_get_info()
                auto_offload = free_b < 2.5 * (1024**3)
            except Exception as e:
                log.debug("Could not read free VRAM: %s", e)

        if not self.load_segmentation_model():
            raise RuntimeError("Failed to load background removal model")

        log.info("Removing background with BiRefNet (auto_offload=%s)...", auto_offload)
        try:
            with torch.inference_mode():
                rgb_image = pil_image.convert("RGB")

                if self.segmentation_processor is None:
                    raise RuntimeError("segmentation_processor not initialized")

                if self.segmentation_model is None:
                    raise RuntimeError("segmentation_model not initialized")

                try:
                    model_dtype = next(self.segmentation_model.parameters()).dtype
                except StopIteration:
                    raise RuntimeError("Segmentation model has no parameters")

                input_tensor = self.segmentation_processor(rgb_image).unsqueeze(0).to(
                    self.device, dtype=model_dtype, memory_format=torch.channels_last
                )

                outputs = self.segmentation_model(input_tensor)
                logits = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs

                mask = F.interpolate(
                    logits,
                    size=pil_image.size[::-1],
                    mode="bilinear",
                    align_corners=False,
                )
                mask = torch.sigmoid(mask).squeeze(0).squeeze(0)
                binary_mask = (mask > threshold).cpu().numpy().astype(np.uint8)

                del input_tensor, outputs, logits, mask

            mask_image = Image.fromarray(binary_mask * 255, mode="L")
            rgba_image = pil_image.convert("RGBA")
            rgba_image.putalpha(mask_image)

            log.info("Background removal complete")
            return rgba_image

        finally:
            if auto_offload:
                self.offload_segmentation_model()

    def process_for_pixel_art(
        self,
        image: Image.Image,
        target_size: Tuple[int, int] = (64, 64),
        colors: int = 16,
        palette: Optional[Sequence[Sequence[int]]] = None,
    ) -> Image.Image:
        """Convert an image into a target_size sprite, keeping transparency.

        Uses at most `colors` colors, or only the colors in `palette` when it is given.
        """
        if colors < 2:
            raise ValueError("Number of colors must be greater than or equal to 2")

        alpha: Optional[Image.Image] = None
        if image.mode in ("RGBA", "LA", "PA", "P"):
            image = image.convert("RGBA")
            alpha = image.getchannel("A")

        sprite, sprite_alpha = pixelize(
            image.convert("RGB"), alpha, target_size, colors,
            palette=np.array(palette, np.uint8) if palette else None,
        )
        if sprite_alpha is not None:
            sprite.putalpha(sprite_alpha)
        return sprite

    def image_to_base64(self, image: Image.Image) -> str:
        """Converts a PIL Image into a base64 encoded string for API transmission."""
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return base64.b64encode(image.tobytes()).decode()
