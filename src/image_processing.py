import base64
import gc
import logging
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from src.pixel_snapper import PixelSnapper

log = logging.getLogger(__name__)


class ImageProcessor:
    """Processes images: background removal (BiRefNet) and pixel art color quantization."""

    def __init__(self, device: str = "cuda", offline_mode: bool = False):
        self.device = device
        self.offline_mode = offline_mode
        self.segmentation_model: Optional[Any] = None
        self.segmentation_processor: Optional[Any] = None

    def load_segmentation_model(self) -> bool:
        """Loads the BiRefNet model for background removal (Load Once, Keep Resident)."""
        if self.segmentation_model and self.segmentation_processor:
            # Model already loaded, ensure it's on the correct device
            model_device = next(self.segmentation_model.parameters()).device
            if model_device != torch.device(self.device):
                self.segmentation_model.to(self.device)
            return True

        log.info("Loading BiRefNet for background removal (will keep resident in memory)...")
        try:
            model_name = "zhengpeng7/BiRefNet"
            self.segmentation_processor = transforms.Compose(
                [
                    transforms.Resize((1024, 1024), interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

            self.segmentation_model = AutoModelForImageSegmentation.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=self.offline_mode,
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
        auto_offload: Optional[bool] = None,
    ) -> Image.Image:
        """Removes the background of the image using BiRefNet.

        If auto_offload is None (smart default), checks available VRAM: keeps BiRefNet
        resident on GPU when sufficient VRAM (>10GB total, >2.5GB free) to save
        200-350ms of CPU-GPU transfer overhead per sprite generation.
        """
        if auto_offload is None:
            auto_offload = True
            if torch.cuda.is_available():
                try:
                    free_b, total_b = torch.cuda.mem_get_info()
                    if total_b >= 10 * (1024**3) and free_b >= 2.5 * (1024**3):
                        auto_offload = False
                except Exception:
                    auto_offload = True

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

                # Clear intermediate tensors immediately to minimize peak VRAM
                del input_tensor, outputs, logits, mask

            mask_image = Image.fromarray(binary_mask * 255, mode="L")
            rgba_image = pil_image.convert("RGBA")
            rgba_image.putalpha(mask_image)

            log.info("Background removal complete")
            return rgba_image

        except Exception as e:
            log.error("Error during background removal: %s", e)
            return pil_image.convert("RGBA")
        finally:
            if auto_offload:
                self.offload_segmentation_model()

    @staticmethod
    def _resize_and_quantize(
        image: Image.Image,
        alpha: Optional[Image.Image],
        target_size: Tuple[int, int],
        colors: int,
    ) -> Tuple[Image.Image, Optional[Image.Image]]:
        """ปรับขนาดภาพด้วย Nearest Neighbor และจัดกลุ่มสี (Median Cut) โดยรักษาขอบคมชัด"""
        image = image.resize(target_size, Image.NEAREST)
        if colors > 0:
            image = image.quantize(
                colors=colors, method=Image.MEDIANCUT, dither=Image.NONE
            ).convert("RGB")
        if alpha is not None:
            alpha = alpha.resize(target_size, Image.NEAREST)
        return image, alpha

    def process_for_pixel_art(
        self,
        image: Image.Image,
        target_size: Tuple[int, int] = (64, 64),
        colors: int = 16,
        alpha_threshold: int = 128,
        enhance_contrast: float = 1.0,
        sharpen_amount: float = 2.0,
        pixel_snapping: bool = False,
        pixel_size_override: float = 0.0,
    ) -> Image.Image:
        """Processes the image to convert it into pixel art with sharp edges and a fixed color palette."""
        log.info("Converting to Pixel Art: size %s, colors %d, snapping %s", target_size, colors, pixel_snapping)

        if colors < 2:
            raise ValueError("Number of colors must be greater than or equal to 2")

        alpha: Optional[Image.Image] = None
        if image.mode in ("RGBA", "LA", "PA", "P"):
            try:
                temp_image = image.convert("RGBA")
                extracted_alpha = temp_image.getchannel("A")

                # Use a Lookup Table (LUT) to threshold the alpha channel
                lut = [255 if i >= alpha_threshold else 0 for i in range(256)]
                alpha = extracted_alpha.point(lut)
                image = temp_image.convert("RGB")
            except Exception as e:
                log.warning("Warning processing alpha: %s", e)

        if image.mode != "RGB":
            image = image.convert("RGB")

        if enhance_contrast != 1.0:
            image = ImageEnhance.Contrast(image).enhance(enhance_contrast)

        if sharpen_amount > 0:
            image = image.filter(
                ImageFilter.UnsharpMask(
                    radius=1, percent=int(100 * sharpen_amount), threshold=2
                )
            )

        if pixel_snapping:
            log.info("Running Pixel Snapping workflow via PixelSnapper...")
            try:
                image, alpha = PixelSnapper.snap(
                    image=image,
                    target_size=target_size,
                    colors=colors,
                    pixel_size_override=pixel_size_override,
                    alpha=alpha,
                )
            except Exception as e:
                log.error("Error during Pixel Snapping: %s. Falling back to default resizing.", e, exc_info=True)
                image, alpha = self._resize_and_quantize(image, alpha, target_size, colors)
        else:
            image, alpha = self._resize_and_quantize(image, alpha, target_size, colors)

        # Force output to exactly target_size to ensure Aseprite canvas alignment
        if image.size != target_size:
            image = image.resize(target_size, Image.NEAREST)
        if alpha is not None and alpha.size != target_size:
            alpha = alpha.resize(target_size, Image.NEAREST)

        if alpha is not None:
            image = image.convert("RGBA")
            image.putalpha(alpha)

        log.info("Pixel art processing successful")
        return image

    def image_to_base64(self, image: Image.Image) -> str:
        """Converts a PIL Image into a base64 encoded string for API transmission."""
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return base64.b64encode(image.tobytes()).decode()
