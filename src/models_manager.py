import gc
import logging
import os
import random
import threading
import warnings
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import psutil
import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    LCMScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
)
from peft.tuners.tuners_utils import BaseTunerLayer

from src.local_assets import local_first
from src.model_inspector import DEFAULT_SDXL_MODEL, MODELS_DIR, is_sdxl_model, is_v_prediction_model, lora_path
from src.prompt_encoder import PromptEncoder

warnings.filterwarnings("ignore", category=UserWarning, module="torch._dynamo")
warnings.filterwarnings("ignore", message=".*Dynamo detected a call to a functools.lru_cache.*")
warnings.filterwarnings("ignore", message=".*Cannot find a working triton installation.*")

log = logging.getLogger(__name__)


class ModelManager:
    """Manage Stable Diffusion model loading, LoRA handling, and VRAM optimization."""

    _CACHE_FREE_RAM_RATIO: float = 0.25
    _CACHE_MIN_FREE_BYTES: int = 2 * 1024**3
    _LORA_ADAPTER: str = "sprite_lora"
    _LORA_COMPONENTS: Tuple[str, ...] = ("unet", "text_encoder", "text_encoder_2")
    _FUSE_RAM_RESERVE_BYTES: int = 2 * 1024**3
    _FAST_CFG_CUTOFF: float = 0.6
    _LOW_VRAM_BYTES: int = int(11.5 * 1024**3)
    _TEXT_ENCODERS: Tuple[str, ...] = ("text_encoder", "text_encoder_2")
    _LCM_KEYWORDS: Tuple[str, ...] = ("lcm",)
    _TRAILING_EULER_KEYWORDS: Tuple[str, ...] = ("lightning", "turbo", "hyper", "dmd2")
    _DISTILLED_KEYWORDS: Tuple[str, ...] = _LCM_KEYWORDS + _TRAILING_EULER_KEYWORDS

    def __init__(self) -> None:
        self.pipeline: Optional[Any] = None
        self.model_loaded: bool = False
        self.current_model: Optional[str] = None
        self.current_lora: Optional[str] = None
        self.current_lora_strength: Optional[float] = None
        self._original_weights: Dict[Tuple[str, str], torch.Tensor] = {}
        self._fused_layers: List[Tuple[str, str]] = []
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_cache: Dict[str, Any] = {}
        self.use_bf16: bool = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.low_vram: bool = self._has_low_vram()

        self.default_settings: Dict[str, Any] = {
            "num_inference_steps": 16,
            "guidance_scale": 7.5,
            "negative_prompt": (
                "blurry, smooth, antialiased, realistic, photographic, 3d render, "
                "low quality, worst quality, lowres, jpeg artifacts, watermark, "
                "signature, username, out of focus, hazy, painting, oil painting, "
                "sketch, drawing, smooth shading, gradients, noise, extra fingers, deformed"
            ),
            "pixel_art_prompt_suffix": ", pixel art, 8bit style, game sprite, masterpiece, sharp pixels",
        }

        if torch.cuda.is_available():
            self._apply_global_cuda_optimizations()
        if self.low_vram:
            log.info("Low VRAM mode: text encoders stay in RAM and images are decoded in tiles")

    @classmethod
    def _has_low_vram(cls) -> bool:
        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < cls._LOW_VRAM_BYTES

    @property
    def _compute_dtype(self) -> torch.dtype:
        """Select an appropriate dtype for the target device (avoiding fp16 on CPU)."""
        if self.device != "cuda":
            return torch.float32
        return torch.bfloat16 if self.use_bf16 else torch.float16

    def _apply_global_cuda_optimizations(self) -> None:
        """Configure general CUDA performance settings."""
        log.info("Applying RTX Global Optimizations...")

        try:
            torch.set_float32_matmul_precision("high")
            log.info("  [OK] TF32 Precision: high")
        except Exception:
            log.warning("  [WARNING] Could not set matmul precision")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log.info("  [OK] TF32 Acceleration: Enabled")

        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(True)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(False)
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        log.info("  [OK] PyTorch SDPA Kernels (Flash / MemEfficient / cuDNN): Fully Accelerated")

    @staticmethod
    def _apply_channels_last(pipeline: Any) -> None:
        """Convert UNet and VAE to channels-last (NHWC) memory format for Tensor Cores."""
        try:
            if hasattr(pipeline, "unet") and pipeline.unet is not None:
                pipeline.unet.to(memory_format=torch.channels_last)
                log.info("  [OK] UNet Memory Format: channels_last (NHWC speedup)")
            if hasattr(pipeline, "vae") and pipeline.vae is not None:
                pipeline.vae.to(memory_format=torch.channels_last)
                log.info("  [OK] VAE Memory Format: channels_last (NHWC speedup)")
        except Exception as e:
            log.warning("  Channels_last setup skipped: %s", e)

    def _place_on_gpu(self, pipeline: Any) -> None:
        """Move the pipeline to the GPU, leaving the text encoders in RAM in low VRAM mode."""
        if not self.low_vram:
            pipeline.to(self.device, dtype=self._compute_dtype)
            return
        for name, module in pipeline.components.items():
            if isinstance(module, torch.nn.Module):
                module.to("cpu" if name in self._TEXT_ENCODERS else self.device, dtype=self._compute_dtype)

    def _move_text_encoders(self, device: str) -> None:
        for name in self._TEXT_ENCODERS:
            encoder = getattr(self.pipeline, name, None)
            if encoder is not None:
                encoder.to(device)
        if device == "cpu":
            torch.cuda.empty_cache()

    def _encode_prompt(self, prompt: str, negative_prompt: str, is_xl: bool) -> Dict[str, Any]:
        """Encode the prompt, borrowing GPU memory for the text encoders only when needed."""
        args = (self.pipeline, prompt, negative_prompt, is_xl, self.device)
        if not self.low_vram or PromptEncoder.is_cached(*args):
            return PromptEncoder.encode(*args)
        self._move_text_encoders(self.device)
        embeds = PromptEncoder.encode(*args)
        self._move_text_encoders("cpu")
        if not embeds:
            raise RuntimeError("Could not encode the prompt")
        return embeds

    @contextmanager
    def _text_encoders_detached(self) -> Iterator[None]:
        """Hide text encoders kept in RAM in low VRAM mode, because diffusers runs on the device of the first component."""
        pipeline = self.pipeline
        names = self._TEXT_ENCODERS if self.low_vram else ()
        encoders = {name: getattr(pipeline, name) for name in names if hasattr(pipeline, name)}
        try:
            for name in encoders:
                setattr(pipeline, name, None)
            yield
        finally:
            for name, encoder in encoders.items():
                setattr(pipeline, name, encoder)

    def make_room_for_segmentation(self) -> None:
        """Move the UNet to RAM in low VRAM mode (the next load_model brings it back)."""
        if self.low_vram and self.pipeline is not None:
            self.pipeline.unet.to("cpu")
            torch.cuda.empty_cache()

    def _set_vae_tiling(self, enabled: bool) -> None:
        """Toggle VAE tiling (enabled only for >1024px images to prevent OOM without small-image overhead)."""
        if self.pipeline is None:
            return
        method = "enable_tiling" if enabled else "disable_tiling"
        fallback = "enable_vae_tiling" if enabled else "disable_vae_tiling"
        try:
            vae = getattr(self.pipeline, "vae", None)
            if vae is not None and hasattr(vae, method):
                getattr(vae, method)()
            elif hasattr(self.pipeline, fallback):
                getattr(self.pipeline, fallback)()
        except Exception:
            pass

    def _optimize_pipeline(self, pipeline: Any, model_type: str = "sdxl",
                           model_name: Optional[str] = None) -> Any:
        """Optimize the pipeline for RTX 40/50 Series GPUs."""
        if self.device != "cuda":
            return pipeline

        log.info("Optimizing %s pipeline...", model_type.upper())

        dtype = self._compute_dtype
        self._place_on_gpu(pipeline)
        log.info("  [OK] Precision: %s", dtype)

        try:
            if hasattr(pipeline, "disable_attention_slicing"):
                pipeline.disable_attention_slicing()
        except Exception as e:
            log.warning("  Attention slicing disable failed: %s", e)

        log.info("  [OK] Attention: Native SDPA (PyTorch built-in)")
        self._apply_channels_last(pipeline)

        try:
            if hasattr(pipeline, "vae") and hasattr(pipeline.vae, "enable_slicing"):
                pipeline.vae.enable_slicing()
            else:
                pipeline.enable_vae_slicing()
            log.info("  [OK] VAE Slicing: Enabled")
        except Exception as e:
            log.warning("  VAE slicing failed: %s", e)

        if model_type == "sdxl":
            self._apply_scheduler(pipeline, model_name, fallback_to_default=True)

        log.info("  [OK] Pipeline optimization complete!")
        return pipeline

    def _apply_scheduler(
        self,
        pipeline: Any,
        name: Optional[str],
        fallback_to_default: bool = True,
    ) -> None:
        """Configure a suitable scheduler for the model or LoRA (prioritizing speed and deterministic ODE)."""
        if not hasattr(pipeline, "scheduler"):
            return

        name_lower = (name or "").lower()
        is_lcm = any(kw in name_lower for kw in self._LCM_KEYWORDS)
        is_trailing_euler = any(kw in name_lower for kw in self._TRAILING_EULER_KEYWORDS)

        try:
            if is_lcm:
                pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config)
                log.info("  [OK] Scheduler: LCM (Fast Consistent Steps)")
            elif is_trailing_euler:
                pipeline.scheduler = EulerDiscreteScheduler.from_config(
                    pipeline.scheduler.config,
                    timestep_spacing="trailing",
                )
                log.info("  [OK] Scheduler: Euler Discrete (Lightning/Hyper-SD Optimized)")
            elif fallback_to_default and pipeline.scheduler.config.get("prediction_type") == "v_prediction":
                pipeline.scheduler = EulerDiscreteScheduler.from_config(
                    pipeline.scheduler.config,
                    timestep_spacing="trailing",
                    rescale_betas_zero_snr=True,
                )
                log.info("  [OK] Scheduler: Euler (v-prediction, zero-terminal-SNR)")
            elif fallback_to_default:
                pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipeline.scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                )
                log.info("  [OK] Scheduler: DPM++ 2M Karras (Fast ODE Deterministic)")
        except Exception as e:
            log.warning("  [WARNING] Scheduler setup failed: %s", e)

    def _add_to_cache(self, model_name: str, pipeline: Any) -> None:
        """Add a CPU-offloaded pipeline to the LRU cache and evict older entries if RAM is low."""
        self.model_cache.pop(model_name, None)

        self.model_cache[model_name] = pipeline
        del pipeline

        while self.model_cache:
            memory = psutil.virtual_memory()
            keep_free = memory.total * self._CACHE_FREE_RAM_RATIO if len(self.model_cache) > 1 else self._CACHE_MIN_FREE_BYTES
            if memory.available >= keep_free:
                break
            evict_key = next(iter(self.model_cache))
            log.info("  Dropping '%s' from RAM (%.1f GB free)", evict_key, memory.available / 1024**3)
            del self.model_cache[evict_key]
            gc.collect()

    def _offload_current_pipeline(self) -> None:
        """Move the active pipeline off GPU and store it in the CPU cache."""
        if self.pipeline is None:
            return

        log.info("  Offloading '%s' to CPU cache...", self.current_model)
        try:
            self._adopt_original_weights()
            self._remove_lora()
            self.pipeline.to("cpu")
            if self.current_model:
                pipeline, self.pipeline = self.pipeline, None
                self._add_to_cache(self.current_model, pipeline)
                del pipeline
        except Exception as e:
            log.warning("  Offload warning (clearing instead): %s", e)
            if self.current_model:
                self.model_cache.pop(self.current_model, None)
        finally:
            self._original_weights.clear()
            self._fused_layers = []
            self.pipeline = None
            self.model_loaded = False
            PromptEncoder.clear_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
                torch.cuda.synchronize()
                vram_used = torch.cuda.memory_allocated(0) / 1024**3
                log.info("  VRAM after offload: %.2f GB used", vram_used)

    def _remove_lora(self) -> None:
        """Unload LoRA weights from the active pipeline."""
        if not self.current_lora:
            return
        if self.pipeline is None or not hasattr(self.pipeline, "unload_lora_weights"):
            self.current_lora = None
            return

        log.info("  Unloading LoRA: %s", self.current_lora)
        try:
            self.pipeline.unload_lora_weights()
        except Exception as e:
            log.warning("  LoRA unload warning: %s", e)
        try:
            self._restore_original_weights()
        finally:
            self.current_lora = None
            self.current_lora_strength = None
            PromptEncoder.clear_cache()
            if self.pipeline:
                self._apply_scheduler(self.pipeline, self.current_model, fallback_to_default=True)

    def _base_weight(self, key: Tuple[str, str]) -> torch.nn.Parameter:
        """Return the underlying layer weight even when wrapped by PEFT."""
        component, path = key
        module = getattr(self.pipeline, component).get_submodule(path)
        return getattr(module, "base_layer", module).weight

    def _adopt_original_weights(self) -> None:
        """Reuse the RAM backup as the layer weight directly before offloading to RAM to avoid GPU round-trips."""
        for key, original in self._original_weights.items():
            self._base_weight(key).data = original
        self._original_weights.clear()
        self._fused_layers = []

    def _restore_original_weights(self) -> None:
        """Restore original weights bit-for-bit (unfuse_lora subtracts in bf16, causing cumulative drift)."""
        for key in self._fused_layers:
            self._base_weight(key).data.copy_(self._original_weights[key])
        self._fused_layers = []
        if hasattr(self.pipeline, "_merged_adapters"):
            self.pipeline._merged_adapters = set()

    def _fuse_current_lora(self) -> None:
        """Fuse LoRA into model weights to eliminate per-step adapter overhead (~14% faster).

        Falls back to unfused LoRA if free RAM is insufficient to back up original weights.
        """
        layers = {
            (component, path): module.get_base_layer().weight
            for component in self._LORA_COMPONENTS
            if isinstance(getattr(self.pipeline, component, None), torch.nn.Module)
            for path, module in getattr(self.pipeline, component).named_modules()
            if isinstance(module, BaseTunerLayer)
        }
        if not layers:
            return
        missing = {key: w for key, w in layers.items() if key not in self._original_weights}
        needed = sum(w.numel() * w.element_size() for w in missing.values())
        if missing and psutil.virtual_memory().available < needed + self._FUSE_RAM_RESERVE_BYTES:
            log.info("  LoRA kept unfused: not enough free RAM (needs %.1f GB)", needed / 1024**3)
            return

        for key, weight in missing.items():
            self._original_weights[key] = weight.detach().to("cpu", copy=True)
        self._fused_layers = list(layers)
        self.pipeline.fuse_lora(
            components=[c for c in self._LORA_COMPONENTS if any(c == component for component, _ in layers)]
        )
        self.pipeline.unload_lora_weights()
        log.info("  [OK] LoRA fused (%d layers)", len(layers))

    def _apply_lora(self, lora_model: str, lora_strength: float) -> None:
        """Load and apply a LoRA to the active pipeline.

        Raises:
            Exception: If loading the LoRA fails (with a friendly error message).
        """
        if self.current_lora and self.current_lora != lora_model:
            self._remove_lora()

        local_path = lora_path(lora_model)

        log.info("  Loading LoRA: %s (strength: %.2f)", lora_model, lora_strength)
        try:
            if os.path.isfile(local_path):
                lora_dir, weight_name = os.path.split(local_path)
                self.pipeline.load_lora_weights(
                    lora_dir, weight_name=weight_name, adapter_name=self._LORA_ADAPTER
                )
            else:
                self.pipeline.load_lora_weights(
                    lora_model, local_files_only=True, adapter_name=self._LORA_ADAPTER
                )
            self.current_lora = lora_model
            self.current_lora_strength = None
            log.info("  [OK] LoRA loaded: %s", lora_model)

            self._apply_scheduler(self.pipeline, lora_model, fallback_to_default=False)
        except Exception as e:
            try:
                if hasattr(self.pipeline, "unload_lora_weights"):
                    self.pipeline.unload_lora_weights()
            except Exception:
                pass
            self.current_lora = None

            err_msg = str(e)
            if "size mismatch" in err_msg.lower():
                raise Exception("Model and LoRA are incompatible! Please choose matching versions (SD 1.5 / SDXL).") from e
            raise Exception(f"Failed to load LoRA: {err_msg}") from e

    def _load_pipeline_from_disk(self, model_name: str, is_sdxl: bool,
                                  precision: torch.dtype) -> Any:
        """Load a pipeline from a local file or Hugging Face Hub.

        Returns:
            The loaded pipeline (not yet moved to GPU).
        """
        local_model_path = os.path.join(MODELS_DIR, model_name)
        is_local_file = os.path.isfile(local_model_path)
        log.info("  Source: %s", local_model_path if is_local_file else f"Hub ({model_name})")

        if is_sdxl:
            vae = self._load_sdxl_vae(precision)
            kwargs: Dict[str, Any] = {
                "torch_dtype": precision,
                "use_safetensors": True,
            }
            if vae is not None:
                kwargs["vae"] = vae
            if is_local_file:
                kwargs["config"] = DEFAULT_SDXL_MODEL
                pipeline = local_first(
                    StableDiffusionXLPipeline.from_single_file, local_model_path, **kwargs
                )
                if is_v_prediction_model(model_name):
                    pipeline.scheduler.register_to_config(prediction_type="v_prediction")
                return pipeline
            return StableDiffusionXLPipeline.from_pretrained(model_name, local_files_only=True, **kwargs)

        if is_local_file:
            return local_first(
                StableDiffusionPipeline.from_single_file,
                local_model_path, torch_dtype=precision, load_safety_checker=False,
            )
        return StableDiffusionPipeline.from_pretrained(
            model_name, torch_dtype=precision, use_safetensors=True, local_files_only=True
        )

    def _load_sdxl_vae(self, precision: torch.dtype) -> Optional[Any]:
        """Load the SDXL fp16-fix VAE, returning None if unavailable."""
        try:
            vae = local_first(
                AutoencoderKL.from_pretrained, "madebyollin/sdxl-vae-fp16-fix", torch_dtype=precision
            )
            log.info("  [OK] Loaded SDXL VAE (fp16-fix)")
            return vae
        except Exception as e:
            log.warning("  [WARNING] Could not load external VAE, using embedded: %s", e)
            return None

    def _warmup_pipeline(self) -> None:
        """Run warmup inference to pre-load CUDA kernels"""
        if self.device != "cuda" or self.pipeline is None or self.low_vram:
            return
        log.info("Running warmup inference...")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.inference_mode():
                    _ = self.pipeline(
                        prompt="pixel", width=512, height=512,
                        num_inference_steps=1, guidance_scale=1.0,
                    )
            log.info("Warmup complete")
        except Exception as e:
            log.warning("Warmup skipped: %s", e)

    def load_model(self, model_name: str) -> bool:
        """Load a checkpoint with CPU LRU caching for fast model switching.

        Returns:
            True if loaded successfully, False otherwise.
        """
        try:
            if self.model_loaded and self.current_model == model_name and self.pipeline is not None:
                log.info("'%s' already on GPU. Skipping.", model_name)
                if self.low_vram:
                    self._place_on_gpu(self.pipeline)
                return True

            cached = self.model_cache.pop(model_name, None)
            if self.pipeline is not None:
                log.info("Model switch: '%s' → '%s'", self.current_model, model_name)
                self._offload_current_pipeline()

            if cached is not None:
                log.info("Restoring '%s' from CPU cache → GPU...", model_name)
                self.pipeline = cached
                if self.device == "cuda":
                    self._place_on_gpu(self.pipeline)
                    self._apply_channels_last(self.pipeline)
                self.current_model = model_name
                self.model_loaded = True
                log.info("[OK] Model restored to GPU from cache!")
                return True

            log.info("Loading model: %s", model_name)
            is_sdxl = is_sdxl_model(model_name)
            self.pipeline = self._load_pipeline_from_disk(model_name, is_sdxl, self._compute_dtype)

            model_type = "sdxl" if is_sdxl else "sd15"
            self.pipeline = self._optimize_pipeline(self.pipeline, model_type, model_name)
            self._warmup_pipeline()

            self.current_model = model_name
            self.model_loaded = True
            log.info("[OK] Model '%s' ready on GPU!", model_name)
            return True

        except Exception as e:
            log.error("Failed to load model '%s': %s", model_name, e, exc_info=True)
            self.pipeline = None
            self.model_loaded = False
            self.current_model = None
            return False

    def preload(self, model_name: str, lora_model: Optional[str], lora_strength: float) -> None:
        """Preload a model and optional LoRA so the first generation does not wait."""
        if self.load_model(model_name) and lora_model:
            self._sync_lora(lora_model, lora_strength)

    def release_gpu(self) -> None:
        """Release VRAM by offloading the model to RAM (the next load_model restores it automatically)."""
        self._offload_current_pipeline()

    def _sync_lora(self, lora_model: Optional[str], lora_strength: float) -> None:
        """Ensure the active pipeline's LoRA matches the requested LoRA and strength."""
        if not lora_model or lora_model.strip().lower() == "none":
            self._remove_lora()
            self._original_weights.clear()
            return
        if self.current_lora == lora_model and self.current_lora_strength == lora_strength:
            log.info("  Reusing loaded LoRA: %s", lora_model)
            return

        if self._fused_layers:
            self._remove_lora()
        if self.current_lora != lora_model:
            self._apply_lora(lora_model, lora_strength)
        PromptEncoder.clear_cache()
        self.pipeline.set_adapters(self._LORA_ADAPTER, float(lora_strength))
        try:
            self._fuse_current_lora()
        except Exception as e:
            log.warning("  LoRA fuse failed, using unfused LoRA: %s", e, exc_info=True)
            self._remove_lora()
            self._apply_lora(lora_model, lora_strength)
            self.pipeline.set_adapters(self._LORA_ADAPTER, float(lora_strength))
        self.current_lora_strength = lora_strength

    def _auto_tune_distilled(self, gen_params: Dict[str, Any], lora_model: Optional[str]) -> bool:
        """Automatically adjust steps and CFG when a distilled model/LoRA is detected (returns True if applied)."""
        lora_lower = (lora_model or "").lower()
        curr_model_lower = (self.current_model or "").lower()
        is_distilled = any(kw in lora_lower for kw in self._DISTILLED_KEYWORDS) or any(
            kw in curr_model_lower for kw in self._DISTILLED_KEYWORDS
        )
        if not is_distilled:
            return False

        current_steps = int(gen_params.get("num_inference_steps", 16))
        current_cfg = float(gen_params.get("guidance_scale", 7.5))
        if current_steps >= 16:
            log.info("  [Auto-Tune] Distilled model/LoRA detected: adjusting steps %d -> 8", current_steps)
            gen_params["num_inference_steps"] = 8
        if current_cfg >= 4.0:
            log.info("  [Auto-Tune] Distilled model/LoRA detected: adjusting CFG %.1f -> 1.5 (2x it/s boost)", current_cfg)
            gen_params["guidance_scale"] = 1.5
        return True

    def _prepare_seed(self, raw_seed: Any) -> Tuple[torch.Generator, int]:
        """Create a torch.Generator and return (generator, used_seed)."""
        generator = torch.Generator(device=self.device)
        try:
            seed_int = int(raw_seed) if raw_seed is not None else -1
        except (ValueError, TypeError):
            seed_int = -1

        if seed_int != -1:
            used_seed = seed_int
            log.info("  Seed: %d (fixed)", used_seed)
        else:
            used_seed = random.randint(0, 2**32 - 1)
            log.info("  Seed: %d (random)", used_seed)

        generator.manual_seed(used_seed)
        return generator, used_seed

    @staticmethod
    def _build_step_callback(
        cancel_event: Optional[threading.Event], cfg_cutoff_step: Optional[int]
    ) -> Callable[..., Any]:
        """Per-step callback: check for cancellation and disable CFG in late steps (halving UNet work)."""
        def on_step_end(pipe: Any, step_index: int, timestep: Any, callback_kwargs: Any) -> Any:
            if cancel_event is not None and cancel_event.is_set():
                log.info("Generation cancelled by user at step %d", step_index)
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = True
                raise InterruptedError("Generation cancelled by user")
            if cfg_cutoff_step is not None and step_index + 1 == cfg_cutoff_step:
                pipe._guidance_scale = 1.0
                return {name: tensor.chunk(2)[1] for name, tensor in callback_kwargs.items()}
            return callback_kwargs

        return on_step_end

    def generate_image(
        self,
        prompt: str,
        lora_model: Optional[str] = None,
        lora_strength: float = 1.0,
        cancel_event: Optional[threading.Event] = None,
        **kwargs: Any,
    ) -> Tuple[Any, int]:
        """Generate an image with Stable Diffusion and optional LoRA.

        Returns:
            Tuple of (PIL.Image, used_seed).

        Raises:
            Exception: If no model is loaded or an error occurs during generation.
        """
        if not self.model_loaded or self.pipeline is None:
            raise RuntimeError("No model loaded. Please load a model before generating.")

        log.info("Generating: '%s...'", prompt[:50])
        self._sync_lora(lora_model, lora_strength)

        gen_params = self.default_settings.copy()
        gen_params.update(kwargs)
        is_distilled = self._auto_tune_distilled(gen_params, lora_model)

        is_xl = is_sdxl_model(self.current_model)
        gen_width = int(gen_params["width"])
        gen_height = int(gen_params["height"])

        if "pixel art" not in prompt.lower():
            prompt += gen_params["pixel_art_prompt_suffix"]

        generator, used_seed = self._prepare_seed(gen_params.get("seed", -1))
        self._set_vae_tiling(self.low_vram or gen_width > 1024 or gen_height > 1024)

        neg_prompt = gen_params.get("negative_prompt", "")
        embed_kwargs = self._encode_prompt(prompt, neg_prompt, is_xl)

        pipeline_kwargs: Dict[str, Any] = {
            "width": gen_width,
            "height": gen_height,
            "num_inference_steps": int(gen_params["num_inference_steps"]),
            "guidance_scale": float(gen_params["guidance_scale"]),
            "generator": generator,
            **(embed_kwargs or {"prompt": prompt, "negative_prompt": neg_prompt}),
        }

        steps = pipeline_kwargs["num_inference_steps"]
        cfg_cutoff_step: Optional[int] = None
        if gen_params.get("fast_cfg") and not is_distilled and pipeline_kwargs["guidance_scale"] > 1.0:
            cfg_cutoff_step = max(1, round(steps * self._FAST_CFG_CUTOFF))
            pipeline_kwargs["callback_on_step_end_tensor_inputs"] = (
                ["prompt_embeds", "add_text_embeds", "add_time_ids"] if is_xl else ["prompt_embeds"]
            )
        if cancel_event is not None or cfg_cutoff_step is not None:
            pipeline_kwargs["callback_on_step_end"] = self._build_step_callback(cancel_event, cfg_cutoff_step)

        with torch.inference_mode(), self._text_encoders_detached():
            result = self.pipeline(**pipeline_kwargs)

        log.info("[OK] Image generation complete")
        return result.images[0], used_seed
