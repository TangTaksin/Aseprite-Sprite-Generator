"""Model Architecture Inspector Module.

Deep module encapsulating model and LoRA architecture detection (SDXL vs SD 1.5).
Analyzes string keywords, checkpoint file sizes, and Safetensors metadata headers.
Also provides architecture tagging utilities for UX clarity ([SDXL] / [SD1.5]).
"""

import functools
import json
import math
import logging
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

ARCH_TAG_SDXL = "[SDXL] "
ARCH_TAG_SD15 = "[SD1.5] "

DEFAULT_SDXL_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_SD15_MODEL = "runwayml/stable-diffusion-v1-5"
DEFAULT_MODELS: Tuple[str, ...] = (DEFAULT_SDXL_MODEL, DEFAULT_SD15_MODEL)
DEFAULT_LORAS: Tuple[str, ...] = (
    "None",
    "nerijs/pixel-art-xl",
    "ntc-ai/SDXL-LoRA-slider.pixel-art",
)

_COMMON_SDXL_KEYWORDS: Tuple[str, ...] = ("sdxl", "pony", "illustrious", "noob")
_MODEL_EXTRA_SDXL_KEYWORDS: Tuple[str, ...] = ("hyphoria", "walnut", "plantmilk")
_LORA_EXTRA_SDXL_KEYWORDS: Tuple[str, ...] = ("shirosu", "ilu")
MODELS_DIR = "models"
LORAS_DIR = "loras"

FAMILY_SD15 = "SD1.5"
FAMILY_SDXL = "SDXL"
FAMILY_PONY = "Pony"
FAMILY_ILLUSTRIOUS = "Illustrious"
FAMILY_NOOBAI = "NoobAI"
_FAMILY_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("pony", FAMILY_PONY),
    ("noob", FAMILY_NOOBAI),
    ("illustrious", FAMILY_ILLUSTRIOUS),
    ("ilxl", FAMILY_ILLUSTRIOUS),
    ("illus", FAMILY_ILLUSTRIOUS),
)
_BASE_MODEL_HASHES: Dict[str, str] = {
    "67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2acc98f090a29b0b3": FAMILY_PONY,
    "3e15ba00387db678ab4a099f75771c4f5ac67fda9e7100a01d263eaf30145aa9": FAMILY_ILLUSTRIOUS,
}
_SIGNATURE_KEY = "conditioner.embedders.0.transformer.text_model.encoder.layers.10.self_attn.q_proj.weight"
_SIGNATURE_SIZE = 16
_SIGNATURE_MAX_DISTANCE = 0.2
_SIGNATURES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "family_signatures.json")
_SDXL_MIN_FILE_BYTES = int(5.0 * 1024 * 1024 * 1024)
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _parse_arch_tag(name: str) -> Optional[bool]:
    """Return True if tagged [SDXL], False if tagged [SD1.5], or None if untagged."""
    stripped = name.strip()
    if stripped.startswith(ARCH_TAG_SDXL):
        return True
    if stripped.startswith(ARCH_TAG_SD15):
        return False
    return None


def _matches_sdxl_keywords(name_lower: str, extra_keywords: Tuple[str, ...]) -> bool:
    """Check for keywords indicating SDXL architecture."""
    if any(kw in name_lower for kw in _COMMON_SDXL_KEYWORDS):
        return True
    if any(kw in name_lower for kw in extra_keywords):
        return True
    return "xl" in name_lower and "excel" not in name_lower


def lora_path(name: str) -> str:
    """Resolve LoRA path: use the name directly if it is a file, otherwise look in loras/."""
    return name if os.path.isfile(name) else os.path.join(LORAS_DIR, name)


def _read_safetensors_header(abs_path: str) -> Dict[str, Any]:
    """Read the safetensors JSON header without loading weights (~30x faster than safe_open)."""
    with open(abs_path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        if not 0 < header_len <= _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError("Invalid safetensors header")
        return json.loads(fp.read(header_len))


def _inspect_local_file(inspector: Callable[[str, int, int], Any], path: str) -> Any:
    """Call a cached inspector keyed by path, mtime, and file size (returns None if not a safetensors file)."""
    if not (path.lower().endswith(".safetensors") and os.path.isfile(path)):
        return None
    stat = os.stat(path)
    return inspector(os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=256)
def _inspect_safetensors_is_sdxl(
    abs_path: str, mtime_ns: int, file_size: int
) -> Optional[str]:
    """Return the reason metadata indicates SDXL, or None if not SDXL or unreadable."""
    _ = (mtime_ns, file_size)
    try:
        metadata = _read_safetensors_header(abs_path).get("__metadata__") or {}
        arch = str(metadata.get("modelspec.architecture", "")).lower()
        if "xl" in arch:
            return f"architecture ({arch})"
        base_ver = str(metadata.get("ss_base_model_version", "")).lower()
        if "xl" in base_ver:
            return f"base version ({base_ver})"
    except Exception:
        return None
    return None


def _is_sdxl_by_safetensors(file_path: str, kind: str, display_name: str) -> bool:
    """Inspect safetensors metadata from a file on disk."""
    try:
        reason = _inspect_local_file(_inspect_safetensors_is_sdxl, file_path)
    except OSError:
        return False

    if reason:
        log.info("Detected SDXL %s via metadata %s: %s", kind, reason, display_name)
        return True
    return False


@functools.lru_cache(maxsize=256)
def _inspect_safetensors_is_v_pred(abs_path: str, mtime_ns: int, file_size: int) -> bool:
    """Detect v-prediction from the `v_pred` marker key or modelspec metadata."""
    _ = (mtime_ns, file_size)
    try:
        header = _read_safetensors_header(abs_path)
        meta = header.get("__metadata__") or {}
        declared = meta.get("modelspec.predict_key") or meta.get("modelspec.prediction_type") or ""
        return "v_pred" in header or str(declared).lower() in ("v", "v_prediction")
    except Exception:
        return False


def is_v_prediction_model(model_name: Optional[str]) -> bool:
    """Return True if a local checkpoint was trained with v-prediction (e.g., NoobAI v-pred)."""
    path = os.path.join(MODELS_DIR, clean_arch_tag(model_name))
    return bool(_inspect_local_file(_inspect_safetensors_is_v_pred, path))


def _family_from_text(text: str) -> Optional[str]:
    """Infer the model family from keywords in the name."""
    text_lower = text.lower()
    return next((family for keyword, family in _FAMILY_KEYWORDS if keyword in text_lower), None)


@functools.lru_cache(maxsize=1)
def _family_signatures() -> Dict[str, List[float]]:
    with open(_SIGNATURES_PATH, encoding="utf-8") as fp:
        return json.load(fp)


def _nearest_family(signature: List[float]) -> Optional[str]:
    """Return the family with the closest weight signature, or None if none is close enough."""
    best_family, best_distance = None, _SIGNATURE_MAX_DISTANCE
    for family, reference in _family_signatures().items():
        distance = math.dist(signature, reference) / math.hypot(*reference)
        if distance < best_distance:
            best_family, best_distance = family, distance
    return best_family


@functools.lru_cache(maxsize=256)
def _checkpoint_family(abs_path: str, mtime_ns: int, file_size: int) -> Optional[str]:
    """Compare actual checkpoint weights against reference signatures (reading only 256 values)."""
    _ = (mtime_ns, file_size)
    try:
        from safetensors import safe_open

        with safe_open(abs_path, framework="pt") as f:
            block = f.get_slice(_SIGNATURE_KEY)[:_SIGNATURE_SIZE, :_SIGNATURE_SIZE]
        return _nearest_family(block.float().flatten().tolist())
    except Exception as e:
        log.debug("Family signature unavailable for %s: %s", abs_path, e)
        return None


@functools.lru_cache(maxsize=256)
def _lora_family(abs_path: str, mtime_ns: int, file_size: int) -> Optional[str]:
    """Read which checkpoint family a LoRA was trained on from kohya metadata."""
    _ = (mtime_ns, file_size)
    try:
        metadata = _read_safetensors_header(abs_path).get("__metadata__") or {}
        by_name = _family_from_text(str(metadata.get("ss_sd_model_name", "")))
        return by_name or _BASE_MODEL_HASHES.get(str(metadata.get("ss_new_sd_model_hash", "")).lower())
    except Exception:
        return None


def clean_arch_tag(name: Optional[str]) -> str:
    """Strip [SDXL] or [SD1.5] tags from a model or LoRA name."""
    if not name:
        return ""
    if not isinstance(name, str):
        name = str(name)
    stripped = name.strip()
    if stripped.startswith(ARCH_TAG_SDXL):
        return stripped.removeprefix(ARCH_TAG_SDXL).strip()
    if stripped.startswith(ARCH_TAG_SD15):
        return stripped.removeprefix(ARCH_TAG_SD15).strip()
    return stripped


def is_sdxl_model(model_name: Optional[str]) -> bool:
    """Determine whether a model is SDXL based on its name, file size, and safetensors metadata."""
    if not model_name:
        return False

    name_clean = clean_arch_tag(model_name)
    if not name_clean:
        return False

    tagged = _parse_arch_tag(model_name)
    if tagged is not None:
        return tagged

    if _matches_sdxl_keywords(name_clean.lower(), _MODEL_EXTRA_SDXL_KEYWORDS):
        return True

    local_model_path = os.path.join(MODELS_DIR, name_clean)
    if os.path.isfile(local_model_path):
        try:
            if os.path.getsize(local_model_path) > _SDXL_MIN_FILE_BYTES:
                log.info("Detected SDXL model via file size (>5GB): %s", name_clean)
                return True
        except Exception:
            pass
        return _is_sdxl_by_safetensors(local_model_path, "model", name_clean)

    return False


def is_sdxl_lora(lora_name: Optional[str]) -> bool:
    """Determine whether a LoRA is SDXL based on its name and metadata."""
    if not lora_name:
        return False

    name_clean = clean_arch_tag(lora_name)
    if not name_clean or name_clean.lower() == "none":
        return False

    tagged = _parse_arch_tag(lora_name)
    if tagged is not None:
        return tagged

    if _matches_sdxl_keywords(name_clean.lower(), _LORA_EXTRA_SDXL_KEYWORDS):
        return True

    return _is_sdxl_by_safetensors(lora_path(name_clean), "LoRA", name_clean)


def tag_model_name(model_name: str) -> str:
    """Prefix a model name with [SDXL] or [SD1.5] for UI display."""
    clean_name = clean_arch_tag(model_name)
    prefix = ARCH_TAG_SDXL if is_sdxl_model(model_name) else ARCH_TAG_SD15
    return f"{prefix}{clean_name}"


def tag_lora_name(lora_name: str) -> str:
    """Prefix a LoRA name with [SDXL] or [SD1.5] (excluding 'None')."""
    clean_name = clean_arch_tag(lora_name)
    if clean_name.lower() in ("none", ""):
        return "None"
    prefix = ARCH_TAG_SDXL if is_sdxl_lora(lora_name) else ARCH_TAG_SD15
    return f"{prefix}{clean_name}"


def get_model_family(model_name: str) -> str:
    """Return checkpoint family: SD1.5 / SDXL / Pony / Illustrious / NoobAI."""
    if not is_sdxl_model(model_name):
        return FAMILY_SD15
    name = clean_arch_tag(model_name)
    by_name = _family_from_text(name)
    by_weights = _inspect_local_file(_checkpoint_family, os.path.join(MODELS_DIR, name))
    if by_weights == FAMILY_ILLUSTRIOUS and by_name == FAMILY_NOOBAI:
        return FAMILY_NOOBAI
    return by_weights or by_name or FAMILY_SDXL


def get_lora_family(lora_name: str) -> str:
    """Return the checkpoint family that a LoRA was trained on."""
    if not is_sdxl_lora(lora_name):
        return FAMILY_SD15
    name = clean_arch_tag(lora_name)
    by_metadata = _inspect_local_file(_lora_family, lora_path(name))
    return by_metadata or _family_from_text(name) or FAMILY_SDXL
