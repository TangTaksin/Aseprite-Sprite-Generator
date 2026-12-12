"""Model Architecture Inspector Module.

Deep module encapsulating model and LoRA architecture detection (SDXL vs SD 1.5).
Analyzes string keywords, checkpoint file sizes, and Safetensors metadata headers.
Also provides architecture tagging utilities for UX clarity ([SDXL] / [SD1.5]).
"""

import functools
import json
import logging
import os
import struct
from typing import Optional, Tuple

log = logging.getLogger(__name__)

# ─── Shared Constants ─────────────────────────────────────────────────────────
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
_SDXL_MIN_FILE_BYTES = int(5.0 * 1024 * 1024 * 1024)
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


# ─── Internal Helpers ─────────────────────────────────────────────────────────

def _parse_arch_tag(name: str) -> Optional[bool]:
    """คืน True ถ้ามีแท็ก [SDXL], False ถ้ามีแท็ก [SD1.5], หรือ None ถ้าไม่มีแท็ก"""
    stripped = name.strip()
    if stripped.startswith(ARCH_TAG_SDXL):
        return True
    if stripped.startswith(ARCH_TAG_SD15):
        return False
    return None


def _matches_sdxl_keywords(name_lower: str, extra_keywords: Tuple[str, ...]) -> bool:
    """ตรวจสอบคีย์เวิร์ดที่บ่งชี้สถาปัตยกรรม SDXL"""
    if any(kw in name_lower for kw in _COMMON_SDXL_KEYWORDS):
        return True
    if any(kw in name_lower for kw in extra_keywords):
        return True
    # ตรวจสอบคำว่า "xl" แต่ยกเว้นคำว่า "excel" เพื่อกัน False Positive
    return "xl" in name_lower and "excel" not in name_lower


@functools.lru_cache(maxsize=256)
def _inspect_safetensors_is_sdxl(
    abs_path: str, mtime_ns: int, file_size: int
) -> Optional[str]:
    """อ่าน Safetensors 8-byte binary header + JSON metadata (เร็วกว่า safe_open ~30x และแคชตามไฟล์)

    Returns:
        ข้อความอธิบายเหตุผลที่ตรวจพบว่าเป็น SDXL หรือ None หากไม่ใช่/อ่านไม่สำเร็จ
    """
    _ = (mtime_ns, file_size)  # ใช้เป็นส่วนหนึ่งของ cache key เพื่อความถูกต้องเมื่อไฟล์เปลี่ยน
    try:
        with open(abs_path, "rb") as fp:
            raw_len = fp.read(8)
            if len(raw_len) < 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return None
            header_bytes = fp.read(header_len)
            if len(header_bytes) < header_len:
                return None
        header = json.loads(header_bytes.decode("utf-8"))
        metadata = header.get("__metadata__")
        if not isinstance(metadata, dict):
            return None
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
    """ตรวจสอบ Safetensors metadata จากไฟล์บนดิสก์"""
    if not (os.path.isfile(file_path) and file_path.lower().endswith(".safetensors")):
        return False
    try:
        stat = os.stat(file_path)
        reason = _inspect_safetensors_is_sdxl(
            os.path.abspath(file_path), stat.st_mtime_ns, stat.st_size
        )
    except Exception:
        return False

    if reason:
        log.info("Detected SDXL %s via metadata %s: %s", kind, reason, display_name)
        return True
    return False


# ─── Public API ───────────────────────────────────────────────────────────────

def clean_arch_tag(name: Optional[str]) -> str:
    """ลบป้ายกำกับ [SDXL] หรือ [SD1.5] ออกจากชื่อโมเดล/LoRA"""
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
    """ตรวจสอบว่าโมเดลเป็นประเภท SDXL หรือไม่ (วิเคราะห์จากชื่อ, ขนาดไฟล์, และ Safetensors Metadata)"""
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

    # ตรวจสอบเพิ่มเติมหากเป็นไฟล์ Checkpoint โลคอล (อ่านขนาดไฟล์และ Metadata)
    local_model_path = os.path.join("models", name_clean)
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
    """ตรวจสอบว่า LoRA เป็นประเภท SDXL หรือไม่ (วิเคราะห์จากชื่อ และ Metadata)"""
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

    # ตรวจสอบเพิ่มเติมหากเป็นไฟล์โลคอล (อ่าน Metadata จาก Safetensors)
    lora_path = name_clean if os.path.exists(name_clean) else os.path.join("loras", name_clean)
    return _is_sdxl_by_safetensors(lora_path, "LoRA", name_clean)


def tag_model_name(model_name: str) -> str:
    """ใส่แท็ก [SDXL] หรือ [SD1.5] กำกับหน้าชื่อโมเดลสำหรับแสดงผลบน UI"""
    clean_name = clean_arch_tag(model_name)
    prefix = ARCH_TAG_SDXL if is_sdxl_model(model_name) else ARCH_TAG_SD15
    return f"{prefix}{clean_name}"


def tag_lora_name(lora_name: str) -> str:
    """ใส่แท็ก [SDXL] หรือ [SD1.5] กำกับหน้าชื่อ LoRA (ยกเว้น 'None')"""
    clean_name = clean_arch_tag(lora_name)
    if clean_name.lower() in ("none", ""):
        return "None"
    prefix = ARCH_TAG_SDXL if is_sdxl_lora(lora_name) else ARCH_TAG_SD15
    return f"{prefix}{clean_name}"
