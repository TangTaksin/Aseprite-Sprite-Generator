"""Local Assets Module — local model/LoRA discovery, defaults, and local-first loading."""

import functools
import glob
import hashlib
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from huggingface_hub.constants import HF_HUB_CACHE

from src.model_inspector import (
    DEFAULT_LORAS,
    DEFAULT_MODELS,
    FAMILY_PONY,
    LORAS_DIR,
    MODELS_DIR,
    get_model_family,
    lora_path,
)

log = logging.getLogger(__name__)

STATE_PATH = "last_model.json"
MODEL_EXTENSIONS = (".safetensors", ".ckpt")
LORA_EXTENSIONS = (".safetensors",)

RECOMMENDED_MODEL_BYTES = 6938041050
RECOMMENDED_LORA_SHA256 = "6abb625146db4d2dc9278688e02867234bde6990732447b491eaa888fc3c2a27"
_RECOMMENDED_LORA_MB = 218


def list_files(directory: str, extensions: tuple) -> List[str]:
    """List files in a directory and its subdirectories (always using '/' for Lua compatibility)."""
    results: List[str] = []
    for root, _, files in os.walk(directory):
        for name in files:
            if name.lower().endswith(extensions):
                results.append(os.path.relpath(os.path.join(root, name), directory).replace("\\", "/"))
    return sorted(results)


def hub_has_weights(repo_id: str, subfolder: str = "", revision: str = "*") -> bool:
    """Return True if the Hugging Face cache contains actual weight files, not just config files."""
    snapshots = os.path.join(HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"), "snapshots")
    return bool(glob.glob(os.path.join(glob.escape(snapshots), revision, subfolder, "*.safetensors")))


def available_models() -> List[str]:
    """Return checkpoints in models/ followed by Hugging Face models already cached locally."""
    hub = [name for name in DEFAULT_MODELS if hub_has_weights(name, "unet")]
    return list_files(MODELS_DIR, MODEL_EXTENSIONS) + hub


def available_loras() -> List[str]:
    hub = [name for name in DEFAULT_LORAS if name != "None" and hub_has_weights(name)]
    return ["None"] + list_files(LORAS_DIR, LORA_EXTENSIONS) + hub


def is_model_available(name: str) -> bool:
    if os.path.isfile(os.path.join(MODELS_DIR, name)):
        return True
    return name in DEFAULT_MODELS and hub_has_weights(name, "unet")


def is_lora_available(name: str) -> bool:
    if os.path.isfile(lora_path(name)):
        return True
    return name in DEFAULT_LORAS and hub_has_weights(name)


@functools.lru_cache(maxsize=256)
def _sha256(abs_path: str, mtime_ns: int) -> str:
    _ = mtime_ns
    with open(abs_path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _is_recommended_lora(name: str) -> bool:
    path = os.path.join(LORAS_DIR, name)
    if round(os.path.getsize(path) / 1024**2) != _RECOMMENDED_LORA_MB:
        return False
    return _sha256(os.path.abspath(path), os.stat(path).st_mtime_ns) == RECOMMENDED_LORA_SHA256


def default_model() -> Optional[str]:
    """Return Pony V6 if present, otherwise the first available model."""
    models = available_models()
    for name in models:
        path = os.path.join(MODELS_DIR, name)
        if os.path.isfile(path) and os.path.getsize(path) == RECOMMENDED_MODEL_BYTES \
                and get_model_family(name) == FAMILY_PONY:
            return name
    return models[0] if models else None


def default_lora(model_name: Optional[str]) -> str:
    """Return shirosu when the default model is Pony-based and the file exists, otherwise None."""
    if model_name and get_model_family(model_name) == FAMILY_PONY:
        for name in list_files(LORAS_DIR, LORA_EXTENSIONS):
            if _is_recommended_lora(name):
                return name
    return "None"


def load_last_used() -> Dict[str, Any]:
    """Return {model, lora, lora_strength} to preload, skipping files that no longer exist."""
    try:
        with open(STATE_PATH, encoding="utf-8") as fp:
            state = json.load(fp)
        model = state["model"]
        if is_model_available(model):
            lora = state.get("lora")
            return {
                "model": model,
                "lora": lora if lora and is_lora_available(lora) else None,
                "lora_strength": float(state.get("lora_strength", 1.0)),
            }
    except FileNotFoundError:
        pass
    except Exception as e:
        log.warning("Ignoring unreadable %s: %s", STATE_PATH, e)
    model = default_model()
    lora = default_lora(model)
    return {"model": model, "lora": None if lora == "None" else lora, "lora_strength": 1.0}


def save_last_used(model: Optional[str], lora: Optional[str], lora_strength: Optional[float]) -> None:
    state = {"model": model, "lora": lora, "lora_strength": 1.0 if lora_strength is None else lora_strength}
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as fp:
            json.dump(state, fp, ensure_ascii=False)
    except OSError as e:
        log.warning("Could not save %s: %s", STATE_PATH, e)


def local_first(loader: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Try local files first and fall back to network access only when files are missing."""
    try:
        return loader(*args, local_files_only=True, **kwargs)
    except Exception as e:
        log.info("  Downloading missing files (first time only)...")
        log.debug("Local load failed: %s", e)
        return loader(*args, local_files_only=False, **kwargs)
