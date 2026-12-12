import logging
import os
import sys
import threading
import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from diffusers.utils import logging as diffusers_logging
from flask import Flask, jsonify, request
from flask_cors import CORS

from src.model_inspector import (
    DEFAULT_LORAS,
    DEFAULT_MODELS,
    clean_arch_tag,
    tag_lora_name,
    tag_model_name,
)
from src.sprite_pipeline import GeneratedSpriteResult, SpriteGenerationSpec, SpritePipeline
from src.version import __version__

# ─── Logging Setup ────────────────────────────────────────────────────────────
# ซ่อน UserWarning เกี่ยวกับ token length ของ transformers เพื่อไม่ให้แสดงคำเตือนที่น่าสับสนใน log
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
# ปิด log ที่ไม่จำเป็น
diffusers_logging.set_verbosity_error()
transformers.logging.set_verbosity_error()
logging.getLogger("werkzeug").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

server_lock = threading.Lock()
active_cancel_event: Optional[threading.Event] = None

app = Flask(__name__)
CORS(app)

# สร้าง global SpritePipeline (Deep Generation Engine)
sprite_pipeline = SpritePipeline()
model_manager = sprite_pipeline.model_manager
image_processor = sprite_pipeline.image_processor


# ─── Helper Functions ─────────────────────────────────────────────────────────

def _list_files_in_dir(directory: str, extensions: tuple) -> List[str]:
    """แสดงรายการไฟล์ในโฟลเดอร์และโฟลเดอร์ย่อยทั้งหมดที่มีนามสกุลตรงตามที่กำหนด (Recursive)"""
    results: List[str] = []
    try:
        os.makedirs(directory, exist_ok=True)
        for root, _, files in os.walk(directory):
            for f in sorted(files):
                if f.lower().endswith(extensions):
                    rel_path = os.path.relpath(os.path.join(root, f), directory)
                    # จัดรูปแบบ path separator เป็น forward slash เพื่อความเข้ากันได้ข้ามแพลตฟอร์มและ Lua
                    results.append(rel_path.replace("\\", "/"))
        return sorted(results)
    except Exception as e:
        log.error("Error listing files in directory %s: %s", directory, e)
        return []


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/generate", methods=["POST"])
def generate() -> Tuple[Any, int]:
    """สร้างภาพ Pixel Art สไปรต์ ผ่าน SpritePipeline Engine"""
    global active_cancel_event
    with server_lock:
        cancel_event = threading.Event()
        active_cancel_event = cancel_event

        try:
            data = request.get_json() or {}
            prompt = data.get("prompt")
            if not prompt or not str(prompt).strip():
                return jsonify({"success": False, "error": "ไม่ได้ระบุ Prompt"}), 400

            log.info("New generation request: %s...", prompt[:30])

            spec = SpriteGenerationSpec.from_dict(
                data, defaults=sprite_pipeline.model_manager.default_settings
            )

            result: GeneratedSpriteResult = sprite_pipeline.render_sprite(
                spec, cancel_event=cancel_event
            )

            return jsonify({
                "success": True,
                "image": {
                    "base64": result.base64_data,
                    "width": result.width,
                    "height": result.height,
                    "mode": "rgba",
                },
                "seed": result.seed,
                "prompt": result.prompt,
                "generation_time": result.generation_time,
            }), 200

        except InterruptedError as e:
            log.info("Generation interrupted by client request: %s", e)
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "การสร้างภาพถูกยกเลิกโดยผู้ใช้",
            }), 200

        except ValueError as e:
            log.warning("Validation error in generate: %s", e)
            return jsonify({"success": False, "error": str(e)}), 400

        except Exception as e:
            log.error("Generation error: %s", e, exc_info=True)
            return jsonify({"success": False, "error": str(e)}), 500

        finally:
            active_cancel_event = None


@app.route("/cancel", methods=["POST"])
def cancel_generation_route() -> Tuple[Any, int]:
    """ส่งสัญญาณยกเลิกงานที่กำลังประมวลผลอยู่ทันทีเพื่อคืน VRAM และปลด Lock"""
    ev = active_cancel_event
    if ev is not None and not ev.is_set():
        log.info("Cancellation requested by client via /cancel")
        ev.set()
        return jsonify({"success": True, "message": "Cancellation requested"}), 200
    return jsonify({"success": True, "message": "No active task running"}), 200


def _get_health_payload() -> Dict[str, Any]:
    vram_used = 0.0
    vram_total = 0.0
    if torch.cuda.is_available():
        vram_used = torch.cuda.memory_allocated(0) / 1024**3
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3

    return {
        "status": "healthy",
        "model_loaded": model_manager.model_loaded,
        "current_model": model_manager.current_model,
        "default_model": model_manager.default_model,
        "current_lora": model_manager.current_lora,
        "device": model_manager.device,
        "vram_used_gb": round(vram_used, 2),
        "vram_total_gb": round(vram_total, 2),
        "cached_models": list(model_manager.model_cache.keys()),
        "version": __version__,
    }


def _get_tagged_models() -> List[str]:
    models: List[str] = list(DEFAULT_MODELS)
    for filename in _list_files_in_dir("models", (".safetensors", ".ckpt")):
        if filename not in models:
            models.append(filename)
    return [tag_model_name(m) for m in models]


def _get_tagged_loras() -> List[str]:
    lora_models: List[str] = list(DEFAULT_LORAS)
    for filename in _list_files_in_dir("loras", (".safetensors",)):
        if filename not in lora_models:
            lora_models.append(filename)
    return [tag_lora_name(l) for l in lora_models]


@app.route("/health", methods=["GET"])
def health_check() -> Any:
    return jsonify(_get_health_payload())


@app.route("/bootstrap", methods=["GET"])
def bootstrap() -> Any:
    """รวมสถานะเซิร์ฟเวอร์ รายการโมเดล และรายการ LoRA ในคำขอเดียวสำหรับ Aseprite Extension"""
    payload = _get_health_payload()
    payload["models"] = _get_tagged_models()
    payload["loras"] = _get_tagged_loras()
    return jsonify(payload)


@app.route("/load_model", methods=["POST"])
def load_model_route() -> Tuple[Any, int]:
    with server_lock:
        try:
            data = request.get_json()
            model_name = data.get("model_name") if data else None

            if not model_name:
                return jsonify({"success": False, "error": "ไม่ได้ระบุ model_name"}), 400

            clean_model = clean_arch_tag(model_name)
            log.info("Loading model via API: %s (clean: %s)", model_name, clean_model)

            if model_manager.load_model(clean_model):
                return jsonify({
                    "success": True,
                    "model": clean_model,
                    "device": model_manager.device,
                    "cached_models": list(model_manager.model_cache.keys()),
                }), 200
            return jsonify({"success": False, "error": f"ไม่สามารถโหลด {clean_model} ได้"}), 500

        except Exception as e:
            log.error("Model load error: %s", e, exc_info=True)
            return jsonify({"success": False, "error": str(e)}), 500


@app.route("/models", methods=["GET"])
def list_models() -> Any:
    return jsonify({"models": _get_tagged_models()})


@app.route("/loras", methods=["GET"])
def list_loras() -> Any:
    return jsonify({"loras": _get_tagged_loras()})


@app.route("/offload_segmentation", methods=["POST"])
def offload_segmentation_route() -> Tuple[Any, int]:
    """Manually offload the segmentation model to free VRAM"""
    with server_lock:
        try:
            image_processor.offload_segmentation_model()
            return jsonify({
                "success": True,
                "message": "Segmentation model offloaded to CPU"
            }), 200
        except Exception as e:
            log.error("Error offloading segmentation model: %s", e, exc_info=True)
            return jsonify({"success": False, "error": str(e)}), 500


def main(default_model_to_load: Optional[str] = None, offline: bool = False) -> None:
    if isinstance(default_model_to_load, str) and default_model_to_load.strip().lower() == "none":
        default_model_to_load = None

    print("\n" + "=" * 60)
    print(f"ASEPRITE SPRITE GENERATOR SERVER v{__version__}")
    print("=" * 60)

    os.makedirs("models", exist_ok=True)
    os.makedirs("loras", exist_ok=True)

    sprite_pipeline.offline_mode = offline
    sprite_pipeline.default_model = default_model_to_load

    log.info("Server Configuration:")
    log.info("  Host        : 127.0.0.1")
    log.info("  Port        : 5000")
    log.info("  Device      : %s", sprite_pipeline.device)
    log.info("  Offline Mode: %s", offline)
    log.info("  Default Model: %s (Lazy Load)", default_model_to_load)
    log.info("Server ready at http://127.0.0.1:5000")
    log.info("Model will load automatically on first request.")
    print("=" * 60 + "\n")

    try:
        cli = sys.modules.get("flask.cli")
        if cli and hasattr(cli, "show_server_banner"):
            setattr(cli, "show_server_banner", lambda *x: None)

        app.run(
            host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False
        )
    except KeyboardInterrupt:
        log.info("Shutting down server...")
    except Exception as e:
        log.error("Server error: %s", e, exc_info=True)
