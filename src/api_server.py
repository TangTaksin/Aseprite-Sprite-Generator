import logging
import os
import sys
import threading
import time
import warnings
from typing import Any, Dict, List, Tuple

import torch
import transformers
from diffusers.utils import logging as diffusers_logging
from flask import Flask, jsonify, request

from src.local_assets import (
    available_loras,
    available_models,
    default_lora,
    default_model,
    load_last_used,
    save_last_used,
)
from src.model_inspector import (
    LORAS_DIR,
    MODELS_DIR,
    get_lora_family,
    get_model_family,
    tag_lora_name,
    tag_model_name,
)
from src.sprite_pipeline import GeneratedSpriteResult, SpriteGenerationSpec, SpritePipeline
from src.version import __version__

warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
diffusers_logging.set_verbosity_error()
transformers.logging.set_verbosity_error()
logging.getLogger("werkzeug").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.WARNING)

log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 5000
LAUNCHER_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Start Server.bat")
IDLE_RELEASE_SECONDS = 10 * 60

server_lock = threading.Lock()
pending_cancel_events: List[threading.Event] = []
preload_done = threading.Event()
preload_done.set()
last_activity = time.monotonic()

app = Flask(__name__)

sprite_pipeline = SpritePipeline()
model_manager = sprite_pipeline.model_manager


def _preload_last_model() -> None:
    """Preload the last used model in the background while the user writes a prompt."""
    global last_activity
    try:
        with server_lock:
            state = load_last_used()
            if state["model"]:
                model_manager.preload(state["model"], state["lora"], state["lora_strength"])
                log.info("Ready to generate.")
            else:
                log.warning("No model found. Put a checkpoint (.safetensors) in the models folder.")
    except Exception as e:
        log.warning("Preload failed, the model will load on the first request: %s", e)
    finally:
        last_activity = time.monotonic()
        preload_done.set()
    try:
        sprite_pipeline.image_processor.download_segmentation_model()
    except Exception as e:
        log.warning("Background removal model not downloaded yet: %s", e)


def _release_gpu_if_idle() -> bool:
    """Release VRAM after an idle period (skipped if a task currently holds the lock)."""
    if not server_lock.acquire(blocking=False):
        return False
    try:
        if not model_manager.model_loaded or time.monotonic() - last_activity < IDLE_RELEASE_SECONDS:
            return False
        log.info("Idle for %d minutes: freeing VRAM", IDLE_RELEASE_SECONDS // 60)
        sprite_pipeline.release_gpu()
        return True
    finally:
        server_lock.release()


def _idle_loop() -> None:
    while True:
        time.sleep(30)
        try:
            _release_gpu_if_idle()
        except Exception as e:
            log.warning("Could not free VRAM: %s", e)


@app.route("/generate", methods=["POST"])
def generate() -> Tuple[Any, int]:
    """Generate a pixel art sprite via SpritePipeline."""
    global last_activity
    cancel_event = threading.Event()
    pending_cancel_events.append(cancel_event)
    with server_lock:
        try:
            if cancel_event.is_set():
                raise InterruptedError("Cancelled while waiting")
            data = request.get_json() or {}
            prompt = data.get("prompt")
            if not prompt or not str(prompt).strip():
                return jsonify({"success": False, "error": "Prompt is required"}), 400

            log.info("New generation request: %s...", prompt[:30])

            spec = SpriteGenerationSpec.from_dict(data)

            result: GeneratedSpriteResult = sprite_pipeline.render_sprite(
                spec, cancel_event=cancel_event
            )

            save_last_used(
                model_manager.current_model, model_manager.current_lora, model_manager.current_lora_strength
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
                "warnings": result.warnings,
                "checks": result.checks,
            }), 200

        except InterruptedError as e:
            log.info("Generation interrupted by client request: %s", e)
            return jsonify({
                "success": False,
                "cancelled": True,
                "error": "Generation cancelled by user",
            }), 200

        except ValueError as e:
            log.warning("Validation error in generate: %s", e)
            return jsonify({"success": False, "error": str(e)}), 400

        except Exception as e:
            log.error("Generation error: %s", e, exc_info=True)
            return jsonify({"success": False, "error": str(e)}), 500

        finally:
            pending_cancel_events.remove(cancel_event)
            last_activity = time.monotonic()


@app.route("/cancel", methods=["POST"])
def cancel_generation_route() -> Tuple[Any, int]:
    """Signal the active generation task to cancel immediately to release VRAM and the lock."""
    events = [ev for ev in list(pending_cancel_events) if not ev.is_set()]
    if events:
        log.info("Cancellation requested by client via /cancel")
        for ev in events:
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
        "loading": not preload_done.is_set(),
        "current_lora": model_manager.current_lora,
        "device": model_manager.device,
        "vram_used_gb": round(vram_used, 2),
        "vram_total_gb": round(vram_total, 2),
        "cached_models": list(model_manager.model_cache.keys()),
        "version": __version__,
    }


@app.route("/health", methods=["GET"])
def health_check() -> Any:
    return jsonify(_get_health_payload())


@app.route("/bootstrap", methods=["GET"])
def bootstrap() -> Any:
    """Return server status, available models, and LoRAs in a single request for the Aseprite extension."""
    payload = _get_health_payload()
    payload["models"] = [tag_model_name(name) for name in available_models()]
    payload["loras"] = [tag_lora_name(name) for name in available_loras()]
    model = default_model()
    payload["default_model"] = tag_model_name(model) if model else None
    payload["default_lora"] = tag_lora_name(default_lora(model))
    payload["launcher"] = LAUNCHER_PATH
    payload["model_families"] = {name: get_model_family(name) for name in payload["models"]}
    payload["lora_families"] = {name: get_lora_family(name) for name in payload["loras"] if name != "None"}
    return jsonify(payload)


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LORAS_DIR, exist_ok=True)

    log.info("Aseprite Sprite Generator v%s on %s (http://%s:%d)", __version__, sprite_pipeline.device, HOST, PORT)
    log.info("Server ready! Keep this window open while using Aseprite.")

    preload_done.clear()
    threading.Thread(target=_preload_last_model, daemon=True).start()
    threading.Thread(target=_idle_loop, daemon=True).start()

    cli = sys.modules.get("flask.cli")
    if cli and hasattr(cli, "show_server_banner"):
        setattr(cli, "show_server_banner", lambda *x: None)
    app.run(host=HOST, port=PORT, debug=False, threaded=True, use_reloader=False)
