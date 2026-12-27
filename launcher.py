"""Check the machine, run first-time setup, and start the server (called from Start Server.bat).

Uses only the standard library so helpful messages can be shown even when dependencies are missing.
"""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
LORAS_DIR = ROOT / "loras"
EXTENSION_FILE = ROOT / "AsepriteSpriteGenerator.aseprite-extension"
INSTALLED_EXTENSION = (
    Path(os.environ.get("APPDATA", "")) / "Aseprite" / "extensions" / "aseprite-sprite-generator" / "package.json"
)

MIN_DRIVER = 580
MIN_VRAM_GB = 8
RECOMMENDED_VRAM_GB = 12
MIN_COMPUTE_CAPABILITY = 7.5

MODEL_NAME = "ponyDiffusionV6XL_v6StartWithThisOne.safetensors"
MODEL_URL = (
    "https://huggingface.co/LyliaEngine/Pony_Diffusion_V6_XL/resolve/"
    "14885f1c01d7723bcbf676773def286c1fd733bc/" + MODEL_NAME
)
MODEL_BYTES = 6938041050
MODEL_SHA256 = "67ab2fd8ec439a89b3fedb15cc65f54336af163c7eb5e4f2acc98f090a29b0b3"
LORA_PAGE = "https://civitai.com/models/493151"

_CHUNK = 1024 * 1024


def ask(question: str, default: str) -> str:
    """Prompt the user for a yes/no answer (Enter or non-interactive stdin uses default)."""
    try:
        return input(f"{question} [{default}]: ").strip().lower() or default
    except EOFError:
        return default


def query_nvidia_smi(fields: str) -> Optional[List[str]]:
    """Return the requested fields of the first GPU, or None if they are unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
        return [part.strip() for part in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def query_gpu() -> Optional[Tuple[str, int, float]]:
    """Return (gpu_name, driver_major_version, vram_gb) or None if no NVIDIA GPU is found."""
    try:
        name, driver, memory = query_nvidia_smi("name,driver_version,memory.total") or ()
        return name, int(driver.split(".")[0]), float(memory) / 1024
    except ValueError:
        return None


def is_gpu_too_old() -> bool:
    """Tell whether the GPU predates the architectures in the bundled PyTorch (False if unknown)."""
    try:
        return float((query_nvidia_smi("compute_cap") or [""])[0]) < MIN_COMPUTE_CAPABILITY
    except ValueError:
        return False


def check_gpu() -> None:
    gpu = query_gpu()
    if gpu is None:
        print("[WARNING] No NVIDIA GPU found. Generating on the CPU takes many minutes per image.")
        return
    name, driver, vram = gpu
    print(f"GPU: {name}, {vram:.0f} GB, driver {driver}")
    if driver < MIN_DRIVER:
        print(f"[WARNING] Driver {driver} is too old (needs {MIN_DRIVER}+). Update it: https://www.nvidia.com/drivers")
    if is_gpu_too_old():
        print("[WARNING] This GPU is too old for the included PyTorch. It needs a GTX 16, RTX 20 or newer card.")
    elif vram < MIN_VRAM_GB - 0.5:
        print(f"[WARNING] {vram:.0f} GB of VRAM may not be enough ({RECOMMENDED_VRAM_GB} GB recommended).")
    elif vram < RECOMMENDED_VRAM_GB - 0.5:
        print(f"Low VRAM mode will be used. Images take longer than with {RECOMMENDED_VRAM_GB} GB or more.")


def server_already_running(host: str = "127.0.0.1", port: int = 5000) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def download(url: str, target: Path, size: int, sha256: str, attempts: int = 5) -> None:
    """Download with resume support and accept the file only when its SHA-256 matches."""
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if shutil.disk_usage(target.parent).free < size - have + 1024**3:
        raise RuntimeError(f"Not enough free disk space (needs {(size - have) / 1e9 + 1:.0f} GB)")

    digest = hashlib.sha256()
    if have:
        print(f"Resuming at {have / 1e9:.1f} GB...")
        with part.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256")

    failures = 0
    while have < size:
        before = have
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(request, timeout=30) as response, part.open("ab") as fp:
                if have and response.status != 206:
                    fp.truncate(0)
                    have, digest = 0, hashlib.sha256()
                shown = 0.0
                while chunk := response.read(_CHUNK):
                    fp.write(chunk)
                    digest.update(chunk)
                    have += len(chunk)
                    if time.monotonic() - shown > 0.5:
                        shown = time.monotonic()
                        print(f"\r  {have / 1e9:.2f} / {size / 1e9:.2f} GB ({have * 100 // size}%)", end="", flush=True)
            if have > size:
                break
            if have < size:
                raise OSError("connection closed early")
        except OSError as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                raise RuntimeError(f"Download refused (HTTP {e.code})") from e
            failures = 1 if have > before else failures + 1
            if failures >= attempts:
                raise RuntimeError(f"Download stopped: {e}. Run Start Server.bat again to resume.") from e
            print(f"\n  Connection lost ({e}), retrying...")
            time.sleep(min(2 ** failures, 15))
    print()
    if have != size or digest.hexdigest() != sha256:
        part.unlink()
        raise RuntimeError("The downloaded file is damaged and was removed. Please try again.")
    part.replace(target)


def has_checkpoint() -> bool:
    return any(p.suffix.lower() in (".safetensors", ".ckpt") for p in MODELS_DIR.rglob("*"))


def open_path(path: Path) -> bool:
    try:
        os.startfile(path)
        return True
    except (OSError, AttributeError):
        return False


def set_up_model() -> None:
    print("\nNo model found. A model is needed to generate images.")
    print(f"  1  Download Pony Diffusion V6 XL ({MODEL_BYTES / 1e9:.1f} GB, recommended)")
    print("  2  I have my own model: open the models folder")
    print("  3  Skip")
    choice = ask("Choose 1, 2 or 3", "1" if sys.stdin.isatty() else "3")
    if choice == "2":
        open_path(MODELS_DIR)
        ask("Copy your .safetensors file there, then press Enter", "ok")
        return
    if choice != "1":
        return
    try:
        download(MODEL_URL, MODELS_DIR / MODEL_NAME, MODEL_BYTES, MODEL_SHA256)
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return
    print("Model ready.")

    print("\nOptional: the shirosu pixel art LoRA gives the style shown in the README.")
    print("Civitai needs a free account, so you download it in your browser.")
    if ask("Open the download page? y/n", "y") == "y":
        webbrowser.open(LORA_PAGE)
        open_path(LORAS_DIR)
        ask("Move the downloaded file to the loras folder, then press Enter", "ok")


def _version(text: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in text.split(".") if part.isdigit())


def _extension_version(package: Path) -> Tuple[int, ...]:
    try:
        return _version(json.loads(package.read_text(encoding="utf-8"))["version"])
    except (OSError, ValueError, KeyError):
        return ()


def bundled_extension_version() -> Tuple[int, ...]:
    import zipfile

    try:
        with zipfile.ZipFile(EXTENSION_FILE) as archive:
            return _version(json.loads(archive.read("package.json"))["version"])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return ()


def offer_extension() -> None:
    bundled = bundled_extension_version()
    installed = _extension_version(INSTALLED_EXTENSION)
    if not bundled or installed >= bundled:
        return
    print(f"\nThe Aseprite extension is {'out of date' if installed else 'not installed'}.")
    if ask("Install it now? Aseprite will open. y/n", "y" if sys.stdin.isatty() else "n") != "y":
        return
    if open_path(EXTENSION_FILE):
        print("Click Install in Aseprite, then restart Aseprite.")
    else:
        print("Could not open it. In Aseprite use Edit > Preferences > Extensions > Add Extension and pick:")
        print(f"  {EXTENSION_FILE}")


def main() -> int:
    os.chdir(ROOT)
    if server_already_running():
        print("The server is already running (port 5000 is in use). You can close this window.")
        return 1
    MODELS_DIR.mkdir(exist_ok=True)
    LORAS_DIR.mkdir(exist_ok=True)

    check_gpu()
    if not has_checkpoint():
        set_up_model()
    offer_extension()

    print("\nStarting server...")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from src.api_server import main as run_server
    except ImportError as e:
        print(f"[ERROR] A library is missing: {e}")
        print("Connect to the internet and run Start Server.bat again to finish the installation.")
        return 1
    run_server()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nServer stopped.")
