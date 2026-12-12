# Aseprite Sprite Generator

Bridge that connects local Stable Diffusion models (SDXL / Pony / Illustrious / SD 1.5) with the Aseprite pixel art editor. Turns text prompts into pixel art sprites, running 100% locally on your GPU.

<img src="sample/Aseprite_Panel.png" alt="Aseprite Extension Panel" width="400">

## Features

* **Local & private:** no images leave your machine.
* **Pixel quantization & snapping:** Median Cut color quantization plus pixel grid snapping for clean, sharp pixel art.
* **Background removal:** BiRefNet outputs transparent PNGs.
* **LoRA support:** apply style LoRAs on top of base models.

## Examples

| Output | Settings |
| :---: | :--- |
| <img src="sample/example_1.png" width="200" alt="Example 1"> | **Model:** [ponyDiffusionV6XL](https://civitai.com/models/257749/pony-diffusion-v6-xl) <br> **LoRA:** [Pony_shirosu0011](https://civitai.com/models/493151/pixel-art-shirosu-artist-style-pony) (1.0) <br> `64x64` \| Steps `30` \| CFG `7` \| Colors `64` |
| <img src="sample/example_2.png" width="200" alt="Example 2"> | **Model:** [hyphoria_v002_2](https://civitai.com/models/1595884/hyphoria) <br> **LoRA:** [[Ilu] Pixel_Resin_x16_contrast_ep20](https://civitai.com/models/1999880/pixelresin-x16-pixel-art) (1.0) <br> `64x64` \| Steps `30` \| CFG `7` \| Colors `32` |

## Requirements

* Windows 10/11
* NVIDIA GPU with 8GB+ VRAM and a driver that supports CUDA 13.0 (PyTorch `cu130` build)
* 10GB+ free disk space
* Aseprite v1.2.10+
* [uv](https://docs.astral.sh/uv/) (recommended; falls back to system Python 3.10+ if missing)

## Getting Started

### 1. Start the backend
1. Clone this repository.
2. Double-click `Start Server.bat`. It creates `.venv/` (Python 3.12 via `uv`), then runs `startup_script.py`, which asks you to pick a default model (SDXL or SD 1.5) and Online/Offline mode.
3. On the first run choose **Online**: dependencies (PyTorch CUDA 13.0 build, diffusers, transformers, ...) are installed and models are downloaded only in Online mode. Later runs can use Offline for faster startup.
4. Wait for **Server ready!** and keep the window open while using Aseprite.

### 2. Install the extension
1. Double-click `AsepriteSpriteGenerator.aseprite-extension` and click **Install** in Aseprite.
2. Restart Aseprite, then open **File > Aseprite Sprite Generator**.

## Models & LoRAs

* Put checkpoints (`.safetensors` / `.ckpt`) in `models/` and LoRAs in `loras/`, then restart the server.
* SDXL vs SD 1.5 is detected automatically from the safetensors header, file size, or filename keywords (`xl`, `pony`, `illustrious`, ...).
* LoRAs appear in the extension's dropdown automatically.

## Project Structure

```text
├── sd_server.py            # Entry point (calls src/api_server.py)
├── startup_script.py       # Setup & startup configuration
├── Start Server.bat        # Setup + run server
├── Pack Extension.bat      # Sync extension source & build package
├── requirements.txt
├── src/                    # Backend: api_server, sprite_pipeline, models_manager,
│                           #   model_inspector, prompt_encoder, image_processing, pixel_snapper
├── tests/                  # Unit tests (one file per module)
├── models/  loras/         # Local checkpoints and LoRAs
└── sample/                 # README images
```

The Lua extension source lives in a separate repo (`extension-aseprite-generator`) and is packaged with `Pack Extension.bat`.

## Credits

Based on the original work by [Red335](https://red335.itch.io/).

## License

MIT License. Copyright (c) 2026 **TangTaksin**
