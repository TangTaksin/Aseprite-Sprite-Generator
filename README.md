# Aseprite Sprite Generator

Generate pixel art sprites from a text prompt inside [Aseprite](https://www.aseprite.org/). Images are made by Stable Diffusion XL models running on your own PC, so prompts and images are not sent anywhere.

<img src="sample/panel.png" width="452" alt="The Aseprite Sprite Generator window in Aseprite">

This repository is the server. The Aseprite window lives in [extension-aseprite-generator](https://github.com/TangTaksin/extension-aseprite-generator) and is included in every release.

## Requirements

- Windows 10 or 11
- NVIDIA graphics card, GTX 16 / RTX 20 series or newer, with driver 580 or newer. 12 GB of VRAM recommended, 8 GB minimum
- 32 GB of RAM recommended. Style LoRAs run slower when RAM is short
- About 15 GB of free disk space, plus any extra models
- Aseprite 1.3 or newer
- Internet for the first setup only

Tested on an RTX 5070 Ti only: about 6 seconds per image at the default 20 steps, or 9 seconds at 30 steps, using up to 9 GB of VRAM.

Cards with less than 12 GB use a low VRAM mode automatically. It was tested by limiting the same card to 7 GB, not on a real 8 GB card. Images can differ slightly from normal mode.

## Install

1. Download `AsepriteSpriteGenerator-…-windows.zip` from [Releases](https://github.com/TangTaksin/Aseprite-Sprite-Generator/releases) and extract it.
2. Double-click **Start Server.bat**. The first run downloads Python and the libraries (about 3 GB).
3. If you have no model yet, choose **1** to download Pony Diffusion V6 XL (6.9 GB). An interrupted download continues the next time you start.
4. Let it install the extension: click **Install** in Aseprite, then restart Aseprite.

Windows may warn about an unknown publisher because the files are not signed.

To update, extract the new zip over the old folder. Your `models` and `loras` folders are kept.

## Use

1. Double-click **Start Server.bat** and keep its window open.
2. In Aseprite open **File > Scripts > Aseprite Sprite Generator**.
3. Write a prompt and click **Generate**. Set **Images** to make up to 8 at once.

- **Prompt Helper...** writes a prompt from a short description, with the quality tags your model needs.
- **Use sprite palette** limits the image to the colors of the open sprite.
- **Remove stray pixels** removes single pixels that match none of their neighbors. Rare colors such as eyes and jewelry are kept. Off by default.
- **Check** shows the number of colors, how much is transparent, and whether the subject touches the edge of the image.
- **Size** works best when it matches the LoRA. In our tests shirosu and Pixel_Resin draw for 64x64, fesba, sakuemonq and ElinSprite for 128x128, and ChibiPixelArt for 48x48.
- **History...** keeps the last 50 images with their settings and seed.

The defaults (64x64, 32 colors, 20 steps, CFG 7) were chosen by comparing images. 30 steps takes about 45% longer for a small difference, below 16 steps details start to go wrong, and 8 colors loses small details.

After the first time, the **Start Server** button in the Aseprite window can start the server too. The last model is loaded in advance, and graphics memory is freed after 10 minutes without use.

## Models and LoRAs

Put checkpoints (`.safetensors` or `.ckpt`) in `models` and LoRAs (`.safetensors`) in `loras`, then click **Refresh Lists** in Settings.

A LoRA works best with the model type it was made for. Settings shows the type of each file, lists matching LoRAs first and marks the others with `!`. Illustrious and NoobAI LoRAs can be shared. SD 1.5 and SDXL files cannot be mixed.

## Generation examples

Both use [Pony Diffusion V6 XL](https://civitai.com/models/257749/pony-diffusion-v6-xl) with the [shirosu](https://civitai.com/models/493151) LoRA at strength 1.0, 64x64, 64 colors, High (1024x1024), 30 steps, CFG 7 and Faster on.

The same seed and settings gave the same image every time on the test PC. Other graphics cards can differ slightly.

### Full body

<img src="sample/example_1.png" width="256" alt="Full body pixel art of Hatsune Miku">

Seed: `4`

Prompt:

```text
shirosu00, chibi, 1girl, solo, Hatsune Miku, long turquoise twintails, turquoise eyes, sleeveless outfit, necktie, cute smile, looking at viewer, full body, simple background, white background, pixel art, 16-bit sprite, sharp pixels, <lora:shirosu00-000011:1>, score_9, score_8_up, score_7_up
```

Negative:

```text
score_4, score_3, score_2, score_1, realistic, 3d, blurry, lowres, bad anatomy, extra limbs, malformed face, text, watermark, cropped, duplicate
```

### Half body

<img src="sample/example_2.png" width="256" alt="Half body pixel art of Boa Hancock">

Seed: `4`

Prompt:

```text
score_9, score_8_up, score_7_up, score_6_up, white background, 1girl, solo, portrait, looking at viewer, BREAK, Boa Hancock, red high collar dress, white cape, long black hair, blue eyes, smug smile, gold earrings, one piece style
```

Negative:

```text
score_6, score_5, score_4, score_3, score_2, score_1, realistic, 3d, photorealistic, blurry, lowres, bad anatomy, bad hands, extra fingers, extra arms, extra legs, malformed limbs, deformed face, mutated hands, text, watermark, signature, duplicate, cropped, worst quality
```

For a half body picture, use `portrait` and leave out `chibi` and `shirosu00`, which pull the result toward a full body.

## Problems

| Problem | What to do |
| --- | --- |
| "Server is not running" | Run `Start Server.bat` and wait for "Server ready!" |
| "No model in the models folder" | Add a checkpoint to `models`, then click **Refresh Lists** |
| Driver warning when starting | Update the [NVIDIA driver](https://www.nvidia.com/drivers) |
| "This GPU is too old" when starting | The included PyTorch needs a GTX 16 / RTX 20 series card or newer |
| Out of memory | Set Quality to Fast (512x512) and close other programs that use the graphics card |
| Installation stopped | Check the internet connection and run `Start Server.bat` again |

## Development

Needs [uv](https://docs.astral.sh/uv/). Clone this repository and `extension-aseprite-generator` next to each other.

```powershell
uv sync
$env:PYTHONPATH="."; .venv\Scripts\python.exe -m unittest discover -s tests
```

`.venv\Scripts\python.exe tools\build_release.py --sync` builds the extension and updates the copy installed in Aseprite.

## License

[MIT](LICENSE), copyright TangTaksin. Included third-party work is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Models and LoRAs have their own licenses.
