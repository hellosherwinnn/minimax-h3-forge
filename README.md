# minimax-h3-forge

MiniMax H3 short-video render forge: local ComfyUI encode/decode plus remote RTX 4090 DiT sampling.

This project keeps the reusable code and prompts together while keeping credentials, private reference images, generated videos, latents, and debug artifacts out of git.

## What This Project Does

The render flow has three stages:

```text
prompt + private reference images
-> local ComfyUI creates conditioning.pt
-> remote authenticated RTX 4090 service creates latent.pt
-> local ComfyUI decodes latent.pt into MP4
```

The remote GPU does the heavy H3 DiT sampling. The local machine still needs ComfyUI and the H3 text encoder / video VAE / audio VAE because it prepares inputs and decodes outputs.

## Repository Layout

```text
ajie_h3_5s_ref_test.py        End-to-end reference-image H3 render script
h3_4090_client.py             Authenticated remote queue client
ajie_4090_smoke.py            Token, task service, and SMB smoke test
queue_four_acts.py            Sequential runner for the four xianxia romance acts
h3_act*_15s_prompt.txt        Four 15-second prompt files, no BGM
ComfyUI-custom-node/          Local ComfyUI bridge node
exported_workflows/           API workflow examples
assets/references/            Local-only private reference image location
```

## Privacy Rules

The repository intentionally ignores:

```text
.h3-task-service.token
*.token
*.pt
debug images
private reference images
intermediate videos
local machine notes
```

Generated videos are not committed. Before publishing, run:

```powershell
git status --ignored -s
```

Check that no token, local reference image, latent file, or debug frame is staged.

## Setup

1. Start local ComfyUI on `http://127.0.0.1:8188`.

2. Install or copy the bridge node into your ComfyUI custom nodes:

```powershell
Copy-Item "ComfyUI-custom-node\h3_bridge.py" "<ComfyUI>\ComfyUI\custom_nodes\h3_bridge.py" -Force
```

3. Confirm the local H3 models are available to ComfyUI:

```text
qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
minimax_h3_video_vae_fp16.safetensors
minimax_h3_audio_vae_fp32.safetensors
```

4. Put private reference images in:

```text
assets/references/xianxia_male_lead_turnaround.png
assets/references/xianxia_female_lead_turnaround.png
```

These files are ignored by git.

5. Put the H3 task-service token in `.h3-task-service.token`.

This file is ignored by git.

## Smoke Test

Run this before spending GPU time:

```powershell
python ajie_4090_smoke.py
```

It verifies the remote task service, token identity, task type availability, and SMB read/write access.

## Render One Prompt

```powershell
python -u ajie_h3_5s_ref_test.py `
  --prompt-file h3_act1_why_so_late_15s_prompt.txt `
  --output xianxia-romance-act-01-you-arrived-late_seed20260831_1216x704.mp4 `
  --seed 20260831 `
  --width 1216 `
  --height 704 `
  --reference-image assets\references\xianxia_male_lead_turnaround.png `
  --reference-image assets\references\xianxia_female_lead_turnaround.png
```

## Render The Four-Act Queue

```powershell
python -u queue_four_acts.py
```

The queue runs one video at a time:

```text
act 01: You Arrived Late
act 02: Don't Move
act 03: Give Me Your Hand
act 04: Then Don't Leave
```

Default render settings:

```text
resolution: 1216x704
fps: 24
frames: 362
duration: about 15.08 seconds
music: none
```

## Resolution Notes

The local scripts enforce:

```text
width and height must be multiples of 32
width * height <= 1344 * 768
```

`1344x768` is a valid maximum canvas, but this project observed gray-noise output with the current two-character reference setup at that size. `1216x704` is the current high-quality stable setting.

## Troubleshooting

If the final MP4 is gray noise:

Use a smaller native resolution such as `1216x704` or `1024x576`. The task can succeed technically while the model output itself is visually invalid.

If remote generation finishes but MP4 appears much later:

The delay is usually local VAE decoding and `SaveVideo`, not the remote 4090. Larger resolutions can take several minutes on the local GPU.

If the script says the ComfyUI queue is not empty:

Wait for the current ComfyUI job to finish before starting another render. The script intentionally avoids overlapping local encode/decode tasks.
