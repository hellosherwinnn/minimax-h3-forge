#!/usr/bin/env python3
"""v6: 4-act chain using stock H3 first_frame keyframe anchoring.

Verified approach (remote 4090 runs stock ComfyUI 0.31, no patches):
  - Act 1 is generated fresh from reference images only.
  - Acts 2-4 each pin the previous act's LAST FRAME as the generated
    clip's first frame via MiniMaxH3ImageToVideo(first_frame=...).
    Stock H3 emits a single resolved_frame_index=0 keyframe with no
    reference blocks, so keyframes+refs coexistence (the bug that needs
    ComfyUI-H3-Motion-Context) is never triggered. Measured: act-N
    frame 0 vs act-(N-1) frame 359 has cosine similarity 0.9975.
  - 260 frames per act (10.8s) stays inside H3's trained range and does
    not corrupt at the tail (362-frame runs corrupt after ~13s).
"""

from __future__ import annotations

import re
import subprocess
import sys
import uuid
from pathlib import Path

import ajie_4090_smoke as smoke
import ajie_h3_5s_ref_test as gen
import h3_4090_client as task_client

ROOT = Path(__file__).resolve().parent
REFERENCE_IMAGES = [
    ROOT / "assets" / "references" / "xianxia_male_lead_turnaround.png",
    ROOT / "assets" / "references" / "xianxia_female_lead_turnaround.png",
]

# (label, prompt_file, output_name, seed, last-frame source or None)
JOBS = [
    (
        "act-01-you-arrived-late",
        "h3_act1_why_so_late_skill_prompt.txt",
        "xianxia-romance-v6-act-01-you-arrived-late_seed20260951_1216x704.mp4",
        20260951,
        None,
    ),
    (
        "act-02-dont-move",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-v6-act-02-dont-move_seed20260952_1216x704.mp4",
        20260952,
        ROOT / "xianxia-romance-v6-act-01-you-arrived-late_seed20260951_1216x704.mp4",
    ),
    (
        "act-03-give-me-your-hand",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-v6-act-03-give-me-your-hand_seed20260953_1216x704.mp4",
        20260953,
        ROOT / "xianxia-romance-v6-act-02-dont-move_seed20260952_1216x704.mp4",
    ),
    (
        "act-04-then-dont-leave",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-v6-act-04-then-dont-leave_seed20260954_1216x704.mp4",
        20260954,
        ROOT / "xianxia-romance-v6-act-03-give-me-your-hand_seed20260953_1216x704.mp4",
    ),
]
FULL_OUTPUT = ROOT / "xianxia-romance-v6-full_seed20260951-54_1216x704.mp4"
COMFY_URL = "http://127.0.0.1:8188"
WIDTH, HEIGHT, FRAMES, STEPS = 1216, 704, 260, 10
LAST_FRAME_PNG = ROOT / "chain_frames"  # extracted last frames


def convert_prompt_to_first_frame(text: str) -> str:
    """Rewrite the v5 reference-video prompt wording for first_frame
    anchoring: no <Video 1>/<Audio 1> references, no audio continuation."""
    # The previous clip's tail description line is no longer a reference input.
    text = re.sub(r"^<Video 1> is the tail of the previous act:.*?^$",
                  "", text, flags=re.MULTILINE | re.DOTALL)
    text = text.replace("from <Video 1>", "from the provided first frame")
    text = text.replace("the direct continuation of <Video 1>",
                        "the direct continuation of the provided first frame")
    text = text.replace("holds exactly where <Video 1> ends",
                        "shows exactly the provided first frame")
    text = text.replace("match <Video 1> exactly",
                        "match the provided first frame exactly")
    text = text.replace("an exact continuation of <Video 1>",
                        "an exact continuation of the provided first frame")
    text = text.replace("continues seamlessly from <Audio 1>",
                        "continues the soundscape of the previous scene")
    text = text.replace("<Audio 1>", "the previous scene's sound")
    return text


def upload_input(path: Path) -> str:
    return gen.upload_comfy_image(COMFY_URL, path)


def extract_last_frame(source: Path, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # last frame = frame (FRAMES-1) of a FRAMES-frame clip; count frames first
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(source)],
        capture_output=True, text=True, check=True,
    )
    total = int(probe.stdout.strip())
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
         "-vf", f"select=eq(n\\,{total - 1})", "-vsync", "0",
         "-frames:v", "1", str(out_png)],
        check=True,
    )
    return out_png


def build_first_frame_encode_graph(
    *,
    prompt: str,
    output_path: Path,
    reference_image_names: list[str],
    first_frame_name: str | None,
) -> dict:
    """Act 1 (first_frame_name=None): reference images only, via
    MiniMaxH3ReferenceToVideo (refs-only, no keyframes).
    Acts 2-4 (first_frame_name set): first_frame keyframe anchor only,
    via MiniMaxH3ImageToVideo. The pinned first frame already carries the
    character appearance and scene from the previous act, so reference
    images are not needed there (and the two stock nodes don't share
    inputs: ImageToVideo has no ref_images, ReferenceToVideo has no
    first_frame)."""
    if first_frame_name is None:
        return gen.build_encode_graph(
            prompt=prompt,
            output_path=output_path,
            width=WIDTH,
            height=HEIGHT,
            frames=FRAMES,
            clip_model=gen.DEFAULT_CLIP_MODEL,
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            reference_image_names=reference_image_names,
        )
    graph = {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": gen.DEFAULT_CLIP_MODEL, "type": "minimax", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": gen.DEFAULT_VIDEO_VAE}},
        "3": {"class_type": "LoadImage", "inputs": {"image": first_frame_name}},
        "4": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["1", 0], "vae": ["2", 0],
                "prompt": prompt, "width": WIDTH, "height": HEIGHT, "length": FRAMES,
                "first_frame": ["3", 0],
            },
        },
        "5": {"class_type": "SaveH3Conditioning",
              "inputs": {"conditioning": ["4", 0], "path": str(output_path)}},
    }
    return graph


def run_remote_sampling(task_id: str, api, username: str, share_root: str,
                        share_prefix: str) -> Path:
    api.commit(task_id)
    remote = api.wait(task_id, timeout=60 * 60, poll_interval=2.0)
    if task_client.task_status(remote) != "succeeded":
        raise RuntimeError(f"remote H3 task failed: {task_client.task_status(remote)}")
    _, output_path = task_client.verified_task_paths(
        remote, username=username, share_root=share_root, share_prefix=share_prefix
    )
    gen.wait_for_stable_file(output_path, timeout=30.0)
    return output_path


def concat_outputs(outputs: list[Path]) -> None:
    if FULL_OUTPUT.exists():
        print(f"=== skipping concat: {FULL_OUTPUT.name} exists ===", flush=True)
        return
    concat_list = ROOT / "xianxia-romance-v6-concat-list.txt"
    escaped = [str(p.resolve()).replace("'", "'\\''") for p in outputs]
    concat_list.write_text("\n".join(f"file '{e}'" for e in escaped) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(concat_list), "-c", "copy", str(FULL_OUTPUT)],
        check=True,
    )
    print(f"=== concatenated -> {FULL_OUTPUT.name} ===", flush=True)


def main() -> int:
    missing = [p for p in REFERENCE_IMAGES if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing reference images: " + ", ".join(map(str, missing)))

    share_root = "Z:/"
    actual_share, share_prefix = smoke.mapped_unc(share_root)
    smoke.probe_smb(share_root, share_prefix=share_prefix)
    token = task_client.load_token(task_client.DEFAULT_TOKEN_FILE)
    api = task_client.TaskClient(task_client.DEFAULT_SERVER_URL, token)
    identity = api.me()
    username = str(identity["username"])
    smoke.validate_identity(identity)

    reference_image_names = [upload_input(p) for p in REFERENCE_IMAGES]

    produced: list[Path] = []
    for label, prompt_file, output_name, seed, source in JOBS:
        output_path = ROOT / output_name
        produced.append(output_path)
        if output_path.exists():
            print(f"=== skipping {label}: {output_name} exists ===", flush=True)
            continue

        first_frame_name = None
        if source is not None:
            print(f"=== {label}: extracting last frame of {source.name} ===", flush=True)
            frame_png = extract_last_frame(source, LAST_FRAME_PNG / f"{label}_last.png")
            first_frame_name = upload_input(frame_png)
            print(f"=== {label}: first_frame anchor {first_frame_name} ===", flush=True)

        raw = (ROOT / prompt_file).read_text(encoding="utf-8-sig").strip()
        prompt = convert_prompt_to_first_frame(raw) if source is not None else raw

        task_id = str(uuid.uuid4())
        model_variant = "ref2va" if first_frame_name is None else "fl2va"
        task = api.create(
            task_id,
            task_type="h3_dit",
            target_slug="ajie-h3-5s-smoke",
            priority=50,
            params={"width": WIDTH, "height": HEIGHT, "frames": FRAMES,
                    "steps": STEPS, "seed": seed, "model_variant": model_variant},
            idempotency_key=f"ajie-h3-v6-{task_id}",
        )
        input_path, _ = task_client.verified_task_paths(
            task, username=username, share_root=share_root, share_prefix=share_prefix
        )
        encode_graph = build_first_frame_encode_graph(
            prompt=prompt, output_path=input_path,
            reference_image_names=reference_image_names,
            first_frame_name=first_frame_name,
        )
        print(f"=== {label}: local conditioning encode (task {task_id}) ===", flush=True)
        gen.run_comfy_graph(COMFY_URL, encode_graph, timeout=15 * 60, label="v6 encode")
        gen.wait_for_stable_file(input_path, timeout=30.0)

        print(f"=== {label}: remote 4090 sampling ===", flush=True)
        latent_path = run_remote_sampling(task_id, api, username, share_root, share_prefix)
        print(f"=== {label}: local decode ===", flush=True)
        decode_graph = gen.build_decode_graph(
            latent_path=latent_path,
            filename_prefix=f"AjieH3/h3_v6_{label}",
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            fps=24.0,
        )
        record = gen.run_comfy_graph(COMFY_URL, decode_graph, timeout=15 * 60, label=f"{label} decode")
        item = gen.find_video_output(record)
        local_output = gen.download_comfy_video(COMFY_URL, item, output_path)
        print(f"=== finished {label}: {local_output.name} ===", flush=True)

    concat_outputs(produced)
    print("=== v6 chain complete ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
