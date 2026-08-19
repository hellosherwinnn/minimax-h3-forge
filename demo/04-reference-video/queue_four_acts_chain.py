#!/usr/bin/env python3
"""Chained 4-act generation via native H3 reference-video continuation.

Act 1 is reused from the spatially-locked v3 run (first act needs no
continuation). Acts 2-4 each encode with the previous act's last 3
seconds as ref_video + ref_video_audio, so the scene, motion, framing
and sound carry over the cut. No Motion Context patch needed on the
remote 4090: reference videos are stock H3.

Pipeline per act:
  previous.mp4 --ffmpeg--> tail.mp4 + tail.wav --upload--> ComfyUI input
  encode graph: refs images + LoadVideo -> GetVideoComponents (VIDEO->IMAGE)
                + LoadAudio -> MiniMaxH3ReferenceToVideo(ref_video, ref_video_audio)
                -> SaveH3Conditioning -> remote 4090 h3_dit -> latent.pt
                -> local VAE decode -> act-N.mp4
Final: ffmpeg concat all four acts.
"""

from __future__ import annotations

import json
import os
import shutil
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

# Act 1 is reused from the v3 independent run (first act: no continuation).
ACT1_SOURCE = ROOT / "xianxia-romance-v3-act-01-you-arrived-late_seed20260921_1216x704.mp4"

JOBS = [
    (
        "act-02-dont-move",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-chain-act-02-dont-move_seed20260922_1216x704.mp4",
        20260922,
        "tail_act01.mp4",
        "tail_act01.wav",
        ACT1_SOURCE,
    ),
    (
        "act-03-give-me-your-hand",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-chain-act-03-give-me-your-hand_seed20260923_1216x704.mp4",
        20260923,
        "tail_act02.mp4",
        "tail_act02.wav",
        ROOT / "xianxia-romance-chain-act-02-dont-move_seed20260922_1216x704.mp4",
    ),
    (
        "act-04-then-dont-leave",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-chain-act-04-then-dont-leave_seed20260924_1216x704.mp4",
        20260924,
        "tail_act03.mp4",
        "tail_act03.wav",
        ROOT / "xianxia-romance-chain-act-03-give-me-your-hand_seed20260923_1216x704.mp4",
    ),
]
FULL_OUTPUT = ROOT / "xianxia-romance-chain-full_seed20260921-24_1216x704.mp4"
TAIL_SECONDS = 3
COMFY_URL = "http://127.0.0.1:8188"
WIDTH, HEIGHT, FRAMES, STEPS = 1216, 704, 362, 10


def extract_tail(source: Path, tail_name: str) -> tuple[Path, Path]:
    """Last 3s of source -> tail.mp4 (video only) + 32kHz stereo tail.wav."""
    tail_video = ROOT / tail_name
    tail_audio = ROOT / Path(tail_name).with_suffix(".wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-sseof", f"-{TAIL_SECONDS}",
            "-i", str(source),
            "-t", str(TAIL_SECONDS),
            "-c:v", "libx264", "-preset", "veryfast", "-an",
            str(tail_video),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-sseof", f"-{TAIL_SECONDS}",
            "-i", str(source),
            "-t", str(TAIL_SECONDS),
            "-vn", "-acodec", "pcm_s16le", "-ar", "32000", "-ac", "2",
            str(tail_audio),
        ],
        check=True,
    )
    return tail_video, tail_audio


def upload_input(path: Path) -> str:
    """Upload a file into ComfyUI's input dir; returns the stored filename."""
    return gen.upload_comfy_image(COMFY_URL, path)


def build_chain_encode_graph(
    *,
    prompt: str,
    output_path: Path,
    reference_image_names: list[str],
    tail_video_name: str,
    tail_audio_name: str,
) -> dict:
    return {
        "1": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": gen.DEFAULT_CLIP_MODEL, "type": "minimax", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": gen.DEFAULT_VIDEO_VAE}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gen.DEFAULT_AUDIO_VAE}},
        "4": {"class_type": "LoadImage", "inputs": {"image": reference_image_names[0]}},
        "5": {"class_type": "LoadImage", "inputs": {"image": reference_image_names[1]}},
        "6": {"class_type": "LoadVideo", "inputs": {"file": tail_video_name}},
        "7": {"class_type": "GetVideoComponents", "inputs": {"video": ["6", 0]}},
        "8": {"class_type": "LoadAudio", "inputs": {"audio": tail_audio_name}},
        "9": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["1", 0], "vae": ["2", 0], "audio_vae": ["3", 0],
                "prompt": prompt,
                "width": WIDTH, "height": HEIGHT, "length": FRAMES,
                "ref_image_size": "max",
                "ref_images.ref_image_0": ["4", 0],
                "ref_images.ref_image_1": ["5", 0],
                "ref_videos.ref_video_0": ["7", 0],
                "ref_video_audios.ref_video_audio_0": ["8", 0],
            },
        },
        "10": {"class_type": "SaveH3Conditioning",
               "inputs": {"conditioning": ["9", 0], "path": str(output_path)}},
    }


def run_remote_sampling(task_id: str, api, username: str, share_root: str,
                        share_prefix: str) -> Path:
    """Commit, wait for the remote 4090, return the output latent path."""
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
    concat_list = ROOT / "xianxia-romance-chain-concat-list.txt"
    lines = [f"file '{str(p.resolve()).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'" for p in outputs]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    if not ACT1_SOURCE.is_file():
        raise FileNotFoundError(f"Act 1 source missing: {ACT1_SOURCE}")

    share_root = "Z:/"
    actual_share, share_prefix = smoke.mapped_unc(share_root)
    smoke.probe_smb(share_root, share_prefix=share_prefix)
    token = task_client.load_token(task_client.DEFAULT_TOKEN_FILE)
    api = task_client.TaskClient(task_client.DEFAULT_SERVER_URL, token)
    identity = api.me()
    username = str(identity["username"])
    smoke.validate_identity(identity)

    reference_image_names = [
        upload_input(img) for img in REFERENCE_IMAGES
    ]

    produced: list[Path] = [ACT1_SOURCE]
    for label, prompt_file, output_name, seed, tail_video, tail_audio, source in JOBS:
        output_path = ROOT / output_name
        produced.append(output_path)
        if output_path.exists():
            print(f"=== skipping {label}: {output_name} exists ===", flush=True)
            continue

        print(f"=== {label}: extracting tail of {source.name} ===", flush=True)
        tail_video_path, tail_audio_path = extract_tail(source, tail_video)
        stored_tail_video = upload_input(tail_video_path)
        stored_tail_audio = upload_input(tail_audio_path)
        prompt = gen.load_h3_prompt(ROOT / prompt_file)
        print(f"=== {label}: building encode graph with ref_video {stored_tail_video} ===", flush=True)

        task_id = str(uuid.uuid4())
        task = api.create(
            task_id,
            task_type="h3_dit",
            target_slug="ajie-h3-5s-smoke",
            priority=50,
            params={"width": WIDTH, "height": HEIGHT, "frames": FRAMES,
                    "steps": STEPS, "seed": seed, "model_variant": "ref2va"},
            idempotency_key=f"ajie-h3-chain-{task_id}",
        )
        input_path, _ = task_client.verified_task_paths(
            task, username=username, share_root=share_root, share_prefix=share_prefix
        )
        encode_graph = build_chain_encode_graph(
            prompt=prompt, output_path=input_path,
            reference_image_names=reference_image_names,
            tail_video_name=stored_tail_video, tail_audio_name=stored_tail_audio,
        )
        print(f"=== {label}: local conditioning encode (task {task_id}) ===", flush=True)
        gen.run_comfy_graph(COMFY_URL, encode_graph, timeout=15 * 60, label="chain encode")
        gen.wait_for_stable_file(input_path, timeout=30.0)

        print(f"=== {label}: remote 4090 sampling ===", flush=True)
        latent_path = run_remote_sampling(task_id, api, username, share_root, share_prefix)
        print(f"=== {label}: local decode ===", flush=True)
        decode_graph = gen.build_decode_graph(
            latent_path=latent_path,
            filename_prefix=f"AjieH3/h3_chain_{label}",
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            fps=24.0, trim_frames=0,
        )
        record = gen.run_comfy_graph(COMFY_URL, decode_graph, timeout=15 * 60, label=f"{label} decode")
        item = gen.find_video_output(record)
        local_output = gen.download_comfy_video(COMFY_URL, item, output_path)
        print(f"=== finished {label}: {local_output.name} ===", flush=True)

    concat_outputs(produced)
    print("=== chain complete ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
