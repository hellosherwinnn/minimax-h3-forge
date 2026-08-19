#!/usr/bin/env python3
"""v5: 4 acts of a continuous 60s romance (corridor -> viewing platform),
chained via native H3 reference-video continuation.

Per the user's v5 prompt set:
  - Only two continuous spaces: open corridor aisle (acts 1-3) -> moonlit
    viewing platform (acts 3-4); act 3 carries the single real walk-through
    scene transition.
  - Female always screen-left, male always screen-right, no axis crossing.
  - Anti-clipping rules throughout; ends are static/stable to avoid
    long-sequence tail corruption.

Act 1 is generated with reference images only. Acts 2-4 each encode with
the previous act's last 3 seconds as ref_video + ref_video_audio (stock
H3 Ref2VA, no server patch needed).
"""

from __future__ import annotations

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

# (label, prompt_file, output_name, seed, tail video name, source mp4 or None)
JOBS = [
    (
        "act-01-you-arrived-late",
        "h3_act1_why_so_late_skill_prompt.txt",
        "xianxia-romance-v5-act-01-you-arrived-late_seed20260941_1216x704.mp4",
        20260941,
        None,
        None,
    ),
    (
        "act-02-dont-move",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-v5-act-02-dont-move_seed20260942_1216x704.mp4",
        20260942,
        "tail_v5_act01.mp4",
        ROOT / "xianxia-romance-v5-act-01-you-arrived-late_seed20260941_1216x704.mp4",
    ),
    (
        "act-03-give-me-your-hand",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-v5-act-03-give-me-your-hand_seed20260943_1216x704.mp4",
        20260943,
        "tail_v5_act02.mp4",
        ROOT / "xianxia-romance-v5-act-02-dont-move_seed20260942_1216x704.mp4",
    ),
    (
        "act-04-then-dont-leave",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-v5-act-04-then-dont-leave_seed20260944_1216x704.mp4",
        20260944,
        "tail_v5_act03.mp4",
        ROOT / "xianxia-romance-v5-act-03-give-me-your-hand_seed20260943_1216x704.mp4",
    ),
]
FULL_OUTPUT = ROOT / "xianxia-romance-v5-full_seed20260941-44_1216x704.mp4"
TAIL_SECONDS = 3
COMFY_URL = "http://127.0.0.1:8188"
WIDTH, HEIGHT, FRAMES, STEPS = 1216, 704, 362, 10


def extract_tail(source: Path, tail_name: str) -> tuple[Path, Path]:
    """Last 3s of source -> tail.mp4 (video only) + 32kHz stereo tail.wav."""
    import subprocess
    tail_video = ROOT / tail_name
    tail_audio = ROOT / Path(tail_name).with_suffix(".wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-sseof", f"-{TAIL_SECONDS}", "-i", str(source),
         "-t", str(TAIL_SECONDS),
         "-c:v", "libx264", "-preset", "veryfast", "-an",
         str(tail_video)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-sseof", f"-{TAIL_SECONDS}", "-i", str(source),
         "-t", str(TAIL_SECONDS),
         "-vn", "-acodec", "pcm_s16le", "-ar", "32000", "-ac", "2",
         str(tail_audio)],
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
    tail_video_name: str | None,
    tail_audio_name: str | None,
) -> dict:
    if tail_video_name is None or tail_audio_name is None:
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
    import subprocess
    if FULL_OUTPUT.exists():
        print(f"=== skipping concat: {FULL_OUTPUT.name} exists ===", flush=True)
        return
    concat_list = ROOT / "xianxia-romance-v5-concat-list.txt"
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

    reference_image_names = [upload_input(img) for img in REFERENCE_IMAGES]

    produced: list[Path] = []
    for label, prompt_file, output_name, seed, tail_video, source in JOBS:
        output_path = ROOT / output_name
        produced.append(output_path)
        if output_path.exists():
            print(f"=== skipping {label}: {output_name} exists ===", flush=True)
            continue

        if source is None:
            print(f"=== {label}: fresh generation (reference images only) ===", flush=True)
            stored_tail_video = None
            stored_tail_audio = None
        else:
            print(f"=== {label}: extracting tail of {source.name} ===", flush=True)
            tail_video_path, tail_audio_path = extract_tail(source, tail_video)
            stored_tail_video = upload_input(tail_video_path)
            stored_tail_audio = upload_input(tail_audio_path)
            print(f"=== {label}: ref_video {stored_tail_video} ===", flush=True)

        prompt = (ROOT / prompt_file).read_text(encoding="utf-8-sig").strip()
        task_id = str(uuid.uuid4())
        task = api.create(
            task_id,
            task_type="h3_dit",
            target_slug="ajie-h3-5s-smoke",
            priority=50,
            params={"width": WIDTH, "height": HEIGHT, "frames": FRAMES,
                    "steps": STEPS, "seed": seed, "model_variant": "ref2va"},
            idempotency_key=f"ajie-h3-v5-{task_id}",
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
        gen.run_comfy_graph(COMFY_URL, encode_graph, timeout=15 * 60, label="v5 encode")
        gen.wait_for_stable_file(input_path, timeout=30.0)

        print(f"=== {label}: remote 4090 sampling ===", flush=True)
        latent_path = run_remote_sampling(task_id, api, username, share_root, share_prefix)
        print(f"=== {label}: local decode ===", flush=True)
        decode_graph = gen.build_decode_graph(
            latent_path=latent_path,
            filename_prefix=f"AjieH3/h3_v5_{label}",
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            fps=24.0,
        )
        record = gen.run_comfy_graph(COMFY_URL, decode_graph, timeout=15 * 60, label=f"{label} decode")
        item = gen.find_video_output(record)
        local_output = gen.download_comfy_video(COMFY_URL, item, output_path)
        print(f"=== finished {label}: {local_output.name} ===", flush=True)

    concat_outputs(produced)
    print("=== v5 chain complete ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
