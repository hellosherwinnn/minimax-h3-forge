#!/usr/bin/env python3
"""9-shot cinematic sequence runner.

Each shot is generated per the required duration (mapped to H3's valid
frame grid), and each shot after shot 01 uses the previous shot's LAST
FRAME as a reference image alongside the character reference images.
The purpose of the previous-frame reference is to carry the characters'
appearance AND the building/spatial layout into the new shot's different
camera setup (normal cinematic editing / match cut), NOT to lock the
first frame. ref2va stock semantics, no patches, no keyframes.

Frame mapping (24 fps, H3 valid grid 90/124/158/192/226/260/294/328/362):
  shot 01 4s -> 124  | shot 02 4s -> 124  | shot 03 6s -> 158
  shot 04 4s -> 124  | shot 05 6s -> 158  | shot 06 4s -> 124
  shot 07 7s -> 158  | shot 08 5s -> 124  | shot 09 9s -> 226
"""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

# Project modules (ajie_4090_smoke, ajie_h3_5s_ref_test, h3_4090_client)
# live in the repository root, two levels up from this demo folder.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import ajie_4090_smoke as smoke
import ajie_h3_5s_ref_test as gen
import h3_4090_client as task_client

ROOT = Path(__file__).resolve().parent
CHARACTER_REFS = [
    ROOT / "assets" / "references" / "xianxia_male_lead_turnaround.png",
    ROOT / "assets" / "references" / "xianxia_female_lead_turnaround.png",
]

# (label, prompt_file, output_name, seed, frames, duration_sec)
SHOTS = [
    ("shot-01-establish-space", "h3_shot01_establish_space_prompt.txt", "xianxia-shots-01-establish-space_seed20260961_1216x704.mp4", 20260961, 124, 4),
    ("shot-02-she-hears-him", "h3_shot02_she_hears_him_prompt.txt", "xianxia-shots-02-she-hears-him_seed20260962_1216x704.mp4", 20260962, 124, 4),
    ("shot-03-first-eye-contact", "h3_shot03_first_eye_contact_prompt.txt", "xianxia-shots-03-first-eye-contact_seed20260963_1216x704.mp4", 20260963, 158, 6),
    ("shot-04-teasing", "h3_shot04_teasing_prompt.txt", "xianxia-shots-04-teasing_seed20260964_1216x704.mp4", 20260964, 124, 4),
    ("shot-05-dont-move", "h3_shot05_dont_move_prompt.txt", "xianxia-shots-05-dont-move_seed20260965_1216x704.mp4", 20260965, 158, 6),
    ("shot-06-you-really-want", "h3_shot06_you_really_want_prompt.txt", "xianxia-shots-06-you-really-want_seed20260966_1216x704.mp4", 20260966, 124, 4),
    ("shot-07-walk-slower", "h3_shot07_walk_slower_prompt.txt", "xianxia-shots-07-walk-slower_seed20260967_1216x704.mp4", 20260967, 158, 7),
    ("shot-08-walk-out", "h3_shot08_walk_out_prompt.txt", "xianxia-shots-08-walk-out_seed20260968_1216x704.mp4", 20260968, 124, 5),
    ("shot-09-dont-rush-dawn", "h3_shot09_dont_rush_dawn_prompt.txt", "xianxia-shots-09-dont-rush-dawn_seed20260969_1216x704.mp4", 20260969, 226, 9),
]
FULL_OUTPUT = ROOT / "xianxia-9shots-full_seed20260961-69_1216x704.mp4"
COMFY_URL = "http://127.0.0.1:8188"
WIDTH, HEIGHT, STEPS = 1216, 704, 10
FRAME_DIR = ROOT / "shot_frames"


def upload_input(path: Path) -> str:
    return gen.upload_comfy_image(COMFY_URL, path)


def extract_last_frame(source: Path, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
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


def main() -> int:
    missing = [p for p in CHARACTER_REFS if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing character references: " + ", ".join(map(str, missing)))

    share_root = "Z:/"
    actual_share, share_prefix = smoke.mapped_unc(share_root)
    smoke.probe_smb(share_root, share_prefix=share_prefix)
    token = task_client.load_token(task_client.DEFAULT_TOKEN_FILE)
    api = task_client.TaskClient(task_client.DEFAULT_SERVER_URL, token)
    identity = api.me()
    username = str(identity["username"])
    smoke.validate_identity(identity)

    character_ref_names = [upload_input(p) for p in CHARACTER_REFS]

    produced: list[Path] = []
    previous_frame_name: str | None = None
    for label, prompt_file, output_name, seed, frames, dur in SHOTS:
        output_path = ROOT / output_name
        produced.append(output_path)
        if output_path.exists():
            print(f"=== skipping {label}: {output_name} exists ===", flush=True)
            prev_png = FRAME_DIR / f"{label}_last.png"
            if prev_png.is_file():
                previous_frame_name = upload_input(prev_png)
            continue

        # reference images = characters + previous shot's last frame (spatial continuity)
        ref_names = list(character_ref_names)
        if previous_frame_name is not None:
            ref_names.append(previous_frame_name)
            print(f"=== {label}: referencing previous shot last frame + characters ({dur}s/{frames}f) ===", flush=True)
        else:
            print(f"=== {label}: characters only ({dur}s/{frames}f) ===", flush=True)

        prompt = (ROOT / prompt_file).read_text(encoding="utf-8-sig").strip()

        task_id = str(uuid.uuid4())
        task = api.create(
            task_id,
            task_type="h3_dit",
            target_slug="ajie-h3-5s-smoke",
            priority=50,
            params={"width": WIDTH, "height": HEIGHT, "frames": frames,
                    "steps": STEPS, "seed": seed, "model_variant": "ref2va"},
            idempotency_key=f"ajie-h3-shots-{task_id}",
        )
        input_path, _ = task_client.verified_task_paths(
            task, username=username, share_root=share_root, share_prefix=share_prefix
        )
        encode_graph = gen.build_encode_graph(
            prompt=prompt,
            output_path=input_path,
            width=WIDTH,
            height=HEIGHT,
            frames=frames,
            clip_model=gen.DEFAULT_CLIP_MODEL,
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            reference_image_names=ref_names,
        )
        print(f"=== {label}: local conditioning encode (task {task_id}) ===", flush=True)
        gen.run_comfy_graph(COMFY_URL, encode_graph, timeout=15 * 60, label="shots encode")
        gen.wait_for_stable_file(input_path, timeout=30.0)

        print(f"=== {label}: remote 4090 sampling ===", flush=True)
        api.commit(task_id)
        remote = api.wait(task_id, timeout=60 * 60, poll_interval=2.0)
        if task_client.task_status(remote) != "succeeded":
            raise RuntimeError(f"remote H3 task failed: {task_client.task_status(remote)}")
        _, output_path_r = task_client.verified_task_paths(
            remote, username=username, share_root=share_root, share_prefix=share_prefix
        )
        gen.wait_for_stable_file(output_path_r, timeout=30.0)

        print(f"=== {label}: local decode ===", flush=True)
        decode_graph = gen.build_decode_graph(
            latent_path=output_path_r,
            filename_prefix=f"AjieH3/h3_shots_{label}",
            video_vae=gen.DEFAULT_VIDEO_VAE,
            audio_vae=gen.DEFAULT_AUDIO_VAE,
            fps=24.0,
        )
        record = gen.run_comfy_graph(COMFY_URL, decode_graph, timeout=15 * 60, label=f"{label} decode")
        item = gen.find_video_output(record)
        local_output = gen.download_comfy_video(COMFY_URL, item, output_path)
        print(f"=== finished {label}: {local_output.name} ===", flush=True)

        # keep last frame as reference for next shot
        last_png = extract_last_frame(local_output, FRAME_DIR / f"{label}_last.png")
        previous_frame_name = upload_input(last_png)

    # concat all shots in order
    if not FULL_OUTPUT.exists():
        concat_list = ROOT / "xianxia-9shots-concat-list.txt"
        escaped = [str(p.resolve()).replace("'", "'\\''") for p in produced]
        concat_list.write_text("\n".join(f"file '{e}'" for e in escaped) + "\n", encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
             "-i", str(concat_list), "-c", "copy", str(FULL_OUTPUT)],
            check=True,
        )
        print(f"=== concatenated -> {FULL_OUTPUT.name} ===", flush=True)
    print("=== 9-shot sequence complete ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
