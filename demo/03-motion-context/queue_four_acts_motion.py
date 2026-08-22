#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GENERATOR = ROOT / "ajie_h3_5s_ref_test.py"
LATENT_DIR = ROOT / "chain_latents"
REFERENCE_IMAGES = [
    ROOT / "assets" / "references" / "xianxia_male_lead_turnaround.png",
    ROOT / "assets" / "references" / "xianxia_female_lead_turnaround.png",
]

JOBS = [
    (
        "act-01-you-arrived-late-motion",
        "h3_act1_why_so_late_skill_prompt.txt",
        "xianxia-romance-motion-act-01-you-arrived-late_seed20260911_1216x704.mp4",
        "xianxia-romance-motion-act-01-latent.pt",
        20260911,
    ),
    (
        "act-02-dont-move-motion",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-motion-act-02-dont-move_seed20260912_1216x704.mp4",
        "xianxia-romance-motion-act-02-latent.pt",
        20260912,
    ),
    (
        "act-03-give-me-your-hand-motion",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-motion-act-03-give-me-your-hand_seed20260913_1216x704.mp4",
        "xianxia-romance-motion-act-03-latent.pt",
        20260913,
    ),
    (
        "act-04-then-dont-leave-motion",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-motion-act-04-then-dont-leave_seed20260914_1216x704.mp4",
        "xianxia-romance-motion-act-04-latent.pt",
        20260914,
    ),
]
FULL_OUTPUT = ROOT / "xianxia-romance-motion-full_seed20260911-20260914_1216x704.mp4"


def concat_outputs(outputs: list[Path]) -> None:
    if FULL_OUTPUT.exists():
        print(f"=== skipping concat: output already exists ({FULL_OUTPUT.name}) ===", flush=True)
        return
    concat_list = ROOT / "xianxia-romance-motion-concat-list.txt"
    lines = []
    for output in outputs:
        escaped = str(output.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-c",
        "copy",
        str(FULL_OUTPUT),
    ]
    print(f"=== concatenating {len(outputs)} trimmed clips -> {FULL_OUTPUT.name} ===", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    missing = [path for path in REFERENCE_IMAGES if not path.is_file()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Missing private reference image(s). Add them locally first:\n" + joined
        )

    LATENT_DIR.mkdir(exist_ok=True)
    previous_latent: Path | None = None
    generated_outputs: list[Path] = []
    for label, prompt, output, latent_name, seed in JOBS:
        output_path = ROOT / output
        generated_outputs.append(output_path)
        latent_path = LATENT_DIR / latent_name
        if output_path.exists() and latent_path.exists():
            print(f"=== skipping {label}: output and latent already exist ===", flush=True)
            previous_latent = latent_path
            continue

        command = [
            sys.executable,
            "-u",
            str(GENERATOR),
            "--prompt-file",
            str(ROOT / prompt),
            "--output",
            str(output_path),
            "--latent-copy-output",
            str(latent_path),
            "--seed",
            str(seed),
            "--width",
            "1216",
            "--height",
            "704",
            "--context-length",
            "22",
            "--audio-context-length",
            "24",
        ]
        if previous_latent is not None:
            command.extend(["--context-latent", str(previous_latent)])
        for image in REFERENCE_IMAGES:
            command.extend(["--reference-image", str(image)])

        print(f"=== running {label}: seed={seed}, output={output} ===", flush=True)
        if previous_latent is not None:
            print(f"=== context latent: {previous_latent} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        print(f"=== finished {label} ===", flush=True)
        previous_latent = latent_path
    concat_outputs(generated_outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
