#!/usr/bin/env python3
"""v3: spatially-locked single-take prompts, independent acts (no motion
context until the 4090 server installs ComfyUI-H3-Motion-Context)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GENERATOR = ROOT / "ajie_h3_5s_ref_test.py"
REFERENCE_IMAGES = [
    ROOT / "assets" / "references" / "xianxia_male_lead_turnaround.png",
    ROOT / "assets" / "references" / "xianxia_female_lead_turnaround.png",
]

JOBS = [
    (
        "act-01-you-arrived-late",
        "h3_act1_why_so_late_skill_prompt.txt",
        "xianxia-romance-v3-act-01-you-arrived-late_seed20260921_1216x704.mp4",
        20260921,
    ),
    (
        "act-02-dont-move",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-v3-act-02-dont-move_seed20260922_1216x704.mp4",
        20260922,
    ),
    (
        "act-03-give-me-your-hand",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-v3-act-03-give-me-your-hand_seed20260923_1216x704.mp4",
        20260923,
    ),
    (
        "act-04-then-dont-leave",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-v3-act-04-then-dont-leave_seed20260924_1216x704.mp4",
        20260924,
    ),
]
FULL_OUTPUT = ROOT / "xianxia-romance-v3-full_seed20260921-24_1216x704.mp4"


def concat_outputs(outputs: list[Path]) -> None:
    if FULL_OUTPUT.exists():
        print(f"=== skipping concat: output already exists ({FULL_OUTPUT.name}) ===", flush=True)
        return
    concat_list = ROOT / "xianxia-romance-v3-concat-list.txt"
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
    print(f"=== concatenating {len(outputs)} clips -> {FULL_OUTPUT.name} ===", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    missing = [path for path in REFERENCE_IMAGES if not path.is_file()]
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Missing private reference image(s). Add them locally first:\n" + joined
        )

    for label, prompt, output, seed in JOBS:
        output_path = ROOT / output
        if output_path.exists():
            print(f"=== skipping {label}: output already exists ({output}) ===", flush=True)
            continue

        command = [
            sys.executable,
            "-u",
            str(GENERATOR),
            "--prompt-file",
            str(ROOT / prompt),
            "--output",
            str(output_path),
            "--seed",
            str(seed),
            "--width",
            "1216",
            "--height",
            "704",
        ]
        for image in REFERENCE_IMAGES:
            command.extend(["--reference-image", str(image)])

        print(f"=== running {label}: seed={seed}, output={output} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        print(f"=== finished {label} ===", flush=True)
    concat_outputs([ROOT / output for _, _, output, _ in JOBS])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
