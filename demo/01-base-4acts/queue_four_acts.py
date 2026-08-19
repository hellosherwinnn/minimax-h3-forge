#!/usr/bin/env python3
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
        "h3_act1_why_so_late_15s_prompt.txt",
        "xianxia-romance-act-01-you-arrived-late_seed20260831_1216x704.mp4",
        20260831,
    ),
    (
        "act-02-dont-move",
        "h3_act2_dont_move_15s_prompt.txt",
        "xianxia-romance-act-02-dont-move_seed20260832_1216x704.mp4",
        20260832,
    ),
    (
        "act-03-give-me-your-hand",
        "h3_act3_give_me_your_hand_15s_prompt.txt",
        "xianxia-romance-act-03-give-me-your-hand_seed20260833_1216x704.mp4",
        20260833,
    ),
    (
        "act-04-then-dont-leave",
        "h3_act4_then_dont_leave_15s_prompt.txt",
        "xianxia-romance-act-04-then-dont-leave_seed20260834_1216x704.mp4",
        20260834,
    ),
]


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
