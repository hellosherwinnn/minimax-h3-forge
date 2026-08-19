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
        "act-01-you-arrived-late-skill",
        "h3_act1_why_so_late_skill_prompt.txt",
        "xianxia-romance-skill-act-01-you-arrived-late_seed20260901_1216x704.mp4",
        20260901,
    ),
    (
        "act-02-dont-move-skill",
        "h3_act2_dont_move_skill_prompt.txt",
        "xianxia-romance-skill-act-02-dont-move_seed20260902_1216x704.mp4",
        20260902,
    ),
    (
        "act-03-give-me-your-hand-skill",
        "h3_act3_give_me_your_hand_skill_prompt.txt",
        "xianxia-romance-skill-act-03-give-me-your-hand_seed20260903_1216x704.mp4",
        20260903,
    ),
    (
        "act-04-then-dont-leave-skill",
        "h3_act4_then_dont_leave_skill_prompt.txt",
        "xianxia-romance-skill-act-04-then-dont-leave_seed20260904_1216x704.mp4",
        20260904,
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
