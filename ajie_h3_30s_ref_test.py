#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import shutil
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
SEGMENT_SCRIPT = DIRECTORY / "ajie_h3_5s_ref_test.py"
PART1_PROMPT = DIRECTORY / "h3_30s_reference_part1_prompt.txt"
PART2_PROMPT = DIRECTORY / "h3_30s_reference_part2_prompt.txt"
PART1_OUTPUT = DIRECTORY / "h3_30s_reference_part1.mp4"
PART2_OUTPUT = DIRECTORY / "h3_30s_reference_part2.mp4"
DEFAULT_OUTPUT = DIRECTORY / "h3_30s_reference_result.mp4"
DEFAULT_FRAMES = 362


def _ffmpeg_executable() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    fallback = Path(r"D:\Master-project\MA\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("ffmpeg not found")


def _run_segment(
    python_exe: str,
    prompt_file: Path,
    output: Path,
    reference_images: list[Path],
    *,
    frames: int,
) -> None:
    command = [
        python_exe,
        str(SEGMENT_SCRIPT),
        "--prompt-file",
        str(prompt_file),
        "--output",
        str(output),
        "--frames",
        str(frames),
        "--fps",
        "24",
    ]
    for image in reference_images:
        command.extend(["--reference-image", str(image)])
    subprocess.run(command, check=True)


def _concat_with_ffmpeg(part1: Path, part2: Path, output: Path) -> None:
    list_file = output.with_suffix(".txt")
    list_file.write_text(
        f"file '{part1.as_posix()}'\nfile '{part2.as_posix()}'\n",
        encoding="utf-8",
    )
    command = [
        _ffmpeg_executable(),
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(output),
    ]
    subprocess.run(command, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Two-segment reference-image H3 render")
    parser.add_argument("--reference-image", type=Path, action="append", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not SEGMENT_SCRIPT.is_file():
        raise FileNotFoundError(SEGMENT_SCRIPT)
    for prompt in (PART1_PROMPT, PART2_PROMPT):
        if not prompt.is_file():
            raise FileNotFoundError(prompt)

    _run_segment(
        args.python,
        PART1_PROMPT,
        PART1_OUTPUT,
        args.reference_image,
        frames=args.frames,
    )
    _run_segment(
        args.python,
        PART2_PROMPT,
        PART2_OUTPUT,
        args.reference_image,
        frames=args.frames,
    )
    _concat_with_ffmpeg(PART1_OUTPUT, PART2_OUTPUT, args.output)
    print(f"完成：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
