#!/usr/bin/env python3
"""Ajie one-command smoke test for the authenticated remote RTX 4090 queue.

This performs read-only API checks plus a temporary SMB write/read/delete
probe.  The real GPU acceptance lives in ``ajie_h3_5s_test.py`` and tests H3,
not SeedVR2.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import uuid
from pathlib import Path

import h3_4090_client as client_module


EXPECTED_API_USER = os.environ.get("H3_EXPECTED_API_USER", "user")
EXPECTED_ROOT_SHARE = os.environ.get("H3_EXPECTED_ROOT_SHARE", r"\\server\h3bridge")
EXPECTED_SCOPED_SHARE = os.environ.get(
    "H3_EXPECTED_SCOPED_SHARE",
    EXPECTED_ROOT_SHARE + rf"\tasks\{EXPECTED_API_USER}",
)
SCOPED_SHARE_PREFIX = os.environ.get(
    "H3_EXPECTED_SHARE_PREFIX",
    f"tasks/{EXPECTED_API_USER}",
)
DEFAULT_DRIVE = client_module.DEFAULT_SHARE_ROOT


class SmokeError(RuntimeError):
    pass


def _normalized_unc(value: str) -> str:
    raw = value.rstrip("\\/").replace("/", "\\")
    # Strip all leading backslashes then re-add exactly one,
    # so \\server\path, \\\\server\path and \server\path all compare equal.
    stripped = raw.lstrip("\\")
    return ("\\" + stripped).casefold()


def validate_expected_share(actual: str) -> tuple[str, str | None]:
    normalized = _normalized_unc(actual)
    if normalized == _normalized_unc(EXPECTED_SCOPED_SHARE):
        return actual, SCOPED_SHARE_PREFIX
    if normalized == _normalized_unc(EXPECTED_ROOT_SHARE):
        return actual, None
    raise SmokeError(
        f"当前共享是 {actual!r}，必须是 {EXPECTED_SCOPED_SHARE!r}"
        f"（推荐）或 {EXPECTED_ROOT_SHARE!r}；"
        "旧 h3bridge/zzd 共享不能作为 Ajie 隔离验收"
    )


def mapped_unc(share_root: str) -> tuple[str, str | None]:
    """Resolve a Windows drive root to its UNC target and verify its identity."""

    raw = os.fspath(share_root).strip()
    if raw.startswith("\\\\"):
        return validate_expected_share(raw)
    if os.name != "nt":
        raise SmokeError("盘符映射检查只能在 Windows 上运行")
    if len(raw) < 2 or raw[1] != ":" or raw[0] not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
        raise SmokeError("共享根必须是 Z:\\ 这样的盘符根，或完整 UNC 路径")
    if raw[2:].strip("\\/"):
        raise SmokeError("共享根不能包含盘符下的子目录")

    drive = raw[:2].upper()
    buffer = ctypes.create_unicode_buffer(32768)
    size = ctypes.c_ulong(len(buffer))
    result = ctypes.windll.mpr.WNetGetConnectionW(drive, buffer, ctypes.byref(size))
    if result != 0:
        raise SmokeError(f"无法读取 {drive} 的网络映射（Windows 错误 {result}）")
    return validate_expected_share(buffer.value)


def validate_identity(identity: dict[str, object]) -> None:
    if identity.get("username") != EXPECTED_API_USER:
        raise SmokeError(
            f"Token 对应用户是 {identity.get('username')!r}，预期为 {EXPECTED_API_USER!r}"
        )
    if identity.get("role") != "user" or identity.get("enabled") is not True:
        raise SmokeError("Ajie API 用户不是已启用的普通用户")


def validate_h3_task_types(value: dict[str, object]) -> None:
    items = value.get("items", [])
    type_ids = {
        item.get("id") for item in items if isinstance(item, dict)
    } if isinstance(items, list) else set()
    if "h3_dit" not in type_ids:
        raise SmokeError("服务器没有启用核心任务 h3_dit")


def probe_smb(
    share_root: str | os.PathLike[str], *, share_prefix: str | None
) -> Path:
    """Verify direct read/write access to tasks/ajie without leaving artifacts."""

    task_root = Path(share_root)
    if share_prefix is None:
        task_root = task_root / "tasks" / EXPECTED_API_USER
    elif share_prefix != SCOPED_SHARE_PREFIX:
        raise SmokeError(f"不支持的共享路径前缀：{share_prefix}")
    if not task_root.is_dir():
        raise SmokeError(f"专属任务目录不可访问：{task_root}")

    probe = task_root / f".h3-remote-smb-smoke-{uuid.uuid4().hex}.tmp"
    payload = b"h3-remote-smb-smoke-v1\n"
    try:
        with probe.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if probe.read_bytes() != payload:
            raise SmokeError("SMB 临时文件写入后读取内容不一致")
    finally:
        try:
            probe.unlink()
        except FileNotFoundError:
            pass
    return task_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="无 GPU 验证 Ajie Token、Z: 独立共享和远程 H3 任务类型"
    )
    parser.add_argument("--share-root", default=DEFAULT_DRIVE, help="默认 Z:\\")
    parser.add_argument(
        "--server-url",
        default=client_module.DEFAULT_SERVER_URL,
        help="4090 任务 API 地址",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print("[1/4] 检查 Z: 是否映射到 Ajie 独立共享…")
    actual_share, share_prefix = mapped_unc(args.share_root)
    print(f"      通过：{actual_share}")
    if share_prefix:
        print(f"      映射模式：Z: 已直接指向 {share_prefix}")
    else:
        print("      映射模式：Z: 指向完整共享根")

    print("[2/4] 验证 Ajie API Token…")
    token = client_module.load_token(client_module.DEFAULT_TOKEN_FILE)
    api = client_module.TaskClient(args.server_url, token)
    identity = api.me()
    validate_identity(identity)
    print("      通过：ajie / user / enabled")

    print("[3/4] 验证任务类型和专属目录读写…")
    validate_h3_task_types(api.task_types())
    task_root = probe_smb(args.share_root, share_prefix=share_prefix)
    print(f"      通过：{task_root}")

    print("[4/4] 无 GPU H3 预检全部通过。")
    print("真实 H3 测试请运行：python ajie_h3_5s_test.py")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        client_module.ClientError,
        SmokeError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as error:
        print(f"测试失败：{error}", file=sys.stderr)
        raise SystemExit(2)
