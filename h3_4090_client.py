#!/usr/bin/env python3
"""Standalone Windows client for the authenticated Linux RTX 4090 queue.

The script intentionally uses only the Python standard library.  It never
accepts a bearer token on the command line: use H3_TASK_SERVICE_TOKEN or place
the token in ``.h3-task-service.token`` next to this file.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any


TOKEN_ENV = "H3_TASK_SERVICE_TOKEN"
URL_ENV = "H3_TASK_SERVICE_URL"
SHARE_ENV = "H3_TASK_SHARE_ROOT"
SHARE_PREFIX_ENV = "H3_TASK_SHARE_PREFIX"


def _load_local_env(path: Path) -> None:
    """Load simple KEY=VALUE settings from a local .env without overwriting env."""

    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_env(Path(__file__).resolve().with_name(".env"))

DEFAULT_SERVER_URL = os.environ.get(URL_ENV, "http://127.0.0.1:8190")
DEFAULT_SHARE_ROOT = "Z:\\"
DEFAULT_SHARE_PREFIX = os.environ.get(SHARE_PREFIX_ENV, "tasks/user")
DEFAULT_TOKEN_FILE = Path(__file__).resolve().with_name(".h3-task-service.token")
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


class ClientError(RuntimeError):
    """Safe, user-facing failure that must not contain bearer material."""


class AuthenticationError(ClientError):
    pass


class TransportError(ClientError):
    pass


class ProtocolError(ClientError):
    pass


class NotFoundError(ClientError):
    pass


class CreateOutcomeUnknown(ClientError):
    pass


def load_token(token_file: Path) -> str:
    """Read the token from the environment or a local file without echoing it."""

    if TOKEN_ENV in os.environ:
        value = os.environ[TOKEN_ENV].strip()
        source = f"环境变量 {TOKEN_ENV}"
    else:
        try:
            value = token_file.expanduser().read_text(encoding="utf-8").strip()
        except OSError:
            raise AuthenticationError(
                f"未找到 Token；请设置 {TOKEN_ENV}，或把 Token 单独保存到 {token_file}"
            ) from None
        source = "Token 文件"

    if not value:
        raise AuthenticationError(f"{source}为空")
    if len(value) > 4096 or any(ord(char) < 0x21 or ord(char) > 0x7E for char in value):
        raise AuthenticationError(f"{source}包含不支持的字符")
    if not value.startswith("h3ts_") or len(value) < 32:
        raise AuthenticationError(f"{source}不是 H3 任务服务 Token")
    return value


def validate_server_url(value: str, *, allow_insecure_http: bool = False) -> str:
    parsed = urllib.parse.urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("服务地址必须是无账号、无查询参数的 http(s) URL")

    if parsed.scheme == "http" and not allow_insecure_http:
        host = parsed.hostname or ""
        private = host.lower() == "localhost"
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None:
            private = address.is_private or address.is_loopback or address.is_link_local
        if not private:
            raise ValueError(
                "拒绝通过公网明文 HTTP 发送 Token；请使用 HTTPS/VPN，"
                "或在明确理解风险后加 --allow-insecure-http"
            )
    return value.rstrip("/")


def share_path(
    share_root: str | os.PathLike[str],
    relative_path: str,
    *,
    username: str | None = None,
    share_prefix: str | None = None,
) -> Path:
    """Map one server-owned POSIX path into a full or user-scoped SMB root."""

    if not isinstance(relative_path, str) or not relative_path or "\\" in relative_path:
        raise ProtocolError("服务返回了无效的共享相对路径")
    relative = PurePosixPath(relative_path)
    parts = relative.parts
    if relative.is_absolute() or not parts or any(part in {"", ".", ".."} for part in parts):
        raise ProtocolError("服务返回的共享路径试图越过共享根目录")
    if any(any(char in '<>:"|?*' or ord(char) < 0x20 for char in part) for part in parts):
        raise ProtocolError("服务返回的共享路径包含 Windows 不支持的字符")
    if username is not None and tuple(parts[:2]) != ("tasks", username):
        raise ProtocolError("服务返回的任务目录不属于当前 Token 用户")

    prefix_parts: tuple[str, ...] = ()
    if share_prefix is not None and str(share_prefix).strip():
        normalized_prefix = str(share_prefix).strip().replace("\\", "/")
        prefix = PurePosixPath(normalized_prefix)
        prefix_parts = prefix.parts
        if (
            prefix.is_absolute()
            or not prefix_parts
            or any(part in {"", ".", ".."} for part in prefix_parts)
            or any(
                any(char in '<>:"|?*' or ord(char) < 0x20 for char in part)
                for part in prefix_parts
            )
        ):
            raise ValueError("共享路径前缀无效")
        if username is not None and prefix_parts != ("tasks", username):
            raise ValueError("用户专属映射的共享路径前缀必须是 tasks/<当前用户>")
        if tuple(parts[: len(prefix_parts)]) != prefix_parts:
            raise ProtocolError("服务返回的共享路径不在已映射的专属目录内")
        parts = parts[len(prefix_parts) :]
        if not parts:
            raise ProtocolError("服务返回的共享路径没有映射目录内的文件名")

    root = Path(os.fspath(share_root))
    if not os.fspath(root):
        raise ValueError("共享根目录不能为空")
    return root.joinpath(*parts)


def _wait_for_path(path: Path, *, timeout: float, want_file: bool) -> None:
    deadline = time.monotonic() + timeout
    while True:
        exists = path.is_file() if want_file else path.is_dir()
        if exists:
            return
        if time.monotonic() >= deadline:
            kind = "文件" if want_file else "目录"
            raise ClientError(f"等待共享{kind}超时：{path}")
        time.sleep(0.25)


def _publish_without_overwrite(temporary: Path, destination: Path) -> None:
    """Atomically publish ``temporary`` while preserving any existing file."""

    try:
        os.link(temporary, destination)
    except FileExistsError:
        raise ClientError(f"目标文件已存在，拒绝覆盖：{destination}") from None
    except OSError:
        # Some SMB/FAT filesystems do not support hard links. Reserve the name
        # with O_EXCL, then replace only the empty placeholder created by us.
        try:
            descriptor = os.open(
                destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
        except FileExistsError:
            raise ClientError(f"目标文件已存在，拒绝覆盖：{destination}") from None
        os.close(descriptor)
        try:
            os.replace(temporary, destination)
        except Exception:
            try:
                destination.unlink()
            except OSError:
                pass
            raise
    else:
        temporary.unlink()


def atomic_publish_input(source: Path, destination: Path) -> None:
    """Copy a local input to the server-allocated SMB path, then publish it."""

    source = source.expanduser().resolve()
    if not source.is_file():
        raise ClientError(f"输入文件不存在：{source}")
    _wait_for_path(destination.parent, timeout=5.0, want_file=False)
    if destination.exists():
        raise ClientError(f"任务输入位置已存在文件，拒绝覆盖：{destination}")

    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with source.open("rb") as source_stream, temporary.open("xb") as target_stream:
            shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
            target_stream.flush()
            os.fsync(target_stream.fileno())
        if temporary.stat().st_size != source.stat().st_size:
            raise ClientError("共享输入复制后的文件大小不一致")
        _publish_without_overwrite(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _versioned_output_path(candidate: Path) -> Path:
    if not candidate.exists():
        return candidate
    for index in range(2, 10_000):
        versioned = candidate.with_name(f"{candidate.stem}-{index}{candidate.suffix}")
        if not versioned.exists():
            return versioned
    raise ClientError("无法为本地输出选择未占用的版本文件名")


def atomic_copy_output(source: Path, destination: Path, *, auto_version: bool) -> Path:
    """Copy a completed SMB result locally without silently replacing a file."""

    _wait_for_path(source, timeout=30.0, want_file=True)
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if auto_version:
        destination = _versioned_output_path(destination)
    elif destination.exists():
        raise ClientError(f"本地输出已存在，拒绝覆盖：{destination}")

    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with source.open("rb") as source_stream, temporary.open("xb") as target_stream:
            shutil.copyfileobj(source_stream, target_stream, length=1024 * 1024)
            target_stream.flush()
            os.fsync(target_stream.fileno())
        if temporary.stat().st_size != source.stat().st_size:
            raise ClientError("结果复制后的文件大小不一致")
        _publish_without_overwrite(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


class TaskClient:
    def __init__(
        self,
        server_url: str,
        token: str,
        *,
        timeout: float = 15.0,
        allow_insecure_http: bool = False,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("网络超时必须大于 0")
        self.server_url = validate_server_url(
            server_url, allow_insecure_http=allow_insecure_http
        )
        self._token = token
        self._timeout = float(timeout)
        self._urlopen = urlopen or urllib.request.urlopen

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        query: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        url = self.server_url + path
        if query:
            encoded = urllib.parse.urlencode(
                [(key, value) for key, value in query.items() if value is not None]
            )
            if encoded:
                url += "?" + encoded

        request_headers = {
            "Accept": "application/json",
            "Authorization": "Bearer " + self._token,
        }
        if headers:
            request_headers.update(headers)
        data = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
            request_headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url, data=data, headers=request_headers, method=method
        )

        try:
            response = self._urlopen(request, timeout=self._timeout)
        except urllib.error.HTTPError as error:
            try:
                error.read(MAX_RESPONSE_BYTES + 1)
            except Exception:
                pass
            if error.code in {401, 403}:
                raise AuthenticationError(
                    f"Token 无效、已停用或无权执行此操作（HTTP {error.code}）"
                ) from None
            if error.code == 404:
                raise NotFoundError("任务或接口不存在（HTTP 404）") from None
            raise ClientError(
                f"4090 任务服务拒绝了 {method} {path}（HTTP {error.code}）"
            ) from None
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ):
            # Transport exceptions can contain request headers.  Never echo them.
            raise TransportError(f"未能连接 4090 任务服务：{method} {path}") from None

        try:
            status = getattr(response, "status", None) or response.getcode()
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        except (OSError, TimeoutError, http.client.HTTPException):
            raise TransportError(f"4090 任务服务响应中断：{method} {path}") from None
        finally:
            try:
                response.close()
            except Exception:
                pass

        if not 200 <= status < 300:
            raise ClientError(f"4090 任务服务返回异常状态（HTTP {status}）")
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ProtocolError("4090 任务服务响应超过大小上限")
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ProtocolError("4090 任务服务返回了无效 JSON") from None

    def me(self) -> dict[str, Any]:
        value = self._request("GET", "/v1/me")
        if not isinstance(value, dict) or not isinstance(value.get("username"), str):
            raise ProtocolError("身份接口返回格式不正确")
        return value

    def task_types(self) -> dict[str, Any]:
        value = self._request("GET", "/v1/task-types")
        if not isinstance(value, dict) or not isinstance(value.get("items"), list):
            raise ProtocolError("任务类型接口返回格式不正确")
        return value

    def create(
        self,
        task_id: str,
        *,
        task_type: str,
        target_slug: str,
        priority: int,
        params: Mapping[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        body = {
            "id": task_id,
            "task_type": task_type,
            "target_slug": target_slug,
            "priority": priority,
            "params": dict(params),
            "idempotency_key": idempotency_key,
        }
        try:
            value = self._request(
                "POST",
                "/v1/tasks",
                body=body,
                headers={"Idempotency-Key": idempotency_key},
            )
        except (TransportError, ProtocolError):
            # POST may already be committed.  Never submit it twice; recover by UUID.
            for attempt in range(3):
                if attempt:
                    time.sleep(0.25)
                try:
                    return self.get(task_id)
                except (NotFoundError, TransportError, ProtocolError):
                    continue
            raise CreateOutcomeUnknown(
                f"任务 {task_id} 的创建结果不确定；请先用 status 查询，切勿重复提交"
            ) from None
        if not isinstance(value, dict):
            raise ProtocolError("创建任务接口返回格式不正确")
        return value

    def get(self, task_id: str) -> dict[str, Any]:
        value = self._request("GET", f"/v1/tasks/{_task_id(task_id)}")
        if not isinstance(value, dict):
            raise ProtocolError("任务详情接口返回格式不正确")
        return value

    def list(self, *, limit: int = 50, status: str | None = None) -> dict[str, Any]:
        value = self._request(
            "GET", "/v1/tasks", query={"limit": limit, "status": status}
        )
        if not isinstance(value, dict) or not isinstance(value.get("items"), list):
            raise ProtocolError("任务列表接口返回格式不正确")
        return value

    def commit(self, task_id: str) -> dict[str, Any]:
        value = self._request("POST", f"/v1/tasks/{_task_id(task_id)}/commit")
        if not isinstance(value, dict):
            raise ProtocolError("提交任务接口返回格式不正确")
        return value

    def cancel(self, task_id: str) -> dict[str, Any]:
        value = self._request("POST", f"/v1/tasks/{_task_id(task_id)}/cancel")
        if not isinstance(value, dict):
            raise ProtocolError("取消任务接口返回格式不正确")
        return value

    def wait(
        self,
        task_id: str,
        *,
        timeout: float,
        poll_interval: float,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        previous_status: str | None = None
        while True:
            task = self.get(task_id)
            status = task_status(task)
            if status != previous_status:
                print(f"状态：{status}")
                previous_status = status
            if status in TERMINAL_STATUSES:
                return task
            now = time.monotonic()
            if now >= deadline:
                raise ClientError(
                    f"等待任务 {task_id} 超时；任务仍在服务器上，可稍后用 status 查询"
                )
            time.sleep(min(poll_interval, max(0.0, deadline - now)))


def _task_id(value: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("任务 ID 必须是有效 UUID") from None


def task_status(task: Mapping[str, Any]) -> str:
    value = task.get("status")
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError("任务响应缺少 status")
    return value.strip().lower()


def verified_task_paths(
    task: Mapping[str, Any],
    *,
    username: str,
    share_root: str,
    share_prefix: str | None = None,
) -> tuple[Path, Path]:
    if task.get("owner") != username:
        raise ProtocolError("任务 owner 与当前 Token 用户不一致")
    paths = task.get("paths")
    if not isinstance(paths, Mapping):
        raise ProtocolError("任务响应缺少 paths")
    input_file = paths.get("input_file")
    output_file = paths.get("output_file")
    if not isinstance(input_file, str) or not isinstance(output_file, str):
        raise ProtocolError("任务响应缺少固定输入或输出路径")
    return (
        share_path(
            share_root,
            input_file,
            username=username,
            share_prefix=share_prefix,
        ),
        share_path(
            share_root,
            output_file,
            username=username,
            share_prefix=share_prefix,
        ),
    )


def print_identity(identity: Mapping[str, Any]) -> None:
    print(f"用户：{identity.get('username', '-')}")
    print(f"角色：{identity.get('role', '-')}")
    print(f"启用：{'是' if identity.get('enabled') else '否'}")


def print_task(task: Mapping[str, Any]) -> None:
    print(f"任务 ID：{task.get('id', '-')}")
    print(f"用户：{task.get('owner', '-')}")
    print(f"类型：{task.get('task_type', '-')}")
    print(f"状态：{task.get('status', '-')}")
    print(f"优先级：{task.get('priority', '-')}")
    for key, label in (
        ("queued_at", "进入队列"),
        ("started_at", "开始运行"),
        ("finished_at", "结束时间"),
    ):
        if task.get(key):
            print(f"{label}：{task.get(key)}")
    result = task.get("result")
    if isinstance(result, Mapping) and result.get("bytes") is not None:
        print(f"结果大小：{result.get('bytes')} 字节")
    error = task.get("error")
    if error:
        print("任务错误：" + json.dumps(error, ensure_ascii=False))


def _default_output(source: Path, task_type: str) -> Path:
    if task_type == "seedvr2_upscale":
        return source.with_name(f"{source.stem}_upscaled.mp4")
    return source.with_name(f"{source.stem}_latent.pt")


def submit_task(
    client: TaskClient,
    *,
    identity: Mapping[str, Any],
    share_root: str,
    source: Path,
    task_type: str,
    slug: str,
    priority: int,
    params: Mapping[str, Any],
    wait: bool,
    timeout: float,
    poll_interval: float,
    output: Path | None,
    share_prefix: str | None = None,
) -> int:
    username = identity.get("username")
    if not isinstance(username, str) or not identity.get("enabled"):
        raise AuthenticationError("当前 Token 用户不存在或已停用")

    task_id = str(uuid.uuid4())
    task = client.create(
        task_id,
        task_type=task_type,
        target_slug=slug,
        priority=priority,
        params=params,
        idempotency_key=f"ajie-client-{task_id}",
    )
    input_path, output_path = verified_task_paths(
        task,
        username=username,
        share_root=share_root,
        share_prefix=share_prefix,
    )
    print(f"已创建任务：{task_id}")

    try:
        atomic_publish_input(source, input_path)
        task = client.commit(task_id)
    except Exception:
        try:
            client.cancel(task_id)
        except ClientError:
            pass
        raise

    print(f"已进入 4090 队列：{task_status(task)}")
    print(f"服务器结果：{output_path}")
    if not wait:
        print(f"稍后查询：python h3_4090_client.py status {task_id}")
        return 0

    task = client.wait(task_id, timeout=timeout, poll_interval=poll_interval)
    print_task(task)
    status = task_status(task)
    if status != "succeeded":
        return 2

    explicit_output = output is not None
    local_output = output or _default_output(source.expanduser().resolve(), task_type)
    copied = atomic_copy_output(
        output_path, local_output, auto_version=not explicit_output
    )
    print(f"已复制到本地：{copied}")
    return 0


def add_submit_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="本地输入文件")
    parser.add_argument("--slug", default="ajie-job", help="任务分组名")
    parser.add_argument("--priority", type=int, default=50, help="普通用户范围 0..80")
    parser.add_argument("--output", type=Path, help="完成后复制到此本地路径；不会覆盖已有文件")
    parser.add_argument("--no-wait", action="store_true", help="入队后立即退出")
    parser.add_argument("--wait-timeout", type=float, default=4 * 60 * 60, help="最长等待秒数")
    parser.add_argument("--poll-interval", type=float, default=3.0, help="状态轮询间隔秒数")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="通过认证队列安全调用 Linux RTX 4090（仅支持服务端已登记任务类型）"
    )
    parser.add_argument(
        "--server-url",
        default=os.environ.get(URL_ENV, DEFAULT_SERVER_URL),
        help=f"任务服务地址；也可设置 {URL_ENV}",
    )
    parser.add_argument(
        "--share-root",
        default=os.environ.get(SHARE_ENV, DEFAULT_SHARE_ROOT),
        help=f"SMB 共享根目录或映射盘；也可设置 {SHARE_ENV}",
    )
    parser.add_argument(
        "--share-prefix",
        default=os.environ.get(SHARE_PREFIX_ENV, DEFAULT_SHARE_PREFIX),
        help=(
            "映射盘在服务端共享中的相对位置；Ajie 的 Z: 默认是 tasks/ajie；"
            f"也可设置 {SHARE_PREFIX_ENV}，完整共享根映射时传空字符串"
        ),
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=DEFAULT_TOKEN_FILE,
        help=f"Token 文件；也可设置 {TOKEN_ENV}",
    )
    parser.add_argument("--network-timeout", type=float, default=15.0)
    parser.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="允许向非私网明文 HTTP 发送 Token（不推荐）",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("whoami", help="验证 Token 并显示当前用户")
    commands.add_parser("types", help="列出服务器允许的任务类型")

    list_parser = commands.add_parser("list", help="列出自己的任务")
    list_parser.add_argument("--status")
    list_parser.add_argument("--limit", type=int, default=50)

    status_parser = commands.add_parser("status", help="查询一个任务")
    status_parser.add_argument("task_id")

    watch_parser = commands.add_parser("watch", help="持续监看一个任务直到结束")
    watch_parser.add_argument("task_id")
    watch_parser.add_argument("--poll-interval", type=float, default=2.0)
    watch_parser.add_argument("--wait-timeout", type=float, default=4 * 60 * 60)

    cancel_parser = commands.add_parser("cancel", help="取消自己的任务")
    cancel_parser.add_argument("task_id")

    seedvr2 = commands.add_parser(
        "submit-seedvr2", help="提交 MP4 到 4090 SeedVR2 放大"
    )
    add_submit_options(seedvr2)
    seedvr2.add_argument("--scale", type=float, default=2.0)
    seedvr2.add_argument("--seed", type=int)
    seedvr2.add_argument(
        "--color-correction", choices=("none", "lab", "wavelet", "adain")
    )

    h3 = commands.add_parser(
        "submit-h3", help="提交已由前处理生成的 conditioning.pt 到 4090 H3 DiT"
    )
    add_submit_options(h3)
    h3.add_argument("--width", type=int, required=True)
    h3.add_argument("--height", type=int, required=True)
    h3.add_argument("--frames", type=int, required=True)
    h3.add_argument("--steps", type=int, default=20)
    h3.add_argument("--seed", type=int)
    h3.add_argument("--model-variant", choices=("ref2va", "fl2va"), default="ref2va")
    return parser


def _validate_submit_args(args: argparse.Namespace) -> None:
    if not 0 <= args.priority <= 80:
        raise ValueError("普通用户 priority 必须在 0..80")
    if args.wait_timeout <= 0 or args.poll_interval <= 0:
        raise ValueError("等待超时和轮询间隔必须大于 0")
    if not args.slug or len(args.slug) > 64:
        raise ValueError("slug 长度必须为 1..64")
    if not args.slug[0].isalnum() or any(
        not (char.isascii() and (char.isalnum() or char in "._-"))
        for char in args.slug
    ):
        raise ValueError("slug 只能包含 ASCII 字母、数字、点、下划线或连字符")
    suffix = args.input.suffix.lower()
    if args.command == "submit-seedvr2":
        if suffix != ".mp4":
            raise ValueError("SeedVR2 输入必须是 .mp4 文件")
        if not 1.0 <= args.scale <= 8.0:
            raise ValueError("SeedVR2 scale 必须在 1..8")
    elif args.command == "submit-h3":
        if suffix != ".pt":
            raise ValueError("H3 输入必须是 conditioning.pt")
        if args.width % 32 or args.height % 32:
            raise ValueError("H3 width 和 height 必须是 32 的倍数")
        if args.width * args.height > 1344 * 768:
            raise ValueError("H3 width*height 超过服务上限")
        if not 90 <= args.frames <= 362 or (
            (args.frames - 5) % 17 or ((args.frames - 5) // 17) % 2 != 1
        ):
            raise ValueError("H3 frames 必须是服务支持的 90, 124, ... 362")
        if not 1 <= args.steps <= 50:
            raise ValueError("H3 steps 必须在 1..50")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = load_token(args.token_file)
    client = TaskClient(
        args.server_url,
        token,
        timeout=args.network_timeout,
        allow_insecure_http=args.allow_insecure_http,
    )

    if args.command == "whoami":
        print_identity(client.me())
        return 0
    if args.command == "types":
        for item in client.task_types()["items"]:
            if isinstance(item, Mapping):
                print(f"{item.get('id', '-')}：{item.get('display_name', '-')}")
                print(f"  输入：{item.get('input_filename', '-')}")
                print(f"  输出：{item.get('output_filename', '-')}")
        return 0
    if args.command == "list":
        if not 1 <= args.limit <= 200:
            raise ValueError("limit 必须在 1..200")
        items = client.list(limit=args.limit, status=args.status)["items"]
        if not items:
            print("没有匹配的任务。")
            return 0
        for index, task in enumerate(items):
            if index:
                print("-")
            if isinstance(task, Mapping):
                print_task(task)
        return 0
    if args.command == "status":
        print_task(client.get(args.task_id))
        return 0
    if args.command == "watch":
        if args.poll_interval <= 0 or args.wait_timeout <= 0:
            raise ValueError("轮询间隔和等待超时必须大于 0")
        task = client.wait(
            args.task_id,
            timeout=args.wait_timeout,
            poll_interval=args.poll_interval,
        )
        print_task(task)
        return 0 if task_status(task) == "succeeded" else 2
    if args.command == "cancel":
        print_task(client.cancel(args.task_id))
        return 0

    _validate_submit_args(args)
    identity = client.me()
    if args.command == "submit-seedvr2":
        params: dict[str, Any] = {"scale": args.scale}
        if args.seed is not None:
            params["seed"] = args.seed
        if args.color_correction is not None:
            params["color_correction"] = args.color_correction
        return submit_task(
            client,
            identity=identity,
            share_root=args.share_root,
            source=args.input,
            task_type="seedvr2_upscale",
            slug=args.slug,
            priority=args.priority,
            params=params,
            wait=not args.no_wait,
            timeout=args.wait_timeout,
            poll_interval=args.poll_interval,
            output=args.output,
            share_prefix=args.share_prefix or None,
        )
    if args.command == "submit-h3":
        params = {
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
            "steps": args.steps,
            "model_variant": args.model_variant,
        }
        if args.seed is not None:
            params["seed"] = args.seed
        return submit_task(
            client,
            identity=identity,
            share_root=args.share_root,
            source=args.input,
            task_type="h3_dit",
            slug=args.slug,
            priority=args.priority,
            params=params,
            wait=not args.no_wait,
            timeout=args.wait_timeout,
            poll_interval=args.poll_interval,
            output=args.output,
            share_prefix=args.share_prefix or None,
        )
    raise AssertionError("unhandled command")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        raise SystemExit(2)
