#!/usr/bin/env python3
"""End-to-end MiniMax H3 test: local encode -> 4090 API -> local decode.

The local ComfyUI loads only the H3 text encoder and VAEs.  The large H3 DiT
model is sampled by the authenticated Linux RTX 4090 task service.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shutil
import sys
import time
import mimetypes
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import ajie_4090_smoke as smoke
import h3_4090_client as task_client


DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_PROMPT_FILE = Path(__file__).resolve().with_name("h3_5s_reference_prompt.txt")
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("h3_5s_reference_result.mp4")
DEFAULT_CLIP_MODEL = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
REQUIRED_LOCAL_NODES = frozenset(
    {
        "CLIPLoader",
        "VAELoader",
        "LoadImage",
        "MiniMaxH3ImageToVideo",
        "MiniMaxH3ReferenceToVideo",
        "SaveH3Conditioning",
        "LoadH3AVLatent",
        "VAEDecode",
        "VAEDecodeAudio",
        "CreateVideo",
        "SaveVideo",
    }
)
MAX_COMFY_RESPONSE_BYTES = 32 * 1024 * 1024
COMFY_INPUT_SUBDIR = "input"


class H3TestError(RuntimeError):
    pass


class ComfyTransportError(H3TestError):
    pass


def validate_comfy_url(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    if (
        parsed.scheme != "http"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("本地 ComfyUI 地址必须是无账号、无参数的 HTTP URL")
    host = parsed.hostname or ""
    loopback = host.lower() == "localhost"
    try:
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    if not loopback:
        raise ValueError("H3 测试只允许连接本机回环地址上的 ComfyUI")
    return value.rstrip("/")


def validate_h3_parameters(width: int, height: int, frames: int, steps: int) -> None:
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("width 和 height 必须是能被 32 整除的正数")
    if width * height > 1344 * 768:
        raise ValueError("width*height 超过 H3 服务上限")
    if not 90 <= frames <= 362 or (frames - 5) % 17 or ((frames - 5) // 17) % 2 != 1:
        raise ValueError("frames 必须是 H3 支持的 90、124、158……362")
    if not 1 <= steps <= 50:
        raise ValueError("steps 必须在 1..50")


def load_h3_prompt(path: Path) -> str:
    try:
        prompt = path.expanduser().read_text(encoding="utf-8-sig").strip()
    except OSError:
        raise H3TestError(f"无法读取 H3 提示词：{path}") from None
    ref_fields = (
        "subject_definitions:",
        "summary:",
        "retention_analysis:",
        "detailed_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    )
    ref_positions = [prompt.find(field) for field in ref_fields]
    if all(position >= 0 for position in ref_positions) and ref_positions == sorted(
        ref_positions
    ):
        return prompt

    fields = (
        "integrated_multimodal_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
    )
    positions = [prompt.find(field) for field in fields]
    if any(position < 0 for position in positions) or positions != sorted(positions):
        raise H3TestError("H3 提示词缺少规定字段，或字段顺序不正确")
    return prompt


def _json_request(
    base_url: str,
    path: str,
    *,
    body: Mapping[str, Any] | None = None,
    timeout: float = 30.0,
) -> Any:
    data = None
    headers = {"Accept": "application/json"}
    method = "GET"
    if body is not None:
        data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        headers["Content-Type"] = "application/json"
        method = "POST"
    request = urllib.request.Request(
        base_url + path,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        try:
            error.read(4096)
        except Exception:
            pass
        raise H3TestError(f"本地 ComfyUI 拒绝 {path}（HTTP {error.code}）") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        raise ComfyTransportError(f"无法连接本地 ComfyUI：{path}") from None
    try:
        raw = response.read(MAX_COMFY_RESPONSE_BYTES + 1)
    finally:
        try:
            response.close()
        except Exception:
            pass
    if len(raw) > MAX_COMFY_RESPONSE_BYTES:
        raise H3TestError("本地 ComfyUI 响应超过大小上限")
    try:
        return json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise H3TestError("本地 ComfyUI 返回了无效 JSON") from None


def _multipart_upload(
    fields: Mapping[str, str],
    file_field_name: str,
    file_name: str,
    file_bytes: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    boundary = "----AjieBoundary" + uuid.uuid4().hex
    parts: list[bytes] = []
    for key, value in fields.items():
        parts.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )
    parts.extend(
        [
            f"--{boundary}\r\n".encode("utf-8"),
            (
                f'Content-Disposition: form-data; name="{file_field_name}"; '
                f'filename="{file_name}"\r\n'
            ).encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
            file_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
    )
    return b"".join(parts), boundary


def upload_comfy_image(base_url: str, image_path: Path) -> str:
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        raise H3TestError(f"参考图不存在：{image_path}")
    file_bytes = image_path.read_bytes()
    content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    stored_name = f"ajie-ref-{uuid.uuid4().hex}{image_path.suffix.lower()}"
    body, boundary = _multipart_upload(
        {"overwrite": "true", "type": "input"},
        "image",
        stored_name,
        file_bytes,
        content_type,
    )
    request = urllib.request.Request(
        base_url + "/upload/image",
        data=body,
        headers={
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=60.0)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        raise ComfyTransportError("无法上传参考图到本地 ComfyUI") from None
    try:
        raw = response.read(MAX_COMFY_RESPONSE_BYTES + 1)
    finally:
        try:
            response.close()
        except Exception:
            pass
    if len(raw) > MAX_COMFY_RESPONSE_BYTES:
        raise H3TestError("本地 ComfyUI 上传响应过大")
    if not raw:
        return stored_name
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise H3TestError("本地 ComfyUI 上传参考图返回了无效 JSON") from None
    if isinstance(payload, Mapping):
        for key in ("name", "filename", "image"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return value
    return stored_name


def _model_choices(object_info: Mapping[str, Any], node: str, field: str) -> set[str]:
    try:
        specification = object_info[node]["input"]["required"][field]
        values = specification[0]
    except (KeyError, IndexError, TypeError):
        return set()
    if not isinstance(values, list):
        return set()
    return {value for value in values if isinstance(value, str)}


def validate_local_h3_capabilities(
    object_info: Mapping[str, Any],
    *,
    clip_model: str,
    video_vae: str,
    audio_vae: str,
) -> None:
    missing_nodes = sorted(REQUIRED_LOCAL_NODES - set(object_info))
    if missing_nodes:
        raise H3TestError(
            "本地 ComfyUI 缺少 H3 节点："
            + ", ".join(missing_nodes)
            + "；请安装随包提供的 h3_bridge.py 并更新/重启 ComfyUI"
        )
    clip_choices = _model_choices(object_info, "CLIPLoader", "clip_name")
    vae_choices = _model_choices(object_info, "VAELoader", "vae_name")
    if clip_model not in clip_choices:
        raise H3TestError(f"本地 ComfyUI 未找到 H3 文本编码器：{clip_model}")
    missing_vaes = [name for name in (video_vae, audio_vae) if name not in vae_choices]
    if missing_vaes:
        raise H3TestError("本地 ComfyUI 未找到 H3 VAE：" + ", ".join(missing_vaes))


def build_encode_graph(
    *,
    prompt: str,
    output_path: Path,
    width: int,
    height: int,
    frames: int,
    clip_model: str,
    video_vae: str,
    audio_vae: str,
    reference_image_names: list[str] | None = None,
) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_model, "type": "minimax", "device": "default"},
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": video_vae},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": audio_vae},
        },
        "4": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": frames,
            },
        },
    }
    if reference_image_names:
        reference_inputs: dict[str, Any] = {}
        for index, image_name in enumerate(reference_image_names):
            node_id = str(4 + index)
            graph[node_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": image_name},
            }
            reference_inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]

        reference_node_id = str(4 + len(reference_image_names))
        graph[reference_node_id] = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "audio_vae": ["3", 0],
                "prompt": prompt,
                "width": width,
                "height": height,
                "length": frames,
                "ref_image_size": "max",
                **reference_inputs,
            },
        }
    else:
        reference_node_id = "4"

    save_node_id = str(5 + len(reference_image_names or []))
    graph[save_node_id] = {
        "class_type": "SaveH3Conditioning",
        "inputs": {"conditioning": [reference_node_id, 0], "path": str(output_path)},
    }
    return graph


def build_decode_graph(
    *,
    latent_path: Path,
    filename_prefix: str,
    video_vae: str,
    audio_vae: str,
    fps: float,
) -> dict[str, Any]:
    return {
        "1": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": video_vae},
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": audio_vae},
        },
        "3": {
            "class_type": "LoadH3AVLatent",
            "inputs": {"path": str(latent_path)},
        },
        "4": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["1", 0]},
        },
        "5": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["3", 0], "vae": ["2", 0]},
        },
        "6": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["4", 0], "audio": ["5", 0], "fps": fps},
        },
        "7": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["6", 0],
                "filename_prefix": filename_prefix,
                "format": "auto",
                "codec": "auto",
            },
        },
    }


def _history_record(base_url: str, prompt_id: str) -> Mapping[str, Any] | None:
    history = _json_request(
        base_url,
        "/history/" + urllib.parse.quote(prompt_id, safe=""),
        timeout=15.0,
    )
    if isinstance(history, Mapping):
        record = history.get(prompt_id)
        if isinstance(record, Mapping):
            return record
    return None


def run_comfy_graph(
    base_url: str,
    graph: Mapping[str, Any],
    *,
    timeout: float,
    label: str,
) -> Mapping[str, Any]:
    prompt_id = str(uuid.uuid4())
    payload = {"prompt": graph, "client_id": uuid.uuid4().hex, "prompt_id": prompt_id}
    try:
        response = _json_request(base_url, "/prompt", body=payload, timeout=60.0)
    except ComfyTransportError as original:
        # The POST may have been accepted.  Never submit it a second time.
        response = None
        for _ in range(20):
            time.sleep(0.5)
            try:
                if _history_record(base_url, prompt_id) is not None:
                    response = {"prompt_id": prompt_id}
                    break
            except ComfyTransportError:
                continue
        if response is None:
            raise H3TestError(
                f"本地 {label} 提交结果无法确认；未重复提交，prompt_id={prompt_id}"
            ) from original
    if not isinstance(response, Mapping) or response.get("prompt_id") != prompt_id:
        raise H3TestError(f"本地 {label} 返回了不一致的 prompt_id")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(1.0)
        try:
            record = _history_record(base_url, prompt_id)
        except ComfyTransportError:
            continue
        if record is None:
            continue
        status = record.get("status")
        if isinstance(status, Mapping) and status.get("status_str") == "error":
            raise H3TestError(f"本地 {label} 执行失败；请查看 ComfyUI 控制台")
        if not isinstance(status, Mapping) or status.get("completed") is not True:
            continue
        return record
    raise H3TestError(f"等待本地 {label} 超时，prompt_id={prompt_id}")


def wait_for_stable_file(path: Path, *, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    previous = -1
    stable = 0
    while time.monotonic() < deadline:
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        if size > 0 and size == previous:
            stable += 1
            if stable >= 2:
                return size
        else:
            stable = 0
        previous = size
        time.sleep(0.5)
    raise H3TestError(f"等待文件落盘超时：{path}")


def find_video_output(record: Mapping[str, Any]) -> Mapping[str, Any]:
    outputs = record.get("outputs")
    if not isinstance(outputs, Mapping):
        raise H3TestError("本地解码没有返回 outputs")
    for node_output in outputs.values():
        if not isinstance(node_output, Mapping):
            continue
        for key in ("videos", "gifs", "images"):
            items = node_output.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if (
                    isinstance(item, Mapping)
                    and isinstance(item.get("filename"), str)
                    and item["filename"].lower().endswith(".mp4")
                ):
                    return item
    raise H3TestError("本地解码没有产生 MP4")


def _versioned_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise H3TestError("无法选择未占用的本地输出文件名")


def download_comfy_video(
    base_url: str,
    item: Mapping[str, Any],
    destination: Path,
) -> Path:
    destination = _versioned_path(destination.expanduser().resolve())
    destination.parent.mkdir(parents=True, exist_ok=True)
    query = urllib.parse.urlencode(
        {
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        }
    )
    request = urllib.request.Request(base_url + "/view?" + query, method="GET")
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        try:
            response = urllib.request.urlopen(request, timeout=600.0)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            raise ComfyTransportError("无法从本地 ComfyUI 下载 H3 成片") from None
        try:
            with temporary.open("xb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            response.close()
        if temporary.stat().st_size <= 0:
            raise H3TestError("本地 ComfyUI 返回了空视频")
        task_client._publish_without_overwrite(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="本地 3060/5070 编码和解码、远程认证 4090 运行 H3 DiT 的 5 秒端到端测试"
    )
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    parser.add_argument("--server-url", default=task_client.DEFAULT_SERVER_URL)
    parser.add_argument("--share-root", default=task_client.DEFAULT_SHARE_ROOT)
    parser.add_argument("--token-file", type=Path, default=task_client.DEFAULT_TOKEN_FILE)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--frames", type=int, default=362)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--priority", type=int, default=50)
    parser.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--video-vae", default=DEFAULT_VIDEO_VAE)
    parser.add_argument("--audio-vae", default=DEFAULT_AUDIO_VAE)
    parser.add_argument("--reference-image", type=Path, action="append", default=[])
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--local-timeout", type=float, default=15 * 60)
    parser.add_argument("--task-timeout", type=float, default=60 * 60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_h3_parameters(args.width, args.height, args.frames, args.steps)
    if not 0 <= args.priority <= 80:
        raise ValueError("普通用户 priority 必须在 0..80")
    if not 0 <= args.seed <= 2**63 - 1:
        raise ValueError("seed 必须在 0..2^63-1")
    if args.fps <= 0:
        raise ValueError("fps 必须大于 0")
    if args.local_timeout <= 0 or args.task_timeout <= 0:
        raise ValueError("超时必须大于 0")
    comfy_url = validate_comfy_url(args.comfy_url)
    prompt = load_h3_prompt(args.prompt_file)
    reference_image_names = [
        upload_comfy_image(comfy_url, image_path)
        for image_path in args.reference_image
    ]

    print("[1/6] 检查 Ajie 专属共享、Token 和 H3 API…")
    actual_share, share_prefix = smoke.mapped_unc(args.share_root)
    smoke.probe_smb(args.share_root, share_prefix=share_prefix)
    token = task_client.load_token(args.token_file)
    api = task_client.TaskClient(args.server_url, token)
    identity = api.me()
    smoke.validate_identity(identity)
    smoke.validate_h3_task_types(api.task_types())
    print(f"      通过：ajie；{actual_share}；h3_dit 已启用")

    print("[2/6] 检查本地 ComfyUI、H3 前后处理节点和模型…")
    _json_request(comfy_url, "/system_stats", timeout=15.0)
    queue = _json_request(comfy_url, "/queue", timeout=15.0)
    if isinstance(queue, Mapping) and (
        queue.get("queue_running") or queue.get("queue_pending")
    ):
        raise H3TestError("本地 ComfyUI 队列不为空；请等待现有任务结束后再测试")
    object_info = _json_request(comfy_url, "/object_info", timeout=60.0)
    if not isinstance(object_info, Mapping):
        raise H3TestError("本地 ComfyUI object_info 格式不正确")
    validate_local_h3_capabilities(
        object_info,
        clip_model=args.clip_model,
        video_vae=args.video_vae,
        audio_vae=args.audio_vae,
    )
    if reference_image_names and "LoadImage" not in object_info:
        raise H3TestError("本地 ComfyUI 缺少 LoadImage 节点，无法加载参考图")
    print("      通过：文本编码器、Video/Audio VAE、H3 Bridge 均可用")

    task_id = str(uuid.uuid4())
    username = str(identity["username"])
    print("[3/6] 创建 H3 任务并在本地生成 conditioning.pt…")
    task = api.create(
        task_id,
        task_type="h3_dit",
        target_slug="ajie-h3-5s-smoke",
        priority=args.priority,
        params={
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
            "steps": args.steps,
            "seed": args.seed,
            "model_variant": "ref2va" if reference_image_names else "fl2va",
        },
        idempotency_key=f"ajie-h3-5s-{task_id}",
    )
    print(f"      任务 ID：{task_id}")
    print(f"      另一个窗口可运行：python h3_4090_client.py watch {task_id}")
    input_path, output_path = task_client.verified_task_paths(
        task,
        username=username,
        share_root=args.share_root,
        share_prefix=share_prefix,
    )
    try:
        started = time.monotonic()
        encode_graph = build_encode_graph(
            prompt=prompt,
            output_path=input_path,
            width=args.width,
            height=args.height,
            frames=args.frames,
            clip_model=args.clip_model,
            video_vae=args.video_vae,
            audio_vae=args.audio_vae,
            reference_image_names=reference_image_names,
        )
        run_comfy_graph(
            comfy_url,
            encode_graph,
            timeout=args.local_timeout,
            label="H3 conditioning 编码",
        )
        conditioning_bytes = wait_for_stable_file(input_path, timeout=30.0)
        print(
            f"      完成：{conditioning_bytes / 1048576:.1f} MB，"
            f"{time.monotonic() - started:.1f} 秒"
        )

        print("[4/6] 通过认证队列让远程 4090 运行 H3 DiT…")
        api.commit(task_id)
        remote = api.wait(task_id, timeout=args.task_timeout, poll_interval=2.0)
        if task_client.task_status(remote) != "succeeded":
            raise H3TestError(f"远程 H3 任务未成功：{task_client.task_status(remote)}")
        _, output_path = task_client.verified_task_paths(
            remote,
            username=username,
            share_root=args.share_root,
            share_prefix=share_prefix,
        )
        latent_bytes = wait_for_stable_file(output_path, timeout=30.0)
        print(f"      完成：latent.pt {latent_bytes / 1048576:.1f} MB")

        print("[5/6] 使用本地 Video/Audio VAE 解码 H3 latent…")
        decode_graph = build_decode_graph(
            latent_path=output_path,
            filename_prefix=f"AjieH3/h3_5s_{task_id}",
            video_vae=args.video_vae,
            audio_vae=args.audio_vae,
            fps=args.fps,
        )
        record = run_comfy_graph(
            comfy_url,
            decode_graph,
            timeout=args.local_timeout,
            label="H3 Video/Audio VAE 解码",
        )
        item = find_video_output(record)
        local_output = download_comfy_video(comfy_url, item, args.output)
    except Exception:
        try:
            current = api.get(task_id)
            if task_client.task_status(current) not in task_client.TERMINAL_STATUSES:
                api.cancel(task_id)
        except task_client.ClientError:
            pass
        raise

    print("[6/6] H3 端到端测试通过。")
    print(f"      成片：{local_output}")
    print(f"      规格：{args.width}×{args.height} / {args.frames} 帧 / 24 fps")
    print(f"      任务 ID：{task_id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        task_client.ClientError,
        smoke.SmokeError,
        H3TestError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as error:
        print(f"H3 测试失败：{error}", file=sys.stderr)
        raise SystemExit(2)
