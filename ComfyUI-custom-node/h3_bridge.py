# h3_bridge.py — H3 双机桥接节点：conditioning / AV latent 落盘互传
# 安装位置：ComfyUI/custom_nodes/h3_bridge.py
import os
import sys
import time
import uuid
from pathlib import Path

import torch

from comfy.nested_tensor import NestedTensor


def atomic_save(obj, path):
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    torch.save(obj, temporary)
    os.replace(temporary, path)


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(item) for item in value)
    return value


class SaveH3Conditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "path": ("STRING", {"default": "/tmp/h3_cond.pt"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "H3/Bridge"
    OUTPUT_NODE = True

    def save(self, conditioning, path):
        atomic_save({"version": 1, "conditioning": to_cpu(conditioning)}, path)
        return ()


class LoadH3Conditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": "/tmp/h3_cond.pt"}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "H3/Bridge"

    @classmethod
    def IS_CHANGED(cls, path):
        try:
            return f"{os.path.getmtime(path)}:{os.path.getsize(path)}"
        except OSError:
            return float("nan")

    def load(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        return (data["conditioning"],)


class SaveH3AVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "path": ("STRING", {"default": "/tmp/h3_latent.pt"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    CATEGORY = "H3/Bridge"
    OUTPUT_NODE = True

    def save(self, latent, path):
        samples = latent["samples"]
        if not isinstance(samples, NestedTensor):
            raise TypeError("Expected H3 NestedTensor latent")
        tensors = samples.tensors
        if len(tensors) != 2:
            raise ValueError("Expected video + audio latent pair")
        extra = {
            key: to_cpu(value)
            for key, value in latent.items()
            if key != "samples"
        }
        atomic_save(
            {
                "version": 1,
                "video": tensors[0].detach().cpu(),
                "audio": tensors[1].detach().cpu(),
                "extra": extra,
            },
            path,
        )
        return ()


class LoadH3AVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": "/tmp/h3_latent.pt"}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "H3/Bridge"

    @classmethod
    def IS_CHANGED(cls, path):
        try:
            return f"{os.path.getmtime(path)}:{os.path.getsize(path)}"
        except OSError:
            return float("nan")

    def load(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        latent = {"samples": NestedTensor((data["video"], data["audio"]))}
        latent.update(data.get("extra", {}))
        return (latent,)


class H3Remote4090DiT:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "project_dir": (
                    "STRING",
                    {"default": ""},
                ),
                "server_url": ("STRING", {"default": "http://127.0.0.1:8190"}),
                "share_root": ("STRING", {"default": "Z:\\"}),
                "token_file": (
                    "STRING",
                    {"default": ".h3-task-service.token"},
                ),
                "width": ("INT", {"default": 512, "min": 64, "max": 4096}),
                "height": ("INT", {"default": 288, "min": 64, "max": 4096}),
                "frames": ("INT", {"default": 362, "min": 1, "max": 4096}),
                "steps": ("INT", {"default": 10, "min": 1, "max": 100}),
                "seed": (
                    "INT",
                    {"default": 20260810, "min": 0, "max": 9223372036854775807},
                ),
                "model_variant": (["ref2va", "fl2va"], {"default": "ref2va"}),
                "priority": ("INT", {"default": 50, "min": 0, "max": 80}),
                "timeout_seconds": ("INT", {"default": 3600, "min": 60, "max": 86400}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "H3/Bridge"

    def run(
        self,
        conditioning,
        project_dir,
        server_url,
        share_root,
        token_file,
        width,
        height,
        frames,
        steps,
        seed,
        model_variant,
        priority,
        timeout_seconds,
    ):
        project_path = str(Path(project_dir).expanduser().resolve())
        if project_path not in sys.path:
            sys.path.insert(0, project_path)

        import ajie_4090_smoke as smoke
        import h3_4090_client as task_client

        actual_share, share_prefix = smoke.mapped_unc(share_root)
        token = task_client.load_token(Path(token_file))
        api = task_client.TaskClient(server_url, token)
        identity = api.me()
        username = str(identity["username"])
        task_id = str(uuid.uuid4())
        task = api.create(
            task_id,
            task_type="h3_dit",
            target_slug="comfyui-h3-single-workflow",
            priority=priority,
            params={
                "width": width,
                "height": height,
                "frames": frames,
                "steps": steps,
                "seed": seed,
                "model_variant": model_variant,
            },
            idempotency_key=f"comfyui-h3-single-{task_id}",
        )
        input_path, output_path = task_client.verified_task_paths(
            task,
            username=username,
            share_root=share_root,
            share_prefix=share_prefix,
        )
        atomic_save({"version": 1, "conditioning": to_cpu(conditioning)}, input_path)
        api.commit(task_id)
        remote = api.wait(task_id, timeout=float(timeout_seconds), poll_interval=2.0)
        if task_client.task_status(remote) != "succeeded":
            raise RuntimeError(f"Remote H3 task did not succeed: {task_client.task_status(remote)}")
        _, output_path = task_client.verified_task_paths(
            remote,
            username=username,
            share_root=share_root,
            share_prefix=share_prefix,
        )
        started = time.monotonic()
        while not os.path.exists(output_path):
            if time.monotonic() - started > 60:
                raise TimeoutError(f"Remote latent was not visible on share: {output_path}")
            time.sleep(0.5)
        data = torch.load(output_path, map_location="cpu", weights_only=True)
        latent = {"samples": NestedTensor((data["video"], data["audio"]))}
        latent.update(data.get("extra", {}))
        return (latent,)


NODE_CLASS_MAPPINGS = {
    "SaveH3Conditioning": SaveH3Conditioning,
    "LoadH3Conditioning": LoadH3Conditioning,
    "SaveH3AVLatent": SaveH3AVLatent,
    "LoadH3AVLatent": LoadH3AVLatent,
    "H3Remote4090DiT": H3Remote4090DiT,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveH3Conditioning": "Save H3 Conditioning",
    "LoadH3Conditioning": "Load H3 Conditioning",
    "SaveH3AVLatent": "Save H3 AV Latent",
    "LoadH3AVLatent": "Load H3 AV Latent",
    "H3Remote4090DiT": "H3 Remote 4090 DiT",
}
