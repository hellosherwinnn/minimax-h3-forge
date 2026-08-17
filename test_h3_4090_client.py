from __future__ import annotations

import importlib.util
import io
import json
import os
import tempfile
import unittest
import urllib.error
import uuid
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).with_name("h3_4090_client.py")
SPEC = importlib.util.spec_from_file_location("h3_4090_client", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
client = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(client)


class FakeResponse:
    def __init__(self, value, status=200):
        self.status = status
        self.data = json.dumps(value).encode("utf-8")

    def getcode(self):
        return self.status

    def read(self, size=-1):
        if size is None or size < 0:
            size = len(self.data)
        result, self.data = self.data[:size], self.data[size:]
        return result

    def close(self):
        return None


class FakeUrlOpen:
    def __init__(self, *actions):
        self.actions = list(actions)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        action = self.actions.pop(0)
        if isinstance(action, BaseException):
            raise action
        return FakeResponse(action)


class TokenAndUrlTests(unittest.TestCase):
    def test_environment_token_is_used_without_echo(self):
        token = "h3ts_" + "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory, "missing.token")
            with mock.patch.dict(os.environ, {client.TOKEN_ENV: token}, clear=True):
                self.assertEqual(token, client.load_token(missing))

    def test_public_plain_http_is_rejected(self):
        with self.assertRaises(ValueError):
            client.validate_server_url("http://8.8.8.8:8190")
        self.assertEqual(
            "http://10.0.0.5:8190",
            client.validate_server_url("http://10.0.0.5:8190"),
        )


class ShareTests(unittest.TestCase):
    def test_default_configuration_matches_the_scoped_z_drive(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            args = client.build_parser().parse_args(["whoami"])
        self.assertEqual("Z:\\", args.share_root)
        self.assertEqual("tasks/user", args.share_prefix)

    def test_path_is_limited_to_authenticated_user(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory, "tasks", "user", "job", "input", "source.mp4")
            actual = client.share_path(
                directory,
                "tasks/user/job/input/source.mp4",
                username="user",
            )
            self.assertEqual(expected, actual)
            for unsafe in (
                "../outside",
                "tasks/other/job/input/source.mp4",
                r"tasks\user\job\input\source.mp4",
            ):
                with self.subTest(unsafe=unsafe), self.assertRaises(client.ProtocolError):
                    client.share_path(directory, unsafe, username="user")

    def test_user_scoped_drive_strips_only_the_exact_owner_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory, "job", "input", "source.mp4")
            actual = client.share_path(
                directory,
                "tasks/user/job/input/source.mp4",
                username="user",
                share_prefix="tasks/user",
            )
            self.assertEqual(expected, actual)
            with self.assertRaises(ValueError):
                client.share_path(
                    directory,
                    "tasks/user/job/input/source.mp4",
                    username="user",
                    share_prefix="tasks/other",
                )
            with self.assertRaises(client.ProtocolError):
                client.share_path(
                    directory,
                    "tasks/user/job/input/source.mp4",
                    share_prefix="tasks/user/job/input/source.mp4",
                )

    def test_input_publish_and_output_versioning_preserve_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"video" * 200)
            remote = root / "share" / "tasks" / "user" / "job" / "input"
            remote.mkdir(parents=True)
            target = remote / "source.mp4"
            client.atomic_publish_input(source, target)
            self.assertEqual(source.read_bytes(), target.read_bytes())

            existing = root / "result.mp4"
            existing.write_bytes(b"old")
            copied = client.atomic_copy_output(target, existing, auto_version=True)
            self.assertEqual(root / "result-2.mp4", copied)
            self.assertEqual(b"old", existing.read_bytes())
            self.assertEqual(source.read_bytes(), copied.read_bytes())
            with self.assertRaises(client.ClientError):
                client.atomic_copy_output(target, existing, auto_version=False)


class ApiTests(unittest.TestCase):
    def new_client(self, transport):
        return client.TaskClient(
            "http://10.0.0.5:8190",
            "h3ts_" + "b" * 40,
            urlopen=transport,
        )

    def test_identity_uses_bearer_header(self):
        transport = FakeUrlOpen(
            {"id": 2, "username": "user", "role": "user", "enabled": True}
        )
        identity = self.new_client(transport).me()
        self.assertEqual("user", identity["username"])
        request = transport.requests[0]
        self.assertEqual("GET", request.get_method())
        self.assertTrue(request.get_header("Authorization").startswith("Bearer h3ts_"))

    def test_lost_create_response_is_recovered_by_get_without_second_post(self):
        task_id = str(uuid.uuid4())
        transport = FakeUrlOpen(
            urllib.error.URLError("response lost"),
            {"id": task_id, "owner": "user", "status": "awaiting_input"},
        )
        api = self.new_client(transport)
        result = api.create(
            task_id,
            task_type="seedvr2_upscale",
            target_slug="demo",
            priority=50,
            params={"scale": 2.0},
            idempotency_key="stable-key",
        )
        self.assertEqual(task_id, result["id"])
        self.assertEqual(["POST", "GET"], [item.get_method() for item in transport.requests])

    def test_http_error_text_never_discloses_token(self):
        secret = "h3ts_" + "s" * 40
        error = urllib.error.HTTPError(
            "http://10.0.0.5:8190/v1/me",
            500,
            "Bearer " + secret,
            {},
            io.BytesIO(json.dumps({"token": secret}).encode("utf-8")),
        )
        api = client.TaskClient(
            "http://10.0.0.5:8190", secret, urlopen=FakeUrlOpen(error)
        )
        with self.assertRaises(client.ClientError) as caught:
            api.me()
        self.assertNotIn(secret, str(caught.exception))

    def test_watch_command_has_safe_positive_poll_defaults(self):
        args = client.build_parser().parse_args(
            ["watch", "00000000-0000-0000-0000-000000000001"]
        )
        self.assertEqual("watch", args.command)
        self.assertGreater(args.poll_interval, 0)
        self.assertGreater(args.wait_timeout, 0)


if __name__ == "__main__":
    unittest.main()
