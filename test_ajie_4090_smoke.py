from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
if str(DIRECTORY) not in sys.path:
    sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location(
    "ajie_4090_smoke", DIRECTORY / "ajie_4090_smoke.py"
)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


class MappingTests(unittest.TestCase):
    def test_accepts_the_dedicated_share_root(self):
        self.assertEqual(
            (smoke.EXPECTED_ROOT_SHARE, None),
            smoke.validate_expected_share(smoke.EXPECTED_ROOT_SHARE),
        )

    def test_accepts_the_working_user_scoped_share(self):
        self.assertEqual(
            (smoke.EXPECTED_SCOPED_SHARE, smoke.SCOPED_SHARE_PREFIX),
            smoke.validate_expected_share(smoke.EXPECTED_SCOPED_SHARE),
        )
        with self.assertRaises(smoke.SmokeError):
            smoke.validate_expected_share(r"\\server\other-share")


class IdentityTests(unittest.TestCase):
    def test_requires_enabled_user(self):
        smoke.validate_identity(
            {"username": smoke.EXPECTED_API_USER, "role": "user", "enabled": True}
        )
        for identity in (
            {"username": "windows", "role": "user", "enabled": True},
            {"username": smoke.EXPECTED_API_USER, "role": "user", "enabled": False},
            {"username": smoke.EXPECTED_API_USER, "role": "admin", "enabled": True},
        ):
            with self.subTest(identity=identity), self.assertRaises(smoke.SmokeError):
                smoke.validate_identity(identity)

    def test_requires_h3_task_type(self):
        smoke.validate_h3_task_types({"items": [{"id": "h3_dit"}]})
        with self.assertRaises(smoke.SmokeError):
            smoke.validate_h3_task_types(
                {"items": [{"id": "seedvr2_upscale"}]}
            )


class SmbProbeTests(unittest.TestCase):
    def test_probe_writes_reads_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            task_root = Path(directory, "tasks", smoke.EXPECTED_API_USER)
            task_root.mkdir(parents=True)
            self.assertEqual(task_root, smoke.probe_smb(directory, share_prefix=None))
            self.assertEqual([], list(task_root.iterdir()))

    def test_probe_supports_a_drive_mapped_directly_to_user_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            task_root = Path(directory)
            self.assertEqual(
                task_root,
                smoke.probe_smb(
                    directory,
                    share_prefix=smoke.SCOPED_SHARE_PREFIX,
                ),
            )
            self.assertEqual([], list(task_root.iterdir()))


if __name__ == "__main__":
    unittest.main()
