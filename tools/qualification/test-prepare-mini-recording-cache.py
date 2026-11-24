# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import prepare_mini_recording_cache as cache

PIN = "sha256:" + "a" * 64
IMAGE = "registry:5000/team/task@" + PIN


class RecordingCacheTests(unittest.TestCase):
    def test_binds_digest_to_repository_and_preserves_registry_port(self):
        reply = subprocess.CompletedProcess([], 0, json.dumps([IMAGE]))
        with patch.object(cache.subprocess, "run", return_value=reply) as run:
            self.assertEqual(cache.immutable_image("registry:5000/team/task:original", PIN), IMAGE)
            with self.assertRaises(ValueError):
                cache.immutable_image("registry:5000/team/other:original", PIN)
            with self.assertRaises(ValueError):
                cache.immutable_image("registry:5000/team/task:original", "sha256:short")
            with self.assertRaises(ValueError):
                cache.immutable_image("registry:5000/team/task@sha256:" + "b" * 64, PIN)
            self.assertEqual(run.call_count, 2)

    def test_existing_directory_is_never_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "task.toml").write_text('[environment]\ndocker_image="example:test"\n')
            with patch.object(cache, "immutable_image", return_value=IMAGE), patch.object(cache.subprocess, "run") as run:
                with self.assertRaises(FileExistsError):
                    cache.prepare(root, PIN, root)
                run.assert_not_called()

    def test_receipt_requires_real_package_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "pkg.deb").write_bytes(b"p")
            self.assertEqual(set(cache.inventory(root, "*.deb")), {"pkg.deb"})
            (root / "alias.deb").symlink_to(root / "pkg.deb")
            with self.assertRaises(ValueError):
                cache.inventory(root, "*.deb")

    def test_private_mounts(self):
        paths = cache.mounts(Path("/run/example"))
        self.assertEqual([m["target"] for m in paths], ["/var/lib/apt/lists", cache.ARCHIVES,
                                                        "/etc/apt/apt.conf.d/99lie-recording"])
        self.assertEqual([m.get("read_only") for m in paths], [None, None, True])
        self.assertTrue(all(m["bind"] == {"create_host_path": False} for m in paths))


if __name__ == "__main__":
    unittest.main()
