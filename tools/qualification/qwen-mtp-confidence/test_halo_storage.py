# SPDX-License-Identifier: MIT
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from halo_storage import budget, check_stage, inventory

POLICY = dict(min_free_bytes=4096, max_run_bytes=512, stores=0, ssd_max_bytes=0)


class ColdStage(unittest.TestCase):
    def test_isolated_profiler_scratch_and_release(self):
        policy = dict(POLICY, profiler_scratch_bytes=16)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            (root/"bench").write_bytes(bytes(100))
            private = root/".rocprofv3"
            private.mkdir()
            with self.assertRaises(ValueError):
                check_stage(root, POLICY)
            data = private/"1-2-kernel_trace.dat"
            data.write_bytes(bytes(16))
            with self.assertRaises(ValueError):
                check_stage(root, policy)
            live = check_stage(root, policy, capturing=True)
            self.assertEqual((live["logical_bytes"], live["profiler_bytes"]), (100, 16))
            with self.assertRaises(ValueError):
                check_stage(root, dict(policy, profiler_scratch_bytes=15), capturing=True)
            data.unlink()
            self.assertEqual(check_stage(root, policy)["profiler_bytes"], 0)
            data.symlink_to(root/"bench")
            with self.assertRaises(ValueError):
                check_stage(root, policy, capturing=True)
            data.unlink()
            data.mkdir()
            with self.assertRaises(ValueError):
                check_stage(root, policy, capturing=True)

    def test_profiler_cannot_borrow_space_or_hide_a_cache(self):
        policy = dict(POLICY, profiler_scratch_bytes=16)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            private = root/".rocprofv3"
            private.mkdir()
            (private/"entry.KV").touch()
            with self.assertRaises(ValueError):
                check_stage(root, policy, capturing=True)
            (private/"entry.KV").unlink()
            (private/"trace").write_bytes(bytes(8))
            (root/"result").write_bytes(bytes(512))
            with patch("os.statvfs", return_value=SimpleNamespace(f_bavail=4103, f_frsize=1)):
                with self.assertRaises(ValueError):
                    check_stage(root, policy, capturing=True)
            with self.assertRaises(ValueError):
                check_stage(root, policy, capturing=True, closeout=1)

    def test_profile_reserves_both_budgets_before_creation(self):
        policy = dict(POLICY, profiler_scratch_bytes=16)
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)/"new"
            fs = SimpleNamespace(f_bavail=4623, f_frsize=1)
            with patch("os.statvfs", return_value=fs):
                with self.assertRaises(ValueError):
                    check_stage(root, policy, before=True)
                fs.f_bavail += 1
                self.assertEqual(check_stage(root, policy, before=True)["remaining_bytes"], 512)

    def test_free_reserve_and_closeout_apply_independently(self):
        self.assertEqual(budget(POLICY, 4608), 512)
        self.assertEqual(budget(POLICY, 4097, 511, 1), 1)
        for args in [(4607,), (4095, 512), (4608, 513), (4608, 511, 2), (4608, -1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                budget(POLICY, *args)
        for key in ("stores", "ssd_max_bytes", "min_free_bytes", "max_run_bytes"):
            policy = dict(POLICY)
            policy[key] = int(not policy[key])
            with self.assertRaises(ValueError):
                budget(policy, 4608)

    def test_new_and_existing_stages(self):
        with tempfile.TemporaryDirectory() as parent:
            stage = Path(parent)/"run"
            self.assertEqual(check_stage(stage, POLICY, before=True)["logical_bytes"], 0)
            self.assertFalse(stage.exists())
            stage.mkdir()
            with self.assertRaises(ValueError):
                check_stage(stage, POLICY, before=True)
            (stage/".hidden").write_bytes(b"0123")
            (stage/"bench").write_bytes(bytes(508))
            self.assertEqual(check_stage(stage, POLICY)["remaining_bytes"], 0)
            with self.assertRaises(ValueError):
                check_stage(stage, POLICY, closeout=1)
            with self.assertRaises(ValueError):
                check_stage(stage, dict(POLICY, max_run_bytes=511))

    def test_no_hidden_scratch_or_shared_inodes(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            outside = root/"outside"
            outside.write_text("unchanged")
            for kind in ("tree", "link", "hard", "store"):
                stage = root/kind
                stage.mkdir()
                if kind == "tree":
                    (stage/"work").mkdir()
                elif kind == "link":
                    (stage/"bin").symlink_to(outside)
                elif kind == "hard":
                    (stage/"bin").hardlink_to(outside)
                else:
                    (stage/"entry.kv").touch()
                with self.assertRaises(ValueError):
                    inventory(stage)
            (root/"alias").symlink_to(root/"tree")
            with self.assertRaises(ValueError):
                inventory(root/"alias")
            self.assertEqual(outside.read_text(), "unchanged")
