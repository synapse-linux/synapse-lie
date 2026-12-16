# SPDX-License-Identifier: MIT
from pathlib import Path
import tempfile
import unittest

from halo_storage import budget, check_stage, inventory

POLICY = dict(min_free_bytes=4096, max_run_bytes=512, stores=0, ssd_max_bytes=0)


class ColdStage(unittest.TestCase):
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
