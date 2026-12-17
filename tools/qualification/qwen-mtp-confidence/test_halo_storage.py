# SPDX-License-Identifier: MIT
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from halo_storage import G01_RECEIPTS, budget, check_stage, inventory, profiler_prefix

POLICY = dict(min_free_bytes=4096, max_run_bytes=512, stores=0, ssd_max_bytes=0)


class ColdStage(unittest.TestCase):
    @patch("halo_storage.G01_RESERVE_BYTES", 4096)
    @patch("halo_storage.G01_SEALED_BYTES", 100)
    @patch("halo_storage.G01_LIMIT_BYTES", 100)
    @patch("halo_storage.G01_LEDGER_BYTES", 2048)
    def test_receipt_only_inventory_is_fixed_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            (root/"g01-original").write_bytes(bytes(100))
            stage = root/"g01-fresh"
            policy = dict(POLICY, archived_receipts={}, reconciled_bytes=100,
                          campaign_limit_bytes=2148, keep=list(G01_RECEIPTS), retained_bytes=512)
            with self.assertRaisesRegex(ValueError, "campaign limit"):
                check_stage(stage, POLICY, before=True)
            self.assertEqual(check_stage(stage, policy, before=True)["campaign_headroom_bytes"], 1536)
            last = root/"g01-released"
            last.mkdir()
            for name in G01_RECEIPTS:
                (last/name).write_bytes(bytes(256))
            policy["reconciled_bytes"] += 768
            with self.assertRaisesRegex(ValueError, "unreconciled"):
                check_stage(stage, policy, before=True)
            policy["archived_receipts"][last.name] = dict.fromkeys(
                G01_RECEIPTS, hashlib.sha256(bytes(256)).hexdigest())
            self.assertEqual(check_stage(stage, policy, before=True)["campaign_headroom_bytes"], 768)
            for change in (dict(keep=["bench"]), dict(profiler_scratch_bytes=1),
                           dict(max_run_bytes=1281, retained_bytes=1281),
                           dict(campaign_limit_bytes=2149), dict(max_run_bytes=5120)):
                with self.assertRaises(ValueError):
                    check_stage(stage, dict(policy, **change), before=True)
            (last/"extra").touch()
            with self.assertRaisesRegex(ValueError, "unexpected receipt"):
                check_stage(stage, policy, before=True)
            (last/"extra").unlink()
            (last/G01_RECEIPTS[0]).write_bytes(b"x"*256)
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                check_stage(stage, policy, before=True)
            self.assertFalse(stage.exists())

    def test_campaign_cannot_relax_disk_policy(self):
        bounds = dict(POLICY, min_free_bytes=300 << 30, max_run_bytes=80 << 20,
                      profiler_scratch_bytes=8 << 20)
        with tempfile.TemporaryDirectory() as parent:
            stage = Path(parent)/"g01-test"
            for before in (True, False):
                if not before:
                    stage.mkdir()
                for key, delta in (("min_free_bytes", -1), ("max_run_bytes", 1),
                                   ("profiler_scratch_bytes", 1)):
                    with self.subTest(key=key, before=before), self.assertRaisesRegex(ValueError, "G01"):
                        check_stage(stage, {**bounds, key: bounds[key]+delta}, before=before)
                self.assertEqual(stage.exists(), not before)

    def test_campaign_budget_exact_fit_and_tighter_plan(self):
        policy = dict(POLICY, min_free_bytes=300 << 30, max_run_bytes=80 << 20,
                      profiler_scratch_bytes=8 << 20)
        with tempfile.TemporaryDirectory() as parent:
            stage = Path(parent)/"g01-test"
            volume = SimpleNamespace(f_frsize=1, f_bavail=(300 << 30)+(88 << 20))
            with patch("halo_storage.os.statvfs", return_value=volume):
                self.assertEqual(check_stage(stage, policy, before=True)["remaining_bytes"], 80 << 20)
                volume.f_bavail -= 1
                with self.assertRaisesRegex(ValueError, "below reserve"):
                    check_stage(stage, policy, before=True)
                tighter = dict(policy, min_free_bytes=(300 << 30)+1, max_run_bytes=79 << 20)
                self.assertEqual(check_stage(stage, tighter, before=True)["remaining_bytes"], 79 << 20)
            self.assertFalse(stage.exists())

    @patch("halo_storage.G01_RESERVE_BYTES", 4096)
    @patch("halo_storage.G01_LIMIT_BYTES", 800)
    def test_campaign_reserves_whole_next_window_and_scratch(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            stage = root/"g01-next"
            previous = root/"g01-old"
            previous.mkdir()
            (previous/"bench").write_bytes(bytes(128))
            partial = root/"g01-aborted"/".rocprofv3"
            partial.mkdir(parents=True)
            (partial/"data").write_bytes(bytes(144))
            (root/"unrelated").write_bytes(bytes(1024))
            policy = dict(POLICY, profiler_scratch_bytes=16)
            snap = check_stage(stage, policy, before=True, closeout=64)
            self.assertEqual(snap["campaign_bytes"], 272)
            self.assertEqual(snap["campaign_headroom_bytes"], 0)
            self.assertEqual(snap["campaign_limit_bytes"], 800)
            (partial/"extra").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "campaign limit"):
                check_stage(stage, policy, before=True)
            self.assertFalse(stage.exists())
            self.assertEqual((partial/"extra").read_bytes(), b"x")

    @patch("halo_storage.G01_RESERVE_BYTES", 4096)
    def test_campaign_rejects_links_and_never_rescans_during_work(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            stage = root/"g01-next"
            previous = root/"g01-old"
            previous.mkdir()
            (previous/"link").symlink_to(root)
            with self.assertRaisesRegex(ValueError, "unexpected G01"):
                check_stage(stage, POLICY, before=True)
            self.assertNotIn("campaign_bytes", check_stage(root/"other", POLICY, before=True))
            stage.mkdir()
            with patch("halo_storage.campaign_inventory", side_effect=AssertionError):
                self.assertEqual(check_stage(stage, POLICY)["logical_bytes"], 0)

    def test_limit_protects_both_outputs_and_closeout(self):
        stage = dict(profiler_limit_bytes=32, remaining_bytes=22, closeout_bytes=6, profiler_bytes=0)
        self.assertIn("--fsize=16:16", profiler_prefix(stage))
        self.assertIn("--fsize=32:32", profiler_prefix(dict(stage, remaining_bytes=100)))
        for change in (dict(profiler_bytes=1), dict(profiler_limit_bytes=0), dict(remaining_bytes=6)):
            with self.assertRaises(ValueError):
                profiler_prefix(dict(stage, **change))

    @unittest.skipUnless(hasattr(os, "memfd_create") and Path("/usr/bin/prlimit").is_file(),
                         "requires Linux memfd and prlimit")
    def test_rapid_single_write_cannot_pass_limit(self):
        args = profiler_prefix(dict(profiler_limit_bytes=4096, remaining_bytes=8192,
                                    closeout_bytes=1024, profiler_bytes=0))
        probe = """
import errno, os, resource, signal
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
assert resource.getrlimit(resource.RLIMIT_FSIZE) == (4096, 4096)
fd = os.memfd_create("hc-storage-limit")
assert os.write(fd, bytes(8192)) == 4096
try:
    os.write(fd, b'x')
except OSError as err:
    assert err.errno == errno.EFBIG
else:
    raise AssertionError("file grew beyond the allowance")
assert os.fstat(fd).st_size == 4096
os.close(fd)
"""
        subprocess.run([*args, sys.executable, "-IB", "-c", probe], check=True, timeout=10)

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
