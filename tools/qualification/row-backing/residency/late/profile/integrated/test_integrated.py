# SPDX-License-Identifier: MIT
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comparison import compare, difference
import integrated_review as review
import native_stage as storage


class Routes(unittest.TestCase):
    def test_separate_admission(self):
        runs = {}
        for arm in review.CROSS:
            runs["probe-"+arm] = dict(output_sha256="same")
            for order in ("a", "b"):
                row = dict(output_sha256="same", calls=128, accepted=0, drafted=0, pp_ns=10, tg_ns=10)
                if arm == "ar-trial":
                    row.update(pp_ns=8, tg_ns=11)
                if arm == "mtp-trial":
                    row.update(pp_ns=12, tg_ns=9)
                runs[f"walk-{arm}-{order}"] = row
        out = compare(runs, {k: [1]*128 for k in runs}, 0)
        for mode, faster, slower in (("ar", "pp", "tg"), ("mtp", "tg", "pp")):
            phases = out["trial_vs_base"][mode]
            self.assertTrue(phases[faster]["faster_in_both"])
            self.assertFalse(phases[slower]["faster_in_both"])

    def test_after_stop(self):
        left = [1, 2, 0] + [4]*125
        right = [1, 2, 0] + [5]*125
        result = difference(left, right, 0)
        self.assertEqual(result["first_difference_zero_based"], 3)
        self.assertTrue(result["same_visible_prefix"])
        right[1] = 3
        self.assertFalse(difference(left, right, 0)["same_visible_prefix"])

    def test_probe_scope(self):
        rows = [[2048*(i+1), 1, 2048*i, 2048, 262273, 1, 1, 36, 47, 96, 0, 0, 0]
                for i in range(5)]
        logs = ["G01_PREFILL "+json.dumps(row) for row in rows]
        self.assertEqual(review.counters(logs, "trial"), rows)
        for lines in (logs[:-1], list(reversed(logs)), logs+["G01_OUTSIDE_PREFILL"]):
            with self.assertRaises(ValueError):
                review.counters(lines, "trial")
        with self.assertRaises(ValueError):
            review.counters(logs, "base")

    def test_opposite_orders_and_single_override(self):
        plan = review.commands(Path("/example/run"), "model")
        self.assertEqual([s["name"] for s in plan if s["name"].startswith("preflight")],
                         ["preflight-probe", "preflight-bench"])
        for mode, order in (("ar", ["base", "trial", "trial", "base"]),
                            ("mtp", ["trial", "base", "base", "trial"])):
            steps = [s for s in plan if s["name"].startswith("walk-"+mode)]
            self.assertEqual([s["name"].split("-")[2] for s in steps], order)
            for s, arm in zip(steps, order):
                self.assertEqual(s["env"], {review.SWITCH: "1"} if arm == "trial" else {})
                self.assertEqual("--mtp" in s["argv"], mode == "mtp")
                self.assertEqual(s["argv"][0], "/example/run/bench")
        for s in plan:
            if "--chat-file" in s["argv"]:
                self.assertNotIn("--ignore-eos", s["argv"])

    def test_native_stage(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            clients = {"bench": b"timed", "probe": b"observer"}
            assets = {}
            for key, blob in clients.items():
                assets[key] = dict(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
            plan = dict(assets=assets, retention=storage.policy())
            with patch.object(storage, "check_stage", return_value={"remaining_bytes": 1 << 20}):
                (root/"probe").write_bytes(clients["probe"])
                (root/"bench").write_bytes(b"other")
                with self.assertRaises(ValueError):
                    storage.turn_over(root, plan, clients)
                self.assertEqual((root/"bench").read_bytes(), b"other")
                (root/"bench").unlink()
                with self.assertRaises(ValueError):
                    storage.turn_over(root, plan, dict(clients, probe=b"tampered"))
                h = storage.turn_over(root, plan, clients)
                self.assertFalse((root/"probe").exists())
                self.assertEqual(review.digest(root/"probe.gz"), h)
                self.assertEqual(gzip.decompress((root/"probe.gz").read_bytes()), clients["probe"])
                self.assertEqual((root/"bench").read_bytes(), clients["bench"])

    def test_receipt_limits(self):
        files = dict.fromkeys(storage.KEEP, 0)
        for k, size in (("bench", storage.ACTIVE+1), ("admission.json", storage.RETAINED+1),
                        ("../a", 0), ("extra", -1)):
            with self.assertRaises(ValueError):
                storage.export_sizes({**files, k: size})
        with self.assertRaises(ValueError):
            storage.export_sizes({})


if __name__ == "__main__":
    unittest.main()
