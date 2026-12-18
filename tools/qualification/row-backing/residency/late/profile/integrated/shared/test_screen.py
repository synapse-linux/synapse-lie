# SPDX-License-Identifier: MIT
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import device
import screen


class Screen(unittest.TestCase):
    def test_instruction_and_metadata_changes_are_detected(self):
        def table(text=b"code", notes=b"metadata", cuid=b"a1"):
            return {k: (1, 2, 0, len(v), v) for k, v in {
                ".dynstr": b"__hip_cuid_" + cuid + b"\0",
                ".dynsym": bytes(24), ".dynamic": bytes(16),
                ".text": text, ".note": notes}.items()}

        with patch.object(device, "objects", side_effect=lambda obj: iter([obj]*47)), \
                patch.object(device, "sections") as sections:
            resolver = {b"old": table(), b"new": table(cuid=b"a2")}
            sections.side_effect = resolver.__getitem__
            self.assertEqual(len(device.compare_device(b"old", b"new")), 47)
            for changed in (table(text=b"Code"), table(notes=b"Metadata")):
                resolver[b"new"] = changed
                with self.assertRaises(ValueError):
                    device.compare_device(b"old", b"new")

    def test_independent_dispatch(self):
        from shared_result import dispatch

        rows = {}
        for arm, panel, hc in zip(screen.CROSS, (36, 0, 36, 0, 36), (47, 0, 0, 47, 47), strict=True):
            prefix = [[0]*7 + [36, 47, 96, 0, 0, 0] for _ in range(4)]
            rows["probe-" + arm] = dict(dispatch=prefix + [[0]*7 + [panel, hc, 96, 0, 0, 0]])
        self.assertTrue(dispatch(rows)["fifth_match"])
        rows["probe-mtp-hc"]["dispatch"][4][7] = 36
        self.assertFalse(dispatch(rows)["fifth_match"])
        self.assertTrue(dispatch(rows)["first_four_match"])
        rows["probe-ar-ref"]["dispatch"][0][8] = 0
        self.assertFalse(dispatch(rows)["first_four_match"])

    def test_isolated_prefill(self):
        review = screen.load(screen.reviewer)
        steps = review.commands(Path("/scratch"), "Q4")
        self.assertEqual(len(steps), 23)
        self.assertEqual([x["name"] for x in steps if x["name"].startswith("preflight")],
                         ["preflight-probe", "preflight-bench"])
        walked = []
        for step in steps:
            kind, mode, *rest = step["name"].split("-")
            if kind == "preflight":
                self.assertEqual(set(step["env"].values()), {"-1"})
                continue
            arm = rest[0]
            self.assertEqual("--mtp" in step["argv"], mode == "mtp")
            self.assertEqual(step["env"][review.SWITCH], "1")
            self.assertEqual(step["env"].get(screen.SHARE, "0"), str(int(arm in ("hc", "panel", "both"))))
            self.assertEqual(step["env"].get(screen.HC, "1"), str(int(arm != "panel")))
            self.assertEqual(step["env"].get(screen.PANEL, "1"), str(int(arm != "hc")))
            if kind == "walk":
                walked.append(mode+"-"+arm)
        self.assertEqual(walked, [*screen.CROSS, *reversed(screen.CROSS)])

    def test_closure(self):
        data = json.dumps(dict(label="x", scans=[], phases={}, artifact_hashes={"log": "h"})).encode()
        receipt = dict(label="x", details_sha256=hashlib.sha256(data).hexdigest())
        self.assertEqual(screen.bind_details(receipt, data)["artifact_hashes"], {"log": "h"})
        with self.assertRaises(ValueError):
            screen.bind_details(receipt, data + b" ")
        with self.assertRaises(ValueError):
            screen.bind_details(dict(receipt, label="y"), data)

    def test_retention(self):
        ws = screen.load(screen.stage)
        sizes = dict.fromkeys(ws.KEEP, 1024)
        self.assertEqual(ws.export_sizes(sizes), (3072, 3072))
        with self.assertRaises(ValueError):
            ws.export_sizes(dict(sizes, **{"release.json": 1025}))

    def test_prefill_evidence_survives_changed_decode(self):
        from shared_result import contrasts

        rows, outputs = {}, {}
        for arm in screen.CROSS:
            changed = arm == "mtp-panel"
            for name in ("probe-"+arm, "walk-"+arm+"-a", "walk-"+arm+"-b"):
                outputs[name] = [int(changed)] * 128
                rows[name] = dict(input_sha256="same", output_sha256=str(changed),
                                  calls=76 if changed else 71, drafted=76, accepted=52 if changed else 57,
                                  pp_ns=8 if changed else 10, tg_ns=12 if changed else 10)
        pairs = contrasts(rows, outputs, 99)["vs_wide"]
        effect = pairs["mtp-panel"]
        self.assertTrue(effect["pp"]["faster_in_both"])
        self.assertTrue(effect["pp"]["same_prompt"])
        self.assertFalse(effect["tg"]["faster_in_both"])
        self.assertFalse(effect["tg"]["common_output"])
        self.assertFalse(effect["tg"]["same_call_and_draft_counts"])
        self.assertTrue(pairs["mtp-both"]["tg"]["common_output"])
        self.assertTrue(pairs["mtp-both"]["tg"]["same_call_and_draft_counts"])


if __name__ == "__main__":
    unittest.main()
