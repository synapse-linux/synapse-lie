# SPDX-License-Identifier: MIT
"""Synthetic CSV and command checks. No device use or performance claims."""
import copy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import c8_selector_trace as trace


class SelectorTraceTest(unittest.TestCase):
    def test_exact_symbols_and_geometry(self):
        def read(root, records):
            path = root / "trace.csv"
            with path.open("w", newline="") as file:
                w = csv.writer(file)
                w.writerow(["Dispatch_Id", "Kernel_Name", "Grid_Size_X", "Grid_Size_Y",
                            "Grid_Size_Z", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"])
                for idx, symbol, size in records:
                    w.writerow([idx, symbol, 256, 1, 1, 64, 1, size])
            return trace.signatures(path)
        with TemporaryDirectory() as work:
            folder = Path(work)
            data = [(1, "void a::First<int>()", 1), (2, "void a::Second()", 1)]
            a = read(folder, data)
            self.assertEqual(trace.compare(a, read(folder, reversed(data)))["unchanged"], 2)
            for changed in ((1, "void a::First<float>()", 1), (1, "void b::First<int>()", 1),
                            (1, "void a::First<int>()", 2)):
                b = read(folder, [changed, data[1]])
                self.assertEqual(trace.compare(a, b)["changed"], {"First to First": 1})
            with self.assertRaises(ValueError):
                read(folder, [data[1], data[1]])
            with self.assertRaises(ValueError):
                trace.compare(a, a[:1])
            with self.assertRaises(ValueError):
                trace.compare(a, list(reversed(a)))

    def test_same_mode_is_not_same_trial(self):
        asset = dict(path="/old/bench", identity=dict(build_id="prior"))
        candidate = dict(path="/new/bench", identity=dict(build_id="4e70ddd519a8ef7e0aa578cba84edce3c7175385"))
        controls = dict.fromkeys(("model_assets", "tokens_sha256", "boot_id", "proof", "expected",
                                  "storage", "cpu_limit_mc", "minimum_available_memory_bytes"), 1)
        preflight = dict(name="preflight-bench")
        before = dict(controls, label="old", assets=dict(bench=asset), work=[preflight])
        after = dict(controls, label="new", assets=dict(bench=candidate), orders=[0, 3], work=[preflight])
        for setting, key in enumerate(trace.KEYS):
            flags = dict.fromkeys(trace.control.FLAGS, str(setting))
            before["work"].append(dict(name=key, env=flags, argv=["/old/bench", "--mtp"]))
            after["work"].append(dict(name=key, env=flags, argv=["/opt/rocm/bin/rocprofv3", "--kernel-trace",
                "--output-format", "csv", "--output-file", key, "--output-directory", "/new",
                "--", "/new/bench", "--mtp"]))
        trace.controls(before, after, candidate)
        for k in trace.control.FLAGS:
            wrong = copy.deepcopy(before)
            wrong["work"][2]["env"][k] = "0"
            with self.assertRaises(ValueError):
                trace.controls(wrong, after, candidate)
        for malformed in (after["work"][::-1], after["work"][:-1], after["work"][:2]*2):
            with self.assertRaises(ValueError):
                trace.controls(before, dict(after, work=malformed), candidate)
