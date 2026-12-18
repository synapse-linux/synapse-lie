# SPDX-License-Identifier: MIT
"""Use the existing synthetic row fixture with a hot and a cold reader cache."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from c8_instrument import HERE, instrument, sub


class C8Survey(unittest.TestCase):
    def test_insertion_refuses_drift(self):
        with self.assertRaises(ValueError):
            instrument(b"unreviewed")

    def test_cold_then_all_cached(self):
        root = HERE.parents[3]
        fixture = (HERE.parents[1]/"qwen-mtp-confidence/row_clock/fixture.c").read_text()
        fixture = sub(fixture, "ROWS = 32055", "ROWS = 2051")
        fixture = sub(fixture, "CALLS = 128", "CALLS = 7")
        fixture = sub(fixture, "opts.cache_bytes = 0;", "opts.cache_bytes = 4096 * 320;")
        fixture = sub(fixture, "k == 0 ? PROMPT : 16", "PROMPT")
        with tempfile.TemporaryDirectory() as work:
            p = Path(work)
            (p/"reader.c").write_text(instrument((root/"src/row_reader.c").read_bytes()))
            (p/"fixture.c").write_text(fixture)
            args = ["cc", "-O1", "-std=c17", "-Wall", "-Wextra", "-Werror", "-I", root/"include"]
            if os.environ.get("G01_C8_SANITIZE") == "1":
                args += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
            subprocess.run([*args, "fixture.c", "reader.c", root/"src/weight_decode.c",
                            root/"src/qwen4exp_norm_scale.c", "-pthread", "-lm", "-o", "fixture"],
                           cwd=p, check=True)
            result = subprocess.run([p/"fixture"], cwd=p, check=True, text=True,
                                    stderr=subprocess.PIPE, timeout=30)
        lines = result.stderr.splitlines()
        def records(key):
            return [json.loads(row[len(key):]) for row in lines if row.startswith(key)]
        pages = records("G01_PREFILL_PAGES ")
        rows = records("G01_C8_READ ")
        self.assertEqual(len(pages), 8)
        self.assertEqual(len(rows), 8)
        for i, (s, r) in enumerate(zip(pages, rows)):
            self.assertEqual(s[0], i+1)
            self.assertEqual(s[3], 161)
            self.assertEqual(s[-1], 257)
            self.assertEqual(r[:4], [i+1, 2051, 2051, 2051 if i else 0])
            self.assertEqual(r[4:6], [0, 0] if i else [2051, 2051*320])
            self.assertEqual(r[7], "f"*512+"7" if i else "0"*513)
            self.assertEqual(sum(int(v, 16).bit_count() for v in r[8]), s[4])
