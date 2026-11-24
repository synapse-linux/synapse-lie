#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The native-footprint reader must fail on missing or stale actual evidence."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('native_reader',Path(__file__).with_name('review-hc-native-chain.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Reader(unittest.TestCase):
    def test_native_graph_checker_is_the_original_checker(self):
        # Native footprint needs no geometry/argument normalization callback.
        self.assertEqual(m.check.__code__.co_names,('base','check'))
        self.assertEqual(m.check.__defaults__,None)

    def test_missing_actual_evidence_exits_one(self):
        with tempfile.TemporaryDirectory()as directory:
            p=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('review-hc-native-chain.py')),
              directory,'0'*64],capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertIs(json.loads(Path(directory,'independent-review.json').read_text())['passed'],False)

if __name__=='__main__':unittest.main()
