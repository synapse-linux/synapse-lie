# SPDX-License-Identifier: MIT
"""Check fixture derivation without weakening any of its original23 cases."""
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('chunk_fixture_composer',HERE/'attention-chunk2048-fixture-compose.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class FixtureComposition(unittest.TestCase):
    def test_reversible(self):
        raw=(HERE/'attention-query-group-gpu.cpp').read_bytes()
        text,edits=m.compose(raw)
        for before,after in reversed(edits):text=text.replace(after,before,1)
        self.assertEqual(text.encode(),raw)
    def test_original_oracle_and_timing_unchanged(self):
        raw=(HERE/'attention-query-group-gpu.cpp').read_bytes();text,_=m.compose(raw)
        original=raw.decode()
        for start,end in [('std::vector<double>oracle(', '\nvoid raw('),
                          ('  if(s.timed){','\n  ++records;')]:
            self.assertEqual(text[text.index(start):text.index(end,text.index(start))],
                             original[original.index(start):original.index(end,original.index(start))])
        self.assertIn('for(uint32_t start:{6144u,129024u})',text)
        self.assertIn('require(v.size()==29',text)
    def test_changed_source_refused(self):
        raw=(HERE/'attention-query-group-gpu.cpp').read_bytes()
        for wrong in (raw+b'\n',raw.replace(b'PairAbs=0',b'PairAbs=0.1')):
            with self.assertRaises(AssertionError):m.compose(wrong)

if __name__=='__main__':unittest.main()
