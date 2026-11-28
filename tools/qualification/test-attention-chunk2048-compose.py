# SPDX-License-Identifier: MIT
"""Reversible composition and explicit private scope; no GPU qualification."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('chunk2048_composer',HERE/'attention-chunk2048-compose.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class Composition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared=(HERE.parents[1]/'kernels/hip/qwen_flash/attention_wmma.hpp').read_bytes()
        cls.parent=module.qualified_sparse_source(cls.shared)
    def test_exact_reversible_body(self):
        text,edits=module.compose(self.shared)
        for before,after in reversed(edits):
            self.assertEqual(text.count(after),1)
            text=text.replace(after,before,1)
        self.assertEqual(text.encode(),self.parent)
    def test_only_parameter_aliases_and_name_change(self):
        text,edits=module.compose(self.parent)
        self.assertEqual(len(edits),2)
        self.assertIn('constexpr std::uint32_t n_tokens = 2048;',text)
        self.assertIn('constexpr std::uint32_t first_query_group = 0;',text)
        self.assertEqual(text[text.index('  // The launcher accepts'):],
                         self.parent.decode()[self.parent.decode().index('  // The launcher accepts'):])
    def test_changed_parent_refused(self):
        for raw in (self.parent+b'\n',self.parent.replace(b'kHeadDim = kWmmaHeadDim',b'kHeadDim = 128'),self.parent[:-1]):
            with self.assertRaises(AssertionError):module.compose(raw)
    def test_no_normal_source_or_default_edit(self):
        self.assertEqual(hashlib.sha256(self.parent).hexdigest(),module.PARENT_SHA256)
        self.assertNotIn('WmmaTaggedChunk2048Kernel',self.parent.decode())

if __name__=='__main__':unittest.main()
