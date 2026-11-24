# SPDX-License-Identifier: MIT
"""Check exact reversible edits, complete entries and fail-closed anchors."""
import importlib.util
from pathlib import Path
import unittest

Q=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('epilogue',Q/'ssm-epilogue-vector-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


class Composition(unittest.TestCase):
    def test_exact_single_axis(self):
        inputs=m.isolation.inputs()
        native, proof=m.compose(*inputs,sentinel=True)
        candidate, changed=m.compose(*inputs)
        key='ssm-epilogue-vector-body.inc'
        self.assertEqual(set(native),set(candidate))
        self.assertEqual({k for k in native if native[k]!=candidate[k]}, {key})
        self.assertEqual(candidate[key].replace(m.AFTER.encode(),m.BEFORE.encode()),native[key])
        self.assertEqual(candidate[key].count(m.AFTER.encode()),1)
        self.assertEqual(proof['reversible_pragma_edits'],0)
        self.assertEqual(changed['reversible_pragma_edits'],1)
        self.assertFalse(changed['normal_default_changed'])

    def test_no_matching_or_duplicate_vector_loop(self):
        raw=m.isolation.inputs()[1]
        for broken in (raw.replace(m.BEFORE.encode(),b'',1),
                       raw+m.BEFORE.encode(),raw.replace(m.BEFORE.encode(),m.AFTER.encode(),1)):
            with self.assertRaises(ValueError):m.change_body(broken)

    def test_complete_entry_and_math(self):
        files,_=m.compose(*m.isolation.inputs())
        entry=files['ssm-epilogue-vector-entry.inc'].decode()
        self.assertEqual(entry.count('hipLaunchKernelGGL('),2)
        self.assertEqual(entry.count('hipGetLastError()'),2)
        self.assertIn('lie_qwen_ssm_lds_layout_plan(',entry)
        body=files['ssm-epilogue-vector-body.inc'].decode()
        self.assertEqual(body.count('__syncthreads()'),m.isolation.inputs()[1].decode().count('__syncthreads()'))
        self.assertEqual(body.count('SsmConv4Value('),m.isolation.inputs()[1].decode().count('SsmConv4Value('))
        for needle in ['const float4 current = src[v];','tok_l >= kOutputTokens - 3',
                       'tok + 3 >= batch','row < channels && tok_l >= 3']:
            self.assertIn(needle,body)

    def test_owning_source_changes_refused(self):
        inputs=list(m.isolation.inputs())
        for i,old,new in [(0,m.isolation.MARKER,'changed'),
                          (2,'DenseF16SsmGrid4FixedKernel(','WrongKernel('),
                          (3,'hipLaunchKernelGGL(','ChangedLaunch(')]:
            broken=inputs[:];broken[i]=broken[i].replace(old.encode(),new.encode(),1)
            with self.assertRaises(ValueError):m.compose(*broken)


if __name__=='__main__':unittest.main()
