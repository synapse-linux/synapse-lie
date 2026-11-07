# SPDX-License-Identifier: MIT
"""CPU sentinel/cache-policy checks plus the unchanged WGP ABI/descriptor tests."""
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, Q / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load('ssm_stream_complete_audit', 'ssm-weight-stream-audit.py')
SENTINEL = load('ssm_stream_native_control', 'ssm-weight-stream-sentinel-compose.py')


class WeightPolicy(unittest.TestCase):
    def test_control_restores_only_native_aux_and_cannot_overwrite_candidate(self):
        raw = SENTINEL.candidate.isolation.inputs()
        native, proof = SENTINEL.compose(*raw)
        candidate, _ = SENTINEL.candidate.compose(*raw)
        self.assertEqual(set(native), set(candidate))
        self.assertFalse(proof['linked_into_fixture'])
        for name in native:
            if name != 'ssm-weight-stream-body.inc':
                self.assertEqual(native[name], candidate[name])
        restored = native['ssm-weight-stream-body.inc'].decode()
        for before, after, count in SENTINEL.LOAD_EDITS:
            self.assertEqual(restored.count(after), count)
            restored = restored.replace(after, before)
        self.assertEqual(restored.encode(), candidate['ssm-weight-stream-body.inc'])

    def test_complete_cache_rows_are_discriminating(self):
        # These are deliberately synthetic ISA rows, not a compiled sentinel or
        # candidate. Production calls this parser only after full ELF byte checks.
        rows = ['buffer_load_u16 v4, v0, s[0:3], 0 offen',
                'buffer_load_b128 v[5:8], v0, s[0:3], 0 offen offset:2',
                'buffer_load_b128 v[9:12], v0, s[0:3], 0 offen offset:18']
        objects = {arm: {'projection': {'ISA': dict(full_function_byte_coverage=True,
            instructions={'buffer_load_u16': 1, 'buffer_load_b128': 2})},
            'boundary': {'ISA': dict(code_sha256='synthetic-same-boundary')}}
            for arm in ('native', 'candidate')}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def write(native, candidate):
                for arm, values in [('native', native), ('candidate', candidate)]:
                    (root / (arm + '-projection-ISA.txt')).write_text(
                        '\n'.join('\t' + line for line in values) + '\n')
            candidate = [line + ' slc' for line in rows]
            write(rows, candidate)
            result = AUDIT.cache_policy_check(objects, root)
            self.assertEqual(result['rows']['candidate']['flagged_instructions'], 3)
            self.assertFalse(result['physical_cache_traffic_or_performance_measured'])
            for defect in ['missing_hint', 'GLC', 'DLC', 'extra_hint',
                           'missing_scale', 'unknown_width', 'metadata_count',
                           'unverified_bytes', 'changed_boundary', 'native_hint']:
                bad = copy.deepcopy(objects)
                n, c = list(rows), list(candidate)
                if defect == 'missing_hint': c[1] = rows[1]
                elif defect == 'GLC': c[0] += ' glc'
                elif defect == 'DLC': c[1] += ' dlc'
                elif defect == 'extra_hint': c += ['s_nop 0 // slc']
                elif defect == 'missing_scale': c.pop(0)
                elif defect == 'unknown_width': c[0] = c[0].replace('buffer_load_u16', 'buffer_load_b32')
                elif defect == 'metadata_count': bad['candidate']['projection']['ISA']['instructions']['buffer_load_b128'] = 3
                elif defect == 'unverified_bytes': bad['candidate']['projection']['ISA']['full_function_byte_coverage'] = False
                elif defect == 'changed_boundary': bad['candidate']['boundary']['ISA']['code_sha256'] = 'changed'
                else: n[0] += ' slc'
                write(n, c)
                with self.subTest(defect=defect), self.assertRaises(ValueError):
                    AUDIT.cache_policy_check(bad, root)

    def test_auditor_source_does_not_change_shared_validation(self):
        original = AUDIT.ORIGINAL_AUDITOR
        changed = AUDIT.audit_source(original)
        self.assertIn(b'DenseF16SsmWeightStreamKernelI', changed)
        self.assertNotIn(b'DenseF16SsmEpilogueVectorKernelI', changed)
        self.assertIn(b'cache_policy=policy,passed=True', changed)
        for anchor in [b'DenseF16SsmEpilogueVectorKernelI',
                       b'SsmEpilogueVectorBoundaryKernel',
                       b'    out=dict(passed=True,GPU_used=False,model_inference=False,']:
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                AUDIT.audit_source(original.replace(anchor, b'changed_anchor', 1))


# Preserve the existing three WGP full-metadata/ABI/descriptor tests. Only
# their private import and function-name coordinates change; no oracle copy.
original = (Q / 'test-ssm-epilogue-vector-audit.py').read_bytes()
changed = original.replace(b'ssm-epilogue-vector-audit.py', b'ssm-weight-stream-audit.py')
changed = changed.replace(b'EpilogueVector', b'WeightStream')
if changed.replace(b'ssm-weight-stream-audit.py', b'ssm-epilogue-vector-audit.py').replace(
        b'WeightStream', b'EpilogueVector') != original:
    raise ValueError('Original WGP audit tests are not reversible')
exec(compile(changed, str(Q / 'test-ssm-epilogue-vector-audit.py'), 'exec'), globals())
