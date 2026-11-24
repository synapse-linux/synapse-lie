#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic HOST wire/case controls; no model or GPU provenance is claimed."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.umask(0o077)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/qualification'))
import sampling_trace_witness as physical
from qwen_actual_frontier.initial import compare_initial, read_initial_rows

FIXTURE = Path(sys.argv.pop(1)).resolve()
SERVER_SHA = 'a' * 64  # Synthetic claim, deliberately NOT an executable proof.


def encoded(value):
    return (json.dumps(value, separators=(',', ':')) + '\n').encode()


def save(path, value):
    path.write_bytes(value if isinstance(value, bytes) else encoded(value))
    path.chmod(0o600)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class InitialTargetData(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='lie-initial-HOST-')
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def capsule(self, name, jobs=1, mode=0):
        root = self.root / name
        root.mkdir(mode=0o700)
        q = subprocess.run([str(FIXTURE), str(root), str(jobs), str(mode)], capture_output=True, timeout=20)
        self.assertEqual(q.returncode, 0, 'Synthetic C17 full-wire fixture failed')
        stats = json.loads(q.stdout)
        self.assertEqual(stats['classification'], 'HOST-FIXTURE-NOT-INFERENCE')
        save(root / 'server.log', f"Sampling trace: events={stats['events']} decisions={stats['decisions']} complete=yes final_io=ok\n".encode())
        save(root / 'server-exit.json', dict(schema='synapse-lie.sampling-capture-server-exit.v1',
            actual_exit_code=0, server_sha256=SERVER_SHA, trace_sha256=digest(root / 'sampling.trace')))
        entries, expected = [], {}
        for job in range(1, jobs + 1):
            prime = jobs == 3 and job == 1
            count = 8036 if prime else 9911
            prompt = [7] * count
            prompt[8035] = 50 if prime else 51
            label = 'prime' if prime else 'repeat' if jobs == 3 and job == 3 else 'target'
            cached = 0 if jobs == 1 or prime else 6144 if job == 2 else 9911
            body = dict(model='HOST-FIXTURE', messages=[dict(role='user', content='Synthetic input ' + ('prime' if prime else 'target'))],
                        max_tokens=1, seed=42)
            names = {kind: f'{job}.{kind}.json' for kind in ['witness', 'prompt', 'output', 'request']}
            save(root / names['request'], body)
            save(root / names['prompt'], prompt)
            save(root / names['output'], [2])
            save(root / names['witness'], dict(schema='synapse-lie.request-witness.v1', job_id=job,
                retired=True, physical_ids_complete=True, prompt_tokens=count, output_tokens=1,
                output_token_limit=1, reasoning_tokens=1, forced_reasoning_tokens=0, finish=2,
                terminal_token=None, cached_tokens=cached, live_cached_tokens=0,
                prefill_tokens=count-cached, prefill_calls=(count-cached+2047)//2048))
            entries.append({kind: dict(file=filename, sha256=digest(root / filename)) for kind, filename in names.items()})
            expected[job] = dict(label=label, prompt=prompt, request_sha256=digest(root / names['request']), cached_tokens=cached)
        manifest = dict(schema='synapse-lie.sampling-physical-binding.v1',
            trace=dict(file='sampling.trace', sha256=digest(root / 'sampling.trace')),
            server_log=dict(file='server.log', sha256=digest(root / 'server.log')),
            server_exit=dict(file='server-exit.json', sha256=digest(root / 'server-exit.json')), jobs=entries)
        save(root / 'binding.json', manifest)
        return root, expected

    def read(self, root, expected, breakers=None):
        if breakers is None:
            breakers = [(17, b''), (18, b''), (19, b'')]
        return read_initial_rows(root / 'binding.json', expected, server_sha256=SERVER_SHA,
                                 compiled_breakers=breakers)

    def test_compiled_records_can_exceed_configured_string_count(self):
        root, expected = self.capsule('expanded-breakers', 1, 9)
        rows = self.read(root, expected, [(17, b''), (18, b''), (19, b''), (20, b''), (21, b'')])
        self.assertEqual(rows.public_summary()['initial_rows'], 1)

    def test_same_count_different_breaker_is_refused(self):
        root, expected = self.capsule('wrong-breaker')
        with self.assertRaisesRegex(RuntimeError, 'initial_compiled_breakers_mismatch'):
            self.read(root, expected, [(17, b''), (18, b''), (20, b'')])

    def test_breaker_order_and_tail_are_bound(self):
        root, expected = self.capsule('wrong-breaker-order')
        for breakers in [[(18, b''), (17, b''), (19, b'')],
                         [(17, b'\x01\x00\x00\x00'), (18, b''), (19, b'')]]:
            with self.assertRaisesRegex(RuntimeError, 'initial_compiled_breakers_mismatch'):
                self.read(root, expected, breakers)

    def test_invalid_breaker_contract_is_refused(self):
        root, expected = self.capsule('invalid-breaker')
        for breakers in [[], [(248320, b'')], [(17, b'x')], [(17, b'\xff'*4)], [(17, b'\0'*84)]]:
            with self.assertRaisesRegex(RuntimeError, 'initial_expected_breakers_invalid'):
                self.read(root, expected, breakers)

    def reseal(self, root, filename):
        path = root / 'binding.json'
        m = json.loads(path.read_bytes())
        for ref in [m['trace'], m['server_log'], m['server_exit'], *[ref for row in m['jobs'] for ref in row.values()]]:
            if ref['file'] == filename:
                ref['sha256'] = digest(root / filename)
        save(path, m)

    def test_exact_rows_remain_data_not_inference(self):
        cold, c = self.capsule('cold')
        hot, h = self.capsule('hot', 3)
        left, right = self.read(cold, c), self.read(hot, h)
        result = compare_initial(left, 1, right, 2)
        self.assertTrue(result['raw_row_bit_equal'])
        self.assertTrue(result['chosen_token_equal'])
        self.assertFalse(result['source_GPU_or_final_inventory_authenticated'])
        self.assertFalse(result['quality_fix_claimed'])
        self.assertNotIn('logits', repr(left))
        self.assertEqual(left.public_summary()['initial_rows'], 1)

    def test_changed_row_is_reported_without_quality_veto(self):
        cold, c = self.capsule('cold')
        hot, h = self.capsule('hot', 3, 1)
        result = compare_initial(self.read(cold, c), 1, self.read(hot, h), 2)
        self.assertFalse(result['raw_row_bit_equal'])
        self.assertEqual(result['raw_row_difference']['different_F32_elements'], 1)
        self.assertEqual(result['raw_row_difference']['max_abs'], 1)
        self.assertAlmostEqual(result['raw_row_difference']['RMS'], 1/math.sqrt(248320))
        self.assertLess(result['raw_row_difference']['mean_offset'], 0)
        self.assertTrue(result['chosen_token_equal'])
        self.assertFalse(result['quality_fix_claimed'])

    def test_signed_zero_stays_a_bit_difference(self):
        cold, c = self.capsule('cold')
        hot, h = self.capsule('hot', 3, 6)
        result = compare_initial(self.read(cold, c), 1, self.read(hot, h), 2)
        self.assertFalse(result['raw_row_bit_equal'])
        self.assertEqual(result['raw_row_difference']['different_F32_elements'], 1)
        self.assertEqual(result['raw_row_difference']['RMS'], 0)

    def test_wrong_physical_case_is_refused(self):
        root, expected = self.capsule('case')
        expected[1]['prompt'][100] = 8
        with self.assertRaisesRegex(RuntimeError, 'initial_physical_case_mismatch'):
            self.read(root, expected)

    def test_wrong_cache_path_is_refused(self):
        root, expected = self.capsule('cache', 3)
        expected[2]['cached_tokens'] = 4096
        with self.assertRaisesRegex(RuntimeError, 'initial_cache_or_output_scope_mismatch'):
            self.read(root, expected)

    def test_wrong_initial_rng_is_refused(self):
        root, expected = self.capsule('rng', 1, 2)
        with self.assertRaisesRegex(RuntimeError, 'initial_sampling_policy_mismatch'):
            self.read(root, expected)

    def test_recorded_min_keep_is_not_normalized_before_binding(self):
        root, expected = self.capsule('min-keep', 1, 8)
        with self.assertRaisesRegex(RuntimeError, 'initial_sampling_policy_mismatch'):
            self.read(root, expected)

    def test_deferred_initial_target_is_refused(self):
        root, expected = self.capsule('deferred', 1, 3)
        with self.assertRaisesRegex(RuntimeError, 'initial_target_position_or_role_invalid'):
            self.read(root, expected)

    def test_wrong_history_is_refused(self):
        root, expected = self.capsule('history', 1, 4)
        with self.assertRaisesRegex(RuntimeError, 'initial_prompt_history_mismatch'):
            self.read(root, expected)
        root, expected = self.capsule('physical-choice', 1, 7)
        with self.assertRaisesRegex(RuntimeError, 'initial_chosen_token_physical_mismatch'):
            self.read(root, expected)

    def test_nonfinite_row_is_refused(self):
        root, expected = self.capsule('nonfinite', 1, 5)
        with self.assertRaisesRegex(RuntimeError, 'frontier_row_nonfinite'):
            self.read(root, expected)

    def test_different_case_cannot_be_compared(self):
        cold, c = self.capsule('cold')
        hot, h = self.capsule('hot', 3)
        left, right = self.read(cold, c), self.read(hot, h)
        with self.assertRaisesRegex(RuntimeError, 'initial_comparison_case_mismatch'):
            compare_initial(left, 1, right, 1)
        with self.assertRaisesRegex(RuntimeError, 'initial_comparison_job_invalid'):
            compare_initial(left, True, right, 2)

    def test_failed_exit_and_final_IO_are_refused(self):
        for name in ['exit', 'IO']:
            root, expected = self.capsule(name)
            if name == 'exit':
                path = root / 'server-exit.json'
                x = json.loads(path.read_bytes()); x['actual_exit_code'] = 1; save(path, x)
                self.reseal(root, path.name)
            else:
                save(root / 'server.log', b'Sampling trace: final_io=failed\n')
                self.reseal(root, 'server.log')
            with self.assertRaises(physical.wire.InvalidTrace):
                self.read(root, expected)

    def test_booleans_and_fake_expected_authority_are_refused(self):
        root, expected = self.capsule('expected')
        for mutation in ['bool', 'authority']:
            bad = copy.deepcopy(expected)
            if mutation == 'bool': bad[1]['cached_tokens'] = True
            else: bad[1]['GPU_verified'] = True
            with self.assertRaises(RuntimeError):
                self.read(root, bad)

    def test_manifest_changed_after_binding_is_refused(self):
        root, expected = self.capsule('changed')
        real = physical.bind
        def changing(*args):
            out = real(*args)
            path = root / 'binding.json'
            value = json.loads(path.read_bytes()); value['extra'] = True; save(path, value)
            return out
        with patch.object(physical, 'bind', changing):
            with self.assertRaisesRegex(RuntimeError, 'initial_manifest_changed_after_binding'):
                self.read(root, expected)

    def test_nonprivate_or_symlink_input_is_refused(self):
        for mode in ['public', 'symlink']:
            root, expected = self.capsule(mode)
            path = root / '1.prompt.json'
            if mode == 'public': path.chmod(0o644)
            else:
                original = root / 'real-prompt.json'; path.rename(original); path.symlink_to(original.name)
            with self.assertRaises((physical.wire.InvalidTrace, OSError)):
                self.read(root, expected)

    def test_full_trace_cannot_carry_a_selection_sidecar(self):
        root, expected = self.capsule('selection')
        save(root / 'sampling-selection.json', {})
        with self.assertRaisesRegex(RuntimeError, 'initial_full_trace_has_selection_sidecar'):
            self.read(root, expected)

    def test_metadata_authority_never_qualifies_GPU(self):
        root, expected = self.capsule('authority')
        path = root / '1.witness.json'
        value = json.loads(path.read_bytes()); value['GPU_verified'] = True; save(path, value)
        self.reseal(root, path.name)
        result = self.read(root, expected).public_summary()
        self.assertFalse(result['source_GPU_or_final_inventory_authenticated'])
        self.assertFalse(result['numerical_equivalence_or_quality_claimed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
