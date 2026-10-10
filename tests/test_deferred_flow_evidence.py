# SPDX-License-Identifier: MIT
"""Private CPU evidence-corruption fixtures; no inference, GPU or qualified files."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import io
import json
import struct
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools/tensorfold-v061' / filename)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


checks = module('deferred_evidence', 'deferred-flow-evidence.py')
archive_checks = module('deferred_archive', 'verify-deferred-flow-archive.py')


def qualified_fixture():
    value = {'exit_code': 0, 'ended_ns': 1, 'errors': [],
             'arms': [{'name': n, 'exit_code': 0, 'argv': []} for n in checks.QUALIFICATION_ARMS],
             'production_files_verified': 200, 'original_selfcheck_fields_exact': 47,
             'guard_cases_passed': 60, 'raw_witnesses_verified': 282,
             'deferred_copy_cases_exact': 6, 'inplace_ple_cases_exact': 4,
             'deferred_uninitialized_guard_cases': 21, 'synthetic_graph_ple_placements': [0, 1],
             'compiled_source_manifest_sha256': checks.SOURCE_SHA256,
             'runtime_changes': checks.RUNTIME_CHANGES, 'runtime_additions': checks.RUNTIME_ADDITIONS,
             'artifacts_sha256': {n: '0' * 64 for n in checks.ARTIFACTS}}
    for k in ('actual_selfcheck_passed', 'process_device_cache_passed',
              'original_numerical_kernels_preserved', 'reactive_runtime_preserved',
              'deferred_graph_guards_qualified', 'sources_and_artifacts_preserved',
              'gpu_free', 'reference_stopped', 'reference_configuration_preserved'):
        value[k] = True
    return value


class Evidence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='deferred-evidence-test-', dir=ROOT / 'evidence')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_terminal_and_scope_rejections(self):
        q = qualified_fixture(); checks.qualification(q)
        mutations = {'exit_code': 125, 'ended_ns': None, 'errors': ['failure'],
                     'production_files_verified': 197, 'deferred_copy_cases_exact': 5,
                     'synthetic_graph_ple_placements': [0], 'reactive_runtime_preserved': False,
                     'runtime_changes': [], 'runtime_additions': [],
                     'compiled_source_manifest_sha256': '1' * 64}
        for k, v in mutations.items():
            with self.subTest(k=k):
                bad = copy.deepcopy(q); bad[k] = v
                with self.assertRaises(RuntimeError): checks.qualification(bad)
        for mode in ('missing', 'reordered', 'failed', 'unrecorded', 'missing-artifact'):
            with self.subTest(mode=mode):
                bad = copy.deepcopy(q)
                if mode == 'missing': bad['arms'].pop()
                elif mode == 'reordered': bad['arms'].reverse()
                elif mode == 'failed': bad['arms'][-1]['exit_code'] = 99
                elif mode == 'unrecorded': del bad['arms'][-1]['exit_code']
                else: bad['artifacts_sha256'].pop('test-cuda-qwen-graph')
                with self.assertRaises(RuntimeError): checks.qualification(bad)

    def test_pair_checks_actual_bytes_and_both_manifests(self):
        field = {'name': 'private-cpu-witness.bin', 'bytes': 4, 'exact': True,
                 'first_byte_mismatch': None}
        manifest = {}; raw = b'\x00\x80\xff\x7f'; h = hashlib.sha256(raw).hexdigest()
        for side in ('native', 'original'):
            p = self.root / (side + '-activations') / field['name']; p.parent.mkdir(); p.write_bytes(raw)
            field[side + '_sha256'] = h; manifest[str(p.relative_to(self.root))] = h
        checks.verify_pair(self.root, field, manifest)
        for side in ('native', 'original'):
            p = self.root / (side + '-activations') / field['name']; p.write_bytes(b'\x01' + raw[1:])
            with self.assertRaises(RuntimeError): checks.verify_pair(self.root, field, manifest)
            p.write_bytes(raw)
        for k, v in (('native_sha256', '0' * 64), ('bytes', 3), ('first_byte_mismatch', 0)):
            bad = dict(field, **{k: v})
            with self.assertRaises(RuntimeError): checks.verify_pair(self.root, bad, manifest)
        bad = dict(manifest); bad['original-activations/' + field['name']] = '0' * 64
        with self.assertRaises(RuntimeError): checks.verify_pair(self.root, field, bad)

    def test_sampling_requires_actual_eight_byte_token_status(self):
        (self.root / 'native-activations').mkdir(); manifest = {}
        for i in range(256):
            relative = f'native-activations/sample-{i:03d}.bin'; raw = struct.pack('<iI', i, 0)
            (self.root / relative).write_bytes(raw); manifest[relative] = hashlib.sha256(raw).hexdigest()
        self.assertEqual(checks.sampling_ids(self.root, manifest), list(range(256)))
        relative = 'native-activations/sample-000.bin'
        for raw in (struct.pack('<i', 0), struct.pack('<iI', 0, 1),
                    struct.pack('<iI', -1, 0), struct.pack('<iI', 248320, 0)):
            (self.root / relative).write_bytes(raw); manifest[relative] = hashlib.sha256(raw).hexdigest()
            with self.assertRaises(RuntimeError): checks.sampling_ids(self.root, manifest)

    def test_full_field_names_are_required(self):
        names = checks.computed_names()
        self.assertEqual(len(names), 548)
        self.assertIn('decode-input-layer-46-recurrent.bin', names)
        self.assertIn('logits-255.bin', names)
        self.assertNotIn('decode-layer-46-recurrent.bin', names)
        (self.root / 'activation-manifest.json').write_text('{}')
        (self.root / 'field-comparison.json').write_text(json.dumps({'fields': []}))
        with self.assertRaises(RuntimeError): checks.model_witnesses(self.root)

    def test_activation_rejects_incomplete_or_different_execution(self):
        q = qualified_fixture()
        a = {'exit_code': 0, 'ended_ns': 1, 'errors': [],
             'arms': [{'name': n, 'exit_code': 0} for n in ('observer-build', 'native', 'original-v061')],
             'compiled_runtime_files_identical': 200, 'fields_compared': 548,
             'captured_logit_vectors': 256, 'upmix_submissions': 6144, 'write_norm_submissions': 6144,
             'physical_prompt_tokens': 131072, 'output_tokens': 256, 'context_capacity': 262144,
             'chunk_limit': 2048, 'kv_bits': 8, 'concurrency': 1, 'prefill_state_frontier': 131072,
             'decode_input_frontier': 131326, 'decode_cache_frontier': 131327,
             'deferred_flow_selections': copy.deepcopy(checks.SELECTIONS),
             'compiled_source_manifest_sha256': q['compiled_source_manifest_sha256'],
             'native_executable_sha256': q['artifacts_sha256']['synapse-lie-bench'],
             'qualified_artifacts_sha256': q['artifacts_sha256']}
        for k in ('all_fields_exact', 'all256_logits_equal', 'all256_outputs_equal',
                  'prefill_upmix_model_selected', 'model_fusion_activation_qualified',
                  'prefill_write_norm_model_selected', 'pending_last_recurrent_row_excluded',
                  'sources_and_qualified_artifacts_preserved', 'gpu_free', 'reference_stopped',
                  'reference_configuration_preserved'): a[k] = True
        checks.activation(a, q)
        for key, value in (('fields_compared', 547), ('captured_logit_vectors', 255),
                           ('physical_prompt_tokens', 130816), ('decode_input_frontier', 131327),
                           ('pending_last_recurrent_row_excluded', False),
                           ('native_executable_sha256', '1' * 64), ('ended_ns', None)):
            bad = copy.deepcopy(a); bad[key] = value
            with self.assertRaises(RuntimeError): checks.activation(bad, q)
        for key in checks.SELECTIONS:
            bad = copy.deepcopy(a); bad['deferred_flow_selections'][key] = 0
            with self.assertRaises(RuntimeError): checks.activation(bad, q)

    def test_actual_graph_report_coverage_is_independently_required(self):
        q = qualified_fixture()
        calls = [(33, 1, 0, 0, 0)] * 2 + [(33, 1, 1, 0, 0)] * 2
        calls += [(33, 1, 2, fault, 0) for _ in range(2) for fault in range(3)]
        calls += [(33, 1, 0, 1, 0), (33, 1, 0, 2, 0), (33, 1, 2, 0, 1)]
        calls += [(1, 0, 0, 0, 0), (1, 0, 0, 1, 0), (1, 0, 0, 0, 1)]
        byte = {'scope': 'GPU guarded byte copy and exact in-place PLE candidates',
                'copy_cases': 6, 'ple_cases': 4, 'uninitialized_guard_cases': 21,
                'exact': True, 'full_model_qualified': False}
        for tool in checks.TOOLS:
            path = self.root / ('deferred-byte-ple-' + tool) / 'command.log'
            path.parent.mkdir(); path.write_text(json.dumps(byte) + '\n')
            for ple in (0, 1):
                name = 'deferred-graph-ple-' + str(ple) + '-' + tool
                for arm in q['arms']:
                    if arm['name'] == name: arm['argv'] = ['fixture', '33', '1', str(ple)]
                rows = [{'scope': 'synthetic-graph-memory', 'compact_device_bytes': 1,
                         'full_device_bytes': 2}]
                for i, (n, mode, head, fault, accepted) in enumerate(calls):
                    rows.append({'scope': 'synthetic-complete-GPU-graph', 'rows': n,
                                 'prefill': mode, 'head_mode': head, 'fault': fault,
                                 'accepted': accepted, 'position': 0 if i < 12 else 34 if i == 15 else 33,
                                 'ple_waits': 1, 'steps': 4})
                path = self.root / name / 'command.log'; path.parent.mkdir()
                path.write_text('\n'.join(json.dumps(v) for v in rows) +
                                '\nexact rollback/recovery and PP-to-TG transition: PASS\n')
        self.assertEqual(len(checks.deferred_controls(self.root, q)), 15)
        path = self.root / 'deferred-graph-ple-1-synccheck/command.log'; old = path.read_text()
        for malformed in (old.replace('"head_mode": 2', '"head_mode": 0', 1),
                          old.replace('"ple_waits": 1', '"ple_waits": 0', 1),
                          old.replace('"position": 34', '"position": 33'),
                          old.replace('transition: PASS', 'transition: FAIL')):
            path.write_text(malformed)
            with self.assertRaises(RuntimeError): checks.deferred_controls(self.root, q)

    def archive(self, members):
        path = self.root / 'evidence.tar.gz'
        with tarfile.open(path, 'w:gz') as tf:
            for name, raw, kind in members:
                info = tarfile.TarInfo(name); info.type = kind; info.size = len(raw)
                if kind == tarfile.SYMTYPE: info.linkname = 'outside'
                tf.addfile(info, io.BytesIO(raw) if kind == tarfile.REGTYPE else None)
        h = hashlib.sha256(b'fixture').hexdigest()
        expected = {'exit_code': 0, 'arm': 'qualification', 'production_files_verified': 200,
                    'compiled_source_manifest_sha256': checks.SOURCE_SHA256,
                    'qualified_artifacts_sha256': {}, 'preceding_artifacts_sha256': {},
                    'files_verified': 1, 'files': {'campaign/fixture.bin': h},
                    'reference_stopped': True, 'reference_configuration_preserved': True,
                    'gpu_free': True, 'conversion_one_to_one_accepted': False,
                    'performance_accepted': False, 'archive_sha256': checks.digest(path),
                    'archive_bytes': path.stat().st_size}
        return path, expected, copy.deepcopy(expected), copy.deepcopy(expected)

    def test_archive_coverage_corruption_and_path_refusals(self):
        members = [('campaign/fixture.bin', b'fixture', tarfile.REGTYPE)]
        args = self.archive(members)
        self.assertEqual(archive_checks.verify(*args)['members_verified'], 1)
        for bad in ([], members * 2, [('campaign/fixture.bin', b'changed', tarfile.REGTYPE)],
                    [('campaign/fixture.bin', b'', tarfile.SYMTYPE)],
                    [('../fixture.bin', b'fixture', tarfile.REGTYPE)],
                    [('/fixture.bin', b'fixture', tarfile.REGTYPE)]):
            with self.assertRaises(RuntimeError): archive_checks.verify(*self.archive(bad))

    def test_archive_rejects_stale_postflight_and_transport(self):
        args = self.archive([('campaign/fixture.bin', b'fixture', tarfile.REGTYPE)])
        for index, key, value in ((1, 'production_files_verified', 197),
                                  (3, 'production_files_verified', 197),
                                  (3, 'compiled_source_manifest_sha256', '1' * 64),
                                  (3, 'gpu_free', False), (2, 'archive_bytes', 1),
                                  (2, 'archive_sha256', '1' * 64),
                                  (3, 'conversion_one_to_one_accepted', True),
                                  (3, 'performance_accepted', True)):
            bad = list(copy.deepcopy(args)); bad[index][key] = value
            with self.assertRaises(RuntimeError): archive_checks.verify(*bad)

    def test_performance_recomputes_actual_intervals_and_complete_output(self):
        q = qualified_fixture(); ids = list(range(256))
        gate = {'exit_code': 0, 'ended_ns': 1, 'errors': [],
                'arms': [{'name': n, 'exit_code': 0} for n in ('native', 'original-v061')],
                'compiled_runtime_files_identical': 200, 'physical_prompt_tokens': 131072,
                'output_tokens': 256, 'context_capacity': 262144, 'chunk_limit': 2048,
                'kv_bits': 8, 'concurrency': 1, 'warmups': 0, 'repetitions': 1,
                'temperature': 0, 'seed': 1234, 'top_k': 20, 'top_p': .95, 'drafts': False,
                'compiled_source_manifest_sha256': q['compiled_source_manifest_sha256'],
                'native_executable_sha256': q['artifacts_sha256']['synapse-lie-bench'],
                'qualified_artifacts_sha256': q['artifacts_sha256']}
        row = {'ids': ids, 'prompt_tokens': 131072, 'outputs': 256, 'outcome': 0,
               'prefill_to_sample_ns': 1000000000, 'ttft_ns': 2000000000,
               'last_output_ns': 3000000000, 'inter_output_ns': 1000000000}
        native = [dict(row, event='request'), {'exit_code': 0}]
        original = [{'event': 'trial', 'requests': [row], 'draft': False}, {'exit_code': 0}]
        for name, values in (('native', native), ('original', original)):
            (self.root / (name + '.jsonl')).write_text('\n'.join(json.dumps(v) for v in values))
        output = {'current_original_ids': ids, 'witnesses':
                  [{'backend': b, 'trial': 0, 'warmup': False, 'outputs': 256,
                    'full_ids_equal': True, 'first_mismatch': None} for b in ('native', 'original-v061')]}
        timing = {'quality_qualified': True, 'arms':
                  {b: {'values': [{'trial': 0, 'warmup': False, 'prefill_token_s': 131072.,
                                   'decode_token_s': 255.}], 'prefill_median_token_s': 131072.,
                       'decode_median_token_s': 255.} for b in ('native', 'original-v061')}}
        (self.root / 'output-comparison.json').write_text(json.dumps(output))
        (self.root / 'timing-summary.json').write_text(json.dumps(timing))
        self.assertEqual(checks.performance_witnesses(self.root, gate, q)['timing_arms_recomputed'], 2)
        bad = copy.deepcopy(gate); bad['native_executable_sha256'] = '1' * 64
        with self.assertRaises(RuntimeError): checks.performance_witnesses(self.root, bad, q)
        timing['arms']['native']['decode_median_token_s'] = 510.
        (self.root / 'timing-summary.json').write_text(json.dumps(timing))
        with self.assertRaises(RuntimeError): checks.performance_witnesses(self.root, gate, q)


if __name__ == '__main__':
    unittest.main()
