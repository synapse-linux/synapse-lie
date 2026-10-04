# SPDX-License-Identifier: MIT
"""Read-only deferred-flow evidence checks; no model execution or device access."""
from pathlib import Path
import hashlib
import json
import struct

TOOLS = ('ordinary', 'memcheck', 'initcheck', 'racecheck', 'synccheck')
QUALIFICATION_ARMS = (
    'cpu-debug', 'cpu-release', 'cpu-asan', 'gpu-driver-syntax', 'cuda-build',
    'asan-driver-build', 'original-private-check', 'original-selfcheck-ordinary',
    'original-selfcheck-asan',
    *('original-selfcheck-' + v for v in TOOLS[1:]),
    *(name for v in TOOLS for name in
      ('deferred-byte-ple-' + v, 'deferred-graph-ple-0-' + v, 'deferred-graph-ple-1-' + v)),
)
ARTIFACTS = {'synapse-lie-bench', 'test-cuda-deferred-flow', 'test-cuda-qwen-graph',
             'test-cuda-hc-write-norm-qualification', 'test-cuda-hc-tiled-weights',
             'test-cuda-layer-guards', 'test-cuda-forward-capture',
             'test-cuda-qsa-score', 'test-cuda-moe'}
SELECTIONS = {'linear_calls': 11484, 'attention_calls': 3828, 'incoming_branches': 14674,
              'no_logits_readouts': 63, 'expected_window_count': 319,
              'all_expected_selections': True}
SOURCE_SHA256 = 'abea718ee917b778c9642928a9c05b54f1da05be9bc91a4c6b84dd308e483c12'
RUNTIME_CHANGES = ['CMakeLists.txt', 'include/lie/cuda_attn_layer.h', 'include/lie/cuda_head.h',
                   'include/lie/cuda_linear_layer.h', 'include/lie/cuda_ple.h',
                   'include/lie/cuda_qwen_graph.h', 'src/cuda_attn_layer.c',
                   'src/cuda_attn_layer_contract.c', 'src/cuda_head.c',
                   'src/cuda_linear_contract.c', 'src/cuda_linear_layer.c', 'src/cuda_ple.c',
                   'src/cuda_ple_contract.c', 'src/cuda_qwen_graph.c',
                   'src/cuda_qwen_graph_contract.c', 'src/cuda_qwen_graph_internal.h']
RUNTIME_ADDITIONS = ['kernels/cuda/qwen_graph_copy.cu', 'src/cuda_deferred_internal.h',
                     'src/cuda_qwen_graph_copy_contract.c']


def load(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def terminal(value, names):
    if (value.get('exit_code') != 0 or not value.get('ended_ns') or value.get('errors')
            or [a.get('name') for a in value.get('arms', ())] != list(names)
            or any(a.get('exit_code') != 0 for a in value['arms'])):
        raise RuntimeError('Incomplete, failed or differently scoped campaign')


def qualification(value):
    terminal(value, QUALIFICATION_ARMS)
    expected = {'production_files_verified': 200, 'original_selfcheck_fields_exact': 47,
                'guard_cases_passed': 60, 'raw_witnesses_verified': 282,
                'deferred_copy_cases_exact': 6, 'inplace_ple_cases_exact': 4,
                'deferred_uninitialized_guard_cases': 21,
                'synthetic_graph_ple_placements': [0, 1],
                'compiled_source_manifest_sha256': SOURCE_SHA256,
                'runtime_changes': RUNTIME_CHANGES, 'runtime_additions': RUNTIME_ADDITIONS}
    if (any(value.get(k) != v for k, v in expected.items())
            or not all(value.get(k) is True for k in
                       ('actual_selfcheck_passed', 'process_device_cache_passed',
                        'original_numerical_kernels_preserved', 'reactive_runtime_preserved',
                        'deferred_graph_guards_qualified', 'sources_and_artifacts_preserved',
                        'gpu_free', 'reference_stopped', 'reference_configuration_preserved'))
            or set(value.get('artifacts_sha256', {})) != ARTIFACTS):
        raise RuntimeError('Deferred-flow qualification coverage or postflight differs')


def activation(value, qualified):
    terminal(value, ('observer-build', 'native', 'original-v061'))
    expected = {'compiled_runtime_files_identical': 200, 'fields_compared': 548,
                'captured_logit_vectors': 256, 'upmix_submissions': 6144,
                'write_norm_submissions': 6144, 'physical_prompt_tokens': 131072,
                'output_tokens': 256, 'context_capacity': 262144, 'chunk_limit': 2048,
                'kv_bits': 8, 'concurrency': 1, 'prefill_state_frontier': 131072,
                'decode_input_frontier': 131326, 'decode_cache_frontier': 131327,
                'deferred_flow_selections': SELECTIONS,
                'compiled_source_manifest_sha256': qualified['compiled_source_manifest_sha256'],
                'native_executable_sha256': qualified['artifacts_sha256']['synapse-lie-bench'],
                'qualified_artifacts_sha256': qualified['artifacts_sha256']}
    if (any(value.get(k) != v for k, v in expected.items())
            or not all(value.get(k) is True for k in
                       ('all_fields_exact', 'all256_logits_equal', 'all256_outputs_equal',
                        'prefill_upmix_model_selected',
                        'model_fusion_activation_qualified', 'prefill_write_norm_model_selected',
                        'pending_last_recurrent_row_excluded', 'sources_and_qualified_artifacts_preserved',
                        'gpu_free', 'reference_stopped', 'reference_configuration_preserved'))):
        raise RuntimeError('Full128K activation/source/actual-dispatch evidence differs')


def deferred_controls(root, value):
    results = {}
    by_name = {arm['name']: arm for arm in value['arms']}
    expected_reports = {'scope': 'GPU guarded byte copy and exact in-place PLE candidates',
                        'copy_cases': 6, 'ple_cases': 4, 'uninitialized_guard_cases': 21,
                        'exact': True, 'full_model_qualified': False}
    calls = [(33, 1, 0, 0, 0)] * 2 + [(33, 1, 1, 0, 0)] * 2
    calls += [(33, 1, 2, f, 0) for _ in range(2) for f in range(3)]
    calls += [(33, 1, 0, f, 0) for f in (1, 2)] + [(33, 1, 2, 0, 1)]
    calls += [(1, 0, 0, 0, 0), (1, 0, 0, 1, 0), (1, 0, 0, 0, 1)]
    for tool in TOOLS:
        name = 'deferred-byte-ple-' + tool
        path = root / name / 'command.log'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{')]
        if rows != [expected_reports]:
            raise RuntimeError('Actual copy/in-place/guard report coverage differs: ' + name)
        results[name] = {'report': rows[0], 'command_log_sha256': digest(path)}
        for ple in (0, 1):
            name = 'deferred-graph-ple-' + str(ple) + '-' + tool
            path = root / name / 'command.log'
            text = path.read_text()
            rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
            graph = [v for v in rows if v.get('scope') == 'synthetic-complete-GPU-graph']
            memory = [v for v in rows if v.get('scope') == 'synthetic-graph-memory']
            actual = [(v['rows'], v['prefill'], v['head_mode'], v['fault'], v['accepted']) for v in graph]
            positions = [0] * 12 + [33, 33, 33, 34]
            if (actual != calls or [v['position'] for v in graph] != positions
                    or any(v['ple_waits'] != 1 or v['steps'] <= 0 for v in graph)
                    or len(memory) != 1
                    or not 0 < memory[0]['compact_device_bytes'] < memory[0]['full_device_bytes']
                    or by_name[name]['argv'][-3:] != ['33', '1', str(ple)]
                    or 'exact rollback/recovery and PP-to-TG transition: PASS' not in text):
                raise RuntimeError('Actual deferred graph/PLE/cancellation coverage differs: ' + name)
            results[name] = {'ple_layer': ple, 'completed_graph_cases': len(graph),
                             'command_log_sha256': digest(path)}
    return results


def computed_names():
    names = {f'logits-{i:03d}.bin' for i in range(256)}
    for kind in ('prefill', 'decode-input'):
        for layer in range(48):
            if layer % 4 != 3:
                names.update(f'{kind}-layer-{layer:02d}-{v}.bin' for v in ('recurrent', 'conv'))
    for kind in ('prefill', 'decode'):
        for layer in range(3, 48, 4):
            names.update(f'{kind}-layer-{layer:02d}-{v}.bin' for v in ('k', 'v', 'ks', 'vs', 'ikc', 'pooled'))
        names.update((kind + '-ple-tail.bin', kind + '-history.bin'))
    return names


def verify_pair(root, field, manifest):
    name = field['name']
    relative = [side + '-activations/' + name for side in ('native', 'original')]
    paths = [root / n for n in relative]
    if (any(p.is_symlink() or not p.is_file() for p in paths) or field['bytes'] <= 0
            or any(p.stat().st_size != field['bytes'] for p in paths)
            or field.get('exact') is not True or field.get('first_byte_mismatch') is not None):
        raise RuntimeError('Raw computed witness shape or equality claim differs: ' + name)
    hashes = [hashlib.sha256(), hashlib.sha256()]
    with paths[0].open('rb') as left, paths[1].open('rb') as right:
        for a in iter(lambda: left.read(1024 * 1024), b''):
            b = right.read(len(a))
            if a != b:
                raise RuntimeError('Raw native/original GPU witness differs: ' + name)
            hashes[0].update(a); hashes[1].update(b)
    for side, relative, h in zip(('native', 'original'), relative, hashes):
        if h.hexdigest() != field[side + '_sha256'] or h.hexdigest() != manifest[relative]:
            raise RuntimeError('Computed field/manifest/hash binding differs: ' + name)


def sampling_ids(root, manifest):
    ids = []
    for i in range(256):
        relative = f'native-activations/sample-{i:03d}.bin'
        path = root / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != 8:
            raise RuntimeError('Actual token/status ABI requires eight bytes')
        raw = path.read_bytes(); token, status = struct.unpack('<iI', raw)
        if status or not 0 <= token < 248320 or hashlib.sha256(raw).hexdigest() != manifest[relative]:
            raise RuntimeError('Actual device sample/status/hash differs')
        ids.append(token)
    return ids


def model_witnesses(root):
    manifest = load(root / 'activation-manifest.json')
    comparison = load(root / 'field-comparison.json')
    fields = comparison['fields']; names = computed_names()
    required = {side + '-activations/' + n for side in ('native', 'original') for n in names}
    required.update(f'native-activations/sample-{i:03d}.bin' for i in range(256))
    if (len(fields) != 548 or {v['name'] for v in fields} != names or set(manifest) != required
            or comparison.get('all_fields_exact') is not True
            or comparison.get('byte_equality_gate') is not True or comparison.get('timings_usable') is not False):
        raise RuntimeError('Complete computed/raw model witness coverage differs')
    for side in ('native', 'original'):
        actual = {p.name for p in (root / (side + '-activations')).glob('*.bin')}
        wanted = names | {f'sample-{i:03d}.bin' for i in range(256)} if side == 'native' else names
        if actual != wanted:
            raise RuntimeError('Actual raw model field coverage differs')
    for field in fields:
        if field['name'].startswith('logits-') and field['bytes'] != 248320 * 2:
            raise RuntimeError('Full BF16 vocabulary logits shape differs')
        verify_pair(root, field, manifest)
    ids = sampling_ids(root, manifest)
    output = load(root / 'output-comparison.json')
    if (output.get('exact') is not True or output.get('count') != 256
            or any(output.get(k) != ids for k in
                   ('native_ids', 'original_ids', 'device_selected_ids', 'retained_ids'))):
        raise RuntimeError('Full actual token sequence and output witnesses differ')
    return {'activation_files_verified': len(manifest), 'computed_fields_exact': len(fields),
            'full_vocab_logit_vectors': 256, 'actual_sampled_ids_verified': len(ids)}


def performance_witnesses(root, gate, qualified):
    terminal(gate, ('native', 'original-v061'))
    expected = {'compiled_runtime_files_identical': 200, 'physical_prompt_tokens': 131072,
                'output_tokens': 256, 'context_capacity': 262144, 'chunk_limit': 2048,
                'kv_bits': 8, 'concurrency': 1, 'warmups': 0, 'repetitions': 1,
                'temperature': 0, 'seed': 1234, 'top_k': 20, 'top_p': .95,
                'compiled_source_manifest_sha256': qualified['compiled_source_manifest_sha256'],
                'native_executable_sha256': qualified['artifacts_sha256']['synapse-lie-bench'],
                'qualified_artifacts_sha256': qualified['artifacts_sha256']}
    if any(gate.get(k) != v for k, v in expected.items()) or gate.get('drafts') is not False:
        raise RuntimeError('Uninstrumented matched workload/source binding differs')
    native = [json.loads(line) for line in (root / 'native.jsonl').read_text().splitlines()]
    original = [json.loads(line) for line in (root / 'original.jsonl').read_text().splitlines()]
    requests = [v for v in native if v.get('event') == 'request']
    trials = [v for v in original if v.get('event') == 'trial']
    if (not native or not original or native[-1].get('exit_code') != 0
            or original[-1].get('exit_code') != 0 or len(requests) != 1 or len(trials) != 1
            or len(trials[0]['requests']) != 1 or requests[0].get('outcome') != 0
            or trials[0].get('draft') is not False):
        raise RuntimeError('Actual uninstrumented request completion differs')
    rows = {'native': requests[0], 'original-v061': trials[0]['requests'][0]}
    ids = rows['native']['ids']
    outputs = load(root / 'output-comparison.json')
    timings = load(root / 'timing-summary.json')
    if (len(ids) != 256 or rows['original-v061']['ids'] != ids
            or outputs.get('current_original_ids') != ids or len(outputs['witnesses']) != 2
            or timings.get('quality_qualified') is not True):
        raise RuntimeError('Actual full performance-control output sequences differ')
    for backend, row in rows.items():
        if row['prompt_tokens'] != 131072 or row['outputs'] != 256:
            raise RuntimeError('Actual full prompt/output length differs')
        delta = row['last_output_ns'] - row['ttft_ns'] if backend == 'native' else row['inter_output_ns']
        if row['prefill_to_sample_ns'] <= 0 or delta <= 0:
            raise RuntimeError('Completed PP/TG timing intervals must be positive')
        pp, tg = 131072e9 / row['prefill_to_sample_ns'], 255e9 / delta
        reported = timings['arms'][backend]
        expected_trial = {'trial': 0, 'warmup': False, 'prefill_token_s': pp, 'decode_token_s': tg}
        if (reported['values'] != [expected_trial] or reported['prefill_median_token_s'] != pp
                or reported['decode_median_token_s'] != tg):
            raise RuntimeError('Reported throughput disagrees with actual request intervals')
        witnesses = [v for v in outputs['witnesses'] if v.get('backend') == backend]
        expected_witness = {'backend': backend, 'trial': 0, 'warmup': False, 'outputs': 256,
                            'full_ids_equal': True, 'first_mismatch': None}
        if witnesses != [expected_witness]:
            raise RuntimeError('Actual performance-control output report differs')
    return {'actual_performance_output_ids_verified': 256, 'timing_arms_recomputed': 2}
