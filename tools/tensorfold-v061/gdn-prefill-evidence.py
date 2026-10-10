# SPDX-License-Identifier: MIT
"""Check actual prefill witness bytes and selected-source qualification bindings.

No model computation or performance inference. Shared by the private collection
and model controllers so an incomplete operator campaign cannot admit a model.
"""
from pathlib import Path
import hashlib
import json
import struct

ROWS = (1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048)
CONTROLS = ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')
ARMS = [('native-build', 0), ('unchanged-original', 0), ('comparison-negative', 99)]
ARMS += [('equal-input-' + name, 0) for name in CONTROLS]
ARMS += [('synthetic-model-graph', 0), ('cross-layer-guards', 0)]
PREVIOUS_MANIFEST = 'abea718ee917b778c9642928a9c05b54f1da05be9bc91a4c6b84dd308e483c12'
NATIVE_SHA = '7ca4c91f4df1f8a065cd0a85b0241764d04cd40405d75d37b3797f4a9db9a8d0'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def packet_outputs(packet, params):
    if len(packet) < 32 or packet[:8] != b'LIEGPF1\0':
        raise RuntimeError('Invalid prefill operand header')
    header = list(struct.unpack_from('<6I', packet, 8))
    if header != params or header[0] != 1 or header[1] not in ROWS or header[2:4] not in ([8, 24], [16, 48]) or not 1 <= header[5] <= 65535:
        raise RuntimeError('Actual prefill operand metadata differs')
    _, rows, nk, nv, eps, _ = header
    epsilon = struct.unpack('<I', struct.pack('<f', 1e-6 if rows % 2 else 1e-5))[0]
    if eps != epsilon:
        raise RuntimeError('Actual prefill epsilon differs')
    channels = (2 * nk + nv) * 128
    widths = [rows * (channels + nv * 128 + 2 * nv) * 2,
              3 * channels * 2, channels * 4 * 2, nv * 128 * 128 * 4,
              nv * 4, nv * 4, 128 * 2,
              rows * nv * 128 * 2, rows * nv * 4 * 4, nv * 128 * 128 * 4,
              3 * channels * 2, rows * nk * 128 * 4, rows * nk * 128 * 4,
              rows * nv * 128 * 2, rows * nv * 4, rows * nv * 4, rows * nv * 128 * 2]
    at, outputs = 32, []
    for i, expected_size in enumerate(widths):
        if at + 8 > len(packet):
            raise RuntimeError('Truncated prefill operand length')
        size, = struct.unpack_from('<Q', packet, at)
        at += 8
        if size != expected_size or at + size * (2 if i >= 7 else 1) > len(packet):
            raise RuntimeError('Prefill operand span differs')
        if i >= 7:
            if packet[at:at + size] != bytes([0xa5]) * size:
                raise RuntimeError('Prefill mutable initial sentinel differs')
            outputs.append(packet[at + size:at + size * 2])
            at += size
        at += size
    if at != len(packet):
        raise RuntimeError('Trailing prefill operand bytes')
    return b''.join(outputs)


def verify_operator(campaign):
    campaign = Path(campaign)
    gate = read(campaign / 'result.json')
    if gate['exit_code'] or not gate.get('ended_ns') or gate.get('errors') or [(x['name'], x['exit_code']) for x in gate['arms']] != ARMS:
        raise RuntimeError('Actual prefill qualification arm coverage differs')
    if gate.get('operator_cases_exact') != 24 or not gate.get('operator_numerical_qualified') or gate.get('production_model_selection') or gate.get('complete_conversion_accepted') or gate.get('complete_model_qualified') or gate.get('performance_accepted'):
        raise RuntimeError('Prefill qualification scope differs')
    if gate.get('runtime_changes') != ['kernels/cuda/gdn_prefill.cu'] or gate.get('production_files_verified') != 200 or not gate.get('original_prefetch_complete') or not gate.get('reactive_runtime_preserved') or not gate.get('compiled_native_prefill_selected'):
        raise RuntimeError('Selected prefill runtime scope differs')
    frozen = campaign / 'original-fixtures'
    original = read(frozen / 'result.json')
    if original['exit_code'] or original.get('errors') or original.get('case_count') != 24 or len(original['cases']) != 24 or not original.get('original_source_unmodified'):
        raise RuntimeError('Original prefill witness scope differs')
    if digest(frozen / 'result.json') != gate['original_report_sha256']:
        raise RuntimeError('Original prefill report binding differs')
    expected_names = {'suite.txt', 'original-gdn-build.ninja', 'original-io-build.ninja'}
    for i in range(24):
        expected_names.update((f'case-{i:03}.bin', f'case-{i:03}-original.bin'))
    if set(original['fixture_manifest']) != expected_names or gate['fixture_files_verified'] != len(expected_names):
        raise RuntimeError('Original prefill raw coverage differs')
    for name, item in original['fixture_manifest'].items():
        path = frozen / name
        if path.is_symlink() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise RuntimeError('Actual original prefill witness changed: ' + name)
    if (frozen / 'suite.txt').read_bytes() != b'24\n':
        raise RuntimeError('Prefill suite length differs')
    for name in ('gdn', 'io'):
        flags = (frozen / ('original-' + name + '-build.ninja')).read_bytes()
        if b'--fmad=false' not in flags or b'compute_121' not in flags or hashlib.sha256(flags).hexdigest() != original['compiler'][name]['ninja_sha256']:
            raise RuntimeError('Actual original prefill compiler flags differ')
    controls = {}
    for suffix in CONTROLS:
        log = campaign / ('equal-input-' + suffix) / 'command.log'
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases = [x for x in rows if 'case' in x]
        complete = [x for x in rows if 'exit_code' in x]
        if len(cases) != 24 or {x['case'] for x in cases} != set(range(24)) or any(not x['all_bytes_exact'] or x['passes'] != 10 for x in cases):
            raise RuntimeError('Actual prefill native control coverage differs: ' + suffix)
        for item in cases:
            meta = original['cases'][item['case']]
            if any(item[k] != meta[k] for k in ('rows', 'nk', 'nv', 'value_rows')):
                raise RuntimeError('Actual native prefill geometry differs')
        if len(complete) != 1 or complete[0]['exit_code'] or complete[0]['cases'] != 24 or complete[0]['passes'] != 240 or complete[0]['fields_exact'] != 4152:
            raise RuntimeError('Actual prefill control completion differs')
        value = dict(complete[0], command_log_sha256=digest(log))
        if gate['actual_controls'][suffix] != value:
            raise RuntimeError('Actual prefill control report changed')
        controls[suffix] = value
    fields, total = [], 0
    for i, item in enumerate(original['cases']):
        nv = 24 if i < 12 else 48
        if item['index'] != i or item['rows'] != ROWS[i % 12] or item['nk'] != nv // 3 or item['nv'] != nv or item['params'][1:4] != [item['rows'], item['nk'], nv] or item['params'][5] != original['multiprocessors'] or item['value_rows'] != (128 if nv >= original['multiprocessors'] else 64):
            raise RuntimeError('Original prefill head/tail matrix differs')
        name = f'case-{i:03}'
        expected = packet_outputs((frozen / (name + '.bin')).read_bytes(), item['params'])
        old = (frozen / (name + '-original.bin')).read_bytes()
        new = (campaign / 'native-fields' / (name + '-native.bin')).read_bytes()
        h = hashlib.sha256(new).hexdigest()
        if expected != old or old != new or len(old) != item['expected_bytes'] or h != item['sha256'] or gate['native_field_manifest'][name + '-native.bin'] != {'bytes': len(new), 'sha256': h}:
            raise RuntimeError('Actual complete prefill numerical bytes differ: ' + name)
        fields.append({'name': name, 'bytes': len(new), 'sha256': h, 'exact': True})
        total += len(old) + len(new)
    return {'operator_cases_exact': 24, 'original_native_raw_pairs_verified': 24,
            'numerical_raw_bytes_compared': total, 'raw_fields': fields, 'actual_controls': controls,
            'qualification_sha256': digest(campaign / 'result.json')}


def verify_binding(root):
    root = Path(root)
    campaign = root / 'evidence/native-gdn-prefill-restore-r1'
    proof = verify_operator(campaign)
    gate = read(campaign / 'result.json')
    source = root / 'builds/native-gdn-prefill-restore-r1/source'
    build = source.parent
    preceding = root / 'builds/native-deferred-flow-qualification-r2/source'
    previous_cuda = preceding.parent / 'cuda'
    if gate['compiled_source'] != str(source) or digest(source / 'source-manifest.json') != gate['compiled_source_manifest_sha256'] or digest(preceding / 'source-manifest.json') != PREVIOUS_MANIFEST:
        raise RuntimeError('Prefill selected source binding differs')
    previous_gate = read(root / 'evidence/native-deferred-flow-qualification-r2/result.json')
    if previous_gate['exit_code'] or not previous_gate.get('ended_ns') or len(previous_gate['arms']) != 28 or any(x['exit_code'] for x in previous_gate['arms']) or previous_gate['compiled_source_manifest_sha256'] != PREVIOUS_MANIFEST or previous_gate['artifacts_sha256'] != gate['qualified_artifacts_sha256'] or not previous_gate.get('actual_selfcheck_passed') or previous_gate.get('original_selfcheck_fields_exact') != 47 or previous_gate.get('guard_cases_passed') != 60 or not previous_gate.get('process_device_cache_passed') or not previous_gate.get('deferred_graph_guards_qualified'):
        raise RuntimeError('Preceding unchanged runtime qualification differs')
    identities = {}
    for directory in (root / 'capsules/801f56ba21ff5eba', root / 'capsules/1c4d8732a97940f1', preceding, source):
        manifest = read(directory / 'source-manifest.json')
        for name, h in manifest.items():
            if digest(directory / name) != h:
                raise RuntimeError('Immutable prefill source changed: ' + name)
        identities[str(directory)] = len(manifest)
    manifest, previous = read(source / 'source-manifest.json'), read(preceding / 'source-manifest.json')
    runtime = lambda names: sorted(n for n in names if n.startswith(('src/', 'include/', 'kernels/')) or n in ('CMakeLists.txt', 'tools/cuda-bench.c'))
    if len(runtime(manifest)) != 200 or runtime(manifest) != runtime(previous) or [n for n in runtime(previous) if manifest[n] != previous[n]] != ['kernels/cuda/gdn_prefill.cu'] or manifest['kernels/cuda/gdn_prefill.cu'] != NATIVE_SHA:
        raise RuntimeError('Prefill selected runtime binding differs')
    if set(gate['artifacts_sha256']) != {'synapse-lie-bench', 'test-cuda-qwen-graph', 'test-cuda-layer-guards', 'liblie_cuda_gdn.a'} or set(gate['diagnostic_artifacts_sha256']) != {'equal-input-ordinary', 'equal-input-asan'} or len(gate['qualified_artifacts_sha256']) != 9:
        raise RuntimeError('Prefill selected artifact coverage differs')
    for directory, key in ((previous_cuda, 'qualified_artifacts_sha256'), (build / 'cuda', 'artifacts_sha256'), (build, 'diagnostic_artifacts_sha256')):
        for name, h in gate[key].items():
            if digest(directory / name) != h:
                raise RuntimeError('Prefill compiled artifact changed: ' + name)
    original = read(campaign / 'original-fixtures/result.json')
    for name, extension in (('gdn', 'tensorfold_gdn_v2.so'), ('io', 'tensorfold_qwen4_exp_gdn_io.so')):
        paths = list((build / 'cache/torch').rglob(extension))
        if len(paths) != 1 or digest(paths[0]) != original['compiler'][name]['extension_sha256'] or digest(paths[0].parent / 'build.ninja') != original['compiler'][name]['ninja_sha256']:
            raise RuntimeError('Actual unchanged original extension binding differs')
    proof.update(source_files_verified=identities, production_files_verified=200)
    return proof
