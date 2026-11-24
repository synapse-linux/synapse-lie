# SPDX-License-Identifier: MIT
"""Compile real C17 owners and observation contracts locally; no GPU work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
R = H.parents[2]
assert (R / 'CMakeLists.txt').is_file()
if len(sys.argv) == 2:
    assert Path(sys.argv[1]).name == sys.argv[1] and sys.argv[1] not in ('.', '..')
    H = H / sys.argv[1]
    H.mkdir()
else:
    assert len(sys.argv) == 1
assert not (H / 'host-checks.json').exists()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
commands = []
sources = set()


def run(name, argv, expected=0):
    result = subprocess.run(argv, cwd=R, capture_output=True, timeout=90)
    (H / (name + '.stdout')).write_bytes(result.stdout)
    (H / (name + '.stderr')).write_bytes(result.stderr)
    row = dict(name=name, argv=list(map(str, argv)), actual_exit_code=result.returncode,
               expected_exit_code=expected,
               stdout_sha256=sha(H / (name + '.stdout')),
               stderr_sha256=sha(H / (name + '.stderr')))
    commands.append(row)
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if expected == 'nonzero':
        assert result.returncode != 0, name
    else:
        assert result.returncode == expected, (name, result.stderr.decode(errors='replace'))
    return result


def build(name, files, extra=(), sanitized=False):
    sources.update(files)
    target = T / name
    flags = ['-std=c17', '-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
             '-Iinclude', '-Itools/qualification', '-pthread']
    if sanitized:
        flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-sanitize-recover=all']
    run('build-' + name, ['/usr/bin/clang', *flags, *extra, *files, '-o', str(target)])
    return target


assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
run('compiler', ['/usr/bin/clang', '--version'])
unchanged = [
    'src/models/qwen_q8_cu_submit.c', 'src/models/qwen_vector.c',
    'kernels/hip/qwen_flash/q8_cu_residency.hip',
    'kernels/hip/qwen_flash/q8_k_cooperative_body.inc',
    'tools/qualification/q8-weight-cache-hint-probe.hip',
    'tools/qualification/q8-weight-cache-hint-loads.h',
    'tools/qualification/q8-weight-cache-hint-compose.py']
for name in unchanged:
    reference = subprocess.run(['git', 'show', 'HEAD:' + name], cwd=R,
                               capture_output=True, check=True).stdout
    assert (R / name).read_bytes() == reference, name
sources.update(unchanged)
with tempfile.TemporaryDirectory(prefix='lie-r872-host-') as temporary:
    T = Path(temporary)
    for sanitized in (False, True):
        suffix = '-san' if sanitized else ''
        for delivery, expected, extra in [
            ('off', 'LIE_QWEN_DENSE_Q8_VEC', []),
            ('native', 'LIE_QWEN_DENSE_Q8_K_CU_MODE', ['-DLIE_QWEN_Q8_CU_MODE_ENABLED=1']),
            ('hint', 'LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT',
             ['-DLIE_QWEN_Q8_CU_MODE_ENABLED=1', '-DLIE_QWEN_Q8_WEIGHT_HINT_ENABLED=1'])]:
            name = 'policy-' + delivery + suffix
            target = build(name, ['tests/test_qwen_q8_cu_policy.c', 'src/models/qwen_q8_cu_policy.c'],
                           [*extra, '-DLIE_TEST_Q8_EXPECTED_ROUTE=' + expected], sanitized)
            run(name, [str(target)])
        observer = build('observer' + suffix,
            ['tests/test_qwen_q8_weight_hint_plan.c', 'src/models/qwen_kernel_plan.c',
             'src/models/qwen_dense.c', 'src/models/qwen_q8_planar.c'], sanitized=sanitized)
        run('observer' + suffix, [str(observer)])
        owner = build('owner' + suffix,
            ['tests/test_qwen_q8_cu_automatic.c', 'src/models/qwen_q8_cu_submit.c',
             'src/models/qwen_vector.c'], ['-DLIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1'], sanitized)
        run('owner' + suffix, [str(owner)])
        run('owner-sticky-failure' + suffix, [str(owner), 'failed-residency'])
        vector = build('vector' + suffix, ['tests/test_qwen_vector.c', 'src/models/qwen_vector.c'],
                       sanitized=sanitized)
        run('vector' + suffix, [str(vector)])
    result = run('hint-without-CU', ['/usr/bin/clang', '-std=c17', '-Iinclude',
        '-DLIE_QWEN_Q8_WEIGHT_HINT_ENABLED=1', '-c', 'src/models/qwen_q8_cu_policy.c',
        '-o', str(T / 'invalid.o')], 'nonzero')
    assert b'The qualified weight hint requires the selected CU delivery' in result.stderr
    run('compose', ['python3', '-B', 'tools/qualification/q8-weight-cache-hint-compose.py',
        'kernels/hip/qwen_flash/q8_k_cooperative_body.inc',
        'kernels/hip/qwen_flash/vector.hip', str(T / 'composed')])
    composition = json.loads((T / 'composed/composition.json').read_bytes())
    assert composition['passed'] and composition['inverse_exact'] and composition['edits'] == 2
    assert not composition['actual_HIP_kernel_compiled'] and not composition['launch_verified']
    spec = importlib.util.spec_from_file_location('hint_composer', R / unchanged[-1])
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    native = (R / 'kernels/hip/qwen_flash/q8_k_cooperative_body.inc').read_bytes()
    negatives = 0
    for before, after in module.EDITS:
        for mutation in (native.replace(before.encode(), b'/*missing anchor*/'),
                         native + b'\n' + before.encode(), native + b'\n' + after.encode()):
            try: module.compose(mutation)
            except ValueError: negatives += 1
            else: raise AssertionError('Accepted ambiguous materializer')
    assert negatives == 6

sources.update(['include/lie/qwen_matrix.h', 'adapters/gufo_matrix_plan.hpp',
    'cmake/qwen-q8-cu-mode.cmake', 'cmake/qwen-matrix.cmake', 'CMakeLists.txt',
    'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json',
    'tests/qwen_q8_k_cooperative_recipe.cmake', 'third_party/gufo/qwen-q8-weight-hint.json'])
for key in ('component_record', 'model_route_record', 'model_performance_record'):
    provenance = json.loads((R / 'third_party/gufo/qwen-q8-weight-hint.json').read_bytes())
    assert (R / provenance['records_directory'] / provenance[key]).is_file(), key
out = dict(passed=True, GPU_used=False, actual_local_compiler=True,
    actual_commands=len(commands), actual_executions=14, ASan_UBSan=True,
    CMake_CTest_executed=False, HIP_build_executed=False,
    production_adapter_link_verified=False, actual_GPU_route_verified=False,
    default_artifact_changed=False, observer_cases_per_build=1728,
    compile_failure_control=True, composition_negative_controls=negatives,
    numerical_and_C17_submit_sources_unchanged=unchanged,
    composition=composition, source_sha256={n: sha(R / n) for n in sorted(sources)},
    driver_sha256=sha(Path(__file__)), future_grant=False)
(H / 'host-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('source_sha256', 'composition',
    'numerical_and_C17_submit_sources_unchanged')}))
