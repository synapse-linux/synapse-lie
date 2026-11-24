# SPDX-License-Identifier: MIT
"""Validate normal-build inputs and real host regressions; no remote actions."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def workspace(name):
    h = E / name
    plan = read(h / 'masked-build-plan.json')
    return h / plan['label'] / 'workspace', plan


assert not (H / 'intake.json').exists()
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
host = E / 'r872-q8-weight-hint-normal-source/actual-host-2/host-checks.json'
qualified_host = read(host)
assert qualified_host['passed'] and qualified_host['ASan_UBSan']
for n, pin in qualified_host['source_sha256'].items():
    assert sha(R / n) == pin, n

p757, _ = workspace('r757-q8-cu-normal-build-r6')
p790, plan790 = workspace('r790-mtp-matrix-views-normal-build-r2')
p866, _ = workspace('r866-mini-context-server-build')
base = read(p757 / 'build-receipt.json')
mtp = read(p790 / 'build-receipt.json')
http = read(p866 / 'build/build-receipt.json')
assert base['passed'] and mtp['passed'] and http['passed']
assert base['actual_CTests'] == 26 and mtp['all39_GPU_images_exact']
assert http['all39_numerical_images_byte_identical'] and http['actual_CTests'] == 2

executor = (p790 / 'canonical-executor.cpp').read_text()
old = 'k_cooperative ? LIE_QWEN_DENSE_Q8_K_CU_MODE : LIE_QWEN_DENSE_Q8_VEC);'
new = 'k_cooperative ? lie_qwen_model_q8_cu_route() : LIE_QWEN_DENSE_Q8_VEC);'
assert executor.count(old) == 1 and new not in executor
expected = executor.replace(old, new)
assert expected.replace(new, old) == executor
assert expected.count('lie_gufo::unbound_matrix_view(') == 3
assert expected.count('ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase') == 2
assert expected.count('lie_hip_qwen_q8_vector_k_cooperative_automatic(w.data, q.data, out, &request, stream_)') == 1
with (H / 'expected-executor.cpp').open('x') as f:
    f.write(expected)

archive = p790 / mtp['archive']['path']
assert sha(archive) == mtp['archive']['sha256']
members = subprocess.check_output(['/usr/bin/ar', 't', str(archive)], text=True).splitlines()
assert len(members) == len(set(members))
for n in ('executor.cpp.o', 'q8-cu-mode-bound.o', 'q8_cu_residency.hip.o', 'qwen_q8_cu_submit.c.o'):
    assert members.count(n) == 1, n
assert 'qwen_q8_cu_policy.c.o' not in members
response = p866 / 'build/response.c.o'
assert response.is_file()
server_link = next(row for row in http['commands'] if row['name'] == 'link-server')
assert str(response).split('/workspace/')[-1] == 'build/response.c.o'
remote_response = next(x for x in server_link['argv'] if x.endswith('/build/response.c.o'))
assert 'lie-mini-context-server-build-20261107-r866' in remote_response
http_pin = read(E / 'r868-q8-weight-hint-symmetric-build/contract.json')['qualified_HTTP_response_object']
assert http_pin['path'] == remote_response and http_pin['sha256'] == sha(response)
for recipe in mtp['link_commands'].values():
    args = recipe['argv']
    assert sum(x.endswith('/build/model/libgufo_qwen38_flash_next.a') for x in args) == 1
    assert args.count('liblie_gufo.a') == 1
    assert sum(x.endswith('/build/model/libgufo_core.a') for x in args) == 1
    assert sum(x.endswith('/build/model/liblie_qwen_matrix.a') for x in args) == 1

commands = []


def run(name, argv):
    row = subprocess.run(list(map(str, argv)), cwd=R, capture_output=True, timeout=90)
    (H / (name + '.stdout')).write_bytes(row.stdout)
    (H / (name + '.stderr')).write_bytes(row.stderr)
    commands.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=row.returncode))
    (H / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert row.returncode == 0, (name, row.stderr.decode(errors='replace'))


assert Path('/usr/include/json-c/json.h').is_file()
files = ['src/models/qwen_kernel_plan.c', 'src/models/qwen_dense.c', 'src/models/qwen_q8_planar.c']
with tempfile.TemporaryDirectory(prefix='lie-r873-intake-') as temporary:
    t = Path(temporary)
    for mode in ('normal', 'sanitized'):
        flags = ['-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror', '-Iinclude', '-pthread']
        if mode == 'sanitized':
            flags += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-sanitize-recover=all']
        objects = []
        for i, source in enumerate(files):
            obj = t / (mode + str(i) + '.o')
            run('compile-' + mode + '-' + str(i), ['/usr/bin/clang', '-std=c17', *flags, '-c', source, '-o', obj])
            objects.append(obj)
        scope = t / ('scope-' + mode)
        run('compile-scope-' + mode, ['/usr/bin/clang++', '-std=c++20', *flags, '-Iadapters',
            'tests/test_qwen_matrix_scope.cpp', *objects, '-o', scope])
        run('scope-' + mode, [scope])
        http_test = t / ('http-' + mode)
        run('compile-http-' + mode, ['/usr/bin/clang', '-std=c17', *flags,
            '-D_POSIX_C_SOURCE=200809L', '-Isrc', '-ffunction-sections', '-fdata-sections',
            'tests/test_http_errors.c', 'src/http/response.c', '-Wl,--gc-sections', '-ljson-c', '-o', http_test])
        run('http-' + mode, [http_test])

source_files = files + ['tests/test_qwen_matrix_scope.cpp', 'tests/test_http_errors.c',
    'adapters/gufo_matrix_observer.hpp', 'adapters/gufo_matrix_plan.hpp', 'src/http/response.c',
    'include/lie/qwen_matrix.h', 'include/lie/kernel_plan.h',
    'cmake/qwen-q8-cu-mode.cmake', 'tools/qualification/q8_cu_normal/CMakeLists.txt']
out = dict(passed=True, GPU_used=False, remote_access=False,
    actual_host_executions=4, ASan_UBSan=True, CMake_CTest_executed=False,
    canonical_source_composition_executed=False, actual_normal_clients_linked=False,
    qualified_R790_model_archive_sha256=sha(archive),
    expected_executor_sha256=sha(H / 'expected-executor.cpp'),
    sole_executor_edit='Query the actual linked CU leaf instead of the old fixed host route ID',
    inverse_to_qualified_R790_exact=True, three_MTP_unbound_views_preserved=True,
    two_actual_ordinary_non_MTP_semantic_gates_preserved=True,
    actual_original_archive_members=members,
    original_C17_submit_and_host_only_residency_members_retained=True,
    normal_build_must_replace=['model:executor.cpp.o', 'model:q8-cu-mode-bound.o',
        'model:qwen_q8_cu_policy.c.o (new)', 'core:qwen_kernel_plan.c.o',
        'matrix:qwen_kernel_plan.c.o', 'adapter:gufo.cpp.o'],
    normal_build_must_keep_exact=['original38 device images', 'C17 submit object',
        'host-only residency object', 'all unaffected archive members', 'R866 HTTP response object'],
    HTTP_response_sha256=sha(response), qualified_HTTP_response_remote_path=remote_response,
    production_CMake_contract_expected_tests=38,
    adapter_recipe_status='Must recover or reproduce the qualified adapter compile recipe; ambient build.ninja is not accepted as qualification',
    before_stage_requirements=['R871 complete strong/release/external retirement',
        'fresh boot/registry/KFD/model/resource/thermal checks',
        'canonical CMake executor/header identity and real compiler command checks',
        'qualified hint function/metadata and all unaffected device images',
        'same provider, capability and observation objects in bench/server/captured'],
    source_sha256={n: sha(R / n) for n in source_files},
    receipt_sha256={str(p.relative_to(R)): sha(p) for p in
        (host, p757 / 'build-receipt.json', p790 / 'build-receipt.json', p866 / 'build/build-receipt.json')},
    actual_commands=commands, future_grant=False, frozen_GPU_plan=False,
    default_artifact_changed=False, driver_sha256=sha(Path(__file__)))
(H / 'intake.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: v for k, v in out.items() if k not in
    ('actual_commands', 'source_sha256', 'receipt_sha256', 'actual_original_archive_members')}))
