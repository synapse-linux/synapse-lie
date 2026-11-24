# SPDX-License-Identifier: MIT
"""Exercise the exact retained model-owner object with mocked numerical leaves."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
P = E / 'r790-mtp-matrix-views-normal-build-r2'
N = E / 'r757-q8-cu-normal-build-r6'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
local = H / 'local-imported-owner'
local.mkdir(exist_ok=False)
pp, np = read(P / 'masked-build-plan.json'), read(N / 'masked-build-plan.json')
pw, nw = P / pp['label'] / 'workspace', N / np['label'] / 'workspace'
archive = pw / 'build/model/libgufo_qwen38_flash_next.a'
native_archive = nw / 'build/model/libgufo_qwen38_flash_next.a'
member = 'qwen_q8_cu_submit.c.o'
owner = local / member
raw = subprocess.check_output(['/usr/bin/ar', 'p', str(archive), member])
assert raw == subprocess.check_output(['/usr/bin/ar', 'p', str(native_archive), member])
owner.write_bytes(raw)
commands = []


def run(name, argv, env=None):
    argv = list(map(str, argv))
    q = subprocess.run(argv, capture_output=True, env=env, timeout=60)
    (local / (name + '.stdout')).write_bytes(q.stdout)
    (local / (name + '.stderr')).write_bytes(q.stderr)
    commands.append(dict(name=name, argv=argv, actual_exit_code=q.returncode))
    (H / 'parent-owner-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert q.returncode == 0, name
    return q.stdout


symbols = run('parent-owner-symbols', ['/usr/bin/nm', '-g', owner]).decode()
assert ' U lie_hip_qwen_q8_cu_mode_enqueue' in symbols
assert ' T lie_hip_qwen_q8_vector_k_cooperative_automatic' in symbols
assert ' T lie_hip_qwen_q8_cu_mode_enqueue' not in symbols
sources = [R / 'tools/qualification/test-q8-weight-cache-hint-model.c',
           R / 'tools/qualification/q8-weight-cache-hint-model-submit.c',
           R / 'src/models/qwen_vector.c']
exe = local / 'test-imported-owner'
run('compile-imported-owner', ['/usr/bin/clang', '-O3', '-std=c17', '-Wall', '-Wextra',
    '-Werror', '-Wpedantic', '-pthread', '-UNDEBUG', '-DLIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1',
    '-I' + str(R / 'include'), '-I' + str(R / 'tools/qualification'),
    '-Wl,--wrap=lie_hip_qwen_q8_cu_mode_enqueue', *sources, owner, '-o', exe])
for setting in ['unset', '0', '1', 'invalid', 'empty']:
    for state in ['ready', 'failed-parent', 'failed-hint']:
        env = dict(os.environ)
        env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT', None)
        env.pop('LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS', None)
        if setting != 'unset':
            env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT'] = '' if setting == 'empty' else setting
        argv = [exe] + ([] if state == 'ready' else [state])
        result = json.loads(run(setting + '-' + state, argv, env))
        assert result['passed'] and not result['GPU_used'] and result['matched_submissions'] == 256
c = read(H / 'contract.json')
cpp = pw / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
code = cpp.read_text()
assert sha(cpp) == c['actual_selected_executor_source_sha256']
assert code.count('ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase') == 2
assert code.count('lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode)') == 1
assert code.count('lie_hip_qwen_q8_vector_k_cooperative_automatic(w.data, q.data, out, &request, stream_)') == 1
r = dict(passed=True, CPU_only=True, actual_parent_archive_sha256=sha(archive),
    actual_owner_member=member, actual_owner_member_sha256=sha(owner),
    R790_owner_identical_to_R757=True, owner_has_undefined_leaf_reference=True,
    exact_retained_owner_linked=True, actual_executions=15, actual_compile_commands=1,
    numerical_leaves_mocked=True, numerical_GPU_execution=False, model_link_tested=False,
    selected_model_caller_source_sha256=sha(cpp), actual_semantic_exclusions_retained=True,
    test_source_sha256={str(p.relative_to(R)):sha(p) for p in sources},
    archive_sha256=sha(H / 'package/workspace.tar.gz'),
    remote_stage=False, admission=False, future_grant=False)
(H / 'parent-owner-link-intake.json').write_text(json.dumps(r, indent=2) + '\n')
print(json.dumps(r))
