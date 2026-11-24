# SPDX-License-Identifier: MIT
"""Refuse unqualified imported objects and unsupported public target envelopes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
b = read(H / 'build-receipt.json')
assert b['passed'] and b['actual_public_runtime_target_host_objects_built']
for name, digest in b['source_sha256'].items():
    assert sha(R / name) == digest, name
qualified = R / b['qualified_object']['path']
native = R / 'build/ssm-grid4-normal-r654/f16_projection.hip.o'
script = H / 'object-check.cmake'
script.write_text('cmake_minimum_required(VERSION 3.21)\ninclude("${ROOT}/cmake/qwen-ssm-group8-model.cmake")\nif(BIND)\n lie_qwen_ssm_group8_bind_target(nonexistent "${ROOT}")\nelse()\n lie_qwen_ssm_group8_object_check("${ROLE}")\nendif()\n')
commands = []
def run(label, argv, expected):
    child = subprocess.run(argv, cwd=R, capture_output=True, text=True, timeout=60)
    (H / ('binding-' + label + '.stdout.log')).write_text(child.stdout)
    (H / ('binding-' + label + '.stderr.log')).write_text(child.stderr)
    commands.append(dict(label=label, argv=argv, actual_exit_code=child.returncode, expected_exit_code=expected))
    assert child.returncode == expected, (label, child.stderr)
base = ['cmake', '-DROOT=' + str(R)]
bad = H / 'unqualified-input.o'
bad.write_bytes(b'not a GPU-qualified numerical object\n')
for role, path in [('NATIVE', native), ('QUALIFIED', qualified)]:
    prefix = base + ['-DROLE=' + role]
    key = '-DLIE_QWEN_SSM_GROUP8_' + role + '_OBJECT='
    run(role + '-pin', prefix + [key + str(path), '-P', str(script)], 0)
    link = H / (role.lower() + '-linked.o')
    link.symlink_to(path)
    for label, value in [('missing', H / 'missing.o'), ('relative', Path('relative.o')), ('wrong', bad), ('symlink', link)]:
        run(role + '-' + label, prefix + [key + str(value), '-P', str(script)], 1)
run('unknown-role', base + ['-DROLE=other', '-P', str(script)], 1)
scope = base + ['-DBIND=ON', '-DENGINE_ENABLE_HIP=ON', '-DLIE_QWEN_Q2_OPTIMIZED=ON',
    '-DLIE_HIP_ARCHITECTURE=gfx1151', '-DLIE_QWEN_SSM_GROUP8_MODEL_SCREEN=ON']
for label, override in [('target', '-DLIE_HIP_ARCHITECTURE=gfx1100'), ('format', '-DLIE_QWEN_Q2_OPTIMIZED=OFF'),
                        ('CPU', '-DENGINE_ENABLE_HIP=OFF'), ('conflict', '-DLIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=ON'), ('other-screen', '-DLIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN=ON')]:
    run('scope-' + label, scope + [override, '-P', str(script)], 1)
run('normal-OFF-no-target-access', base + ['-DBIND=ON', '-DLIE_QWEN_SSM_GROUP8_MODEL_SCREEN=OFF', '-P', str(script)], 0)
out = dict(passed=True, GPU_used=False, configured_and_built_actual_public_target=True,
    qualified_object_refusals=8, unknown_role_refusals=1, unsupported_scope_refusals=5,
    normal_OFF_does_not_touch_target=True, commands=commands,
    build_receipt_sha256=sha(H / 'build-receipt.json'), source_sha256=b['source_sha256'],
    model_GPU_launch_verified=False, model_PP_TG_measured=False, goal_complete=False)
(H / 'binding-verification.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, refusing_controls=14, actual_public_objects_built=True)))
