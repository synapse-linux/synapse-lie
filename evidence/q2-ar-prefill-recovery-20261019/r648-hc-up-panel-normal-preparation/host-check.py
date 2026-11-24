# SPDX-License-Identifier: MIT
"""Focused real adapter/policy tests; fake GPU leaves and no model inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/hc-up-panel-normal-r648'
assert all(os.environ.get(k) == '-1' for k in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
files = ['include/lie/qwen_hc_up_panel_model.h', 'src/models/qwen_hc_up_panel_model.c',
    'adapters/hip/qwen-hc-up-panel-model.inc', 'adapters/hip/qwen-hc-up-panel-executor.inc',
    'tests/test_qwen_hc_up_panel_model.c', 'tests/test_qwen_hc_up_panel_adapter.cpp',
    'tests/qwen_hc_up_panel_delivery_policy.cmake', 'cmake/qwen-hc-up-panel-delivery.cmake',
    'tools/qualification/hc_up_panel_model/CMakeLists.txt', 'src/gpu_weight_mirror_owner.c',
    'src/gpu_weight_mirror_budget.c', 'src/gpu_resources.c', 'src/memory_live.c',
    'include/lie/gpu_weight_mirror_owner.h', 'include/lie/gpu_weight_mirror_budget.h']
pins = {}
for name in files:
    raw = (R / name).read_bytes()
    pins[name] = hashlib.sha256(raw).hexdigest()
    copy = H / 'host-inputs' / name
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(raw)
commands = []
for label, argv in [
    ('configure', ['cmake', '-G', 'Ninja', '-S', R / 'tools/qualification/hc_up_panel_model', '-B', B / 'host-contracts']),
    ('build', ['cmake', '--build', B / 'host-contracts', '--parallel', '2']),
    ('CTest', ['ctest', '--test-dir', B / 'host-contracts', '--output-on-failure', '--output-junit', H / 'host-tests.xml'])]:
    with (H / (label + '.log')).open('xb') as stream:
        code = subprocess.run(list(map(str, argv)), cwd=R, stdout=stream, stderr=subprocess.STDOUT, timeout=600).returncode
    commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=code))
    (H / 'host-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(commands[-1]), flush=True)
    if code:
        print((H / (label + '.log')).read_text()[-6000:], flush=True)
        raise SystemExit(code)
assert '100% tests passed, 0 tests failed out of 7' in (H / 'CTest.log').read_text()
for name, digest in pins.items():
    assert hashlib.sha256((R / name).read_bytes()).hexdigest() == digest, name
out = dict(passed=True, GPU_used=False, model_inference=False, performance_assessed=False,
    C17_CXX20=True, CPU_CTests=7, ASan_UBSan_LSan=True,
    normal_and_diagnostic_adapter_bodies_tested=True, normal_ignores_diagnostic_environment=True,
    model_target_memory_phase_failure_and_lifetime_contracts=True,
    source_sha256=pins, commands=commands, normal_artifact_selected=False, MTP_paused=True)
(H / 'host-checks.json').write_text(json.dumps(out, indent=2) + '\n')
