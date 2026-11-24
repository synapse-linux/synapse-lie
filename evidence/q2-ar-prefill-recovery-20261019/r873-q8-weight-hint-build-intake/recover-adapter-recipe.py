# SPDX-License-Identifier: MIT
"""Recover the executed control adapter recipe, not an ambient Ninja command."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert not (H / 'adapter-recipe.json').exists()
intake = read(H / 'intake.json')
assert intake['passed'] and not intake['remote_access']
p = E / 'r821-q8-compatible-model-build'
plan = read(p / 'masked-build-plan.json')
root = p / plan['label']
verified = read(p / 'verification.json')
assert verified['passed'] and verified['external_passed']
strong = read(root / 'strong-closure.json')
assert sha(root / 'strong-closure.json') == verified['strong_sha256']
receipt = root / 'workspace/build/build-receipt.json'
assert strong['artifact_hashes']['workspace/build/build-receipt.json'] == sha(receipt)
value = read(receipt)
assert value['passed'] and value['actual_CTests'] == 13
commands = value['model_compile_commands']
control = commands['control-adapter']
candidate = commands['candidate-adapter']
prefix = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/workspace'
off = '-DLIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN=0'
on = '-DLIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN=1'
assert control.count(off) == candidate.count(on) == 1
inverse = [arg.replace('/build/candidate/', '/build/control/') for arg in candidate]
inverse[inverse.index(on)] = off
assert inverse == control
assert control[0] == '/usr/bin/c++' and '-std=c++20' in control
for feature in ('LIE_MTP', 'LIE_QWEN_Q2_OPTIMIZED', 'LIE_DS4_RUNTIME_CACHE',
                'LIE_C17_SAMPLING', 'LIE_C17_QWEN_TOKENIZER', 'LIE_GUFO_STATE_ACCESS'):
    assert '-D' + feature + '=1' in control, feature
assert control[control.index('-c') + 1] == prefix + '/adapters/gufo.cpp'
assert control[control.index('-o') + 1] == prefix + '/build/control/gufo.cpp.o'
normal = [arg.replace(prefix, '<WORKSPACE>') for arg in control if arg != off]
identity = [arg for arg in normal if arg.startswith('-DLIE_PROVIDER_NUMERICAL_ID=')]
assert len(identity) == 1
normal[normal.index(identity[0])] = '-DLIE_PROVIDER_NUMERICAL_ID="<CANONICAL_PROVIDER_NUMERICAL_ID>"'
normal[normal.index('-o') + 1] = '<WORKSPACE>/build/model/gufo.cpp.o'
assert not any('GENERIC_CU_MODEL_SCREEN' in arg for arg in normal)
assert not any(arg.startswith('-O') for arg in normal)
# No inference that a different optimization level is an equivalent recipe.
# The recorded control did not request an -O level; preserve that for delivery.
out = dict(passed=True, GPU_used=False, remote_access=False,
    actual_historical_command=True, source_receipt=str(receipt.relative_to(R)),
    source_receipt_sha256=sha(receipt), source_strong_sha256=verified['strong_sha256'],
    historical_actual_CTests=value['actual_CTests'], control_argv=control,
    candidate_inverse_exact=True, normal_argv_template=normal,
    removed_private_false_flag=off, all_feature_flags_preserved=True,
    optimization_flags_changed=False, compiler_executed_now=False,
    current_normal_adapter_compile_verified=False, current_normal_link_verified=False,
    required_current_metadata='Resolve CANONICAL_PROVIDER_NUMERICAL_ID with the actual current CMake numerical identity; do not copy the old identifier',
    required_current_headers='Staged current owned headers and exact R790 vendor with the one proved route-query edit; not the R821 private vendor headers',
    before_freeze=['Reproduce canonical current executor/header composition',
        'Ensure exactly this adapter archive is linked in bench/server/captured',
        'Bind the actual CMake-produced hint capability and numerical leaf',
        'Retain the exact R866 response object in the server',
        'R871 strong/release/external retirement and fresh live admission'],
    no_remote_action_authorized_by_template=True, frozen_GPU_plan=False,
    future_grant=False, source_sha256=sha(Path(__file__)))
(H / 'adapter-recipe.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('control_argv','normal_argv_template')}))
