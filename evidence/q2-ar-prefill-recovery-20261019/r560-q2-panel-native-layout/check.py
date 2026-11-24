# SPDX-License-Identifier: MIT
"""Price the reached native consumer and qualify raw-byte address adapters."""
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
P = E/'r559-q2-panel-short-model256k'
B = R/'build/q2-panel-native-layout-r560'
read = lambda path: json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
p = read(P/'window-plan.json')
v = read(P/'verification.json')
assert v['passed'] and v['external_passed'] and read(P/'independent-exact-CPU-replay.json')['passed']
root = P/p['label']
strong = read(root/'strong-closure.json')
assert sha(root/'strong-closure.json') == v['strong_sha256']
assert sha(root/'independent-review.json') == strong['artifact_hashes']['independent-review.json']
spec = importlib.util.spec_from_file_location('closed_profile_attribution', P/'attribute-result.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
saved = read(root/'independent-review.json')['profiles'][0]
relative = Path(saved['path'])
assert not relative.is_absolute() and '..' not in relative.parts
assert sha(root/relative) == saved['sha256'] == strong['artifact_hashes'][str(relative)]
observed = a.inspect_trace(root/relative, saved)
target = [row for row in observed['kernels'] if row['phase'] == 'decode_diagnostic' and '::Q2DownRowsKernel<' in row['symbol']]
assert target and sum(x['calls'] for x in target) == 48
decode = next(x for x in observed['phases'] if x['phase'] == 'decode_diagnostic')
priced = dict(stored_type='Q2_K', original_GGUF_type=10, layers=48, experts=512,
    active_slot_count=10, m=2560, stored_k=768, logical_k=640,
    source_block_bytes=84, physical_blocks_per_row=3,
    complete_original_tensor_bytes_per_layer=512*2560*3*84,
    complete_original_tensor_bytes_all_layers=48*512*2560*3*84,
    logical_requested_weight_span_per_diagnostic_step=48*10*2560*3*84,
    exact_physical_transactions_measured=False, DRAM_bandwidth=None,
    DRAM_ceiling=None, diagnostic_steps=1, actual_calls=48,
    target_kernel_ns=sum(x['kernel_ns'] for x in target), complete_decode_kernel_ns=decode['kernel_ns'],
    target_share_percent=sum(x['kernel_ns'] for x in target)*100/decode['kernel_ns'],
    actual_symbol_and_geometry=target)
assert priced['complete_original_tensor_bytes_all_layers'] == p['mirror_bytes'] == 15854469120
(H/'reached-native-cost.json').write_text(json.dumps(priced, indent=2)+'\n')
commands = []
assert not B.exists(), 'Keep prior build failures intact'


def run(name, argv):
    with (H/(name+'.log')).open('xb') as log:
        result = subprocess.run(list(map(str, argv)), cwd=R, stdout=log, stderr=subprocess.STDOUT)
    commands.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    print(name, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


run('configure', ['cmake', '-S', R/'tools/qualification/q2_panel_native_layout', '-B', B,
    '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
run('build', ['cmake', '--build', B, '-j', '2'])
run('CTest', ['ctest', '--test-dir', B, '-V', '--output-on-failure', '--output-junit', H/'CTest.xml'])
for group in ['source_sha256', 'source_dependencies_sha256']:
    for name, digest in p[group].items():
        assert sha(R/name) == digest, name
sources = ['tools/qualification/q2-panel-native-map.h', 'tools/qualification/test-q2-panel-native-map.c',
    'tools/qualification/q2_panel_native_layout/CMakeLists.txt', 'tools/qualification/q2-weight-panel-map.h',
    'kernels/hip/quantized_dot.hpp', 'kernels/hip/packed_dot.hpp',
    'kernels/hip/qwen_flash/moe_vector.hpp', 'kernels/hip/qwen_flash/moe_vector.hip',
    'kernels/hip/qwen_flash/routed.hpp', 'src/models/qwen_moe_vector.c',
    'src/models/qwen_q2_panel_owner.c', 'adapters/hip/qwen-q2-panel-model.inc',
    'adapters/hip/qwen-q2-panel-executor.inc']
record = dict(schema='synapse-lie.q2-panel-native-layout.v1', passed=True,
    state='RAW_BYTE_ADDRESS_ADAPTER_CPU_QUALIFIED_GPU_AND_MODEL_PENDING',
    GPU_used=False, CPU_model_forward=False, normal_default_changed=False,
    original_decoder_and_numerical_sources_unchanged=True, R559_inputs_unchanged=True,
    source_sha256={name: sha(R/name) for name in sources},
    existing_packer_and_permutation_reused=True, byte_field_adapter_not_new_quantization=True,
    normal_and_ASan_UBSan_LSan_cases=2, source_and_K_padding_preserved=True,
    source_script_sha256=sha(Path(__file__)), reached_native_price=priced,
    command_exits=[x['actual_exit_code'] for x in commands],
    source_reference=dict(plan_sha256=sha(P/'window-plan.json'), strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'], trace_sha256=saved['sha256']),
    numerical_reduction_qualified=False, GPU_native_adapter_implemented=False,
    model_upload_replaced=False, duplicated_resident_bytes_removed=0,
    remaining=['Adapt the existing scalar Q2 dot loader only; preserve dot/FMA/reduction and native controls.',
        'Audit every other Q2 down caller, including generic prefill and unsupported regimes, before a single-layout model upload.',
        'Qualify actual GPU complete outputs, tails, inactive slots, refresh/graphs, failures and timing before model admission.',
        'Implement bounded single-copy upload and source/graph ownership before claiming the duplicate allocation removed.',
        'Expose actual typed layout/selection/fallback through the common C17 kernel plan.'],
    MTP_optimization_paused=True, future_grant=False)
output = R/'docs/development/validation/qwen-q2-panel-native-layout-2026-10-29.json'
output.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(dict(passed=True, GPU_used=False, output=str(output), target_cost=priced['target_kernel_ns'],
    target_share_percent=priced['target_share_percent'], no_actual_memory_saving_claim=True)))
