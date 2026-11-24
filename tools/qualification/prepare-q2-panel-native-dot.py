# SPDX-License-Identifier: MIT
"""Generate two exact native-dot bodies with reversible weight-address edits."""
import hashlib
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
B = Path(sys.argv[1]).resolve()
B.mkdir(parents=True, exist_ok=True)
source = (R/'kernels/hip/quantized_dot.hpp').read_text()
start = source.index('static __device__ __forceinline__ float vec_dot_q2_K_q8_1(')
end = source.index('static __device__ __forceinline__ float vec_dot_q3_K_q8_1(', start)
original = source[start:end]
assert original.count('vec_dot_q2_K_q8_1(') == 1
edits = [
    ('float vec_dot_q2_K_q8_1(', 'float lie_q2_panel_native_dot('),
    ('    const block_q2_K * bq2_K = (const block_q2_K *) vbq + kbx;',
     '    const auto * panel = static_cast<const unsigned char *>(vbq);\n'
     '    const auto offsets = lie_q2_panel_load_make(static_cast<uint32_t>(kbx), static_cast<uint32_t>(iqs));\n'
     '    half2 dm2;\n'
     '    __builtin_memcpy(&dm2, panel + offsets.dm, sizeof dm2);'),
    ('    const uint8_t * scales = bq2_K->scales + scale_offset;',
     '    const uint8_t * scales = panel + offsets.scales + scale_offset;'),
    ('    const int v = get_int_b4(bq2_K->qs, iqs);',
     '    int v;\n'
     '    __builtin_memcpy(&v, panel + offsets.code, sizeof v);'),
    ('return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);',
     'return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, dm2, d8);'),
]
candidate = original
for old, new in edits:
    assert candidate.count(old) == 1, old
    candidate = candidate.replace(old, new)
recovered = candidate
for old, new in reversed(edits):
    assert recovered.count(new) == 1
    recovered = recovered.replace(new, old)
assert recovered == original
control = original.replace('float vec_dot_q2_K_q8_1(', 'float lie_q2_panel_rowmajor_dot(')
for name, text in [('q2-panel-native-dot-body.inc', candidate), ('q2-panel-rowmajor-dot-body.inc', control)]:
    (B/name).write_text('// SPDX-License-Identifier: MIT\n// ggml authors; original MIT notice in kernels/hip/quantized_dot.hpp.\n'+text)
record = dict(passed=True, GPU_used=False, original_source='kernels/hip/quantized_dot.hpp',
    original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
    original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
    exact_reversible_weight_address_edits=True, weight_edits=len(edits)-1,
    original_Q8_input_loop_and_dot_helper_unchanged=True,
    numerical_reduction_tested=False,
    outputs={name:hashlib.sha256((B/name).read_bytes()).hexdigest() for name in [
        'q2-panel-native-dot-body.inc', 'q2-panel-rowmajor-dot-body.inc']})
(B/'q2-panel-dot-source.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
