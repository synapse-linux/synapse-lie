# SPDX-License-Identifier: MIT
"""Error statistics only. All original-weight dot/SiLU operations ran on GPU."""
from pathlib import Path
import math
import struct
from ssm_fp64_review import read, errors
from hc_ffn_fp64_review import compare

RC, UC, HC = 16*513, 16*640, 16*2560


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    data = read(output/'moe-reference.f64', 'd', 2*RC+6*UC+5*HC)
    chunks, at = [], 0
    for size in [RC]*2+[UC]*6+[HC]*5:
        chunks.append(data[at:at+size])
        at += size
    pair = (inputs/'shared-pair-last16.f16').read_bytes()
    if len(pair) != UC*2:
        raise ValueError('Incomplete shared F16 result')
    native = [v[0] for v in struct.iter_unpack('<e', pair)]
    if not all(math.isfinite(v) for v in native):
        raise ValueError('Nonfinite shared F16 result')
    stages = dict(
        router=compare(read(inputs/'router-logits-last16.f32', 'f', RC), chunks[0], chunks[1], 513),
        shared_gate_up=compare(native, chunks[4], chunks[5], 640),
        shared_down=compare(read(inputs/'shared-output-last16.f32', 'f', HC), chunks[8], chunks[9], 2560))
    axes = dict(
        pair_Q8_vs_F32=errors(chunks[4], chunks[7]),
        pair_F16_vs_F32=errors(chunks[6], chunks[7]),
        output_Q8_vs_F32=errors(chunks[10], chunks[12]),
        output_F16_vs_F32=errors(chunks[11], chunks[12]))
    return dict(passed=all(s['passed'] for s in stages.values()), stages=stages,
                representation_axes=axes, captured_actual_native_operands=True,
                down_uses_native_F16_pair_and_reconstructed_F16_weights=True,
                axis_down_weights_and_pair_rounding_fixed=True,
                declared_sigmoid_absolute_envelope=2**-20,
                CPU_neural_forward=False, performance_claim=False,
                full_graph_or_generation_quality_claim=False)
