# SPDX-License-Identifier: MIT
"""Statistics and representation checks only; original arithmetic ran on GPU."""
from pathlib import Path
import math
import struct
from ssm_fp64_review import read, errors
from hc_ffn_fp64_review import compare

SLOTS, PC, DC, HC = 40, 25600, 102400, 10240


def half(path, count):
    data = Path(path).read_bytes()
    if len(data) != count * 2:
        raise ValueError('F16 operand size differs')
    values = [x[0] for x in struct.iter_unpack('<e', data)]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('F16 operand is nonfinite')
    return values


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    raw = read(output / 'moe-routed-reference.f64', 'd', 481440)
    chunks, at = [], 0
    for size in [SLOTS] * 3 + [PC] * 6 + [SLOTS] + [DC] * 3 + [HC] * 2:
        chunks.append(raw[at:at + size]); at += size
    ids = read(inputs / 'moe-selected-last4.i32', 'i', SLOTS)
    valid_ids = all(0 <= x < 512 for x in ids)
    selected = valid_ids and ids == chunks[0]
    swapped = [v for t in range(4) for v in ids[t*10:(t+1)*10][::-1]]
    id_control = swapped != list(chunks[0])
    stages = dict(
        topk_weights=compare(read(inputs/'moe-combine-weights-last4.f32', 'f', SLOTS), chunks[1], chunks[2], 10),
        iq2_gate_up=compare(read(inputs/'routed-pair-last4.f32', 'f', PC), chunks[5], chunks[6], 640),
        q2_down=compare(half(inputs/'routed-output-last4.f16', DC), chunks[10], chunks[11], 2560),
        moe_combine=compare(read(inputs/'moe-output-last4.f32', 'f', HC), chunks[13], chunks[14], 2560))
    packed = half(inputs/'routed-scaled-last4.f16', PC)
    inverse = read(inputs/'routed-inverse-last4.f32', 'f', SLOTS)
    pack_exact = packed == list(chunks[8]) and list(inverse) == list(chunks[9])
    pack_controls = dict(wrong_half_scale=[2*x for x in packed] != list(chunks[8]),
                         wrong_inverse=[2*x for x in inverse] != list(chunks[9]))
    return dict(passed=selected and id_control and pack_exact and all(pack_controls.values()) and all(x['passed'] for x in stages.values()),
                stages=stages, topk_exact_IDs=selected, topk_order_control_rejected=id_control,
                power_of_two_pack_exact=pack_exact, pack_controls=pack_controls,
                representation_axes=dict(iq2_reconstructed_half_vs_raw=errors(chunks[5], chunks[7]),
                                         q2_reconstructed_half_vs_raw=errors(chunks[10], chunks[12])),
                original_native_operand_boundaries=True, CPU_neural_forward=False,
                isolated_down_uses_native_scaled_input=True, final_uses_native_half_expert_output=True,
                declared_sigmoid_absolute_envelope=2**-20, performance_claim=False,
                full_graph_or_generation_quality_claim=False)
