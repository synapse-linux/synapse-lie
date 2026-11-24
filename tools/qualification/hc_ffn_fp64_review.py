# SPDX-License-Identifier: MIT
"""Error statistics on independent GPU results, not CPU neural forward."""
from pathlib import Path
import math
from ssm_fp64_review import read, errors

ROWS, HIDDEN, RANK = 16, 2560, 320
DC, MC, IC = ROWS*RANK, ROWS*HIDDEN, ROWS*12


def compare(native, reference, bounds, stride):
    measured = errors(native, reference, bounds)
    bad = list(native)
    bad[0] = math.nan
    alternatives = {'wrong_channel': native[1:]+native[:1],
                    'wrong_row': native[stride:]+native[:stride],
                    'wrong_scale': [2*x for x in native], 'nonfinite': bad}
    refused = {key: errors(value, reference, bounds)['outside_predeclared_bound'] > 0
               for key, value in alternatives.items()}
    return dict(passed=measured['outside_predeclared_bound'] == 0 and all(refused.values()),
                measured=measured, negative_controls=refused)


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    raw = read(output/'ffn-reference.f64', 'd', 4*DC+6*MC+2*IC)
    sizes = [DC]*4+[MC]*2+[IC]*2+[MC]*4
    chunks, offset = [], 0
    for size in sizes:
        chunks.append(raw[offset:offset+size])
        offset += size
    stages = {}
    for name, file, count, stride, a in [
            ('down', 'ffn-down-last16.f32', DC, RANK, 0),
            ('isolated_silu', 'ffn-silu-last16.f32', DC, RANK, 2),
            ('up_and_mix', 'ffn-mixed-last16.f32', MC, HIDDEN, 4),
            ('inject_partials', 'ffn-inject-last16.f32', IC, 12, 6),
            ('packed_Q8_view', 'ffn-mixed-last16.f32', MC, HIDDEN, 8)]:
        native = read(inputs/file, 'f', count)
        stages[name] = compare(native, chunks[a], chunks[a+1], stride)
    scale = errors(chunks[10], [0.]*MC, chunks[11])
    scale_bad = errors([2*x for x in chunks[11]], [0.]*MC, chunks[11])
    passed = all(x['passed'] for x in stages.values()) and scale['outside_predeclared_bound'] == 0
    return dict(passed=passed and scale_bad['outside_predeclared_bound'] == MC,
                stages=stages, packed_Q8_scale=scale,
                scale_negative_control_refused=scale_bad['outside_predeclared_bound'] == MC,
                declared_sigmoid_absolute_envelope=2**-20,
                Q8_quantization_is_lossy=True,
                captured_actual_native_operands=True,
                isolated_SiLU_uses_native_down=True,
                mixed_uses_captured_low_F16=True,
                no_entire_chain_error_or_quality_claim=True,
                CPU_neural_forward=False, performance_claim=False)
