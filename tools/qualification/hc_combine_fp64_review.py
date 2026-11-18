# SPDX-License-Identifier: MIT
"""Error statistics on captured GPU arithmetic, never CPU neural forward."""
from pathlib import Path
import math
from ssm_fp64_review import read, errors

HIDDEN, STREAMS, ROWS = 2560, 4, 4
COUNT = HIDDEN * STREAMS * ROWS
U = 2**-24
NORMAL_RELATIVE = 3 * (HIDDEN * U / (1 - HIDDEN * U)) + 8 * U


def compare(native, reference, bounds, stride):
    measured = errors(native, reference, bounds)
    bad = list(native)
    bad[0] = math.nan
    alternatives = {'wrong_channel': native[1:] + native[:1],
                    'wrong_stream': native[stride:] + native[:stride],
                    'wrong_scale': [2*x for x in native], 'nonfinite': bad}
    refused = {key: errors(value, reference, bounds)['outside_predeclared_bound'] > 0
               for key, value in alternatives.items()}
    return dict(passed=measured['outside_predeclared_bound'] == 0 and all(refused.values()),
                measured=measured, negative_controls=refused)


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    residual = read(inputs/'hc-res-after-last4.f32', 'f', COUNT)
    normal = read(inputs/'hc-normal-last4.f32', 'f', COUNT)
    expected_residual = read(output/'residual.f64', 'd', COUNT)
    expected_normal = read(output/'normal.f64', 'd', COUNT)
    rb = read(output/'residual-bound.f64', 'd', COUNT)
    if any(x <= 0 for x in rb):
        raise ValueError('Invalid GPU residual error envelope')
    r = compare(residual, expected_residual, rb, HIDDEN)
    n = compare(normal, expected_normal,
                [abs(x)*NORMAL_RELATIVE+1e-12 for x in expected_normal], HIDDEN)
    return dict(passed=r['passed'] and n['passed'], residual=r, isolated_normalization=n,
                residual_sigmoid_absolute_weight_envelope=2**-18,
                normalization_relative_envelope=NORMAL_RELATIVE,
                normalization_input_is_captured_native_residual=True,
                CPU_neural_forward=False, full_graph_or_quality_claim=False,
                performance_claim=False)
