# SPDX-License-Identifier: MIT
"""Fixed-operand GPU result error analysis; no CPU model forward."""
from pathlib import Path
import math
from ssm_fp64_review import read, errors

M, K, N = 2560, 6144, 4
U32, U64 = 2**-24, 2**-53
GAMMA = K*U32/(1-K*U32) + K*U64/(1-K*U64)


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    native = read(inputs/'gdn-output-last4.f32', 'f', N*M)
    rounded = read(output/'rounded.f64', 'd', N*M)
    exact = read(output/'exact-weight.f64', 'd', N*M)
    l1 = read(output/'l1.f64', 'd', N*M)
    if any(x < 0 for x in l1):
        raise ValueError('Negative GPU L1 sum')
    bounds = [GAMMA*x+1e-12 for x in l1]
    measured = errors(native, rounded, bounds)
    damaged = list(native)
    damaged[0] = math.nan
    alternatives = {'wrong_channel': native[1:]+native[:1],
                    'wrong_token_row': native[M:]+native[:M],
                    'wrong_scale': [2*x for x in native], 'nonfinite': damaged}
    negatives = {key: errors(value, rounded, bounds)['outside_predeclared_bound'] > 0
                 for key, value in alternatives.items()}
    return dict(passed=measured['outside_predeclared_bound'] == 0 and all(negatives.values()),
                native_vs_matched_rounded_FP64=measured,
                weight_rounding_axis=errors(rounded, exact),
                negative_controls=negatives, relative_L1_bound=GAMMA,
                absolute_bound=1e-12, CPU_neural_forward=False,
                native_activation_input_held_fixed=True,
                full_graph_or_quality_claim=False, performance_claim=False)
