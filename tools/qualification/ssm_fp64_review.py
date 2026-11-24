# SPDX-License-Identifier: MIT
"""Offline error analysis of GPU-computed projections; no CPU neural forward."""
import array
import math
from pathlib import Path

M, K, N, C = 16384, 2560, 4, 10240
U32, U64 = 2**-24, 2**-53
GAMMA = K*U32/(1-K*U32) + K*U64/(1-K*U64)


def read(path, code, count):
    result = array.array(code)
    result.frombytes(Path(path).read_bytes())
    if len(result) != count or not all(math.isfinite(x) for x in result):
        raise ValueError('Nonfinite or incomplete GPU operand/result')
    return result


def errors(actual, expected, bounds=None):
    if len(actual) != len(expected) or not actual:
        raise ValueError('Empty or different comparison dimensions')
    maximum, squared, reference, bad, over = 0., 0., 0., 0, 0.
    for i, (a, b) in enumerate(zip(actual, expected)):
        d = abs(a-b)
        if not math.isfinite(d):
            bad += 1
            continue
        maximum = max(maximum, d)
        squared += d*d
        reference += b*b
        if bounds is not None:
            bound = bounds[i]
            if not math.isfinite(bound) or bound <= 0:
                raise ValueError('Invalid predefined comparison bound')
            over = max(over, d/bound)
            bad += d > bound
    return dict(elements=len(actual), max_absolute=maximum,
                RMS=math.sqrt(squared/len(actual)),
                relative_L2=math.sqrt(squared/reference) if reference else None,
                outside_predeclared_bound=bad, maximum_bound_fraction=over)


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    native = read(inputs/'ssm-raw-last3.f32', 'f', 3*M)
    activated = read(inputs/'ssm-convolved-last.f32', 'f', C)
    coefficients = read(inputs/'ssm-conv-weights.f32', 'f', 4*C)
    rounded = read(output/'rounded-raw.f64', 'd', N*M)
    l1 = read(output/'l1-raw.f64', 'd', N*M)
    if any(v < 0 for v in l1):
        raise ValueError('GPU L1 result is negative')
    bounds = [GAMMA*x+1e-12 for x in l1]
    raw = errors(native, rounded[M:], bounds[M:])
    ra = read(output/'rounded-activated.f32', 'f', C)
    # Bound propagation only: this is not a CPU convolution or activation.
    # SiLU Lipschitz factor 2 is conservative; native/shared F32 activation
    # allowance is 16u*max(1,|a|). No bound is widened after observing data.
    gamma4 = 4*U32/(1-4*U32)
    conv_bounds = []
    for i in range(C):
        propagated, round_sum = 0., 0.
        for j in range(4):
            w = abs(coefficients[4*i+j])
            propagated += w*bounds[j*M+i]
            round_sum += w*(abs(rounded[j*M+i])+bounds[j*M+i])
        conv_bounds.append(2*(propagated+gamma4*round_sum)+16*U32*max(1,abs(ra[i])))
    conv = errors(activated, ra, conv_bounds)
    negatives = {}
    negatives['wrong_channel'] = errors(native[1:]+native[:1], rounded[M:], bounds[M:])['outside_predeclared_bound'] > 0
    negatives['wrong_row'] = errors(native, rounded[:3*M], bounds[:3*M])['outside_predeclared_bound'] > 0
    negatives['wrong_scale'] = errors([2*x for x in native], rounded[M:], bounds[M:])['outside_predeclared_bound'] > 0
    damaged = list(native)
    damaged[0] = math.nan
    negatives['nonfinite'] = errors(damaged, rounded[M:], bounds[M:])['outside_predeclared_bound'] > 0
    negatives['wrong_convolution_channel'] = errors(activated[1:]+activated[:1], ra, conv_bounds)['outside_predeclared_bound'] > 0
    exact = read(output/'exact-weight-raw.f64', 'd', N*M)
    full = read(output/'full-input-raw.f64', 'd', N*M)
    axes = dict(weight_representation=errors(rounded,exact),
                input_representation=errors(exact,full))
    return dict(passed=raw['outside_predeclared_bound']==0 and conv['outside_predeclared_bound']==0 and all(negatives.values()),
                raw_native_vs_rounded_FP64=raw,
                convolution_native_vs_rounded_FP64_shared_SiLU=conv,
                representation_axes=axes, negative_controls=negatives,
                raw_relative_L1_bound=GAMMA, absolute_bound=1e-12,
                activation_independently_verified=False,
                full_graph_or_quality_claim=False, CPU_neural_forward=False,
                performance_claim=False)
