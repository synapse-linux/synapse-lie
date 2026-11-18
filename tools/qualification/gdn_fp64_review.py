# SPDX-License-Identifier: MIT
"""Review saved GPU results. CPU computes errors/invariants, never a forward."""
import array
import math
import struct
from pathlib import Path

T, KH, VH, D = 2048, 16, 48, 128
LIMITS = dict(raw_relative_L2=1e-4, raw_max_scaled=1e-3,
              state_relative_L2=1e-4, state_max_scaled=1e-3,
              epilogue_relative_L2=1e-3, epilogue_max_scaled=1.5e-3,
              QK_norm_residual=4*(128*2**-24)/(1-128*2**-24),
              KQ_gamma=(128*2**-24)/(1-128*2**-24), KQ_absolute=1e-12)


def read(path, code, count):
    a = array.array(code)
    a.frombytes(Path(path).read_bytes())
    if len(a) != count or not all(math.isfinite(v) for v in a):
        raise ValueError('Nonfinite or incomplete GDN result')
    return a


def compare(a, b, relative, scaled):
    if not a or len(a) != len(b):
        raise ValueError('Comparison geometry differs')
    maximum, square, denominator, ratio, nonfinite = 0., 0., 0., 0., 0
    for x, y in zip(a, b):
        delta = abs(x-y)
        if not math.isfinite(delta):
            nonfinite += 1
            continue
        maximum = max(maximum, delta)
        square += delta*delta
        denominator += y*y
        ratio = max(ratio, delta/max(1., abs(y)))
    rel = math.sqrt(square/denominator) if denominator else (0. if square == 0 else math.inf)
    return dict(passed=not nonfinite and rel <= relative and ratio <= scaled,
                elements=len(a), nonfinite=nonfinite, max_absolute=maximum,
                RMS=math.sqrt(square/len(a)), relative_L2=rel, max_scaled=ratio,
                predefined_relative_L2_limit=relative, predefined_scaled_limit=scaled)


def review(inputs, output):
    inputs, output = Path(inputs), Path(output)
    raw = read(inputs/'gdn-raw.f32', 'f', T*VH*D)
    reference = read(output/'gdn-raw.f64', 'd', T*VH*D)
    raw_result = compare(raw, reference, LIMITS['raw_relative_L2'], LIMITS['raw_max_scaled'])
    # Wrong mapping controls inspect the first full physical row. Existence of
    # one mismatch is sufficient for rejection; positive coverage stays complete.
    negatives = dict(
        wrong_head=any(abs(raw[i]-reference[(i+D) % (VH*D)])/max(1.,abs(reference[(i+D) % (VH*D)])) > LIMITS['raw_max_scaled'] for i in range(VH*D)),
        wrong_token_row=any(abs(raw[i]-reference[VH*D+i])/max(1.,abs(reference[VH*D+i])) > LIMITS['raw_max_scaled'] for i in range(VH*D)),
        wrong_scale=any(abs(raw[i]*2-reference[i])/max(1.,abs(reference[i])) > LIMITS['raw_max_scaled'] for i in range(VH*D)),
        nonfinite=not compare([math.nan],[1.],1e-4,1e-3)['passed'])
    del raw, reference
    state = read(inputs/'gdn-state-after.f32', 'f', VH*D*D)
    state_reference = read(output/'gdn-state-after.f64', 'd', VH*D*D)
    state_result = compare(state, state_reference, LIMITS['state_relative_L2'], LIMITS['state_max_scaled'])
    del state, state_reference
    scales = read(inputs/'gdn-scales.f32', 'f', T*KH*3)
    stats = read(output/'gdn-prep-stats.f64', 'd', T*KH*4)
    eps = struct.unpack('<f', struct.pack('<f', 1e-6))[0]
    bad, norm_max, kq_max = 0, 0., 0.
    for i in range(T*KH):
        inv_k, q_scale, kq = scales[i*3:i*3+3]
        qq, kk, ref_kq, l1 = stats[i*4:i*4+4]
        if qq < 0 or kk < 0 or l1 < 0:
            raise ValueError('Negative squared/L1 norm')
        qerr = abs(q_scale*q_scale*(qq+eps)*D-1)
        kerr = abs(inv_k*inv_k*(kk+eps)-1)
        bound = LIMITS['KQ_gamma']*l1+LIMITS['KQ_absolute']
        dot_fraction = abs(kq-ref_kq)/bound
        norm_max = max(norm_max, qerr, kerr)
        kq_max = max(kq_max, dot_fraction)
        bad += qerr > LIMITS['QK_norm_residual'] or kerr > LIMITS['QK_norm_residual'] or dot_fraction > 1
    negatives['wrong_normalization_scale'] = abs(4*scales[0]**2*(stats[1]+eps)-1) > LIMITS['QK_norm_residual']
    prep = dict(passed=bad == 0, key_head_rows=T*KH, failures=bad,
                max_squared_norm_residual=norm_max, max_KQ_error_bound_fraction=kq_max,
                decay_and_beta_independently_verified=False)
    native_half = array.array('d', (x[0] for x in struct.iter_unpack('<e',(inputs/'gdn-output-last.f16').read_bytes())))
    expected = read(output/'gdn-epilogue-last.f64', 'd', VH*D)
    if len(native_half) != VH*D or not all(math.isfinite(x) for x in native_half):
        raise ValueError('Native F16 epilogue incomplete or nonfinite')
    epilogue = compare(native_half, expected, LIMITS['epilogue_relative_L2'], LIMITS['epilogue_max_scaled'])
    return dict(passed=raw_result['passed'] and state_result['passed'] and prep['passed'] and epilogue['passed'] and all(negatives.values()),
                raw_recurrence=raw_result, final_state=state_result,
                QK_normalization_and_dot=prep, epilogue_with_shared_sigmoid=epilogue,
                negative_controls=negatives, predeclared_thresholds=LIMITS,
                shared_native_decay_beta_and_scales=True, shared_native_sigmoid=True,
                full_graph_or_quality_proof=False, CPU_neural_forward=False,
                throughput_claim=False)
