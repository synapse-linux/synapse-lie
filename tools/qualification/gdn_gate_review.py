# SPDX-License-Identifier: MIT
"""Check saved Qwen GDN gates against independently evaluated scalar identities."""
import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import statistics
import struct

from gdn_fp64_review import D, KH, T, VH


def read_capture(root, pins, filename, code, count, last=None):
    path = root / filename
    fmt = struct.Struct("<" + code)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != pins[filename]:
            raise ValueError(f"{filename}: checksum mismatch")
        if source.seek(0, 2) != count * fmt.size:
            raise ValueError(f"{filename}: invalid capture size")
        source.seek((count - last) * fmt.size if last is not None else 0)
        values = [x for x, in fmt.iter_unpack(source.read())]
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{filename}: nonfinite capture")
    return values


def sigmoid(x):
    tail = math.exp(-abs(x))
    return (1.0 if x >= 0 else tail) / (1.0 + tail)


def decay(alpha, bias, coefficient):
    x = alpha + bias
    softplus = max(x, 0.0) + math.log1p(math.exp(-abs(x)))
    return math.exp(coefficient * softplus)


def errors(observed, expected):
    delta = [abs(x - y) for x, y in zip(observed, expected, strict=True)]
    peak = max(delta)
    return dict(values=len(delta), max_absolute_error=peak, index_of_max=delta.index(peak),
                rms=math.sqrt(math.fsum(d*d for d in delta) / len(delta)))


def check_gates(root, pins):
    n = T * VH
    raw = read_capture(root, pins, "gdn-alpha-beta.f32", "f", 2*n)
    ab = read_capture(root, pins, "gdn-decay-beta.f32", "f", 2*n)
    a = read_capture(root, pins, "gdn-a.f32", "f", VH)
    dt = read_capture(root, pins, "gdn-dt.f32", "f", VH)
    if not all(0 <= x <= 1 for x in ab):
        raise ValueError("Observed gate outside [0, 1]")
    expected_decay, expected_beta, no_bias, rotated = [], [], [], []
    for t in range(T):
        row = raw[t*2*VH:(t+1)*2*VH]
        for h in range(VH):
            expected_decay.append(decay(row[h], dt[h], a[h]))
            expected_beta.append(sigmoid(row[VH+h]))
            no_bias.append(decay(row[h], 0, a[h]))
            rotated.append(sigmoid(row[VH+(h+1) % VH]))
    return dict(decay=errors(ab[0::2], expected_decay), beta=errors(ab[1::2], expected_beta),
                missing_bias_control=errors(ab[0::2], no_bias),
                shifted_beta_head_control=errors(ab[1::2], rotated),
                measured_decay=ab[0::2], measured_beta=ab[1::2], expected_decay=expected_decay)


def retention(gates, scales, stats):
    # With identical operands, a difference in the incoming state is multiplied
    # by decay*(I-beta*k*k^T). Its spectral norm is decay for beta*|k|^2 <= 2.
    max_factor = 0.0
    for t in range(T):
        for h in range(VH):
            kh = t*KH + h % KH
            key_square = stats[4*kh+1] * scales[3*kh]**2
            factor = gates["measured_beta"][t*VH+h] * key_square
            if not 0 <= factor <= 2:
                raise ValueError("Rank-one update can expand the incoming state")
            max_factor = max(max_factor, factor)
    reports = {}
    for n in (1, 16, 128, 512, T):
        start = (T-n)*VH
        suffixes = [gates["measured_decay"][start+h::VH] for h in range(VH)]
        factors = [math.prod(row) for row in suffixes]
        zeros = sum(0.0 in row for row in suffixes)
        log_products = [math.fsum(math.log10(x) for x in row) if 0.0 not in row else -math.inf
                        for row in suffixes]
        maximum = max(factors)
        slowest = factors.index(maximum)
        median_log = statistics.median(log_products)
        reports[str(n)] = dict(maximum=maximum, head_of_max=slowest,
                               independent_decay_product_for_same_head=math.prod(gates["expected_decay"][start+slowest::VH]),
                               heads_above_half=sum(f > 0.5 for f in factors), heads_with_a_zero_decay=zeros,
                               median_log10_product=median_log if math.isfinite(median_log) else None)
    return dict(max_beta_times_key_squared_norm=max_factor, suffix_tokens=reports)


def backward_key_update(direction, key, decay_value, beta):
    """Adjoint for a state difference with identical inputs. V cancels."""
    projection = beta * math.fsum(k*x for k, x in zip(key, direction, strict=True))
    return [decay_value * (x - projection*k) for x, k in zip(direction, key, strict=True)]


def head_query_sensitivity(raw, head, gates, scales, suffixes):
    kh = head % KH
    channels = (2*KH+VH)*D
    row = struct.Struct(f"<{D}f")
    final_query = row.unpack_from(raw, ((T-1)*channels+kh*D)*4)
    length = math.hypot(*final_query)
    if not math.isfinite(length) or length == 0:
        raise ValueError("Invalid final query")
    direction = [x / length for x in final_query]
    log_gain = log_bound = 0.0
    results = {}
    for t in reversed(range(T)):
        decay_value = gates["measured_decay"][t*VH+head]
        log_decay = math.log(decay_value) if decay_value else -math.inf
        log_bound += log_decay
        if math.isfinite(log_gain):
            key_raw = row.unpack_from(raw, (t*channels+(KH+kh)*D)*4)
            key = [k*scales[(t*KH+kh)*3] for k in key_raw]
            step = backward_key_update(direction, key, 1.0, gates["measured_beta"][t*VH+head])
            length = math.hypot(*step)
            if not math.isfinite(length):
                raise ValueError("Nonfinite key update")
            if length and decay_value:
                log_gain += log_decay + math.log(length)
                direction = [x / length for x in step]
            else:
                log_gain = -math.inf
        if T-t in suffixes:
            if log_gain > log_bound + 1e-9:
                raise ValueError("Query sensitivity exceeds decay product")
            results[T-t] = log_gain
    return results


def final_query_sensitivity(root, pins, gates, scales, stats, bounds):
    """Measure sensitivity of each final query to entering state with every operand fixed."""
    suffixes = [int(n) for n in bounds["suffix_tokens"]]
    with (root / "gdn-convolved.f32").open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != pins["gdn-convolved.f32"]:
            raise ValueError("Convolved capture checksum mismatch")
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            if len(raw) != T*(2*KH+VH)*D*4:
                raise ValueError("Convolved capture size mismatch")
            heads = [head_query_sensitivity(raw, h, gates, scales, suffixes) for h in range(VH)]
    # The independent GPU capture supplies three dot products for a separate
    # closed-form one-token check. No vector from the backwards pass is reused.
    one_step = []
    for h in range(VH):
        i = (T-1)*KH+h % KH
        qq, kk, kq = stats[4*i:4*i+3]
        inv = scales[3*i]
        beta = gates["measured_beta"][(T-1)*VH+h]
        decay_value = gates["measured_decay"][(T-1)*VH+h]
        gain_squared = 1 + beta*(beta*inv**2*kk - 2)*(inv*kq)**2/qq
        one_step.append(decay_value*math.sqrt(gain_squared))
    one_step_check = errors([math.exp(head[1]) for head in heads], one_step)
    if one_step_check["max_absolute_error"] > 1e-12:
        raise ValueError("One-token sensitivity disagrees with the GPU dot products")
    results = {}
    for n in suffixes:
        logs = [head[n] for head in heads]
        peak = max(logs)
        median = statistics.median(logs)
        results[str(n)] = dict(head_of_max=logs.index(peak), maximum_ratio=math.exp(peak),
                               median_log10_ratio=median/math.log(10) if math.isfinite(median) else None,
                               heads_above_half=[h for h, v in enumerate(logs) if v > math.log(0.5)])
    return dict(heads_checked=VH, one_step_FP64_dot_product_check=one_step_check, suffix_tokens=results)


def check_epilogue(root, pins):
    width = VH*D
    raw = read_capture(root, pins, "gdn-raw.f32", "f", T*width, last=width)
    norm = read_capture(root, pins, "gdn-norm.f32", "f", D)
    z = read_capture(root, pins, "gdn-z-last.f32", "f", width)
    actual = read_capture(root, pins, "gdn-output-last.f16", "e", width)
    eps, = struct.unpack("<f", struct.pack("<f", 1e-6))
    ungated, expected = [], []
    for h in range(VH):
        row = raw[h*D:(h+1)*D]
        inverse = 1.0 / math.sqrt(math.fsum(x*x for x in row) / D + eps)
        for j, x in enumerate(row):
            weighted = x * inverse * norm[j]
            ungated.append(weighted)
            expected.append(weighted * sigmoid(z[h*D+j]))
    mismatches = []
    for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
        if struct.pack("<e", x) != struct.pack("<e", y):
            nearest, = struct.unpack("<e", struct.pack("<e", y))
            mismatches.append(dict(index=i, native=x, rounded_reference=nearest, reference=y))
    return dict(against_binary64=errors(actual, expected), matching_rounded_F16_bits=width-len(mismatches),
                first_rounding_mismatches=mismatches[:4],
                without_sigmoid_control=errors(actual, ungated))


def review(root, strong_pin):
    strong = (root / "strong-closure.json").read_bytes()
    if hashlib.sha256(strong).hexdigest() != strong_pin:
        raise ValueError("Unexpected source receipt")
    receipt = json.loads(strong)
    if not receipt["passed"]:
        raise ValueError("Source collection incomplete")
    plan_bytes = (root / "plan.json").read_bytes()
    if hashlib.sha256(plan_bytes).hexdigest() != receipt["plan_sha256"]:
        raise ValueError("Source plan differs from its receipt")
    op = json.loads(plan_bytes)["operation"]
    if (op["kind"], op["tokens"], op["key_heads"], op["value_heads"], op["dim"]) != (
            "captured-first-GDN-recurrence", T, KH, VH, D):
        raise ValueError("Unexpected operator or input geometry")
    pins = receipt["artifact_hashes"]
    gates = check_gates(root, pins)
    scales = read_capture(root, pins, "gdn-scales.f32", "f", T*KH*3)
    stats = read_capture(root, pins, "capture/gdn-prep-stats.f64", "d", T*KH*4)
    bounds = retention(gates, scales, stats)
    sensitivity = final_query_sensitivity(root, pins, gates, scales, stats, bounds)
    del gates["measured_decay"], gates["measured_beta"], gates["expected_decay"]
    return dict(source_strong_sha256=strong_pin, source_plan_sha256=receipt["plan_sha256"],
                scope="Archived first GDN prefill block, independent scalar and state-sensitivity checks",
                new_model_run=False, SQLite_layer46_measured=False, tokens=T, value_heads=VH, layer=0,
                gates=gates, retention_for_identical_operands_in_real_arithmetic=bounds,
                final_query_fixed_operand_sensitivity=sensitivity,
                last_token_epilogue=check_epilogue(root, pins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("strong_sha256")
    args = parser.parse_args()
    print(json.dumps(review(args.collection, args.strong_sha256), allow_nan=False, indent=2))
