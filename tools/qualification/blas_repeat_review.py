# SPDX-License-Identifier: MIT
"""CPU comparison of saved synthetic GPU outputs; no model or forward math."""
import array
import hashlib
import json
import math
from pathlib import Path
import sys


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path, code, count):
    raw = path.read_bytes()
    out = array.array(code)
    require(sys.byteorder == 'little' and len(raw) == count * out.itemsize,
            'Array shape or byte order differs')
    out.frombytes(raw)
    require(all(math.isfinite(v) for v in out), 'Nonfinite output')
    return raw, out


def compare(actual, expected, absolute, k, exact):
    require(len(actual) == len(expected) == len(absolute) and len(actual),
            'Comparison geometry differs')
    # Conservative standard forward-error bound for F32 sequential products
    # and sums. This is a local operator gate, not a generation-quality bound.
    u = 2.0 ** -24
    require(0 < k <= 10240, 'Reduction length outside scope')
    gamma = (2 * k * u) / (1 - 2 * k * u)
    errors = []
    for value, ref, scale in zip(actual, expected, absolute):
        require(all(math.isfinite(v) for v in (value, ref, scale)) and
                scale >= 0 and abs(ref) <= scale + 1e-10,
                'Invalid numerical witness')
        error = abs(value - ref)
        bound = 0 if exact else gamma * scale + 1e-12
        require(error <= bound, 'Independent FP64 bound exceeded')
        errors.append(error)
    return max(errors)


def review(root):
    root = Path(root)
    shapes = [(3, 4, 5, 0)] + [(320, n, 10240, p)
        for p in (0, 1) for n in (2048, 464, 1)]
    rows = []
    for i, (m, n, k, pattern) in enumerate(shapes):
        meta = json.loads((root / f'case-{i}.json').read_bytes())
        require(meta == dict(m=m, n=n, k=k, pattern=pattern, repeats=8,
            atomics_mode=0, math_mode=0, pointer_mode=0, stream_verified=True,
            retired=True, columns=[0, n//3, 2*n//3, n-1]), 'Runtime state or case differs')
        original, actual = read(root / f'case-{i}-repeat-0.f32', 'f', m*n)
        for repeat in range(1, 8):
            raw, _ = read(root / f'case-{i}-repeat-{repeat}.f32', 'f', m*n)
            require(raw == original, 'Fixed-input SGEMM is not bit-repeatable')
        _, expected = read(root / f'case-{i}-reference.f64', 'd', 4*m)
        _, absolute = read(root / f'case-{i}-absolute-sum.f64', 'd', 4*m)
        if i == 0:
            require(list(expected) == [1.087890625, .650390625, -.314453125,
                -.896484375, -.8828125, -.0830078125, .1396484375, 1.435546875,
                -.1376953125, .2509765625, -.1826171875, .287109375],
                'Independent tiny oracle fixture differs')
        selected = [actual[t*m+j] for t in meta['columns'] for j in range(m)]
        maximum = compare(selected, expected, absolute, k, pattern == 0)
        rows.append(dict(m=m, n=n, k=k, pattern=pattern, repeats=8,
            all_outputs_repeatable=True, compared_FP64_values=4*m,
            max_abs_error=maximum, output_sha256=hashlib.sha256(original).hexdigest(),
            actual_atomics_mode=meta['atomics_mode']))
    return dict(passed=True, cases=rows, model_inference=False, quality_claim=False,
                throughput_claim=False, original_task_retry=False)


if __name__ == '__main__':
    print(json.dumps(review(sys.argv[1]), indent=2))
