#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exhaust the finite top-k interval rule for a proposed two-pass refiner.

This checks the order/tie theorem, not the gfx1151 WMMA error envelope.
All values are integer quarters, so the comparison itself has no rounding.
"""

import itertools
import json


def topk(values, count):
    return set(sorted(range(len(values)), key=lambda i: (-values[i], i))[:count])


def check(approx, exact, count, error):
    winners = topk(approx, count)
    rank = min(approx[i] for i in winners)
    exact_floor = min(exact[i] for i in winners)
    old = winners | {i for i, value in enumerate(approx)
                     if value >= rank - 2 * error}
    new = winners | {i for i, value in enumerate(approx)
                     if value + error >= exact_floor}
    assert new <= old, (approx, exact, old, new)
    assert topk(exact, count) <= new, (approx, exact, new)
    return len(old) - len(new)


def main():
    cases = 0
    strict = 0
    max_saved = 0
    for approx in itertools.product((-2, 0, 2), repeat=5):
        for delta in itertools.product((-1, 0, 1), repeat=5):
            exact = tuple(a + d for a, d in zip(approx, delta))
            saved = check(approx, exact, 2, 1)
            cases += 1
            strict += saved > 0
            max_saved = max(max_saved, saved)
    assert cases == 59049
    assert strict > 0
    # Equality with the exact 512th score must remain eligible: lower pool
    # index wins a tie, including when the outsider was ranked later in the
    # approximate order.
    # Approximate winners are rows 1/2, but outsider row 0 ties them exactly
    # and wins by lower index when its upper bound equals the exact floor.
    assert topk((0, 2, 2), 2) == {1, 2}
    assert topk((1, 1, 1), 2) == {0, 1}
    assert check((0, 2, 2), (1, 1, 1), 2, 1) >= 0
    print(json.dumps({"cases": cases, "strict_reduction_cases": strict,
                      "max_candidates_saved_in_toy_case": max_saved,
                      "conditional_on_error_envelope": True,
                      "original_model_or_gpu_test": False}, sort_keys=True))


if __name__ == "__main__":
    main()
