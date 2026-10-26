# SPDX-License-Identifier: MIT
"""Independent interval/owner accounting; not floating-point or GPU evidence."""
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
M = R / 'build/q2-indexer-query-reuse4-r418/method'
spec = importlib.util.spec_from_file_location('reuse4_review', M / 'review-indexer-query-reuse4.py')
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def compare(case, width, wrong=None):
    n, start, first, ratio, budget, blocks, _ = case
    assert 2 <= n <= 1024 and 1 <= ratio <= 16
    ends = [(start + first + row + 1) // ratio for row in range(n)]
    assert 0 <= min(ends) <= max(ends) <= blocks
    expected = {row: end if end > budget else 0 for row, end in enumerate(ends)}
    observed, loads = {}, 0
    groups = (n + width - 1) // width if wrong != 'floor_grid' else n // width
    for block in range(groups):
        base = block * (2 if wrong == 'alias_owners' else width)
        last = min(base + width - 1, n - 1)
        if base >= n:
            continue
        final = (start + first + last + 1) // ratio
        if final <= budget:
            for row in range(base, min(base + width, n)):
                assert row not in observed
                observed[row] = 0
            continue
        loads += final
        for row in range(base, min(base + width, n)):
            assert row not in observed, 'A query has multiple writers'
            end = final if wrong == 'group_causality' else (start + first + row + 1) // ratio
            if wrong == 'extra_key':
                end += 1
            observed[row] = min(final, end) if end > budget else 0
    assert observed == expected, 'A score interval changed or a query is missing'
    for row, end in observed.items():
        assert row * blocks + end <= (row + 1) * blocks <= n * blocks
    return dict(rows=n, ratio=ratio, start=start, first=first,
        score_writes=sum(expected.values()), query_groups=groups, key_row_requests=loads)


def main():
    numeric = [compare(case, width) for case in review.CASES for width in (2, 4)]
    count = 0
    # Exhaust all admitted row counts, not only the model's full 512-row panel.
    for n in range(2, 1025):
        for ratio in (1, 3, 4, 16):
            for start in (0, 511 * ratio - 1, 512 * ratio - 1, 513 * ratio - 1, 262144 - n):
                case = (n, start, 17, ratio, 512, 65600, 0)
                if (start + 17 + n) // ratio > 65600:
                    continue
                compare(case, 4)
                count += 1
    rejected = []
    for wrong in ('floor_grid', 'alias_owners', 'group_causality', 'extra_key'):
        witness = (17, 2050, 0, 4, 512, 65600, 0)
        try:
            compare(witness, 4, wrong)
        except AssertionError:
            rejected.append(wrong)
        else:
            raise AssertionError('A deliberately wrong ownership rule passed: ' + wrong)
    result = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, fixture_cases=len(review.CASES),
        exact_case_width_checks=numeric, additional_four_query_cases=count,
        malformed_ownership_controls=rejected, every_admitted_row_count_covered=[2, 1024],
        reused_key_values_narrowed=False)
    (H / 'ownership-proof.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'exact_case_width_checks'}))


if __name__ == '__main__':
    main()
