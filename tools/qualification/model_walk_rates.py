# SPDX-License-Identifier: MIT
"""Pure rate arithmetic for qualified C1 PP2048/TG128 corpus-walk records.

This is postprocessing, not an inference path or numerical/performance gate.
The caller must first verify its frozen workload, outputs, hashes and retirement.
"""
from fractions import Fraction

PHASES = (('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128))
CASES = ('control-warmup', 'candidate-warmup', 'control-a', 'candidate-a',
         'candidate-b', 'control-b')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(runs, depths, *, include_warmups=True):
    """Retain every declared point/order; rates are tokens / summed phase ns."""
    _require(type(depths) is list and depths and all(type(n) is int for n in depths),
             'Invalid physical frontiers')
    _require(depths == list(range(2048, depths[-1] + 1, 2048)) and depths[-1] <= 262144,
             'Frontiers must be the complete declared PP2048 curve')
    cases = CASES if include_warmups else CASES[2:]
    _require(type(runs) is list and [run['case'] for run in runs] == list(cases),
             'Incomplete ordered runs')
    for run in runs:
        candidate = run['case'].startswith('candidate')
        warmup = run['case'].endswith('warmup')
        _require(type(run['candidate']) is bool and run['candidate'] is candidate,
                 'Arm does not match the command')
        _require(type(run['performance_assessed']) is bool and
                 run['performance_assessed'] is (not warmup), 'Wrong measured/warmup role')
        _require(type(run['predeclared_process_warmup']) is bool and
                 run['predeclared_process_warmup'] is warmup, 'Wrong process warmup role')
        _require([point['context'] for point in run['points']] == depths,
                 'Missing, duplicated or reordered physical frontier')
        for point in run['points']:
            for _, key, _ in PHASES:
                _require(type(point[key]) is int and point[key] > 0,
                         'Phase duration must be a positive integer ns value')
    measured = runs[2:] if include_warmups else runs
    by_case = {run['case']: run for run in measured}
    aggregate, orders = {}, {}
    for phase, key, tokens in PHASES:
        totals = {candidate: sum(point[key] for run in measured
                  if run['candidate'] is candidate for point in run['points'])
                  for candidate in (False, True)}
        count = 2 * len(depths)
        rate = {arm: Fraction(count * tokens * 10**9, ns) for arm, ns in totals.items()}
        aggregate[phase] = dict(control_tps=float(rate[False]), candidate_tps=float(rate[True]),
            delta_percent=float(100 * (rate[True] / rate[False] - 1)),
            control_ns=totals[False], candidate_ns=totals[True], tokens_per_arm=count * tokens)
        orders[phase] = {}
        for suffix in ('a', 'b'):
            old = sum(point[key] for point in by_case['control-' + suffix]['points'])
            new = sum(point[key] for point in by_case['candidate-' + suffix]['points'])
            orders[phase][suffix] = float(100 * (Fraction(old, new) - 1))
    contexts = []
    strata = []
    for index, context in enumerate(depths):
        cell = dict(context=context, control={}, candidate={})
        signed = dict(context=context)
        for phase, key, tokens in PHASES:
            totals = {arm: sum(run['points'][index][key] for run in measured
                             if run['candidate'] is arm) for arm in (False, True)}
            rates = {arm: Fraction(2 * tokens * 10**9, ns) for arm, ns in totals.items()}
            cell['control'][phase] = float(rates[False])
            cell['candidate'][phase] = float(rates[True])
            cell[phase + '_delta_percent'] = float(100 * (rates[True] / rates[False] - 1))
            for suffix, order in (('a', 'AB'), ('b', 'BA')):
                old = by_case['control-' + suffix]['points'][index][key]
                new = by_case['candidate-' + suffix]['points'][index][key]
                group = signed.setdefault(order, {})
                group[phase + '_control_ns'] = old
                group[phase + '_candidate_ns'] = new
                group[phase + '_delta_percent'] = float(100 * (Fraction(old, new) - 1))
                group[phase + '_sign'] = (old > new) - (old < new)
        contexts.append(cell)
        strata.append(signed)
    signs = {}
    for phase, _, _ in PHASES:
        counts = dict(both_positive=0, both_negative=0, opposed=0, includes_tie=0)
        for row in strata:
            a, b = row['AB'][phase + '_sign'], row['BA'][phase + '_sign']
            category = ('both_positive' if a == b == 1 else 'both_negative' if a == b == -1
                        else 'opposed' if a * b < 0 else 'includes_tie')
            counts[category] += 1
        signs[phase] = counts
    return dict(aggregate=aggregate, order_pair_delta_percent=orders, per_context=contexts,
                context_orders=strata, context_order_sign_counts=signs,
                raw_warmup_and_measured_samples=len(runs) * len(depths),
                measured_samples=len(measured) * len(depths),
                arbitrary_gain_floor=None, posthoc_context_cutoff=False)
