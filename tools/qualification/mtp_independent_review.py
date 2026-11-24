#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review saved independent-prefix/first-forward comparisons, never inference.

This is an additional numerical-report check, not the full capture inventory,
process retirement, model quality or performance reviewer. The window reviewer
must run its existing complete checks too. Numerical differences are reported;
missing comparisons or inaccurate metadata refuse qualification.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct


class ReviewError(ValueError):
    """Fixed diagnostic category; never includes private model text or IDs."""


def require(condition, category):
    if not condition:
        raise ReviewError(category)


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def bounded_file(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and 0 <= info.st_size <= limit,
                'invalid-file-bound')
        with os.fdopen(fd, 'rb', closefd=False) as source:
            raw = source.read(limit + 1)
        require(len(raw) == info.st_size, 'incomplete-file-read')
        return raw
    finally:
        os.close(fd)


def document(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, 'duplicate-JSON-key')
            result[key] = value
        return result
    def nonfinite(_):
        raise ReviewError('nonfinite-JSON-value')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


def equal_controls(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and set(actual) == set(expected)
                and all(equal_controls(actual[k], v) for k, v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(actual) == len(expected)
                and all(equal_controls(a, b) for a, b in zip(actual, expected)))
    if number(expected):
        return number(actual) and actual == expected
    return type(actual) is type(expected) and actual == expected


def difference(left, right):
    require(len(left) == len(right) and len(left) > 0 and len(left) % 4 == 0,
            'row-shape-mismatch')
    count, squared, maximum = 0, 0.0, 0.0
    for i, ((a,), (b,)) in enumerate(zip(struct.iter_unpack('<f', left),
                                        struct.iter_unpack('<f', right))):
        require(math.isfinite(a) and math.isfinite(b), 'nonfinite-row')
        count += left[4*i:4*i+4] != right[4*i:4*i+4]
        delta = abs(a - b)
        maximum = max(maximum, delta)
        squared += delta * delta
    return dict(different_elements=count, max_abs=maximum,
                rms=math.sqrt(squared / (len(left) // 4)))


def review_independent_prefix(case_file, capture_directory, expected_controls,
                              *, allow_synthetic=False):
    """Bind actual case/controls and recompute all independent row annotations.

    expected_controls must come from the frozen caller's resolved generation
    policy. This reader does not implement a second penalty-option parser.
    """
    case_raw = bounded_file(Path(case_file), 8 * 1024**2)
    case = document(case_raw)
    directory = Path(capture_directory)
    raw = bounded_file(directory / 'capture.json', 8 * 1024**2)
    capture = document(raw)
    require(isinstance(case, dict) and isinstance(capture, dict)
            and isinstance(expected_controls, dict) and expected_controls,
            'invalid-document-shape')
    require(case.get('independent_prefix_oracle') is True,
            'independent-mode-not-requested')
    require(capture.get('independent_prefix_oracle_requested') is True,
            'independent-mode-not-captured')
    require(capture.get('case_sha256') == hashlib.sha256(case_raw).hexdigest(),
            'case-hash-mismatch')
    require(capture.get('schema') == 'synapse-lie.mtp-frontier-capture.v1',
            'unsupported-capture-schema')
    require(capture.get('binary_encoding') ==
            'native little-endian F32/I32/U32; penalties are U32 triples',
            'unsupported-row-encoding')
    classification = 'NOT-INFERENCE' if allow_synthetic else 'ORIGINAL-WEIGHT-NUMERICAL-DIAGNOSTIC'
    require(capture.get('classification') == classification,
            'wrong-capture-classification')
    require(capture.get('capture_valid') is True
            and capture.get('completed_arms') == 11,
            'incomplete-capture')
    require(equal_controls(capture.get('generation_controls'), expected_controls),
            'generation-controls-mismatch')
    for key in ('context', 'chunk', 'seed'):
        require(type(case.get(key)) is int and capture.get(key) == case[key]
                and type(capture.get(key)) is int, 'case-geometry-mismatch')
    vocab = capture.get('vocab')
    require(integer(vocab, 2, 1048576), 'invalid-vocabulary-size')
    prompt, prefix = case.get('prompt_ids'), case.get('prefix_ids')
    require(isinstance(prompt, list) and isinstance(prefix, list) and prompt
            and all(integer(t, 0, vocab-1) for t in prompt+prefix),
            'invalid-case-token-shape')
    require(integer(capture.get('prompt_count'), 1, len(prompt))
            and capture['prompt_count'] == len(prompt)
            and integer(capture.get('forced_prefix_count'), 0, len(prefix))
            and capture['forced_prefix_count'] == len(prefix),
            'case-prefix-count-mismatch')
    warmup = capture.get('warmup')
    limit = case.get('warmup_cycles', 0)
    require(integer(limit, 0, 32)
            and integer(capture.get('warmup_cycles_limit'), 0, 32)
            and capture['warmup_cycles_limit'] == limit
            and isinstance(warmup, list) and len(warmup) <= limit
            and bool(warmup) == bool(limit), 'invalid-warmup-shape')
    warm_count = 0
    for index, row in enumerate(warmup):
        require(isinstance(row, dict) and row.get('cycle') == index
                and type(row.get('cycle')) is int
                and integer(row.get('emitted'), 1, 8)
                and integer(row.get('drafted'), 0, 7)
                and integer(row.get('accepted'), 0, row['drafted'])
                and row.get('stop') == 0 and type(row.get('stop')) is int,
                'invalid-warmup-outcome')
        warm_count += row['emitted']
    if warmup and len(warmup) < limit:
        require(warmup[-1]['drafted'] == warmup[-1]['accepted'] == 7,
                'unexplained-early-warmup-end')
    require(integer(capture.get('new_warmup_tokens'), 0, 256)
            and capture['new_warmup_tokens'] == warm_count
            and type(capture.get('common_frontier_tokens')) is int
            and capture['common_frontier_tokens'] == len(prompt)+len(prefix)+warm_count,
            'warmup-frontier-mismatch')
    inventory = capture.get('artifacts')
    require(isinstance(inventory, dict), 'missing-artifact-inventory')
    checked = {}

    def blob(name, size):
        require(name in inventory, 'missing-independent-artifact')
        record = inventory[name]
        require(isinstance(record, dict), 'invalid-artifact-record')
        data = bounded_file(directory / name, 4 * 1048576)
        require(type(record.get('bytes')) is int
                and record['bytes'] == len(data) == size
                and record.get('sha256') == hashlib.sha256(data).hexdigest(),
                'independent-artifact-hash-or-size-mismatch')
        checked[name] = record['sha256']
        return data

    row_bytes = vocab * 4
    pairs = [('before_warmup', 'independent-forced-frontier.f32', 'forced-frontier.f32'),
             ('after_warmup', 'independent-common-frontier.f32', 'common-frontier.f32')]
    oracle = capture.get('independent_prefix_oracle')
    require(isinstance(oracle, dict) and oracle.get('rebuilt_without_state_restore') is True
            and oracle.get('comparison_complete') is True,
            'missing-independent-comparison')
    require(type(oracle.get('forced_generated_tokens')) is int
            and oracle['forced_generated_tokens'] == warm_count,
            'independent-warmup-count-mismatch')
    arms = capture.get('arms')
    require(isinstance(arms, list) and len(arms) == 11, 'invalid-arm-list')
    first = arms[0]
    require(isinstance(first, dict) and type(first.get('arm')) is int
            and first['arm'] == 0 and type(first.get('requested_budget')) is int
            and first['requested_budget'] == 1
            and integer(first.get('emitted'), 0, 1)
            and type(first.get('actual_status')) is int
            and first['actual_status'] == 0
            and integer(first.get('stop'), 0, 1), 'invalid-first-arm')
    emitted = first['emitted']
    blob('arm-00-output.i32', emitted * 4)
    require(type(oracle.get('restored_state_first_forward_checked')) is bool
            and oracle['restored_state_first_forward_checked'] == bool(emitted),
            'first-forward-coverage-mismatch')
    if emitted:
        require(first['stop'] == 0, 'first-arm-claims-forward-and-terminal')
        pairs.append(('after_confirmed_seed', 'independent-after-seed.f32',
                      'arm-00-frontier.f32'))
    else:
        require(first.get('stop') == 1 and type(first.get('stop')) is int,
                'missing-natural-terminal')
        require('after_confirmed_seed' not in oracle
                and 'independent-after-seed.f32' not in inventory,
                'terminal-claims-unexecuted-first-forward')
    comparisons = {}
    for phase, left, right in pairs:
        computed = difference(blob(left, row_bytes), blob(right, row_bytes))
        recorded = oracle.get(phase)
        require(isinstance(recorded, dict)
                and integer(recorded.get('different_elements'), 0, vocab)
                and recorded['different_elements'] == computed['different_elements']
                and number(recorded.get('max_abs'))
                and recorded['max_abs'] == computed['max_abs']
                and number(recorded.get('rms'))
                and math.isclose(recorded['rms'], computed['rms'],
                                 rel_tol=1e-12, abs_tol=1e-15),
                'independent-difference-annotation-mismatch')
        comparisons[phase] = computed
    return dict(schema='synapse-lie.independent-prefix-review.v1', passed=True,
                classification=classification,
                case_sha256=hashlib.sha256(case_raw).hexdigest(),
                capture_sha256=hashlib.sha256(raw).hexdigest(),
                comparisons=comparisons, verified_independent_artifacts=checked,
                actual_first_forward_checked=bool(emitted),
                first_forward_skip_reason=None if emitted else 'natural-terminal-no-forward',
                numerical_differences_found=any(v['different_elements'] for v in comparisons.values()),
                full_capture_operational_review_performed=False,
                numerical_differences_are_quality_veto=False,
                quality_qualified=False, performance_qualified=False,
                new_model_forward=False, GPU_used=False,
                raw_prompt_reply_or_token_ID_exported=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('expected_controls', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        controls = document(bounded_file(args.expected_controls, 65536))
        result = review_independent_prefix(args.case, args.capture, controls)
        code = 0
    except (ReviewError, OSError, ValueError, TypeError, KeyError):
        result = dict(schema='synapse-lie.independent-prefix-review.v1', passed=False,
                      error_category='independent-prefix-review-refused',
                      quality_qualified=False, GPU_used=False)
        code = 1
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps({key: result[key] for key in ('passed', 'quality_qualified', 'GPU_used')}))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
