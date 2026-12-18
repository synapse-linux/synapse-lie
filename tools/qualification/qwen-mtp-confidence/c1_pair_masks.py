#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Classify samples before opening benchmark clocks. Never discard an unmatched pair."""
import argparse
import json
from pathlib import Path

from c1_model_order import INVERSE, ORDERS, timing_names
from report import check, read


def initial(samples):
    check(set(samples) == {'q2', 'q4'}, 'model set')
    result = {}
    for model, sample in samples.items():
        check(type(sample['read_bytes_delta']) is int and sample['read_bytes_delta'] == 0,
              'observer storage read')
        masks = sample['masks']
        check(set(masks) == {'prompt', 'decode'}, 'page sample keys')
        for field, size in (('prompt', 512), ('decode', 1024)):
            bits = masks[field]
            check(isinstance(bits, str) and len(bits) == size and set(bits) <= {'0','1'},
                  'sample geometry')
        result[model] = masks
    return result


def compare(model, left, right):
    def mismatch(key):
        return {field: sum(a != b for a, b in zip(left[key][field], right[key][field], strict=True))
                for field in ('prompt', 'decode')}

    own = mismatch(model)
    peer = mismatch('q2' if model == 'q4' else 'q4')
    return dict(model_equal=not any(own.values()), both_equal=left == right,
                model_different_pages=own, peer_different_pages=peer)


def classify(first, second):
    # No timing or quality fields enter this comparison.
    panels = {}
    for folder, order, key in ((first, ORDERS, 'original'), (second, INVERSE, 'inverse')):
        plan = read(folder/'plan.json')
        names = list(timing_names(order))
        check(plan['orders'] == order and [w['name'] for w in plan['work']] ==
              ['preflight-bench', *names], 'wrong complementary order')
        if key == 'original':
            reference = plan
        else:
            for field in ('page_probes', 'probe_sha256', 'model_assets', 'boot_id', 'tokens_sha256',
                          'archived_outputs', 'expected_counts', 'qualification'):
                check(plan[field] == reference[field], 'inconsistent '+field)
            check(plan['assets']['bench']['sha256'] == reference['assets']['bench']['sha256'],
                  'benchmark changed')
        masks = {}
        for name in names:
            before, after = read(folder/(name+'-exit.json'))['page_probes']
            initial(after)  # Validate geometry and I/O without matching on post-run state.
            masks[name] = initial(before)
        panels[key] = masks
    result = {}
    for label in ORDERS:
        model = label[:2]
        cells = {}
        for letter in 'abcd':
            a, b = [f'timing-{label}-{arm}-{letter}' for arm in ('control','quad')]
            cells[letter] = {
                k: compare(model, panel[a], panel[b]) for k,panel in panels.items()
            }
            # At equal launch rank the arm assignment reverses between panels.
            for rank in (0, 1):
                i = 2 * 'abcd'.index(letter) + rank
                first_a = ORDERS[label][i] == 'A'
                left, right = (a,b) if first_a else (b,a)
                cells[letter]['rank'+str(i+1)] = compare(
                    model, panels['original'][left], panels['inverse'][right])
        result[label] = cells
    return result


def encode(data):
    return json.dumps(data, sort_keys=True, indent=2)+'\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    opt = parser.parse_args()
    print(encode(classify(opt.first, opt.second)), end='')
