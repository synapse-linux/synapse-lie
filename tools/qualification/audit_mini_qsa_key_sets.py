# SPDX-License-Identifier: MIT
"""Compare the archived reference selections with LIE's full-block selection on identical scores."""
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

REPORT = 'mini-reference-topk-actual-r1233-r1236-2026-11-19.json'


def vector(raw, kind):
    result = array(kind, raw)
    if result.itemsize != 4:
        raise ValueError('Expected four-byte score or token ID')
    if sys.byteorder != 'little':
        result.byteswap()
    return result


def inspect_row(scores, ids, ratio=4, budget=2048):
    # These captures are last-query rows from one contiguous text sequence.
    # Reject an incomplete tail rather than infer its ranking from the scores.
    active = sum(map(math.isfinite, scores))
    if (not active or active % ratio or budget % ratio or
            any(not math.isfinite(v) or v < 0 for v in scores[:active]) or
            any(v != -math.inf for v in scores[active:])):
        raise ValueError('Expected contiguous nonnegative complete blocks and masked padding')
    bases = range(0, active, ratio)
    if any(any(v != scores[i] for v in scores[i+1:i+ratio]) for i in bases):
        raise ValueError('Token scores within a pooled block disagree')
    if len(set(ids)) != len(ids) or any(i < 0 or i >= len(scores) for i in ids):
        raise ValueError('Invalid reference indices')
    ranked = sorted(bases, key=lambda i: (-scores[i], i))
    chosen = {i + j for i in ranked[:budget//ratio] for j in range(ratio)}
    visible = {i for i in ids if i < active}
    return dict(active_cells=active, reference_visible=len(visible), whole_blocks_visible=len(chosen),
                reference_only=sorted(visible-chosen), whole_blocks_only=sorted(chosen-visible))


def audit(repo):
    source = json.loads((repo/'docs/development/validation'/REPORT).read_bytes())['capture']
    root = repo/source['collected']
    strong = (root/'strong-closure.json').read_bytes()
    if hashlib.sha256(strong).hexdigest() != source['strong_sha256']:
        raise ValueError('Original strong receipt differs')
    inventory = json.loads(strong)['artifact_hashes']

    def verified(name):
        raw = (root/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != inventory[name]:
            raise ValueError(f'Changed capture {name}')
        return raw

    if hashlib.sha256(verified('plan.json')).hexdigest() != source['plan_sha256']:
        raise ValueError('Plan binding differs')
    counts = Counter()
    last_layer = []
    seen = set()
    for ordinal in range(source['actual_rows']):
        stem = f'capture/original-prefix-rows/row-{ordinal:03}'
        meta = json.loads(verified(stem+'.json'))
        scores = vector(verified(stem+'-scores.f32'),'f')
        ids = vector(verified(stem+'-ids.i32'),'i')
        if ordinal != meta['ordinal'] or len(scores) != meta['cols'] or len(ids) != meta['k']:
            raise ValueError('Captured geometry differs')
        row = inspect_row(scores,ids)
        key = row['active_cells'],meta['layer']
        if key in seen:
            raise ValueError('Repeated layer and query')
        seen.add(key)
        diff = len(row['reference_only']),len(row['whole_blocks_only'])
        counts[diff] += 1
        if meta['layer']==47:
            last_layer.append(row)
    sources = [
        'adapters/gufo-state/qwen-attention-host-dispatch-owned-edits.json',
        'kernels/hip/qwen_flash/indexer.hpp',
        'kernels/hip/qwen_flash/attention.hpp',
        'evidence/mini-independent-reference-admission-20261113-r1009/full-source/src/models/qwen4exp.cpp',
    ]
    return dict(source_report=REPORT, source_sha256={path:hashlib.sha256((repo/path).read_bytes()).hexdigest() for path in sources}, plan_sha256=source['plan_sha256'], strong_sha256=source['strong_sha256'],
                original_prefix='Cython', matched_scores=True, rows=len(seen),
                counts=[dict(reference_only=a,whole_blocks_only=b,rows=n) for (a,b),n in sorted(counts.items())],
                last_layer_rows=last_layer, actual_native_selected_ids_observed=False,
                description='Each reference ID set came from a GPU capture. The whole-block set was computed on CPU using the same expanded scores, groups of four and lowest-index ties. All captured queries had complete tails. No original task was rerun.')


if __name__=='__main__':
    print(json.dumps(audit(Path(__file__).resolve().parents[2]), indent=2, allow_nan=False))
