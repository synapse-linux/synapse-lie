# SPDX-License-Identifier: MIT
"""Compare two captured last-token router decisions on the same physical prompt."""
from array import array
import math
import sys


def load_row(directory, filename, count, code='f'):
    raw = (directory / filename).read_bytes()
    values = array(code)
    if values.itemsize != 4 or len(raw) != count * 4:
        raise ValueError(f'Unexpected router geometry in {filename}')
    values.frombytes(raw)
    if sys.byteorder != 'little':
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError(f'Nonfinite router value in {filename}')
    return values


def decision(scores, ids, weights):
    if len(scores) != 512 or len(ids) != 10 or len(weights) != len(ids):
        raise ValueError('Expected 512 routed experts and ten actual selections')
    if not all(math.isfinite(s) for s in scores) or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ValueError('Invalid router output')
    if len(set(ids)) != len(ids) or not all(type(i) is int and 0 <= i < len(scores) for i in ids):
        raise ValueError('Invalid routed expert IDs')
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    peak = max(scores[i] for i in ids)
    exps = [math.exp(scores[i] - peak) for i in ids]
    denom = math.fsum(exps)
    return dict(ids=list(ids), weights=list(weights), matches_ranked_scores=list(ids)==ranked[:len(ids)],
                boundary_gap=scores[ranked[9]] - scores[ranked[10]],
                normalized_weight_max_error=max(abs(w-e/denom) for w,e in zip(weights,exps,strict=True)),
                weight_sum=math.fsum(weights))


def relative_l2(a,b):
    energy=math.fsum(v*v for v in b)
    return math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b,strict=True))/energy) if energy else None


def compare(native, reference):
    data = {}
    for engine,directory in [('lie',native),('reference',reference)]:
        x=load_row(directory,'router-input.f32',2560)
        s=load_row(directory,'router-logits.f32',512)
        ids=load_row(directory,'router-selected.i32',10,'i')
        weights=load_row(directory,'router-weights.f32',10)
        data[engine] = (x,s,decision(s,ids,weights))
    x,s,left=data['lie']
    y,t,right=data['reference']
    a=dict(zip(left['ids'],left['weights'],strict=True))
    b=dict(zip(right['ids'],right['weights'],strict=True))
    return dict(native=left,reference=right,common_ids=sorted(a.keys() & b.keys()),
                only_native=sorted(a.keys()-b.keys()),only_reference=sorted(b.keys()-a.keys()),
                routing_weight_total_variation=0.5*math.fsum(abs(a.get(i,0)-b.get(i,0)) for i in a.keys() | b.keys()),
                input_relative_l2=relative_l2(x,y),logits_relative_l2=relative_l2(s,t))
