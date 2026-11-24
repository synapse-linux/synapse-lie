# SPDX-License-Identifier: MIT
"""Separate recorded residual updates from incoming state on one decode token.

The reference HC combines add the projected attention and FFN vectors with a
scalar per stream. Projecting the paired increment difference perpendicular to
both attention vectors gives a lower bound on the discrepancy in the FFN-side
updates, up to floating-point accumulation. It does not condition the engines
on the same inputs or measure task quality.
"""
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def subtract(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def without(vector, basis):
    residual = list(vector)
    for axis in basis:
        coefficient = dot(residual, axis)
        residual = [v-coefficient*u for v, u in zip(residual, axis, strict=True)]
    return residual


def basis(vectors):
    axes = []
    for vector in vectors:
        residual = without(without(vector, axes), axes)
        length = math.sqrt(dot(residual, residual))
        if length > 1e-12 * math.sqrt(dot(vector, vector)):
            axes.append([v/length for v in residual])
    return axes


def decompose(prev, curr, attention, terminal, width):
    if (len(prev) != 2 or len(curr) != 2 or len(attention) != 2 or width <= 0
            or not terminal or len(terminal) % width
            or any(len(row) != len(terminal) for row in (*prev, *curr))
            or any(len(row) != width for row in attention)):
        raise ValueError('Expected two matching sets of full-width streams')
    changes = [[subtract(out[s:s+width], old[s:s+width])
                for s in range(0, len(old), width)]
               for old, out in zip(prev, curr, strict=True)]
    # Check the single-engine combine premise on the actual data. After its
    # own attention direction is removed, the four row updates should align.
    defects = []
    for rows, att in zip(changes, attention, strict=True):
        axes = basis([att])
        residuals = [without(row, axes) for row in rows]
        total = math.fsum(dot(v, v) for v in residuals)
        line = basis([max(residuals, key=lambda v: dot(v, v))])
        off = [without(row, line) for row in residuals]
        defects.append(math.sqrt(math.fsum(dot(v, v) for v in off)/total) if total else 0.)
    common = basis(attention)
    diff = [subtract(x, y) for x, y in zip(*changes, strict=True)]
    outside = [without(row, common) for row in diff]
    total = math.fsum(dot(v, v) for v in diff)
    perp = math.fsum(dot(v, v) for v in outside)
    flat = [v for row in diff for v in row]
    last_sq = dot(terminal, terminal)
    return dict(update_rms=math.sqrt(total/len(flat)), orthogonal_update_rms=math.sqrt(perp/len(flat)),
                orthogonal_squared_fraction=perp/total if total else None,
                attention_span_dimension=len(common), single_engine_rank_one_relative_residual=defects,
                signed_projection_onto_final_error=dot(flat, terminal)/last_sq if last_sq else None)


def unexplained_by_scalar_mixing(before, after, attention, width):
    """Fit independent scalar weights per stream, granting both engines' attention directions.

    The reference residual increment supplies a third direction that includes its
    FFN contribution. Any native increment outside this span requires a different
    output direction, up to floating-point accumulation and the block's topology.
    """
    if (width <= 0 or len(before) != 2 or len(after) != 2 or len(attention) != 2
            or not after[0] or len(after[0]) % width or any(len(x) != len(after[0]) for x in (*before, *after))
            or any(len(x) != width for x in attention)):
        raise ValueError('Expected two complete residual streams and attention rows')
    discrepancy, outside = [], []
    for offset in range(0, len(after[0]), width):
        stream = slice(offset, offset+width)
        native, reference = [subtract(y[stream], x[stream]) for x, y in zip(before, after, strict=True)]
        difference = subtract(native, reference)
        orthogonal = without(difference, basis([*attention, reference]))
        discrepancy.append(dot(difference, difference))
        outside.append(dot(orthogonal, orthogonal))
    total = math.fsum(discrepancy)
    return math.fsum(outside)/total if total else None


def analyze(root):
    qualification = (Path(__file__).resolve().parents[2] / 'docs/development/validation'
                     / 'mini-sqlite-decode-layers-r1289-2026-11-20.json')
    archived = json.loads(qualification.read_bytes())

    def verified(relative, expected):
        content = (root / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Changed source: {relative}')
        return content

    strong = json.loads(verified('strong-closure.json', archived['strong_sha256']))
    release = json.loads(verified('release.json', archived['release_sha256']))
    pins = strong['artifact_hashes']

    def raw(relative):
        return verified(relative, pins[relative])

    raw('plan.json')
    review = json.loads(raw('independent-review.json'))
    if not (strong['passed'] and release['passed'] and review['passed']
            and review['matches_archived_execution']
            and archived['strong_sha256'] == release['strong_closure_sha256']
            and archived['plan_sha256'] == pins['plan.json'] == review['plan_sha256']
            == strong['plan_sha256'] == release['plan_sha256']):
        raise ValueError('Requires both original frontiers and positive closure')

    def row(owner, layer, stage):
        values = array('f', raw(f'capture/{owner}/activation-{layer:02}-{stage}.f32'))
        if sys.byteorder!='little': values.byteswap()
        if len(values)!=(2560 if stage=='attention' else 10240) or not all(map(math.isfinite, values)):
            raise ValueError('Expected a finite full-width decode row')
        return values

    if not re.search(rb'qwen4exp\.ple\.layers\s+arr\[u64,1\]\s+= \[1\]',raw('reference.stderr')):
        raise ValueError('The additive two-branch formula excludes PLE blocks')
    native_hashes = {}
    for key, value in re.findall(
            rb'LIE_MTP_STAGE pos=5367 layer=(\d+) phase=ffn rows=1 hash=([0-9a-f]{16})',
            raw('lie.stderr')):
        layer = int(key)
        if layer in native_hashes:
            raise ValueError(f'Ambiguous native stage {layer} at the recorded token')
        native_hashes[layer] = value
    if native_hashes[0]==native_hashes[4301] or any(native_hashes[j-1]!=native_hashes[4300+j] for j in range(2,48)):
        raise ValueError('Native block-entry identity disagrees with the recorded PLE layer')

    def pair(layer, stage):
        return [row(name, layer, stage) for name in ('lie','reference')]

    terminal = subtract(*pair(47, 'ffn'))
    prev = pair(1,'ffn')
    initial_share = dot(subtract(*prev),terminal)/dot(terminal,terminal)
    layers = []
    for i in range(2,48):
        curr = pair(i,'ffn')
        result = decompose(prev, curr, pair(i,'attention'), terminal, 2560)
        result['layer'] = i
        layers.append(result)
        prev = curr
    projected = initial_share + math.fsum(x['signed_projection_onto_final_error'] for x in layers)
    if not math.isclose(projected,1.,abs_tol=1e-12):
        raise ValueError('Paired increments do not reconstruct the measured final error')
    return dict(plan_sha256=review['plan_sha256'], strong_sha256=archived['strong_sha256'],
                release_sha256=archived['release_sha256'], physical_position=5367,
                layer1_projection=initial_share,
                telescoping_sum=projected, layers=layers)


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, allow_nan=False))
