#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent complete-chain archive, captured ABI and FP64 review; CPU only."""
from array import array
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

_spec = importlib.util.spec_from_file_location(
    'hqv_saved_arrays', Path(__file__).with_name('review-hc-q8-norm-view.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
G, H, D, ROWS = base.G, base.H, base.D, base.ROWS
SLOTS = base.SLOTS[:-1] + [7, 5]


def shape(n, slot):
    return (n * 4, 4) if slot == 7 else base.shape(n, slot)


def graph_contract(logs, symbols, mixer_only=False):
    roles = {'native', 'candidate', 'down', 'producer' if mixer_only else 'mix'}
    if set(symbols) != roles:
        raise ValueError('Missing frozen graph symbols')
    if len(set(symbols.values())) != 4 or any(
            not v.startswith('_Z') for v in symbols.values()):
        raise ValueError('Ambiguous graph symbol identities')
    for pattern in (1, 2, 3):
        bindings = [x for x in logs if x.get('graph_bindings') == pattern]
        nodes = [x for x in logs if x.get('graph_node') == pattern]
        edges = [x for x in logs if x.get('graph_edge') == pattern]
        if len(bindings) != 1 or len(nodes) != 6 or len(edges) != 5:
            raise ValueError('Incomplete captured graph evidence')
        b = bindings[0]
        if set(b) != {'graph_bindings', 'rows', 'arms'} or b['rows'] != 128:
            raise ValueError('Wrong captured graph row shape')
        arms, n = b['arms'], b['rows']
        need = [n*D*4, n*H*4, n*12*4, D*4, 4*D*4, n*D*4,
                n*D*2, n*4*4, n*12*4, 320*D*2, D*320*2,
                n*320*4, n*320*2, n*H*4, n*H*2, 8*80*576]
        if len(arms) != 2 or any(len(a) != 16 for a in arms):
            raise ValueError('Wrong captured span inventory')
        for spans in arms:
            for i, (address, size) in enumerate(spans):
                if type(address) is not int or address <= 0 or address % 16 or size != need[i]:
                    raise ValueError('Wrong captured span extent/alignment')
                for j, (other, extent) in enumerate(spans[:i]):
                    if address == other and (i, j) in ((8, 2), (14, 6)):
                        continue
                    if address < other + extent and other < address + size:
                        raise ValueError('Unexpected captured span overlap')
            if spans[8][0] != spans[2][0] or spans[14][0] != spans[6][0]:
                raise ValueError('Required captured alias missing')
        for address, size in arms[0]:
            if any(address < other+extent and other < address+size for other, extent in arms[1]):
                raise ValueError('Graph comparison arms share writable storage')
        seen = set()
        for node in nodes:
            if set(node) != {'graph_node', 'node', 'name', 'grid', 'block', 'dynamic_lds', 'args'}:
                raise ValueError('Wrong captured node fields')
            i = node['node']
            if type(i) is not int or not 0 <= i < 6 or i in seen:
                raise ValueError('Wrong or duplicate captured node')
            seen.add(i)
            arm, stage = divmod(i, 3)
            spans = arms[arm]
            p = lambda slot: struct.pack('<Q', spans[slot][0]).hex()
            u = lambda v: struct.pack('<I', v).hex()
            f = lambda v: struct.pack('<f', v).hex()
            names = ([symbols['producer'], symbols['down'], symbols['candidate' if arm else 'native']]
                     if mixer_only else
                     [symbols['candidate' if arm else 'native'], symbols['down'], symbols['mix']])
            args = [[p(0), p(1), p(2), u(3), p(3), p(5), p(6), u(H), f(1e-6), p(4), p(8), p(7)],
                    [p(9), p(6), p(11), u(320), u(D), u(n), u(D), u(D), p(12), f(.25)],
                    [p(10), p(12), p(13), struct.pack('<Q', n).hex(), p(0), p(14), p(15), p(3), p(7)]]
            grids, blocks = [[n, 1, 1], [5, 4, 1], [1, 40, 1]], [[256, 1, 1], [256, 1, 1], [512, 1, 1]]
            if (node['name'] != names[stage] or node['grid'] != grids[stage] or
                    node['block'] != blocks[stage] or node['dynamic_lds'] != 0 or
                    node['args'] != args[stage]):
                raise ValueError('Captured function, geometry or actual arguments differ')
        if any(set(e) != {'graph_edge', 'from', 'to'} for e in edges) or {
                (e['from'], e['to']) for e in edges} != {(i, i+1) for i in range(5)}:
            raise ValueError('Captured dependency sequence differs')
    return {'graphs': 3, 'captured_nodes': 18, 'captured_edges': 15,
            'raw_argument_values_checked': 186, 'shared_half_arena': True,
            'in_place_injection': True}


def transcript(logs, steady=False):
    records = [x for x in logs if 'record' in x]
    if len(records) != 15 or len(logs) != 60:
        raise ValueError('Incomplete complete-chain transcript')
    for i, (actual, n) in enumerate(zip(records, ROWS)):
        expected = dict(record=i, rows=n,
            kind='timing-reference' if i == 8 else 'case' if i < 10 else 'graph',
            full_array_pairs=9, exact=True, elided_unchanged=True,
            inject_inplace=True, shared_half_arena=True,
            GPU_full_array_pairs=8, CPU_normalized_reconstruction_pairs=1)
        if i >= 10:
            expected.update(pattern=1 if i == 10 else 2 if i == 11 else 3,
                replay=max(0, i-12), nodes=6, bound_functions=4,
                argument_bindings=True, dependency_edges=5)
        if actual != expected:
            raise ValueError('Wrong retained record order or complete-chain scope')
    if logs[-1] != dict(complete=True, records=15, graph_replays=5,
            array_pairs=135, timed_full_array_pairs=72, retired=True,
            archive_closed=True, model_inference=False):
        raise ValueError('Incomplete chain retirement')
    timings = [x for x in logs if 'timing_trial' in x]
    if len(timings) != 8:
        raise ValueError('Missing timing pairs')
    fields = {'timing_trial', 'warmup', 'first', 'calls', 'parent_ms',
              'candidate_ms', 'full_array_pairs', 'matches_retained_reference'}
    if steady:
        fields.add('conditioning_calls')
    calls = 32 if steady else 4
    for i, t in enumerate(timings):
        if (set(t) != fields or
                t['timing_trial'] != i or type(t['warmup']) is not bool or
                t['warmup'] != (i < 2) or t['first'] != i % 2 or t['calls'] != calls or
                (steady and t['conditioning_calls'] != 8) or
                t['full_array_pairs'] != 9 or t['matches_retained_reference'] is not True or
                any(not math.isfinite(t[k]) or t[k] <= 0 for k in ('parent_ms', 'candidate_ms'))):
            raise ValueError('Unmatched complete-chain timing')
    a = sum(t['parent_ms'] for t in timings[2:]) / (6*calls)
    b = sum(t['candidate_ms'] for t in timings[2:]) / (6*calls)
    return dict(pairs=timings, parent_ms=a, candidate_ms=b,
        latency_delta_pct=100*(b/a-1), speed_delta_pct=100*(a/b-1),
        improving_pairs=sum(t['candidate_ms'] < t['parent_ms'] for t in timings[2:]))


def fp64(residual, normalized, scales, next_w, injection, n):
    """Post-update GPU residual controls scale/dot sanity independently in FP64.

    Exact native/candidate arrays are mandatory separately; this bound never
    relaxes the bit comparison or claims original-model F32 equivalence.
    """
    expect = [(residual, n*D), (normalized, n*D), (scales, n*4),
              (next_w, 4*D), (injection, n*12)]
    values = []
    for raw, count in expect:
        if len(raw) != (count+2*G)*4 or raw[:G*4] != b'\xa5'*(G*4) or raw[-G*4:] != b'\xa5'*(G*4):
            raise ValueError('FP64 witness extent/guard differs')
        v = array('f'); v.frombytes(raw[G*4:-G*4]); values.append(v)
    r, norm, sc, weight, out = values
    summaries = []
    for row in (0, n//3, 2*n//3, n-1):
        for stream in range(4):
            at = row*D + stream*H
            total = math.fsum(float(x)*x for x in r[at:at+H])
            want = 1/math.sqrt(total/H + base.f32(1e-6))
            actual = sc[row*4+stream]
            bound = abs(want)*2**-18
            if not math.isfinite(actual) or abs(actual-want) > bound:
                raise ValueError('Independent FP64 normalization scale differs')
            summaries.append(dict(row=row, stream=stream, kind='scale',
                reference=want, actual=actual, error=abs(actual-want), bound=bound))
        for output in range(4):
            for part in range(3):
                terms = [float(norm[row*D+s*H+i])*weight[output*D+s*H+i]
                    for s in range(4) for i in range(part*1024, min((part+1)*1024, H))]
                want = math.fsum(terms)
                actual = out[(row*4+output)*3+part]
                bound = (1+math.fsum(map(abs, terms)))*2**-17
                if not math.isfinite(actual) or abs(actual-want) > bound:
                    raise ValueError('Independent FP64 next-injection dot differs')
                summaries.append(dict(row=row, output=output, part=part, kind='injection',
                    reference=want, actual=actual, error=abs(actual-want), bound=bound))
    return summaries


def check(root, wanted, mixer_only=False):
    if sys.byteorder != 'little':
        raise ValueError('Explicit little-endian host required')
    root = Path(root)
    if hashlib.sha256((root/'plan.json').read_bytes()).hexdigest() != wanted:
        raise ValueError('Frozen plan mismatch')
    plan = json.loads((root/'plan.json').read_text())
    schema = ('synapse-lie.hc-view-parallel-component.v1' if mixer_only else
              'synapse-lie.hc-q8-register-even-component.v1')
    if plan['schema'] != schema or plan['cases'] != ['fixture']:
        raise ValueError('Wrong complete-chain scope')
    transcript_path = root/('fixture.stdout.jsonl' if mixer_only else 'fixture.jsonl')
    logs = [json.loads(l) for l in transcript_path.read_text().splitlines()]
    timing, graphs = transcript(logs, steady=mixer_only), graph_contract(
        logs, plan['graph_symbols'], mixer_only=mixer_only)
    if json.loads((root/'fixture-exit.json').read_text())['actual_exit_code'] != 0:
        raise ValueError('Fixture failed')
    images = json.loads((root/'loaded-codeobjects.json').read_text())
    if images.get('passed') is not True or len(images.get('targets', [])) != 3:
        raise ValueError('Missing complete loaded numerical images')
    for role, target in zip(('parent', 'candidate', 'carry'), images['targets']):
        expected = (root/('expected-'+role+'.hsaco')).read_bytes()
        loaded = (root/('loaded-'+role+'-storage.hsaco')).read_bytes()
        if (target.get('name') != role or
                hashlib.sha256(expected).hexdigest() != plan['expected_image_sha256'][role] or
                target.get('expected_prefix_bytes') != len(expected) or
                target.get('loaded_storage_bytes') != len(loaded) or
                len(loaded) < len(expected) or loaded[:len(expected)] != expected):
            raise ValueError('Actual loaded complete numerical image differs')
    hashes, witnesses, proofs, total_bytes = [], [], 0, 0
    with gzip.open(root/'arrays.bin.gz', 'rb') as stream:
        if base.read(stream, 8) != (b'LIEHVP01' if mixer_only else b'LIEHQE01'):
            raise ValueError('Wrong register-delivery archive schema')
        for serial, n in enumerate(ROWS):
            retained = {}
            for slot in SLOTS:
                active, width = shape(n, slot); count = (active+2*G)*width
                if struct.unpack('<5Q', base.read(stream, 40)) != (serial, n, slot, width, count):
                    raise ValueError('Array role, extent or order differs')
                ha, hb, keep = hashlib.sha256(), hashlib.sha256(), bytearray()
                for offset in range(0, count, 16384):
                    z = min(16384, count-offset)
                    a, b = base.read(stream, z), base.read(stream, z)
                    base.check_chunk(a, b, offset, count, width)
                    ha.update(a); hb.update(b)
                    if slot in (0, 5, 7, 8): keep.extend(a)
                if slot in (0, 5, 7, 8): retained[slot] = bytes(keep)
                hashes.append(dict(record=serial, slot=slot, width=width, bytes=count,
                    parent_sha256=ha.hexdigest(), candidate_sha256=hb.hexdigest(),
                    origin='CPU reconstruction from each arm GPU residual/scales' if slot == 5 else 'GPU output'))
                total_bytes += count*2
            sizes = struct.unpack('<5Q', base.read(stream, 40))
            if sizes != (serial, (D+2*G)*4, (n*4+2*G)*4, (4*D+2*G)*4, n*D):
                raise ValueError('Missing independent proof factors')
            gamma, scales, weight = [base.read(stream, z) for z in sizes[1:4]]
            if scales != retained[7]:
                raise ValueError('Normalization proof is not the retained GPU scales')
            proofs += base.norm_proof(retained[0], retained[5], gamma, scales, n)
            witnesses.append(dict(record=serial, values=fp64(retained[0], retained[5],
                scales, weight, retained[8], n)))
        if stream.read(1):
            raise ValueError('Trailing or duplicate array records')
    return dict(full_array_pairs=len(hashes), GPU_full_array_pairs=120,
        CPU_normalized_reconstruction_pairs=15, full_array_bytes_compared=total_bytes,
        timed_logical_array_checks=72, timed_GPU_array_checks=64,
        array_sha256=hashes, independent_F32_samples=proofs,
        FP64_summaries=sum(len(w['values']) for w in witnesses), FP64_witnesses=witnesses,
        captured_graphs=graphs, timing=timing, both_F32_materializations_elided=True,
        complete_loaded_images=(['unchanged_selected_producer', 'native_and_private_mixer', 'unchanged_down']
                               if mixer_only else
                               ['producer_native_and_private', 'unchanged_mixer', 'unchanged_down']),
        model_selected=False, quality_assessed=False, model_throughput_claim=False)


if __name__ == '__main__':
    root, wanted = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=wanted)
    try:
        result.update(check(root, wanted), passed=True)
    except Exception as exc:
        result['error'] = repr(exc)
    (root/'numerical-review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('array_sha256', 'FP64_witnesses')}))
    raise SystemExit(0 if result['passed'] else 1)
