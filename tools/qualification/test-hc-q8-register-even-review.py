#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic CPU fault controls; no GPU numerical/performance evidence."""
from array import array
import copy
import importlib.util
import math
from pathlib import Path
import struct

s = importlib.util.spec_from_file_location('hqre_review',
    Path(__file__).with_name('review-hc-q8-register-even.py'))
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
refused = []


def bad(name, fn):
    try:
        fn()
    except (ValueError, KeyError, IndexError):
        refused.append(name)
    else:
        raise AssertionError('Invalid control accepted: '+name)


def raw(values):
    return b'\xa5'*64+array('f', values).tobytes()+b'\xa5'*64


n, H, D = 4, m.H, m.D
r = [(.25+i%13/128) for i in range(n*D)]
sc = [m.base.f32(1/math.sqrt(math.fsum(float(x)*x for x in
      r[row*D+stream*H:row*D+(stream+1)*H])/H+m.base.f32(1e-6)))
      for row in range(n) for stream in range(4)]
normal = [m.base.f32(x*m.base.f32(sc[i//H]*1.25)) for i, x in enumerate(r)]
weights = [m.base.f32((1 if i%3 else -1)*(1+i%5)/1024) for i in range(4*D)]
out = [m.base.f32(math.fsum(float(normal[row*D+stream*H+i])*weights[o*D+stream*H+i]
       for stream in range(4) for i in range(p*1024, min((p+1)*1024, H))))
       for row in range(n) for o in range(4) for p in range(3)]
witness = [raw(x) for x in (r, normal, sc, weights, out)]
assert len(m.fp64(*witness, n)) == 64
for name, slot, value in [('changed-scale', 2, 42.), ('changed-dot', 4, 42.),
                         ('nonfinite-dot', 4, float('nan'))]:
    wrong = witness.copy(); v = bytearray(wrong[slot]); struct.pack_into('<f', v, 64, value)
    wrong[slot] = bytes(v); bad(name, lambda: m.fp64(*wrong, n))
wrong = witness.copy(); wrong[3] = wrong[3][:-4]
bad('short-weight', lambda: m.fp64(*wrong, n))
wrong = witness.copy(); wrong[0] = b'\x00'+wrong[0][1:]
bad('changed-witness-guard', lambda: m.fp64(*wrong, n))

symbols = dict(native='_Znative', candidate='_Zcandidate', down='_Zdown', mix='_Zmix')
logs = []
for pattern in (1, 2, 3):
    n = 128
    sizes = [n*D*4,n*H*4,n*12*4,D*4,4*D*4,n*D*4,n*D*2,n*4*4,n*12*4,
             320*D*2,D*320*2,n*320*4,n*320*2,n*H*4,n*H*2,8*80*576]
    arms = [[[2**40+arm*2**44+slot*2**30, size] for slot, size in enumerate(sizes)] for arm in range(2)]
    for spans in arms:
        spans[8][0] = spans[2][0]; spans[14][0] = spans[6][0]
    logs.append(dict(graph_bindings=pattern, rows=n, arms=arms))
    for arm, spans in enumerate(arms):
        p = lambda i: struct.pack('<Q', spans[i][0]).hex()
        u = lambda x: struct.pack('<I', x).hex()
        f = lambda x: struct.pack('<f', x).hex()
        args = [[p(0),p(1),p(2),u(3),p(3),p(5),p(6),u(H),f(1e-6),p(4),p(8),p(7)],
                [p(9),p(6),p(11),u(320),u(D),u(n),u(D),u(D),p(12),f(.25)],
                [p(10),p(12),p(13),struct.pack('<Q', n).hex(),p(0),p(14),p(15),p(3),p(7)]]
        names = [symbols['candidate' if arm else 'native'], symbols['down'], symbols['mix']]
        for stage in range(3):
            logs.append(dict(graph_node=pattern, node=arm*3+stage, name=names[stage],
                grid=[[128,1,1],[5,4,1],[1,40,1]][stage],
                block=[[256,1,1],[256,1,1],[512,1,1]][stage], dynamic_lds=0,args=args[stage]))
    logs.extend(dict(graph_edge=pattern, **{'from': i, 'to': i+1}) for i in range(5))
assert m.graph_contract(logs, symbols)['raw_argument_values_checked'] == 186
for pos, node in enumerate(logs):
    if node.get('graph_node') != 1:
        continue
    for arg in range(len(node['args'])):
        wrong = copy.deepcopy(logs); wrong[pos]['args'][arg] = 'ff'*len(bytes.fromhex(node['args'][arg]))
        bad('raw-argument-'+str((node['node'], arg)), lambda: m.graph_contract(wrong, symbols))
    for field, value in [('name', '_Zwrong'), ('grid', [1,1,1]),
                         ('block', [32,1,1]), ('dynamic_lds', 32)]:
        wrong = copy.deepcopy(logs); wrong[pos][field] = value
        bad('node-'+field+str(node['node']), lambda: m.graph_contract(wrong, symbols))
for name, edit in [
    ('missing-node', lambda x: x.pop(1)),
    ('missing-injection-alias', lambda x: x[0]['arms'][0][8].__setitem__(0,2**60)),
    ('missing-half-alias', lambda x: x[0]['arms'][0][14].__setitem__(0,2**60)),
    ('overlap', lambda x: x[0]['arms'][0][5].__setitem__(0,x[0]['arms'][0][0][0])),
    ('shared-arms', lambda x: x[0]['arms'].__setitem__(1,copy.deepcopy(x[0]['arms'][0]))),
    ('short-span', lambda x: x[0]['arms'][0][9].__setitem__(1,16)),
    ('misaligned', lambda x: x[0]['arms'][0][0].__setitem__(0,17)),
    ('missing-edge', lambda x: x.pop(7)),
    ('wrong-edge', lambda x: x[7].update(to=0))]:
    wrong = copy.deepcopy(logs); edit(wrong)
    bad(name, lambda: m.graph_contract(wrong, symbols))

records = []
for i, n in enumerate(m.ROWS):
    r = dict(record=i,rows=n,kind='timing-reference' if i==8 else 'case' if i<10 else 'graph',
        full_array_pairs=9,exact=True,elided_unchanged=True,inject_inplace=True,
        shared_half_arena=True,GPU_full_array_pairs=8,CPU_normalized_reconstruction_pairs=1)
    if i >= 10:
        r.update(pattern=1 if i==10 else 2 if i==11 else 3,replay=max(0,i-12),
            nodes=6,bound_functions=4,argument_bindings=True,dependency_edges=5)
    records.append(r)
records.extend(dict(timing_trial=i,warmup=i<2,first=i%2,calls=4,parent_ms=4.,candidate_ms=3.,
    full_array_pairs=9,matches_retained_reference=True) for i in range(8))
records = logs+records
records.append(dict(complete=True,records=15,graph_replays=5,array_pairs=135,
    timed_full_array_pairs=72,retired=True,archive_closed=True,model_inference=False))
assert len(records) == 60 and m.transcript(records)['improving_pairs'] == 6
for name, edit in [('timing-order', lambda x: x[-2].update(first=0)),
        ('integer-warmup', lambda x: x[-2].update(warmup=0)),
        ('unchecked-time-output', lambda x: x[-2].update(matches_retained_reference=False)),
        ('invalid-time', lambda x: x[-2].update(candidate_ms=0)),
        ('unretired', lambda x: x[-1].update(retired=False)),
        ('wrong-output-count', lambda x: x[-1].update(array_pairs=120)),
        ('missing-proof', lambda x: x[-10].update(argument_bindings=False))]:
    wrong = copy.deepcopy(records); edit(wrong)
    bad(name, lambda: m.transcript(wrong))
assert m.shape(128, 7) == (512, 4)
assert m.SLOTS == [0,6,8,11,12,13,15,7,5]
print('HC Q8 register-even CPU reader:', len(refused), 'negative controls passed; no GPU use')
