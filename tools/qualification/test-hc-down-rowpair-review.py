# SPDX-License-Identifier: MIT
"""CPU-only adversarial checks for the saved-array/graph/timing reader."""
import copy
import gzip
import hashlib
import importlib.util
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
import numpy as np

assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
spec = importlib.util.spec_from_file_location('reader', Path(__file__).with_name('review-hc-down-rowpair.py'))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
failures = []


def reject(name, call):
    try:
        call()
    except (AssertionError, EOFError, struct.error, ValueError, KeyError):
        failures.append(name)
    else:
        raise AssertionError('Corrupt record accepted: ' + name)


M, K, G = r.M, r.K, r.G
w = (((np.arange(r.WCOUNT, dtype=np.int64) % 11) - 5) / 4).astype('<f2')
x = (((np.arange(r.XCOUNT, dtype=np.int64) % 17) - 8) / 8).astype('<f4')
y = np.full(r.COUNT, -83.125, dtype='<f4')
wb = w[G:G + M * K].reshape(M, K).astype(np.float64)
xb = x[G:G + K].astype(np.float64)
y[G:G + M] = np.einsum('rk,k->r', wb, xb, optimize=False)
a = y.tobytes(); ww = w.tobytes(); xx = x.tobytes()
r.exact(a, a, G); r.fp64(ww, xx, a, G); r.pattern_check(ww, xx, 0)
wrong = bytearray(a); wrong[G * 4] ^= 1
reject('one-bit', lambda: r.exact(a, wrong, G))
for index in (0, G + M):
    bad = y.copy(); bad[index] = 0
    reject('guard-' + str(index), lambda: r.exact(bad.tobytes(), bad.tobytes(), G))
reject('short-output', lambda: r.exact(a[:-1], a[:-1], G))
bad = y.copy(); bad[G] = np.inf
reject('nonfinite-output', lambda: r.exact(bad.tobytes(), bad.tobytes(), G))
reject('nonfinite-oracle', lambda: r.fp64(ww, xx, bad.tobytes(), G))
bad = y.copy(); bad[G + M // 2] += 1e8
reject('wrong-FP64-row', lambda: r.fp64(ww, xx, bad.tobytes(), G))
reject('short-weights', lambda: r.fp64(ww[:-1], xx, a, G))
reject('short-input', lambda: r.fp64(ww, xx[:-1], a, G))
badw = w.copy(); badw[G] = np.nan
reject('nonfinite-weight', lambda: r.fp64(badw.tobytes(), xx, a, G))
badx = x.copy(); badx[G] = np.nan
reject('nonfinite-input', lambda: r.fp64(ww, badx.tobytes(), a, G))
for pattern in (1, 2, 3, 4):
    bits = np.zeros(r.WCOUNT, dtype='<u2'); inputs = x.copy()
    if pattern == 1:
        bits[::2] = 0x7bff; bits[1::2] = 0xfbff
        inputs[::2] = 1024; inputs[1::2] = -1024
    elif pattern == 2:
        bits[::5] = 0x3400; inputs[::2] = 1; inputs[1::2] = -1
    elif pattern == 3:
        bits[:] = 3
    r.pattern_check(bits.tobytes(), inputs.tobytes(), pattern)
    bits[1] = 0x3c00
    reject('missing-pattern-' + str(pattern),
           lambda: r.pattern_check(bits.tobytes(), inputs.tobytes(), pattern))

symbols = dict(native='native-HcDownF16VecKernel', candidate='new-HcDownRowPairF16Kernel')
logs = []
for label, count, arm in [('changed', 2, None), ('timing-0', 16, 0), ('timing-1', 16, 1)]:
    for bank in range(count):
        selected = bank if arm is None else arm
        weight = 0x10000000 + bank * 0x1000000
        inp = 0x50000000 + bank * 0x1000000
        out = (0x90000000 if selected == 0 else 0xb0000000) + bank * 0x1000000
        if label == 'changed': weight = 0xd0000000; inp = 0xd1000000
        b = dict(graph_bank=label, bank=bank, weights=weight, input=inp, output=out,
                 weight_bytes=M * K * 2, input_bytes=K * 4, output_bytes=M * 4)
        n = dict(graph_node=label, bank=bank, arm=selected,
                 symbol=symbols['candidate' if selected else 'native'],
                 grid=[M // 2 if selected else M, 1, 1], block=[512, 1, 1],
                 dynamic_lds=0, arguments=[weight, inp, out])
        logs += [b, n]
    logs += [dict(graph_edge=label, **{'from': bank, 'to': bank + 1}) for bank in range(count - 1)]
assert r.graph_contract(logs, symbols) == dict(graphs=3, nodes=34, edges=31,
    explicit_arguments=102, native_arguments=3, candidate_arguments=3)
for name, field, value in [('pointer', 'arguments', [1, 2, 3]),
    ('grid', 'grid', [321, 1, 1]), ('block', 'block', [256, 1, 1]),
    ('symbol', 'symbol', 'wrong'), ('arm', 'arm', 1), ('lds', 'dynamic_lds', 128)]:
    bad = copy.deepcopy(logs); next(row for row in bad if 'graph_node' in row)[field] = value
    reject('graph-' + name, lambda: r.graph_contract(bad, symbols))
bad = copy.deepcopy(logs); bad.pop()
reject('missing-edge', lambda: r.graph_contract(bad, symbols))
bad = copy.deepcopy(logs); next(row for row in bad if row.get('graph_bank') == 'timing-0')['weight_bytes'] = 1
reject('short-graph-span', lambda: r.graph_contract(bad, symbols))
bad = copy.deepcopy(logs); bank = next(row for row in bad if row.get('graph_bank') == 'timing-1'); bank['input'] = bank['weights']
reject('graph-alias', lambda: r.graph_contract(bad, symbols))

times = [dict(timing_round=i, warmup=i < 2, first=i % 2, calls=192,
              conditioning_replays=128, native_ms=32 + i * 0.01,
              candidate_ms=31 + i * 0.01) for i in range(8)]
assert r.timing(times)['improving_pairs'] == 6
for field, value in [('warmup', 1), ('calls', 96), ('conditioning_replays', 8),
                     ('first', 1), ('native_ms', 0), ('candidate_ms', float('nan'))]:
    bad = copy.deepcopy(times); bad[0][field] = value
    reject('timing-' + field, lambda: r.timing(bad))
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'bad.gz'
    with gzip.open(path, 'wb') as out: out.write(b'LIEHCDRP')
    reject('truncated-archive', lambda: r.arrays(path))
    with gzip.open(path, 'wb') as out: out.write(b'LIEQ6144')
    reject('wrong-archive-format', lambda: r.arrays(path))
result = dict(passed=True, CPU_only=True, GPU_used=False, negative_controls=len(failures),
    refused=failures, synthetic_full_rows_FP64=M, graph_contract=r.graph_contract(logs, symbols),
    raw_archive_bytes=r.RAW_BYTES,
    source_sha256={str(Path(__file__).relative_to(Path(__file__).resolve().parents[2])):
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'tools/qualification/review-hc-down-rowpair.py':
        hashlib.sha256(Path(__file__).with_name('review-hc-down-rowpair.py').read_bytes()).hexdigest()})
if len(sys.argv) == 2: Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
