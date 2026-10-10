#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unchanged original choose_rows and lexsort over synthetic completed HOST data.

No CUDA runtime, GPU arithmetic, neural model forward or performance test.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir()
    path = root / 'third_party/tensorfold-v061-path/src/tensorfold/engine/exact_sampling.py'
    source = path.read_text()
    expected = '2c48ecd6ae129e5c08706cd7a1508893c0772e995914af1c02e4b5aa6053c8d8'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    nodes = [n for n in ast.parse(source).body if getattr(n, 'name', None) in
             ('Sampling', '_mix', 'uniform_rows', 'choose_rows')]
    assert len(nodes) == 4
    namespace = ModuleType('lie_original_choose_rows')
    sys.modules[namespace.__name__] = namespace
    namespace.__dict__.update(np=np, math=math, dataclass=dataclass)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future]+nodes, type_ignores=[])), str(path), 'exec'), namespace.__dict__)
    rng = random.Random(4096)
    frames, lines, references = [], [], []
    for rows in (0, 1, 2, 3):
        for columns in (1, 4, 9, 28, 129, 1024):
            for scenario in range(9):
                case = len(frames)
                mode = case % 3
                seeds = (3, 17, (1 << 64)-1)
                seed = seeds[case % 3]
                sampling = namespace.Sampling(seed, (0.7, 1e-8, 3.0)[scenario % 3],
                    (0, 1, max(1, columns//2), columns, (1 << 32)-1)[scenario % 5],
                    (0, 0.05, 0.95, 1.0)[scenario % 4], (0, 0.9, 1.01)[scenario % 3])
                values = np.empty((rows, columns), dtype=np.float32)
                ids = np.broadcast_to(np.arange(columns, dtype=np.int64), (rows, columns)).copy()
                broadcast = np.arange(columns-1, -1, -1, dtype=np.int64)+10000
                for row in range(rows):
                    cols = np.arange(columns, dtype=np.int64)
                    if scenario == 0:
                        values[row] = -cols.astype(np.float32)/16
                    elif scenario == 1:
                        values[row] = np.where(cols % 2, np.float32(-0.0), np.float32(0.0))
                    elif scenario == 2:
                        values[row] = np.where(cols % 3, -np.inf, 0)
                    elif scenario == 3:
                        values[row] = ((cols*7919+row*17) % 101-50).astype(np.float32)
                    elif scenario == 4:
                        values[row] = -np.inf
                        values[row, 0] = 0
                    elif scenario == 5:
                        values[row] = -cols.astype(np.float32)
                        values[row, -1] = np.nan
                    elif scenario == 6:
                        values[row] = np.inf
                    elif scenario == 7:
                        values[row] = 0
                    else:
                        values[row] = -np.inf
                    if mode == 1:
                        ids[row] = cols[::-1]+row*2000
                    elif mode == 2:
                        ids[row] = broadcast
                positions = [rng.randrange(1 << 64) for _ in range(rows)]
                lines.append(f'{rows} {columns} {mode} {seed} {sampling.temperature!r} {sampling.top_p!r} {sampling.min_p!r} {sampling.top_k}')
                lines.append(' '.join(map(str, positions)))
                lines.append(' '.join(map(str, values.view(np.uint32).reshape(-1).tolist())))
                if mode:
                    data = broadcast if mode == 2 else ids.reshape(-1)
                    lines.append(' '.join(map(str, data.tolist())))
                with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                    reference = namespace.choose_rows(values, ids, positions, sampling)
                references.append(reference)
                frames.append({'rows': rows, 'columns': columns, 'mode': mode, 'scenario': scenario, 'picks': reference})
    # Explicit original upper-midpoint uniform==1 plus -inf score, where a
    # heap consumer that removes masks or substitutes +inf changes the pick.
    mask = (1 << 64)-1
    def unmix(value):
        def unshift(value, shift):
            out = value
            for step in range(shift, 64, shift):
                out ^= value >> step
            return out
        value = unshift(value, 31)*pow(0x94D049BB133111EB, -1, 1 << 64) & mask
        value = unshift(value, 27)*pow(0xBF58476D1CE4E5B9, -1, 1 << 64) & mask
        return unshift(value, 30)
    rare_seed = (unmix(unmix(unmix(mask)))-0x9E3779B97F4A7C15) & mask
    edges = [([0], 1.0, 0.0), ([0], 0.95, 0.0), ([0], 1.0, 0.9),
             ([0, mask], 1.0, 0.0), ([(1 << 63)+1, mask], 1.0, 0.0)]
    for positions, top_p, min_p in edges:
        rows, columns = len(positions), 2
        sampling = namespace.Sampling(rare_seed, 0.7, 0, top_p, min_p)
        values = np.tile(np.array([-np.inf, 0.0], dtype=np.float32), (rows, 1))
        ids = np.tile(np.array([0, 1], dtype=np.int64), (rows, 1))
        lines.append(f'{rows} 2 0 {rare_seed} 0.7 {top_p!r} {min_p!r} 0')
        lines.append(' '.join(map(str, positions)))
        lines.append(' '.join(map(str, values.view(np.uint32).reshape(-1).tolist())))
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            reference = namespace.choose_rows(values, ids, positions, sampling)
        references.append(reference)
        frames.append({'rows': rows, 'columns': columns, 'mode': 0, 'scenario': 'uniform-upper-midpoint', 'picks': reference})
    assert references[-5] == [0] and references[-4] == references[-3] == [1]
    command = [str(args.native.resolve()), '--oracle']
    payload = '\n'.join(lines)+'\n'
    (out / 'native.input').write_text(payload)
    result = subprocess.run(command, input=payload, capture_output=True, text=True)
    (out / 'native.command.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (out / 'native.log').write_text(result.stdout+result.stderr)
    (out / 'native.exit').write_text(str(result.returncode)+'\n')
    result.check_returncode()
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert actual == references, next(((i, a, b) for i, (a,b) in enumerate(zip(actual,references)) if a!=b), (len(actual),len(references)))
    (out / 'original-reference.json').write_text(json.dumps(frames)+'\n')
    command = [str(args.native.resolve()), '--sort-json']
    result = subprocess.run(command, capture_output=True, text=True)
    (out / 'sort.command.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (out / 'sort.log').write_text(result.stdout+result.stderr)
    (out / 'sort.exit').write_text(str(result.returncode)+'\n')
    result.check_returncode()
    sorts = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(sorts) == 52
    sorted_indices = 0
    for actual in sorts:
        n, kind = actual['columns'], actual['kind']
        cols = np.arange(n, dtype=np.int64)
        ids = cols % 7 if kind == 1 else n-cols
        if kind == 0:
            values = -cols.astype(np.float32)/16
        elif kind == 1:
            values = np.zeros(n, dtype=np.float32)
        elif kind == 2:
            values = ((cols*7919) % 101).astype(np.float32)
        else:
            values = np.where(cols%7==0, np.nan, np.where(cols%7==1, np.inf,
                              np.where(cols%7==2, -np.inf, cols%13))).astype(np.float32)
        assert actual['order'] == np.lexsort((ids, -values)).tolist(), (n, kind)
        sorted_indices += n
    receipt = {'schema': 'synapse.lie.original-choose-rows-host.v1',
        'tensorfold_pin': '17c73e189f5e6a5304cda7ea37f086f9c49b4788', 'original_source_sha256': expected,
        'original_method_sha256': {n.name: hashlib.sha256(ast.get_source_segment(source,n).encode()).hexdigest() for n in nodes},
        'native_sha256': hashlib.sha256(args.native.read_bytes()).hexdigest(), 'numpy_version': np.__version__,
        'packet_cohorts': len(frames), 'token_matches': sum(len(f['picks']) for f in frames),
        'empty_cohorts': sum(f['rows']==0 for f in frames), 'lexsort_cases': len(sorts), 'ordered_index_matches': sorted_indices,
        'host_only': True, 'synthetic_payloads': True, 'gpu_math_tested': False,
        'scope': 'Unchanged original choose_rows AST with real NumPy; retained two-pass NumPy stable I64/F32 indirect sort over explicit HOST packets'}
    (out / 'verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:receipt[k] for k in ('packet_cohorts','token_matches','lexsort_cases','ordered_index_matches','host_only')}))


if __name__ == '__main__':
    main()
