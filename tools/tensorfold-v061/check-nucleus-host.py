# SPDX-License-Identifier: MIT
"""Original CUDA _draw over explicit completed packets; no neural forward.

This checks the HOST rule, not GPU scaling, exponentiation, sums or top-k.
"""
import argparse
import ast
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
from types import ModuleType
from types import SimpleNamespace
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary', type=Path, required=True)
parser.add_argument('--groups-binary', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
exact = original / 'engine/exact_sampling.py'
cuda = original / 'cuda/sampling.py'
namespace = ModuleType('lie_original_nucleus')
sys.modules[namespace.__name__] = namespace
namespace.__dict__.update(np=np, math=math, Fraction=Fraction, dataclass=dataclass)
future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
nodes = [node for node in ast.parse(exact.read_text()).body
         if getattr(node, 'name', None) in ('Sampling', '_mix', 'uniform')]
nodes.append(next(node for node in ast.parse(cuda.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name == '_draw'))
exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + nodes, type_ignores=[])),
             str(cuda), 'exec'), namespace.__dict__)


def unmix(value):
    mask = (1 << 64) - 1
    def unshift(value, shift):
        out = value
        for step in range(shift, 64, shift):
            out ^= value >> step
        return out
    value = unshift(value, 31)
    value = value * pow(0x94D049BB133111EB, -1, 1 << 64) & mask
    value = unshift(value, 27)
    value = value * pow(0xBF58476D1CE4E5B9, -1, 1 << 64) & mask
    return unshift(value, 30)


rare_seed = (unmix(unmix(unmix((1 << 64) - 1))) - 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
assert namespace.uniform(rare_seed, 0, np.array([0], dtype=np.int64))[0] == 1.0
rng = random.Random(4096)
frames = []
for case in range(120):
    rows, world = 1 + case % 3, 1 + case % 4
    count = (1, 4, 9, 31)[case % 4]
    widths = [count if case % 6 < 3 else count + 3 + rank for rank in range(world)]
    top_p = (0.0, 0.5, 0.95, 1.0)[case % 4]
    min_p = (0.0, 0.5, 0.8, 1e-12)[(case // 4) % 4]
    seed = rng.randrange(1 << 64)
    positions = [rng.randrange(1 << 64) for _ in range(rows)]
    for whole in (False, True):
        columns = max(widths) if whole else count
        values = np.full((world, rows, columns), -np.inf, dtype=np.float64)
        ids = np.full((world, rows, columns), -1, dtype=np.int64)
        mass = np.zeros((world, rows, columns), dtype=np.int64)
        sums = np.zeros((world, rows), dtype=np.int64)
        ws = np.broadcast_to(np.array(widths, dtype=np.int64)[:, None], sums.shape).copy()
        for rank in range(world):
            for row in range(rows):
                for column in range(widths[rank]):
                    m = (1 << 40) >> min(column, 40)
                    sums[rank, row] += m
                    if column < columns:
                        values[rank, row, column] = 0.0 if case % 7 == 0 else -column * 0.5 - rank * 0.25
                        # Include cross-rank duplicate IDs and value ties.
                        ids[rank, row, column] = (0 if case % 7 == 0 else rank * 2000) + widths[rank] - column - 1
                        mass[rank, row, column] = m
        frames.append((case, whole, positions, namespace.Sampling(seed, 1, 0, top_p, min_p), (values, ids, mass, sums, ws)))
# Actual1024 shortlist, mixed-width padding and original whole-shard fallback.
for case in range(6):
    width = 1057 + case
    for columns in (1024, width):
        values = np.zeros((1, 2, columns), dtype=np.float64)
        ids = np.broadcast_to(np.arange(columns, dtype=np.int64), values.shape).copy()
        mass = np.full_like(ids, 1 << 40)
        sums = np.full((1, 2), width * (1 << 40), dtype=np.int64)
        widths = np.full_like(sums, width)
        frames.append((120 + case, columns == width, [10, 11], namespace.Sampling(case, 1, 0, 0.95, 0), (values, ids, mass, sums, widths)))
# Zero-mass -inf mask and the original upper-midpoint uniform==1 edge: _draw
# selects first NaN score just as np.argmax does. This does not emulate GPU math.
values = np.array([[[-np.inf, 0.0]]])
ids = np.array([[[0, 1]]], dtype=np.int64)
mass = np.array([[[0, 1 << 40]]], dtype=np.int64)
frames.append((126, True, [0], namespace.Sampling(rare_seed, 1, 0, 1, 0),
               (values, ids, mass, np.array([[1 << 40]], dtype=np.int64), np.array([[2]], dtype=np.int64))))

lines, expected = [], []
for case, whole, positions, sampling, got in frames:
    values, ids, mass, sums, widths = got
    world, rows, columns = values.shape
    lines.append(f'{rows} {world} {columns} {sampling.seed} {sampling.top_p!r} {sampling.min_p!r}')
    lines.append(' '.join(map(str, positions)))
    for rank in range(world):
        for row in range(rows):
            for plane in (values, ids, mass):
                lines.append(' '.join(map(str, plane[rank, row].tolist())))
            lines.append(f'{int(sums[rank, row])} {int(widths[rank, row])}')
    with np.errstate(divide='ignore', invalid='ignore'):
        expected.append(namespace._draw(got, positions, sampling))
completed = subprocess.run([str(args.binary.resolve()), '--oracle'], input='\n'.join(lines) + '\n', text=True, capture_output=True)
assert completed.returncode == 0, (completed.returncode, completed.stderr)
observed = [json.loads(line) for line in completed.stdout.splitlines()]
assert len(observed) == len(expected)
fallback = picks = 0
for index, (actual, original_draw) in enumerate(zip(observed, expected)):
    if original_draw is None:
        fallback += 1
        assert actual['ready'] == 0 and all(row == [-2, -1] for row in actual['picks']), index
    else:
        assert actual['ready'] == 1, index
        assert len(actual['picks']) == len(original_draw)
        for a, b in zip(actual['picks'], original_draw):
            assert a[0] == b[0] and struct.pack('d', a[1]) == struct.pack('d', b[1]), (index, a, b)
            picks += 1

fractions = []
for i in range(600):
    p = (math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0), 0.95, 0.5, rng.random())[i % 5]
    total = (1, (1 << 53) + 1, (1 << 63) - 1, rng.randrange(1, 1 << 63))[i % 4]
    fractions.append((p, total))
completed = subprocess.run([str(args.binary.resolve()), '--need'],
                           input='\n'.join(f'{p!r} {total}' for p, total in fractions) + '\n', text=True, capture_output=True)
assert completed.returncode == 0, (completed.returncode, completed.stderr)
cutoffs = [int(x) for x in completed.stdout.splitlines()]
assert cutoffs == [math.ceil(Fraction(p) * total) for p, total in fractions]
float_differences = sum(exact != math.ceil(p * total) for exact, (p, total) in zip(cutoffs, fractions))
assert float_differences > 0

# Execute unchanged sample_streams with inert tensor/producer endpoints. They
# record original grouping, slice/concatenation and launch-before-read order;
# returned shapes/IDs are explicit metadata, never model arithmetic.
sample_streams_node = next(node for node in ast.parse(cuda.read_text()).body
                           if isinstance(node, ast.FunctionDef) and node.name == 'sample_streams')
group_namespace = {'np': np, 'MARGIN': 8}
exec(compile(ast.fix_missing_locations(ast.Module(body=[future, sample_streams_node], type_ignores=[])),
             str(cuda), 'exec'), group_namespace)
completed = subprocess.run([str(args.groups_binary.resolve()), '--traces'], text=True, capture_output=True)
assert completed.returncode == 0, (completed.returncode, completed.stderr)
group_traces = [json.loads(line) for line in completed.stdout.splitlines()]
assert len(group_traces) == 24
for trace in group_traces:
    case = trace['case']
    width = 1 if case % 3 == 0 else 33 if case % 3 == 1 else 250000
    starts = [0]
    samplings = []
    for stream in range(8):
        starts.append(starts[-1] + 1 + (stream + case) % 3)
        kind = (stream + case) % 6
        samplings.append(None if kind == 0 else namespace.Sampling(0, -1 if kind == 1 else 1,
                         0 if kind == 2 else 10 if kind == 3 else 20 if kind == 4 else (1 << 32) - 1, 0.95))
    assert trace['starts'] == starts and trace['vocabulary'] == width
    positions = [list(range(1000 + starts[s], 1000 + starts[s + 1])) for s in range(8)]
    launches, nucleus_streams, events = [], [], []

    class Array:
        def __init__(self, rows, columns):
            self.shape = rows, columns
        def __getitem__(self, piece):
            return Array(piece.stop - piece.start, self.shape[1])

    class Packet:
        def __init__(self, data, name):
            self.data, self.name = data, name
        def cpu(self):
            events.append(self.name)
            return self
        def numpy(self):
            return self.data

    class Rows:
        def __init__(self, members):
            self.members = members
            self.shape = sum(starts[s + 1] - starts[s] for s in members), width
        def launch(self, count):
            offsets = [0]
            for s in self.members:
                offsets.append(offsets[-1] + starts[s + 1] - starts[s])
            self.record = {'count': count, 'rows': self.shape[0], 'members': self.members.copy(), 'offsets': offsets}
            launches.append(self.record)
            events.append('launch')
        def float(self):
            self.launch(width)
            return self
        def argmax(self, *, dim):
            assert dim == -1
            self.launch(0)
            return Packet(np.zeros(self.shape[0], dtype=np.int64), 'ids')
        def cpu(self):
            events.append('values')
            return self
        def numpy(self):
            return Array(*self.shape)

    class Logits:
        shape = starts[-1], width
        def __getitem__(self, piece):
            stream = next(s for s in range(8) if starts[s] == piece.start and starts[s + 1] == piece.stop)
            return Rows([stream])

    def topk(rows, count, *, dim, sorted):
        assert dim == -1 and sorted is False
        rows.record['count'] = count
        shape = rows.shape[0], count
        return Packet(Array(*shape), 'values'), Packet(np.zeros(shape, dtype=np.int64), 'ids')

    def nucleus_rows(rows, pos, sampling):
        nucleus_streams.extend(rows.members)
        events.append('nucleus')
        return list(pos)

    def choose_rows(values, ids, pos, sampling):
        assert values.shape == ids.shape and values.shape[0] == len(pos)
        return list(pos)

    group_namespace.update(torch=SimpleNamespace(cat=lambda pieces: Rows([s for p in pieces for s in p.members]), topk=topk),
                           nucleus_rows=nucleus_rows, choose_rows=choose_rows)
    output = group_namespace['sample_streams'](Logits(), starts, positions, samplings)
    assert launches == trace['groups'] and nucleus_streams == trace['nucleus'], case
    prefix = ['nucleus'] * len(nucleus_streams) + ['launch'] * len(launches)
    assert events[:len(prefix)] == prefix and all(e in ('ids', 'values') for e in events[len(prefix):]), case
    for stream in range(8):
        assert len(output[stream]) == len(positions[stream])
        if samplings[stream] is not None and samplings[stream].temperature > 0:
            assert output[stream] == positions[stream]

report = {
    'schema': 'synapse-lie-original-nucleus-host/1',
    'original_pin': '17c73e189f5e6a5304cda7ea37f086f9c49b4788',
    'qualification': 'unchanged original _draw over explicit completed HOST packet fixtures',
    'packet_frames': len(frames), 'whole_stream_fallbacks': fallback,
    'matching_tokens_probability_bits': picks, 'exact_rational_cutoffs': len(fractions),
    'floating_multiply_cutoff_counterexamples': float_differences,
    'uniform_one_mask_nan_edge_preserved': True, 'packed_integer_strides': True,
    'original_sample_streams_group_cases': len(group_traces), 'all_group_launches_before_readback': True,
    'gpu_scaling_mass_topk_production': False, 'neural_cpu_forward': False,
    'gpu_model_inference': False, 'whole_algorithm_parity': False, 'performance_parity': False,
    'binary_sha256': hashlib.sha256(args.binary.read_bytes()).hexdigest(),
    'groups_binary_sha256': hashlib.sha256(args.groups_binary.read_bytes()).hexdigest(),
    'original_sha256': {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (exact, cuda)},
}
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as output:
    json.dump(report, output, indent=2)
    output.write('\n')
print(f'Original nucleus: {len(frames)} packets, {fallback} fallback decisions, {picks} exact picks/probabilities; 600 rational cutoffs ({float_differences} float-multiply counterexamples) and24 original stream groups, HOST ONLY')
