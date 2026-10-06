# SPDX-License-Identifier: MIT
"""Original _picks over explicit packets versus actual collective C17 consumption.

No CPU neural forward, numerical gather/top-k/reduction emulation or GPU run.
Tensor endpoints only record original operation order and return packet fixtures.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
multi = original / 'families/qwen4_exp/cuda/multi.py'
sampling = original / 'engine/exact_sampling.py'
vocab_path = original / 'families/qwen4_exp/cuda/draft_vocab.txt'
reference = ModuleType('lie_original_packet_sampling')
sys.modules[reference.__name__] = reference
reference.__dict__.update(np=np, math=math, dataclass=dataclass)
nodes = [node for node in ast.parse(sampling.read_text()).body
         if getattr(node, 'name', None) in ('Sampling', '_mix', 'uniform_rows', 'choose_rows')]
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + nodes, type_ignores=[])), str(sampling), 'exec'), reference.__dict__)
margin = next(node.value.value for node in ast.parse(sampling.read_text()).body
              if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'MARGIN' for t in node.targets))
trace = []


class Matrix:
    def __init__(self, data, name=None):
        self.data, self.name = np.asarray(data, dtype=np.float32), name
    def float(self):
        trace.append(self.name)
        return self
    def cpu(self):
        trace.append('readback')
        return self
    def numpy(self):
        return self.data


class Rows:
    def __init__(self, rows, vocabulary):
        self.rows, self.shape = rows, (len(rows), vocabulary)
    def float(self):
        trace.append('f32')
        return self
    def max(self, *, dim, keepdim):
        assert dim == -1 and keepdim
        trace.append('max')
        return Matrix([[r['top']] for r in self.rows]), Matrix([[r['top_column']] for r in self.rows], 'column_f32')


class Torch:
    def topk(self, row, k, *, dim, sorted):
        assert dim == -1 and not sorted and all(len(r['values']) == k for r in row.rows)
        trace.append('topk')
        return Matrix([r['values'] for r in row.rows]), Matrix([r['columns'] for r in row.rows], 'index_f32')
    def logsumexp(self, row, *, dim, keepdim):
        assert dim == -1 and keepdim
        trace.append('lse')
        return Matrix([[r['logsumexp']] for r in row.rows])
    def cat(self, parts, *, dim):
        assert dim == 1
        trace.append('cat')
        return Matrix(np.concatenate([r.data for r in parts], axis=dim))


tree = ast.parse(multi.read_text())
method = next(node for node in next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MultiDecoder').body
              if isinstance(node, ast.FunctionDef) and node.name == '_picks')
namespace = dict(torch=Torch(), np=np, MARGIN=margin, choose_rows=reference.choose_rows)
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), method], type_ignores=[])), str(multi), 'exec'), namespace)
owner = SimpleNamespace(draft_host=np.asarray([int(line) for line in vocab_path.read_text().splitlines()], dtype=np.int64))
frames = [json.loads(line) for line in subprocess.check_output([str(args.binary.resolve()), '--packet-traces'], text=True).splitlines()]
tokens, exact, maximum_ulp, filtered = 0, 0, 0, 0
for frame in frames:
    trace.clear()
    configs = [None, None]
    if frame['kind'] in (1, 2):
        configs[0] = reference.Sampling(seed=1234, temperature=.8, top_k=20, top_p=.95, min_p=.1)
    if frame['kind'] == 2:
        configs[1] = reference.Sampling(seed=93, temperature=.7, top_k=0, top_p=.85, min_p=.2)
    rows = frame['rows']
    selected = [r['selected'] for r in rows]
    assert selected == sorted(set(selected)) and all(0 <= i < frame['source_rows'] for i in selected)
    expected = namespace['_picks'](owner, Rows(rows, frame['vocabulary']),
                                   [r['position'] for r in rows], [configs[r['slot']] for r in rows])
    assert trace == ['f32', 'topk', 'max', 'lse', 'index_f32', 'column_f32', 'cat', 'readback'], trace
    ops = ([0] if len(rows) != frame['source_rows'] else []) + [1, 6, 7, 2, 3, 4, 5, 8]
    assert frame['ops'] == ops, (frame, ops)
    filtered += len(rows) != frame['source_rows']
    for actual, (token, confidence) in zip(rows, expected):
        assert actual['token'] == token, (actual, token)
        a = struct.unpack('Q', struct.pack('d', actual['probability']))[0]
        b = struct.unpack('Q', struct.pack('d', confidence))[0]
        delta = abs(a-b)
        assert delta == 0, (actual, confidence, delta)
        tokens += 1
        exact += a == b
        maximum_ulp = max(maximum_ulp, delta)
receipt = dict(schema='synapse-lie.original-draft-packet-host.v1',
               original_sha256={str(p.relative_to(original)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (multi, sampling, vocab_path)},
               binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(), numpy_version=np.__version__,
               frames=frames, matching_packet_cohorts=len(frames), filtered_cohorts=filtered,
               matching_physical_tokens=tokens, exact_confidences=exact, maximum_confidence_ulp=maximum_ulp,
               scope='actual C17 collective and packet owner with inert CUDA endpoints and explicit completed packets',
               cuda_compiled=False, gpu_candidate_extraction=False, original_weight_inference=False,
               full_algorithm_parity=False, performance_parity=False)
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('x') as output:
    json.dump(receipt, output, indent=2, sort_keys=True)
    output.write('\n')
print(f'Original _picks/order match {len(frames)} packet cohorts, {tokens} physical tokens and {exact} confidence bits; {filtered} filtered cohorts (HOST ONLY)')
