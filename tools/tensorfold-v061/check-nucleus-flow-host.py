#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare C17 nucleus control with unchanged original AST over synthetic packets.

GPU mass operations carry shape/dtype only. Explicit synthetic readbacks feed
the original NumPy packet views and draw. No CUDA arithmetic or model forward.
"""
import argparse
import ast
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir()
    original = root / 'third_party/tensorfold-v061-path/src/tensorfold'
    cuda, exact = original / 'cuda/sampling.py', original / 'engine/exact_sampling.py'
    prior = json.loads((root / 'docs/benchmarks/2026-10-07/main-sampling/verification.json').read_text())
    original_sha = {str(p.relative_to(root)): digest(p) for p in (cuda, exact)}
    assert original_sha == prior['original_report']['original_sha256']
    cuda_source, exact_source = cuda.read_text(), exact.read_text()
    cuda_tree, exact_tree = ast.parse(cuda_source), ast.parse(exact_source)
    cuda_nodes = [n for n in cuda_tree.body if getattr(n, 'name', None) in
                  ('nucleus_rows', '_draw', '_stacked', 'one_rank')]
    exact_nodes = [n for n in exact_tree.body if getattr(n, 'name', None) in
                   ('Sampling', '_mix', 'uniform')]
    assert len(cuda_nodes) == 4 and len(exact_nodes) == 3
    shares_node = next(n for n in cuda_tree.body if getattr(n, 'name', None) == '_shares')
    assert isinstance(shares_node.body[-1], ast.Return)
    view_expression = compile(ast.fix_missing_locations(ast.Expression(shares_node.body[-1].value)), str(cuda), 'eval')
    namespace = ModuleType('lie_original_nucleus_flow')
    sys.modules[namespace.__name__] = namespace
    namespace.__dict__.update(np=np, math=math, Fraction=Fraction, dataclass=dataclass,
                              MASS=2.0**40, NUCLEUS=1024)
    mass_calls = 0

    class Tensor:
        """Inert shape/dtype endpoints for the original mass prefix only."""
        def __init__(self, shape, dtype):
            self.shape, self.dtype = tuple(shape), dtype

        def numel(self):
            return math.prod(self.shape)

        def float(self):
            nonlocal mass_calls
            assert self.dtype == 'bf16'
            mass_calls += 1
            return Tensor(self.shape, 'f32')

        def double(self):
            assert self.dtype == 'f32'
            return Tensor(self.shape, 'f64')

        def __truediv__(self, temperature):
            assert self.dtype == 'f64' and temperature == 0.7
            return Tensor(self.shape, self.dtype)

        def max(self, dim):
            assert (len(self.shape), dim) in ((2, -1), (2, 0))
            return SimpleNamespace(values=Tensor(self.shape[:1] if dim == -1 else self.shape[1:], self.dtype))

        def contiguous(self):
            return self

        def view(self, value):
            if value == -1:
                return Tensor((self.numel(),), self.dtype)
            sizes = {'f32': 4, 'f64': 8, 'i64': 8}
            return Tensor((*self.shape[:-1], self.shape[-1]*sizes[self.dtype]//sizes[value]), value)

        def reshape(self, *shape):
            known = math.prod(value for value in shape if value != -1)
            assert self.numel() % known == 0
            return Tensor(tuple(self.numel()//known if value == -1 else value for value in shape), self.dtype)

        def __getitem__(self, key):
            if key is None:
                return Tensor((1, *self.shape), self.dtype)
            assert key == (slice(None), None) and len(self.shape) == 1
            return Tensor((*self.shape, 1), self.dtype)

        def __sub__(self, other):
            assert self.dtype == other.dtype == 'f64' and other.shape == (self.shape[0], 1)
            return Tensor(self.shape, self.dtype)

        def __mul__(self, mass):
            assert self.dtype == 'f64' and mass == 2.0**40
            return Tensor(self.shape, self.dtype)

        def to(self, dtype):
            assert self.dtype == 'f64' and dtype == 'i64'
            return Tensor(self.shape, dtype)

    def unary(t):
        assert t.dtype == 'f64'
        return Tensor(t.shape, t.dtype)

    namespace.torch = SimpleNamespace(float32='f32', int64='i64', exp=unary, floor=unary)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future]+exact_nodes+cuda_nodes, type_ignores=[]))
    exec(compile(module, str(cuda), 'exec'), namespace.__dict__)
    calls, active = [], None

    def shares(gather, scaled, mass, count, offset, id_map):
        """Explicit synthetic GPU-producer boundary, with original HOST views."""
        assert gather is namespace.one_rank and offset == 0 and id_map is None
        rows, width = active['rows'], active['width']
        assert scaled.shape == mass.shape == (rows, width)
        assert scaled.dtype == 'f64' and mass.dtype == 'i64'
        assert count == (width if calls else 1024)
        calls.append(count)
        both = np.empty((1, rows, 3*count+2), dtype=np.int64)
        columns = np.arange(count, dtype=np.int64)
        for row in range(rows):
            values = np.where(columns < width, -columns.astype(np.float64)/1024.0, -np.inf)
            if active['scenario'] == 3 and row+1 == rows:
                values[columns < width] = 0.0
            both[0, row, :count] = values.view(np.int64)
            both[0, row, count:2*count] = np.where(columns < width, columns, -1)
            both[0, row, 2*count:3*count] = (columns < width).astype(np.int64)
            both[0, row, 3*count:] = width
        return eval(view_expression, {'np': np}, {'both': both, 'count': count})

    namespace._shares = shares
    command = [str(args.native.resolve()), '--flow-json']
    result = subprocess.run(command, capture_output=True, text=True)
    (out / 'native.command.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (out / 'native.log').write_text(result.stdout+result.stderr)
    (out / 'native.exit').write_text(str(result.returncode)+'\n')
    result.check_returncode()
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(frames) == 216
    references, pick_count = [], 0
    for active in frames:
        rows, width = active['rows'], active['width']
        calls.clear()
        mass_calls = 0
        sampling = namespace.Sampling(active['seed'], 0.7, 0,
                                     (0.05, 1.0, 0.999, 0.1)[active['scenario']], active['min_p'])
        probabilities = []
        tokens = namespace.nucleus_rows(Tensor((rows, width), 'bf16'),
                                        [8192+row*7 for row in range(rows)], sampling, probs=probabilities)
        picks = [[token, struct.unpack('<Q', struct.pack('<d', probability))[0]]
                 for token, probability in zip(tokens, probabilities)]
        reference = dict(active, retries=len(calls)-1, frontiers=2*len(calls), mass_calls=mass_calls, picks=picks)
        assert reference == active, (reference, active)
        assert mass_calls == 1 and len(calls) in (1, 2)
        references.append(dict(reference, shares_counts=calls.copy()))
        pick_count += len(picks)
    (out / 'original-flow.json').write_text(json.dumps(references)+'\n')
    method_sha = {n.name: hashlib.sha256(ast.get_source_segment(source, n).encode()).hexdigest()
                  for source, nodes in ((cuda_source, cuda_nodes), (exact_source, exact_nodes)) for n in nodes}
    method_sha['_shares_return'] = hashlib.sha256(ast.get_source_segment(cuda_source, shares_node.body[-1]).encode()).hexdigest()
    receipt = {'schema': 'synapse.lie.original-nucleus-flow-host.v1',
               'tensorfold_commit': '17c73e189f5e6a5304cda7ea37f086f9c49b4788',
               'original_source_sha256': original_sha, 'original_method_sha256': method_sha,
               'native_sha256': digest(args.native), 'numpy_version': np.__version__,
               'cohorts': len(frames), 'token_probability_bit_pairs': pick_count,
               'whole_stream_retries': sum(f['retries'] for f in frames),
               'completion_frontiers': sum(f['frontiers'] for f in frames),
               'mass_prefix_calls': sum(f['mass_calls'] for f in frames),
               'host_only': True, 'synthetic_readbacks': True, 'gpu_arithmetic_tested': False,
               'main_sampler_selected': False, 'performance_tested': False,
               'scope': 'Unchanged original nucleus_rows/_draw/_stacked/one_rank and Sampling/_mix/uniform AST; inert mass shapes, explicit synthetic packets, real NumPy return views and draw'}
    (out / 'verification.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    print(json.dumps({k: receipt[k] for k in ('cohorts', 'token_probability_bit_pairs',
                      'whole_stream_retries', 'completion_frontiers', 'host_only')}))


if __name__ == '__main__':
    main()
