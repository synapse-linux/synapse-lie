#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original sample_streams/sample_rows AST against actual C17 producer control.

DEVICE endpoints carry shape only; NumPy sees explicit synthetic readbacks.
No CUDA arithmetic, GPU/model execution or performance measurement.
"""
import argparse
import ast
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir()
    base = root / 'third_party/tensorfold-v061-path/src/tensorfold'
    exact, cuda = base / 'engine/exact_sampling.py', base / 'cuda/sampling.py'
    expected = {
        str(exact.relative_to(root)): '2c48ecd6ae129e5c08706cd7a1508893c0772e995914af1c02e4b5aa6053c8d8',
    }
    # The existing independent source-bound receipt owns the CUDA-source pin.
    prior = json.loads((root / 'docs/benchmarks/2026-10-07/main-sampling/verification.json').read_text())
    expected[str(cuda.relative_to(root))] = prior['original_report']['original_sha256'][str(cuda.relative_to(root))]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (exact, cuda)}
    assert hashes == expected
    selected = []
    names = ('Sampling', '_mix', 'uniform', 'uniform_rows', 'choose_rows',
             'sample_streams', 'sample_rows', 'nucleus_rows', '_draw', '_stacked', 'one_rank')
    for path, wanted in ((exact, names[:5]), (cuda, names[5:])):
        selected.extend(n for n in ast.parse(path.read_text()).body if getattr(n, 'name', None) in wanted)
    assert len(selected) == len(names)
    namespace = ModuleType('lie_original_stream_sampling')
    sys.modules[namespace.__name__] = namespace
    namespace.__dict__.update(np=np, math=math, Fraction=Fraction, dataclass=dataclass,
                              MASS=2.0**40, NUCLEUS=1024, MARGIN=8)
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future]+selected, type_ignores=[])), str(cuda), 'exec'), namespace.__dict__)
    shares = next(n for n in ast.parse(cuda.read_text()).body if getattr(n, 'name', None) == '_shares')
    expression = compile(ast.fix_missing_locations(ast.Expression(shares.body[-1].value)), str(cuda), 'eval')
    trace, nuclear = [], False

    def emit(name, rows, count):
        # Original numerical/copy endpoints on ordinary empty tensors have no
        # payload launch/DMA. Logical group membership remains in the original.
        if rows or name in ('packet',):
            trace.append([name, rows, count])

    class MassTensor:
        """Inert original mass operations; no payload arithmetic."""
        def __init__(self, shape, dtype):
            self.shape, self.dtype = tuple(shape), dtype

        def numel(self):
            return math.prod(self.shape)

        def double(self):
            return MassTensor(self.shape, 'f64')

        def __truediv__(self, scalar):
            assert scalar > 0
            return self

        def max(self, dim):
            return SimpleNamespace(values=MassTensor(self.shape[:1] if dim == -1 else self.shape[1:], self.dtype))

        def contiguous(self):
            return self

        def view(self, value):
            if value == -1:
                return MassTensor((self.numel(),), self.dtype)
            size = {'f32': 4, 'f64': 8, 'i64': 8}
            return MassTensor((*self.shape[:-1], self.shape[-1]*size[self.dtype]//size[value]), value)

        def reshape(self, *shape):
            known = math.prod(x for x in shape if x != -1)
            return MassTensor(tuple(self.numel()//known if x == -1 else x for x in shape), self.dtype)

        def __getitem__(self, key):
            if key is None:
                return MassTensor((1, *self.shape), self.dtype)
            assert key == (slice(None), None)
            return MassTensor((*self.shape, 1), self.dtype)

        def __sub__(self, other):
            assert other.shape == (self.shape[0], 1)
            return self

        def __mul__(self, scalar):
            assert scalar == 2.0**40
            return self

        def to(self, dtype):
            return MassTensor(self.shape, dtype)

    class Tensor:
        is_cuda = True
        ndim = 2

        def __init__(self, rows, width, kind='logits', count=None):
            self.rows, self.width, self.kind = rows, width, kind
            self.count = width if count is None else count
            self.shape = (rows, width)

        def __getitem__(self, key):
            assert isinstance(key, slice) and self.kind in ('logits', 'float')
            start, stop, step = key.indices(self.rows)
            assert step == 1
            return Tensor(stop-start, self.width, self.kind)

        def float(self):
            if nuclear:
                emit('nucleus', self.rows, self.width)
                return MassTensor(self.shape, 'f32')
            emit('cast', self.rows, self.width)
            return Tensor(self.rows, self.width, 'float')

        def argmax(self, dim):
            assert dim == -1
            emit('argmax', self.rows, 0)
            return Tensor(self.rows, self.width, 'ids', 0)

        def cpu(self):
            emit('ids' if self.kind == 'ids' else 'values', self.rows, self.count)
            return self

        def numpy(self):
            columns = self.count or 1
            if self.kind == 'ids':
                values = np.arange(self.width-1, self.width-columns-1, -1, dtype=np.int64)
            else:
                values = np.float32(2)-((np.arange(columns)//3).astype(np.float32)*np.float32(.125))
            data = np.broadcast_to(values, (self.rows, columns)).copy()
            return data[:, 0] if self.kind == 'ids' and not self.count else data

        def tolist(self):
            return self.numpy().tolist()

    def cat(values):
        width = values[0].width
        rows = sum(t.rows for t in values)
        assert all(t.width == width for t in values)
        emit('cat', rows, width)
        return Tensor(rows, width)

    def topk(t, count, dim, sorted):
        assert dim == -1 and not sorted and t.kind == 'float'
        emit('topk', t.rows, count)
        return Tensor(t.rows, t.width, 'values', count), Tensor(t.rows, t.width, 'ids', count)

    namespace.torch = SimpleNamespace(float32='f32', int64='i64', exp=lambda t: t, floor=lambda t: t, cat=cat, topk=topk)
    def explicit_shares(gather, scaled, mass, count, offset, id_map):
        assert offset == 0 and id_map is None and scaled.shape == mass.shape
        rows, width = scaled.shape
        packet = np.empty((1, rows, count*3+2), dtype=np.int64)
        values = packet[:, :, :count].view(np.float64)
        for col in range(count):
            values[:, :, col] = -col/1024 if col < width else -np.inf
            packet[:, :, count+col] = col if col < width else -1
            packet[:, :, count*2+col] = int(col < width)
        packet[:, :, count*3:] = width
        trace.append(['packet', 0, 0])
        return eval(expression, namespace.__dict__, {'np': np, 'both': packet, 'count': count})

    namespace._shares = explicit_shares
    original_nucleus = namespace.nucleus_rows

    def nucleus(*args, **kwargs):
        nonlocal nuclear
        nuclear = True
        try:
            return original_nucleus(*args, **kwargs)
        finally:
            nuclear = False

    namespace.nucleus_rows = nucleus
    command = [str(args.native.resolve()), '--traces']
    process = subprocess.run(command, capture_output=True, text=True)
    (out / 'native.command.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (out / 'native.log').write_text(process.stdout+process.stderr)
    (out / 'native.exit').write_text(str(process.returncode)+'\n')
    process.check_returncode()
    frames = [json.loads(line) for line in process.stdout.splitlines()]
    references, tokens, operations = [], 0, 0
    policies = [namespace.Sampling(3,.7,0,.95,0), namespace.Sampling(11,0,0,1,0),
                namespace.Sampling(5,.9,4,.8,.02), namespace.Sampling(7,1,(1 << 32)-1,1,0)]
    for case, frame in enumerate(frames):
        trace.clear()
        settings = [policies[slot] for slot in frame['slots']]
        positions = [frame['positions'][a:b] for a, b in zip(frame['starts'], frame['starts'][1:])]
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            if frame['single']:
                result = [namespace.sample_rows(Tensor(len(frame['positions']), frame['width']), positions[0], settings[0])]
            else:
                result = namespace.sample_streams(Tensor(len(frame['positions']), frame['width']), frame['starts'], positions, settings)
        picked = [token for stream in result for token in stream]
        reference = {'case': case, 'picks': picked, 'trace': trace.copy()}
        references.append(reference)
        (out / 'references.json').write_text(json.dumps(references, indent=2)+'\n')
        assert picked == frame['picks'], (case, picked, frame['picks'])
        assert trace == frame['trace'], (case, trace, frame['trace'])
        tokens += len(picked)
        operations += len(trace)
    report = {'schema': 'synapse.lie.original-sampling-streams-host.v1',
              'native_sha256': hashlib.sha256(args.native.read_bytes()).hexdigest(),
              'original_sha256': hashes, 'numpy_version': np.__version__,
              'cohorts': len(frames), 'tokens': tokens, 'operations': operations,
              'scope': 'Unchanged original sample_streams/sample_rows/nucleus_rows/_draw AST; DEVICE arithmetic inert, explicit synthetic HOST packets',
              'host_only': True, 'gpu_math_tested': False, 'real_model_inference': False,
              'whole_algorithm_parity': False, 'performance_evidence': False}
    (out / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
