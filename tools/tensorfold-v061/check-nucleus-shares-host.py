#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare actual C17 shares order to unchanged original HOST AST control.

Tensor/NumPy facades carry shape, dtype and strides only. No payload, CUDA
arithmetic, neural CPU/GPU forward or performance is evaluated.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace
import numpy as real_numpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir()
    path = root / 'third_party/tensorfold-v061-path/src/tensorfold/cuda/sampling.py'
    source = path.read_text()
    prior = json.loads((root / 'docs/benchmarks/2026-10-07/nucleus-mass/verification.json').read_text())
    expected_sha = prior['original_host_reference']['tensorfold_source_sha256']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha
    tree = ast.parse(source)
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('_shares', '_stacked', 'one_rank')]
    assert len(selected) == 3
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + selected, type_ignores=[])
    ast.fix_missing_locations(module)
    trace = []
    prefix = 0
    values_copy = None
    def bits(value):
        return struct.unpack('<Q', struct.pack('<d', value))[0]
    class Array:
        def __init__(self, shape, strides, dtype):
            self.shape, self.strides, self.dtype = tuple(shape), tuple(strides), dtype
        def __getitem__(self, key):
            assert len(key) == 3 and key[0] == key[1] == slice(None)
            last = key[2]
            if isinstance(last, int):
                return Array(self.shape[:2], self.strides[:2], self.dtype)
            assert last.step is None
            start = last.start or 0
            stop = self.shape[2] if last.stop is None else last.stop
            return Array((*self.shape[:2], stop-start), self.strides, self.dtype)
        def view(self, dtype):
            assert dtype == 'f64' and self.dtype == 'i64'
            return Array(self.shape, self.strides, dtype)
    class Tensor:
        def __init__(self, shape, dtype, role, broadcast=False):
            self.shape, self.dtype, self.role, self.broadcast = tuple(shape), dtype, role, broadcast
        def numel(self):
            n = 1
            for value in self.shape:
                n *= value
            return n
        def __add__(self, value):
            assert self.role == 'cols' and self.dtype == 'i64'
            trace.append([1, 8, *self.shape, int(value) % 2**64])
            return Tensor(self.shape, 'i64', 'ids')
        def new_full(self, shape, value):
            assert self.role in ('vals', 'ids') and shape[0] == self.shape[0]
            if self.dtype == 'f64':
                assert value == -float('inf')
                trace.append([1, 11, *shape, bits(value)])
            else:
                assert self.dtype == 'i64' and value == -1
                trace.append([1, 10, *shape, int(value) % 2**64])
            return Tensor(shape, self.dtype, self.role + '_padding')
        def new_zeros(self, shape):
            assert self.role == 'kept' and self.dtype == 'i64'
            trace.append([1, 10, *shape, 0])
            return Tensor(shape, 'i64', 'kept_padding')
        def gather(self, dim, indices):
            assert dim == 1 and self.role == 'mass' and indices.role == 'cols'
            assert self.shape[0] == indices.shape[0]
            trace.append([3, 0, *self.shape, indices.shape[1]])
            return Tensor(indices.shape, 'i64', 'kept')
        def expand(self, rows, columns):
            assert self.role == 'shard' and self.shape == (1, 1) and columns == 1
            return Tensor((rows, 1), self.dtype, self.role, rows > 1)
        def sum(self, dim, keepdim):
            assert self.role == 'mass' and self.dtype == 'i64' and dim == -1 and keepdim
            trace.append([6, 2, *self.shape, 1])
            return Tensor((self.shape[0], 1), 'i64', 'sums')
        def contiguous(self):
            assert self.role == 'packed'
            return self
        def view(self, value):
            if value == -1:
                return Tensor((self.numel(),), self.dtype, self.role)
            sizes = {'i64': 8, 'f64': 8, 'f32': 4}
            return Tensor((*self.shape[:-1], self.shape[-1]*sizes[self.dtype]//sizes[value]), value, self.role)
        def reshape(self, *shape):
            known = 1
            for value in shape:
                if value != -1:
                    known *= value
            assert self.numel() % known == 0
            shape = tuple(self.numel()//known if value == -1 else value for value in shape)
            return Tensor(shape, self.dtype, self.role)
        def __getitem__(self, key):
            assert key is None
            return Tensor((1, *self.shape), self.dtype, self.role)
        def cpu(self):
            assert self.role == 'packed' and self.shape[0] == 1 and self.dtype == 'i64'
            trace.append([4, 1, self.shape[1], self.shape[2], 0])
            return self
        def numpy(self):
            assert self.role == 'packed' and len(self.shape) == 3
            return Array(self.shape, (self.shape[1]*self.shape[2], self.shape[2], 1), self.dtype)
        @property
        def device(self):
            return 'cuda'
    def topk(t, k, dim=-1, largest=True, sorted=True):
        assert t.role == 'scaled' and t.dtype == 'f64' and dim == -1 and largest and sorted
        trace.append([0, 0, *t.shape, k])
        return Tensor((t.shape[0], k), 'f64', 'vals'), Tensor((t.shape[0], k), 'i64', 'cols')
    def cat(inputs, dim):
        assert dim == 1 and len(inputs) in (2, 5)
        rows = inputs[0].shape[0]
        assert all(t.shape[0] == rows and t.dtype == inputs[0].dtype for t in inputs)
        columns = sum(t.shape[1] for t in inputs)
        if len(inputs) == 2:
            role = inputs[0].role
            assert role in ('vals', 'ids', 'kept') and inputs[1].role == role + '_padding'
            op = {'vals': 0, 'ids': 1, 'kept': 2}[role]
        else:
            assert [t.role for t in inputs] == ['vals', 'ids', 'kept', 'sums', 'shard']
            assert inputs[-1].shape[1] == 1 and inputs[-2].shape[1] == 1
            op, role = 3, 'packed'
        trace.append([2, op, rows, columns, int(len(inputs) == 5 and inputs[-1].broadcast)])
        return Tensor((rows, columns), inputs[0].dtype, role)
    def tensor(data, dtype, device):
        nonlocal prefix
        assert len(data) == len(data[0]) == 1 and dtype == 'i64' and device == 'cuda'
        trace.append([4, 0, 1, 1, data[0][0]])
        prefix = len(trace)  # Original constructor's memcpy_and_sync frontier.
        return Tensor((1, 1), dtype, 'shard')
    def contiguous(a):
        nonlocal values_copy
        assert a.dtype == 'i64' and a.shape[0] == 1
        values_copy = int(a.shape[1] > 1 and a.strides[1] != a.shape[2])
        return Array(a.shape, (a.shape[1]*a.shape[2], a.shape[2], 1), a.dtype) if values_copy else a
    namespace = {'torch': SimpleNamespace(topk=topk, cat=cat, tensor=tensor, int64='i64', float32='f32'),
        'np': SimpleNamespace(ascontiguousarray=contiguous, float64='f64')}
    exec(compile(module, str(path), 'exec'), namespace)
    command = [str(args.native.resolve()), '--flow-json']
    run = subprocess.run(command, capture_output=True, text=True)
    (out / 'native.command.json').write_text(json.dumps({'argv': command}, indent=2)+'\n')
    (out / 'native.log').write_text(run.stdout + run.stderr)
    (out / 'native.exit').write_text(str(run.returncode)+'\n')
    run.check_returncode()
    frames = [json.loads(line) for line in run.stdout.splitlines()]
    expected = []
    for actual in frames:
        rows, width, count, offset = actual['args']
        trace.clear()
        prefix, values_copy = 0, None
        got = namespace['_shares'](namespace['one_rank'], Tensor((rows, width), 'f64', 'scaled'),
            Tensor((rows, width), 'i64', 'mass'), count, offset, None)
        assert got[0].shape == (1, rows, count) and got[0].dtype == 'f64'
        assert all(t.shape == (1, rows, count) for t in got[1:3])
        assert all(t.shape == (1, rows) for t in got[3:])
        assert got[0].strides == ((rows*count, count, 1) if rows>1 else (3*count+2, 3*count+2, 1))
        assert all(t.strides[:2] == (rows*(3*count+2), 3*count+2) for t in got[1:])
        original = {'args': actual['args'], 'prefix': trace[:prefix], 'suffix': trace[prefix:], 'values_copy': values_copy}
        expected.append(original)
        assert original == actual, (original, actual)
    (out / 'original-flow.json').write_text(json.dumps(expected)+'\n')
    # Evaluate the unchanged original return expression with real NumPy over
    # synthetic HOST packets. This is bit-copy/view evidence, not NN arithmetic.
    shares = next(n for n in selected if n.name == '_shares')
    expression = ast.Expression(body=shares.body[-1].value)
    ast.fix_missing_locations(expression)
    command_view = [str(args.native.resolve()), '--view-json']
    view_run = subprocess.run(command_view, capture_output=True, text=True)
    (out / 'view.command.json').write_text(json.dumps({'argv': command_view}, indent=2)+'\n')
    (out / 'view.log').write_text(view_run.stdout + view_run.stderr)
    (out / 'view.exit').write_text(str(view_run.returncode)+'\n')
    view_run.check_returncode()
    views = [json.loads(line) for line in view_run.stdout.splitlines()]
    assert len(views) == 21
    numpy_reference = []
    for actual in views:
        rows, count = actual['rows'], actual['count']
        columns = 3*count+2
        data = real_numpy.arange(rows*columns, dtype=real_numpy.uint64) + real_numpy.uint64(0x7ff8000000001234)
        both = data.view(real_numpy.int64).reshape(1, rows, columns)
        got = eval(compile(expression, str(path), 'eval'), {'np': real_numpy}, {'both': both, 'count': count})
        original = {'rows': rows, 'count': count,
            'value_strides': [s//8 for s in got[0].strides],
            'integer_strides': [s//8 for s in got[1].strides],
            'integer_offsets': [(plane.ctypes.data-both.ctypes.data)//8 for plane in got[1:]],
            'values_alias_packet': int(real_numpy.shares_memory(got[0], both)),
            'values_bits': got[0].view(real_numpy.uint64).reshape(-1).tolist()}
        assert original == actual, (original, actual)
        numpy_reference.append(original)
    (out / 'numpy-reference.json').write_text(json.dumps(numpy_reference)+'\n')
    capsule = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((capsule / 'source.json').read_text())
    files = ('aten/src/ATen/native/Fill.cpp', 'aten/src/ATen/native/TensorFactories.cpp',
        'torch/csrc/utils/tensor_new.cpp', 'c10/cuda/CUDAFunctions.h', 'aten/src/ATen/native/cuda/Copy.cu')
    original_sha = {}
    for name in files:
        raw = (capsule / name).read_bytes()
        original_sha[name] = hashlib.sha256(raw).hexdigest()
        assert inventory['files'][name]['sha256'] == original_sha[name]
    fill = (capsule / files[0]).read_text()
    start = fill.index('Tensor& zero_(Tensor &self)')
    zero = fill[start:fill.index('Tensor& zero_meta_', start)]
    assert 'self.device() == at::kCPU' in zero and 'return self.fill_(0);' in zero
    constructor = (capsule / files[2]).read_text()
    assert 'device, inferred_scalar_type, /*non_blocking=*/false, /*copy=*/false' in constructor
    copy = (capsule / files[4]).read_text()
    assert 'at::cuda::memcpy_and_sync(dst, src, nbytes, kind, stream)' in copy
    sync = (capsule / files[3]).read_text()
    assert 'cudaMemcpyAsync(dst, src, nbytes, kind, stream)' in sync and 'cudaStreamSynchronize(stream)' in sync
    receipt = {'schema': 'synapse.lie.original-shares-host.v1', 'tensorfold_commit': '17c73e189f5e6a5304cda7ea37f086f9c49b4788',
        'tensorfold_source_sha256': expected_sha, 'pytorch_commit': inventory['commit'], 'original_source_sha256': original_sha,
        'original_method_sha256': {n.name: hashlib.sha256(ast.get_source_segment(source, n).encode()).hexdigest() for n in selected},
        'native_sha256': hashlib.sha256(args.native.read_bytes()).hexdigest(), 'cohorts': len(frames),
        'operation_matches': sum(len(t['prefix'])+len(t['suffix']) for t in frames),
        'padding_cohorts': sum(f['args'][2] > f['args'][1] for f in frames),
        'whole_shard_topk_cohorts': sum(f['args'][2] >= f['args'][1] for f in frames),
        'zero_offset_cohorts': sum(f['args'][3] == 0 for f in frames),
        'original_numpy_packet_view_cases': len(views), 'numpy_version': real_numpy.__version__,
        'host_only': True, 'gpu_arithmetic_tested': False, 'main_sampler_selected': False,
        'scope': 'Unchanged original AST order/dtype/shape/strides and transfer frontiers over inert endpoints only'}
    (out / 'verification.json').write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    print(json.dumps({k: receipt[k] for k in ('cohorts', 'operation_matches', 'padding_cohorts', 'whole_shard_topk_cohorts', 'host_only')}))


if __name__ == '__main__':
    main()
