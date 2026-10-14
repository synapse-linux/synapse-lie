# SPDX-License-Identifier: MIT
"""Compare actual shared-owner round tables with unchanged original Python."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


class HostArray:
    """Only integer HOST table expressions used by the unchanged constructor.

    No NumPy/Torch dependency, model weights, floating arithmetic or CUDA.
    This endpoint implements slicing/broadcasting at the original np boundary.
    """
    def __init__(self, values, dtype='int32'):
        self.values = values
        self.dtype = dtype

    @property
    def shape(self):
        def dimensions(values):
            return (len(values),) + dimensions(values[0]) if isinstance(values, list) and values else ()
        return dimensions(self.values)

    def flat(self):
        def flatten(values):
            if isinstance(values, list):
                for value in values:
                    yield from flatten(value)
            else:
                yield values
        return list(flatten(self.values))

    @property
    def size(self):
        return len(self.flat())

    @property
    def nbytes(self):
        return self.size * (8 if self.dtype == 'int64' else 4)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            assert len(key) == 2 and None in key
            if key[0] is None:
                return HostArray([self.values[key[1]]], self.dtype)
            return HostArray([[value] for value in self.values[key[0]]], self.dtype)
        return HostArray(self.values[key], self.dtype)

    def __len__(self):
        return len(self.values)

    def __setitem__(self, key, value):
        values = value.values if isinstance(value, HostArray) else value
        if isinstance(key, tuple):
            target = self.values
            for index in key[:-1]:
                target = target[index]
            target[key[-1]] = values
        elif isinstance(key, slice):
            if not isinstance(values, list):
                values = [values] * len(range(*key.indices(len(self.values))))
            self.values[key] = values
        else:
            self.values[key] = values

    def binary(self, other, operation):
        if isinstance(other, HostArray):
            assert len(self.shape) == len(other.shape) == 2
            rows, columns = max(self.shape[0], other.shape[0]), max(self.shape[1], other.shape[1])
            return HostArray([[operation(self.values[r % self.shape[0]][c % self.shape[1]],
                                         other.values[r % other.shape[0]][c % other.shape[1]])
                               for c in range(columns)] for r in range(rows)], self.dtype)
        def apply(values):
            return [apply(v) for v in values] if isinstance(values, list) else operation(values, other)
        return HostArray(apply(self.values), self.dtype)

    def __add__(self, other):
        return self.binary(other, lambda a, b: a+b)

    __radd__ = __add__

    def __lt__(self, other):
        return self.binary(other, lambda a, b: a < b)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        values = iter(self.flat())
        def build(dimensions):
            return [build(dimensions[1:]) for _ in range(dimensions[0])] if dimensions else next(values)
        result = HostArray(build(shape), self.dtype)
        assert result.size == self.size
        return result

    def ravel(self):
        return HostArray(self.flat(), self.dtype)

    def any(self):
        return any(self.flat())

    def tolist(self):
        return self.values


def host_numpy():
    def empty(shape, *, dtype):
        if isinstance(shape, int):
            shape = (shape,)
        def build(dimensions):
            return [build(dimensions[1:]) for _ in range(dimensions[0])] if dimensions else 0
        return HostArray(build(shape), dtype)
    def concatenate(arrays):
        return HostArray([value for array in arrays for value in array.flat()], arrays[0].dtype)
    def where(condition, yes, no):
        assert condition.shape == yes.shape == no.shape
        return HostArray([[yes.values[r][c] if condition.values[r][c] else no.values[r][c]
                           for c in range(condition.shape[1])] for r in range(condition.shape[0])], yes.dtype)
    return SimpleNamespace(int32='int32', int64='int64',
        arange=lambda n: HostArray(list(range(n))), empty=empty, zeros=empty,
        asarray=lambda values, dtype: HostArray(values, dtype), concatenate=concatenate, where=where)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.source_root
    helper_path = root/'tools/tensorfold-v061/check-gdn-tables.py'
    spec = importlib.util.spec_from_file_location('original_gdn_tables', helper_path)
    helper = importlib.util.module_from_spec(spec)
    previous_numpy = sys.modules.get('numpy')
    sys.modules['numpy'] = host_numpy()
    try:
        spec.loader.exec_module(helper)
    finally:
        if previous_numpy is None:
            del sys.modules['numpy']
        else:
            sys.modules['numpy'] = previous_numpy
    namespace = helper.oracle(root)
    source = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn.py'
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'to_device')
    calls = []

    class PinnedTensor(helper.Tensor):
        def pin_memory(self):
            calls.append(dict(operation='pin_memory', dtype=str(self.a.dtype), bytes=self.a.nbytes))
            return self

        def to(self, device, *, non_blocking):
            assert device == 'cuda' and non_blocking is True
            calls.append(dict(operation='to', dtype=str(self.a.dtype), bytes=self.a.nbytes,
                              non_blocking=non_blocking))
            return self

    def tensor(values, *, dtype):
        data = helper.np.asarray(values, dtype=dtype)
        calls.append(dict(operation='tensor', dtype=str(data.dtype), bytes=data.nbytes))
        return PinnedTensor(data)

    environment = {'Sequence': helper.Sequence,
                   'torch': SimpleNamespace(tensor=tensor, dtype=object)}
    future = ast.parse('from __future__ import annotations').body
    exec(compile(ast.Module(body=future+[node], type_ignores=[]), str(source), 'exec'), environment)
    namespace['shared'].to_device = environment['to_device']
    result = subprocess.run([str(args.binary.resolve()), '--tables-oracle'], capture_output=True, text=True)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'native.jsonl').write_text(result.stdout)
        (args.output/'native.stderr').write_text(result.stderr)
        (args.output/'command.json').write_text(json.dumps({'argv': result.args, 'exit_code': result.returncode}, indent=2)+'\n')
    assert result.returncode == 0, result.stderr
    reference = []
    fields = 0
    for line in result.stdout.splitlines():
        record = json.loads(line)
        segments, pending, base = [], [], 0
        for segment in record['segments']:
            state = SimpleNamespace(conv=[helper.Pointer(p) for p in segment['conv']],
                                    rec=helper.Rec([segment['rec'], segment['rec']]),
                                    cur=[li % 2 for li in range(record['layers'])])
            segments.append((state, base, base+segment['rows']))
            pending.append(segment['held'])
            base += segment['rows']
        calls.clear()
        tables = namespace['Tables'](SimpleNamespace(device='cuda'),
                    SimpleNamespace(lin=record['layers'], parity=record['parity']), segments, pending)
        integers = helper.np.concatenate([tables.sid.a.ravel(), tables.win.a.ravel(),
            tables.plan.entries.a.ravel(), tables.plan.starts.a.ravel(),
            tables.held.a.ravel(), tables.held_counts.a.ravel()])
        pointers = helper.np.concatenate([tables.conv.a.ravel(), tables.state.a.ravel()])
        assert integers.tolist() == record['integers'] and pointers.tolist() == record['pointers']
        assert integers.nbytes == record['i32_bytes'] and pointers.nbytes == record['i64_bytes']
        expected = [dict(operation=operation, dtype=dtype, bytes=size,
                         **({'non_blocking': True} if operation == 'to' else {}))
                    for dtype, size in (('int32', integers.nbytes), ('int64', pointers.nbytes))
                    for operation in ('tensor', 'pin_memory', 'to')]
        assert calls == expected
        fields += len(integers)+len(pointers)
        reference.append(dict(original_integers=integers.tolist(), original_pointers=pointers.tolist(),
                              original_to_device_calls=list(calls)))
    assert len(reference) == 2
    helper.oracle(root)  # Recheck the original pin and source after execution.
    proof = dict(scope='HOST actual C17 shared-owner allocation/upload payloads; unchanged Tables and to_device over inert endpoints',
        cases=len(reference), exact_table_fields=fields, exact_nonblocking_copy_calls=4,
        original_to_device_ast_sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
        original_source_sha256=helper.SOURCES, gpu_model_qualified=False,
        full_algorithm_parity_accepted=False, matched_performance_accepted=False, exit_code=0)
    if args.output:
        (args.output/'original.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reference))
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
