# SPDX-License-Identifier: MIT
"""Compare synthetic HOST traces against unchanged pinned ReadAhead bodies."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import threading
from typing import Any

import numpy as np


class Table:
    def __init__(self, gate=False):
        self.calls = []
        self.gate = gate
        self.started = threading.Event()
        self.open = threading.Event()
        self.lock = threading.Lock()

    def gather(self, ids):
        copied = np.asarray(ids, dtype=np.int64).reshape(-1).copy()
        with self.lock:
            first = not self.calls
            self.calls.append(copied.tolist())
        if self.gate and first:
            self.started.set()
            if not self.open.wait(5):
                raise RuntimeError('Synthetic reference gate timed out')
        return copied.astype(np.uint32)[:, None] * 3, copied[:, None], copied[:, None] + 1


def reference_cases(cls):
    traces = []
    table = Table(gate=True)
    ahead = cls(table)
    try:
        ahead.read_ahead(np.array([0]))
        if not table.started.wait(5):
            raise RuntimeError('Reference future did not start')
        for i in (1, 0, 2):
            ahead.read_ahead(np.array([i]))
        assert len(ahead._ahead) == 2
        assert list(ahead._ahead) == [np.array([i], dtype=np.int64).tobytes() for i in (1, 2)]
        table.open.set()
        values = [int(ahead.gather(np.array([i]))[0][0, 0]) for i in (1, 2, 5, 0)]
        traces.append(dict(case='eviction', calls=table.calls, values=values))
    finally:
        table.open.set()
        ahead._pool.shutdown(wait=True)

    table = Table()
    ahead = cls(table)
    try:
        ids = np.array([[[3, 7], [9, 1]]])
        ahead.read_ahead(ids)
        values = ahead.gather(ids.reshape(2, 2))[0].reshape(-1).tolist()
        values += ahead.gather(ids.reshape(-1))[0].reshape(-1).tolist()
        assert len(table.calls) == 2
        traces.append(dict(case='flatten', calls=table.calls, values=values))
    finally:
        ahead._pool.shutdown(wait=True)

    table = Table(gate=True)
    ahead = cls(table)
    try:
        ahead.read_ahead(np.array([3]))
        if not table.started.wait(5):
            raise RuntimeError('Reference independent future did not start')
        direct = ahead.gather(np.array([5]))
        assert not table.open.is_set()
        table.open.set()
        future = ahead.gather(np.array([3]))
        traces.append(dict(case='independent-lanes', calls=table.calls,
                           values=[int(direct[0][0, 0]), int(future[0][0, 0])]))
    finally:
        table.open.set()
        ahead._pool.shutdown(wait=True)
    return traces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    original = root/'third_party/tensorfold-v061-path'
    manifest = json.loads((original/'manifest.json').read_text())
    selected = ['src/tensorfold/families/qwen4_exp/host_table.py',
                'src/tensorfold/families/qwen4_exp/cuda/multi.py',
                'src/tensorfold/families/qwen4_exp/cuda/forward.py']
    hashes = {n: hashlib.sha256((original/n).read_bytes()).hexdigest() for n in selected}
    proof = dict(scope='Synthetic HOST keys/cache/concurrency only; no model/GPU',
                 exit_code=1, source_pin=manifest['source_pin'],
                 recipe_pin=manifest['recipe_pin'], original_source_sha256=hashes)
    try:
        assert all(manifest['files'][n] == h for n, h in hashes.items())
        source = ast.parse((original/selected[0]).read_text())
        nodes = [n for n in source.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and n.name in ('ReadAhead', '_key')]
        assert len(nodes) == 2
        namespace = dict(np=np, Any=Any)
        # Execute exact original bodies; no Torch/CUDA import or replacement.
        exec(compile(ast.Module(body=nodes, type_ignores=[]),
                     str(original/selected[0]), 'exec'), namespace)
        assert namespace['ReadAhead'].depth == 2
        expected = reference_cases(namespace['ReadAhead'])
        result = subprocess.run([str(args.binary.resolve())], cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=30)
        (args.output/'native-stdout.log').write_text(result.stdout)
        (args.output/'native-stderr.log').write_text(result.stderr)
        proof['native_exit_code'] = result.returncode
        assert result.returncode == 0
        actual = [json.loads(s) for s in result.stdout.splitlines() if s.startswith('{')]
        assert len(actual) == len(expected) == 3
        comparisons = []
        for native, reference in zip(actual, expected, strict=True):
            assert native['scope'] == 'read-ahead-synthetic-host'
            filtered = {k: native[k] for k in ('case', 'calls', 'values')}
            equal = filtered == reference
            comparisons.append(dict(native=filtered, original=reference, equal=equal))
            assert equal
        proof.update(exit_code=0, unchanged_original_bodies=True,
                     cases=3, comparisons=comparisons)
    except Exception as e:
        proof['error'] = repr(e)
    finally:
        proof['original_sources_preserved'] = all(
            hashlib.sha256((original/n).read_bytes()).hexdigest() == h
            for n, h in hashes.items())
        if not proof['original_sources_preserved']:
            proof['exit_code'] = 125
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
        print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
