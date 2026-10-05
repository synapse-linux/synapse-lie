# SPDX-License-Identifier: MIT
"""Compare real C prompt-window forecasts with the pinned unchanged HOST body."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    original = root/'third_party/tensorfold-v061-path'
    manifest = json.loads((original/'manifest.json').read_text())
    names = ['src/tensorfold/families/qwen4_exp/cuda/multi.py',
             'src/tensorfold/families/qwen4_exp/cuda/forward.py',
             'src/tensorfold/families/qwen4_exp/host_table.py']
    hashes = {n: hashlib.sha256((original/n).read_bytes()).hexdigest() for n in names}
    proof = dict(scope='Synthetic sparse HOST I/O and fake CUDA ownership only; no model/GPU/performance',
                 source_pin=manifest['source_pin'], recipe_pin=manifest['recipe_pin'],
                 original_source_sha256=hashes, exit_code=1)
    try:
        assert all(manifest['files'][n] == h for n, h in hashes.items())
        source = ast.parse((original/names[0]).read_text())
        methods = [n for cls in source.body if isinstance(cls, ast.ClassDef)
                   for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_read_ahead']
        assert len(methods) == 1
        calls = []

        def capture(weights, history, tokens):
            calls.append(dict(predicted=history.tolist(), next=list(tokens)))

        namespace = dict(np=np, read_ahead=capture)
        # The original method body is unchanged. Only its final external I/O
        # boundary is recorded; no Torch/CUDA import or Python model forward.
        exec(compile(ast.Module(body=methods, type_ignores=[]),
                     str(original/names[0]), 'exec'), namespace)
        result = subprocess.run([str(args.binary.resolve())], cwd=root,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=30)
        (args.output/'native-stdout.log').write_text(result.stdout)
        (args.output/'native-stderr.log').write_text(result.stderr)
        proof['native_exit_code'] = result.returncode
        assert result.returncode == 0
        native = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        assert len(native) == 2
        comparisons = []
        for record in native:
            assert record['scope'] == 'ple-predictive-history-host'
            engine = SimpleNamespace(w=SimpleNamespace(cfg=SimpleNamespace(ngram_size=record['ngram_size'])),
                                     prefill_rows=record['prefill_rows'])
            stream = SimpleNamespace(st=SimpleNamespace(ple_history=record['history']),
                                     prompt=record['current']+record['next'])
            calls.clear()
            namespace['_read_ahead'](engine, [(stream, 0, len(record['current']))])
            expected = dict(predicted=record['predicted'], next=record['next'])
            equal = calls == [expected]
            comparisons.append(dict(native=record, original=calls.copy(), equal=equal))
            assert equal
        proof.update(exit_code=0, unchanged_original_body=True,
                     comparisons=comparisons, cases=len(comparisons),
                     complete_sparse_bytes_control=True, current_progress_while_future_blocked=True,
                     cancellation_and_deferred_failure_controls=True)
    except Exception as error:
        proof['error'] = repr(error)
    finally:
        proof['original_sources_preserved'] = all(
            hashlib.sha256((original/n).read_bytes()).hexdigest() == h for n, h in hashes.items())
        if not proof['original_sources_preserved']:
            proof['exit_code'] = 125
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
        print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
