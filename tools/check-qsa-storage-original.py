# SPDX-License-Identifier: MIT
"""Unchanged-original QSA cache/fixed-stride HOST shape oracle, no model math."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace


class Tensor:
    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.nbytes = math.prod(shape)*{'bf16': 2, 'f16': 2, 'f32': 4, 'i32': 4, 'i8': 1, 'u8': 1}[dtype]


def execute(path, namespace, classes, functions, methods=None):
    body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            body.append(node)
        if isinstance(node, ast.ClassDef) and node.name in classes:
            if methods:
                node.body = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name in methods]
            body.append(node)
    assert len(body) == 1+len(classes)+len(functions)
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), 'exec'), namespace)


class ScoreCall:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def record(*args, **options):
            self.calls.append((grid, args[4], options))
        return record


def original(paths, case):
    torch = SimpleNamespace(bfloat16='bf16', float16='f16', float32='f32', int32='i32', int8='i8', uint8='u8',
                            zeros=Tensor, empty=Tensor, zeros_like=lambda tensor: Tensor(tensor.shape, tensor.dtype, tensor.device))
    ns = {'torch': torch, 'GROUP': 32, 'SCALE_DTYPE': 'f16', 'DTYPES': ('bf16', 'int8', 'int4'),
          'BITS_OF': {'bf16': 16, 'int8': 8, 'int4': 4}, 'CHUNK': 512}
    execute(paths[0], ns, {'KVCache'}, {'check', 'row_bytes'})
    ns['kvcache'] = SimpleNamespace(**{name: ns[name] for name in ('KVCache', 'check', 'row_bytes')})
    execute(paths[1], ns, {'State'}, set(), {'__init__'})
    execute(paths[2], ns, {'AttnScratch'}, {'qsa_rows'}, {'__init__'})
    cfg = SimpleNamespace(conv_kernel=4, conv_dim=0, nv=1, dv=1, dk=1, index_ratio=4, index_dim=128,
                          kv_heads=2, head_dim=256, streams=1, hidden=1, ple_kernel=1, ngram_size=1, ple_layers=[])
    weights = SimpleNamespace(cfg=cfg, device='synthetic-host-shapes', mtp=None,
                              layers=[SimpleNamespace(linear=False, index=0)])
    state = ns['State'](weights, case['cache'], 1, 'int8', limit=case['fixed'])
    scratch = ns['AttnScratch'](case['rows'], 24, 256, case['fixed'], weights.device)
    score, selects = ScoreCall(), []
    ns.update(_scores=score, triton=SimpleNamespace(cdiv=lambda n, d: (n+d-1)//d),
              _launch_select=lambda sc, pos, rows, blocks: selects.append((rows, blocks)))
    ns['qsa_rows'](Tensor((case['rows'], 4, 128), 'bf16', weights.device), state.pooled[0],
                   state.pos_dev, scratch, case['rows'], context=state.capacity)
    assert len(score.calls) == 1 and len(selects) == 1
    grid, stride, options = score.calls[0]
    assert grid == (case['rows'], (selects[0][1]+63)//64)
    assert options == dict(HI=4, DI=128, RATIO=4, TOP=512, BB=64, num_warps=4)
    return {'score_stride': stride, 'launch_blocks': selects[0][1], 'keys': state.ikc[0].nbytes,
            'pooled': state.pooled[0].nbytes, 'scores': scratch.scores.nbytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    base = root/'third_party/tensorfold-v061-path'
    names = ['src/tensorfold/families/qwen4_exp/cuda/'+name for name in ('kvcache.py', 'state.py', 'attention.py')]
    manifest = json.loads((base/'manifest.json').read_text())
    hashes = {name: hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    proof = {'scope': 'Synthetic HOST storage and fixed-score/launch shapes only; no numerical/GPU/model/memory-fit/performance qualification',
             'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
             'original_source_sha256': hashes, 'unchanged_original_bodies': True,
             'substitutions': 'Shape-only tensors; _scores/_launch_select explicitly recorded, not executed',
             'rotary_scope': 'Native mode spans tested separately; this oracle does not qualify vision',
             'cases': [], 'exit_code': 1, 'errors': []}
    try:
        assert all(manifest['files'][name] == sha for name, sha in hashes.items())
        argv = [str(args.binary.resolve()), '--oracle']
        run = subprocess.run(argv, capture_output=True)
        (args.output/'native.stdout').write_bytes(run.stdout)
        (args.output/'native.stderr').write_bytes(run.stderr)
        proof.update(argv=argv, command_exit_code=run.returncode)
        assert run.returncode == 0
        cases = json.loads(run.stdout)
        assert len(cases) == 144
        for case in cases:
            expected = original([base/name for name in names], case)
            actual = {name: case[name] for name in expected}
            proof['cases'].append({'inputs': {name: case[name] for name in ('fixed', 'cache', 'rows', 'mode')},
                                   'original': expected, 'native': actual, 'equal': expected == actual})
            assert expected == actual
        assert all(hashlib.sha256((base/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append({'type': type(error).__name__, 'message': str(error)})
    (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({'exit_code': proof['exit_code'], 'cases': len(proof['cases']), 'errors': proof['errors']}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
