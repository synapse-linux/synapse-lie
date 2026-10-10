# SPDX-License-Identifier: MIT
"""Compare C physical cache geometry with unchanged original HOST metadata bodies."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace


class Shape:
    def __init__(self, shape, dtype, **unused):
        self.shape, self.dtype = tuple(shape), dtype

    @property
    def bytes(self):
        return math.prod(self.shape)*{'bf16': 2, 'f32': 4, 'i32': 4}[self.dtype]


def load_class(path, names, namespace, methods=None):
    body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name in names:
            if methods is not None:
                node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
            body.append(node)
    assert len(body) == len(names)+1
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), 'exec'), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    original = root/'third_party/tensorfold-v061-path'
    names = ['src/tensorfold/cuda/capacity.py',
             'src/tensorfold/families/qwen4_exp/cuda/attention.py',
             'src/tensorfold/families/qwen4_exp/cuda/state.py',
             'src/tensorfold/families/qwen4_exp/cuda/engine.py',
             'src/tensorfold/families/qwen4_exp/cuda/__init__.py']
    manifest = json.loads((original/'manifest.json').read_text())
    hashes = {n: hashlib.sha256((original/n).read_bytes()).hexdigest() for n in names}
    proof = dict(scope='HOST shape metadata only; no tensor allocation, CUDA/model execution or performance',
                 source_pin=manifest['source_pin'], recipe_pin=manifest['recipe_pin'],
                 original_source_sha256=hashes, unchanged_original_bodies=True,
                 original_kv_allocator_stubbed=True, compared_state_fields=['capacity', 'ikc.shape', 'pooled.shape'],
                 command_exit_code=None, exit_code=1, cases=[])
    try:
        assert all(manifest['files'][n] == h for n, h in hashes.items())
        namespace = {'__name__': '__main__', 'dataclass': dataclass, 'CHUNK': 512,
                     'torch': SimpleNamespace(zeros=Shape, empty=Shape, float32='f32', bfloat16='bf16', int32='i32'),
                     'kvcache': SimpleNamespace(check=lambda dtype: dtype, row_bytes=lambda *args: 0,
                                                KVCache=lambda *args: SimpleNamespace()),
                     'gdn_mod': SimpleNamespace(GDNScratch=lambda *args: SimpleNamespace())}
        load_class(original/names[0], {'Weights', 'Geometry', 'Plan'}, namespace)
        load_class(original/names[1], {'AttnScratch'}, namespace, {'__init__'})
        load_class(original/names[2], {'State'}, namespace, {'__init__'})
        # Engine/default constants are read from their immutable AST; no engine
        # import, runtime initialization or replacement of algorithm bodies.
        constants = {}
        for name in (names[3], names[4]):
            for node in ast.parse((original/name).read_text()).body:
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            constants[target.id] = node.value.value
        assert constants['DEPTH'] == 6 and constants['MAX_DEPTH'] == 15
        result = subprocess.run([str(args.binary.resolve()), '--oracle'], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        proof['command_exit_code'] = result.returncode
        (args.output/'native.jsonl').write_text(result.stdout)
        (args.output/'native.stderr').write_text(result.stderr)
        assert result.returncode == 0
        records = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(records) == 144
        for r in records:
            geometry = namespace['Geometry'](lambda capacity: capacity, r['reserve'], r['minimum'])
            plan = namespace['Plan'](r['logical'], r['logical'], True, r['logical'], 0,
                                     namespace['Weights'](0, 0), geometry)
            receipt = plan.receipt(r['logical'])
            assert receipt['cache_slots'] == r['physical'] == geometry.needed(r['logical'])
            scratch = namespace['AttnScratch'](r['rows'], 24, 256, r['physical'], None)
            assert scratch.nb == r['blocks']
            if scratch.scores is not None:
                assert scratch.scores.bytes == r['scores_bytes']
            cfg = SimpleNamespace(conv_kernel=4, conv_dim=5120, nv=24, nk=8, dv=128, dk=128,
                                  index_ratio=4, index_dim=128, kv_heads=2, head_dim=256,
                                  streams=1, hidden=512, ple_kernel=4, ngram_size=3, ple_layers=())
            weights = SimpleNamespace(cfg=cfg, device=None, layers=[SimpleNamespace(linear=False, index=0)], mtp=None)
            state = namespace['State'](weights, r['physical'], r['rows'], limit=r['physical'])
            assert state.capacity == r['physical']
            assert state.ikc[0].bytes == r['index_keys_bytes'] and state.pooled[0].bytes == r['pooled_bytes']
            proof['cases'].append(dict(logical=r['logical'], reserve=r['reserve'], minimum=r['minimum'],
                                      rows=r['rows'], kv_bits=r['kv_bits'], physical=r['physical'], blocks=r['blocks'],
                                      geometry_equal=True, index_cache_extent_equal=True,
                                      original_scores_allocated=scratch.scores is not None,
                                      scores_stride_equal=True, unused_native_scores=scratch.scores is None))
        assert all(hashlib.sha256((original/n).read_bytes()).hexdigest() == h for n, h in hashes.items())
        proof['exit_code'] = 0
    except Exception as error:
        proof['error'] = type(error).__name__+': '+str(error)
    (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({k: proof[k] for k in ('scope', 'exit_code', 'command_exit_code')}, sort_keys=True))
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
