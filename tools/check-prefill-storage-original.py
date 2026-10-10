# SPDX-License-Identifier: MIT
"""Unchanged-original text prefill HOST prefix/window oracle; no numerical forward."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('multi_shape_oracle', ROOT/'tools/check-multi-storage-original.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class Tensor(helper.Tensor):
    def fill_(self, value):
        self.value = value
        return self


class Kernel:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __getitem__(self, grid):
        def record(*args, **options):
            call = {'name': self.name, 'grid': list(grid), 'options': {k: v for k, v in options.items() if k not in ('ROPE', 'DELTA')}}
            if self.name == '_chunks':
                call['first'] = args[5].value
            self.calls.append(call)
        return record


def original(paths, case):
    torch = SimpleNamespace(bfloat16='bf16', float16='f16', float32='f32', int32='i32', int8='i8', uint8='u8',
                            zeros=Tensor, empty=Tensor, zeros_like=lambda t: Tensor(t.shape, t.dtype, t.device))
    ns = {'torch': torch, 'GROUP': 32, 'SCALE_DTYPE': 'f16', 'DTYPES': ('bf16', 'int8', 'int4'),
          'BITS_OF': {'bf16': 16, 'int8': 8, 'int4': 4}, 'CHUNK': 512, 'ATT_ROWS': 256}
    execute = helper.helper.execute
    execute(paths[0], ns, {'KVCache'}, {'check', 'row_bytes'})
    ns['kvcache'] = SimpleNamespace(**{key: ns[key] for key in ('KVCache', 'check', 'row_bytes')})
    execute(paths[1], ns, {'State'}, set(), {'__init__'})
    execute(paths[2], ns, {'AttnScratch'}, {'qsa_pool', 'qsa_rows', 'attention'}, {'__init__'})
    calls = []
    for name in ('_pool', '_scores', '_chunks', '_merge'):
        ns[name] = Kernel(name, calls)
    ns['triton'] = SimpleNamespace(cdiv=lambda n, d: (n+d-1)//d)
    ns['_launch_select'] = lambda sc, pos, rows, blocks: calls.append({'name': '_select', 'rows': rows, 'blocks': blocks})
    ns['attn_mod'] = SimpleNamespace(**{name: ns[name] for name in ('qsa_pool', 'qsa_rows', 'attention')})
    cfg = SimpleNamespace(conv_kernel=4, conv_dim=0, nv=1, dv=1, dk=1, index_ratio=4, index_dim=128,
                          kv_heads=2, head_dim=256, heads=24, index_heads=4, eps=1e-6, mrope_section=(0, 11, 10),
                          streams=4, hidden=2560, ple_kernel=1, ngram_size=1, ple_layers=[])
    dev = 'synthetic-host-shapes'
    scales = SimpleNamespace(q_scale=Tensor((256,), 'f32', dev), k_scale=Tensor((256,), 'f32', dev),
                             iq_scale=Tensor((128,), 'f32', dev), ik_scale=Tensor((128,), 'f32', dev), proj=object(), o=object())
    layer = SimpleNamespace(linear=False, index=0, attn=scales)
    weights = SimpleNamespace(cfg=cfg, device=dev, mtp=None, inv_freq=Tensor((32,), 'f32', dev), layers=[layer])
    state = ns['State'](weights, case['actual'], 1, 'int8' if case['bits'] else 'bf16', limit=case['fixed'])
    state.pos = case['first']
    state.pos_dev.fill_(case['first'])
    # Original Buffers owns all 256 attention rows even for a short piece.
    # Compare only each descriptor's used prefix; physical allocation is separate.
    scratch = ns['AttnScratch'](256, 24, 256, case['fixed'], dev)
    rows = case['rows']
    buffers = SimpleNamespace(prefill=True, attn=scratch, mixed=Tensor((rows, 2560), 'bf16', dev),
                              xs_mixed=Tensor((rows, 80), 'f32', dev), pa=Tensor((rows, 13952), 'bf16', dev),
                              q=Tensor((rows, 24, 256), 'bf16', dev), iq=Tensor((rows, 4, 128), 'bf16', dev),
                              attn_o=Tensor((rows, 24, 256), 'bf16', dev), gated=Tensor((rows, 6144), 'bf16', dev),
                              xs_gated=Tensor((rows, 192), 'f32', dev), pos_blk=Tensor((1,), 'i32', dev))
    ns['_mm'] = lambda x, *args: calls.append({'name': 'input_projection', 'rows': x.shape[0]})
    ns['_out_proj'] = lambda w, b, x, *args: calls.append({'name': 'output_projection', 'rows': x.shape[0]})
    ns['glue'] = SimpleNamespace(attn_prep=lambda pa, *args, **opts: calls.append({'name': 'prep', 'rows': pa.shape[0], 'bits': opts['bits']}),
                                attn_gate=lambda o, *args, **opts: calls.append({'name': 'gate', 'rows': o.shape[0]}))
    execute(paths[3], ns, set(), {'_caches', 'attn_block'})
    ns['attn_block'](layer, weights, [(state, 0, rows)], buffers, rows, False)
    windows = []
    for call in calls:
        if call['name'] == '_chunks':
            n = call['grid'][0]
            windows.append([call['first']-state.pos, n, call['first']+n])
            expected_keys = min(call['first']+n, 2051) if scratch.qsa else call['first']+n
            assert call['grid'] == [n, 2, min(scratch.nch, (expected_keys+511)//512)]
            assert call['options']['NCH'] == scratch.nch and call['options']['QSA'] == scratch.qsa
    expected = ['input_projection', 'prep']+(['_pool'] if scratch.qsa else [])
    for _, n, _ in windows:
        expected += (['_scores', '_select'] if scratch.qsa else [])+['_chunks', '_merge']
    expected += ['gate', 'output_projection']
    assert [c['name'] for c in calls] == expected
    assert all(c['rows'] == rows for c in calls if c['name'] in ('input_projection', 'prep', 'gate', 'output_projection'))
    assert sum(c['name'] == '_pool' for c in calls) == int(scratch.qsa)
    if scratch.qsa:
        pool = next(c for c in calls if c['name'] == '_pool')
        assert pool['grid'] == [rows//4+2]
    for call, window in zip((c for c in calls if c['name'] == '_scores'), windows):
        assert call['grid'] == [window[1], (((window[2]+3)//4)+63)//64]
    merges = [c for c in calls if c['name'] == '_merge']
    assert all(c['grid'] == [window[1], 2] and c['options']['NCH'] == scratch.nch for c, window in zip(merges, windows))
    prefix = case['tile']
    return {'index_bytes': state.ikc[0].nbytes, 'pool_bytes': state.pooled[0].nbytes,
            'score_bytes': scratch.scores[:prefix].nbytes if scratch.qsa else 0,
            'partial_bytes': scratch.po[:prefix].nbytes, 'windows': windows}, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = ROOT/'third_party/tensorfold-v061-path'
    names = ['src/tensorfold/families/qwen4_exp/cuda/'+name for name in ('kvcache.py', 'state.py', 'attention.py', 'forward.py')]
    manifest = json.loads((base/'manifest.json').read_text())
    hashes = {name: hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    proof = {'scope': 'HOST actual cache loans, used scratch prefixes, original text prefill windows and recorded calls only; no CPU/GPU numerical forward or memory-fit/performance qualification',
             'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'], 'original_source_sha256': hashes,
             'unchanged_original_bodies': True, 'substitutions': 'Shape-only tensors and recorded QMM/glue/kernel calls; original 256-row scratch is retained and only used prefixes compared',
             'cases': [], 'errors': [], 'exit_code': 1}
    try:
        assert all(manifest['files'][name] == sha for name, sha in hashes.items())
        argv = [str(args.binary.resolve()), '--oracle']
        run = subprocess.run(argv, capture_output=True)
        (args.output/'native.stdout').write_bytes(run.stdout)
        (args.output/'native.stderr').write_bytes(run.stderr)
        proof.update(argv=argv, command_exit_code=run.returncode)
        assert run.returncode == 0
        cases = json.loads(run.stdout)
        assert len(cases) == 244
        for case in cases:
            expected, calls = original([base/name for name in names], case)
            actual = {key: case[key] for key in expected}
            proof['cases'].append({'inputs': {key: case[key] for key in ('bits', 'fixed', 'actual', 'first', 'rows', 'tile')},
                                   'original': expected, 'native': actual, 'original_calls': calls, 'equal': expected == actual})
            assert expected == actual
        assert all(hashlib.sha256((base/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append(repr(error))
    (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({'exit_code': proof['exit_code'], 'cases': len(proof['cases']), 'errors': proof['errors']}))
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
