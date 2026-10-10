# SPDX-License-Identifier: MIT
"""Unchanged-original dynamic multi HOST tables/stride/stage oracle, no forward."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('qsa_shape_oracle', ROOT/'tools/check-qsa-storage-original.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class Tensor:
    next_address = 0x400000000000
    widths = {'bf16': 2, 'f16': 2, 'f32': 4, 'i32': 4, 'i64': 8, 'i8': 1, 'u8': 1}

    def __init__(self, shape, dtype, device):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.nbytes = math.prod(shape)*self.widths[dtype]
        self.address = Tensor.next_address
        Tensor.next_address += ((self.nbytes+255)//256)*256+256
        self.values = None

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return self.address

    def __getitem__(self, key):
        result = object.__new__(Tensor)
        if isinstance(key, int):
            start, result.shape = key, self.shape[1:]
        else:
            start, stop, step = key.indices(self.shape[0])
            assert step == 1
            result.shape = (max(0, stop-start), *self.shape[1:])
        result.dtype, result.device = self.dtype, self.device
        result.address = self.address+start*math.prod(self.shape[1:])*self.widths[self.dtype]
        result.nbytes = math.prod(result.shape)*self.widths[result.dtype]
        result.values = self.values[key] if self.values is not None else None
        return result

    def view(self, *shape):
        assert math.prod(shape) == self.numel()
        result = object.__new__(Tensor)
        result.__dict__ = dict(self.__dict__, shape=shape)
        if result.values is not None:
            result.values = result.values.reshape(shape)
        return result


class Kernel:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __getitem__(self, grid):
        def record(*args, **options):
            self.calls.append({'name': self.name, 'grid': list(grid), 'options': options})
        return record


def original(paths, case):
    torch = SimpleNamespace(bfloat16='bf16', float16='f16', float32='f32', int32='i32', int64='i64',
                            int8='i8', uint8='u8', zeros=Tensor, empty=Tensor,
                            zeros_like=lambda t: Tensor(t.shape, t.dtype, t.device))
    ns = {'torch': torch, 'GROUP': 32, 'SCALE_DTYPE': 'f16', 'DTYPES': ('bf16', 'int8', 'int4'),
          'BITS_OF': {'bf16': 16, 'int8': 8, 'int4': 4}, 'CHUNK': 512, 'PTRS': 6,
          'SimpleNamespace': SimpleNamespace, 'np': np}
    helper.execute(paths[0], ns, {'KVCache'}, {'check', 'row_bytes'})
    ns['kvcache'] = SimpleNamespace(**{name: ns[name] for name in ('KVCache', 'check', 'row_bytes')})
    helper.execute(paths[1], ns, {'State'}, set(), {'__init__'})
    helper.execute(paths[2], ns, {'AttnScratch'}, {'qsa_rows'}, {'__init__'})
    cfg = SimpleNamespace(conv_kernel=4, conv_dim=0, nv=1, dv=1, dk=1, index_ratio=4, index_dim=128,
                          kv_heads=2, head_dim=256, heads=24, index_heads=4, eps=1e-6, mrope_section=(0, 11, 10),
                          streams=1, hidden=1, ple_kernel=1, ngram_size=1, ple_layers=[])
    dev = 'synthetic-host-shapes'
    scales = SimpleNamespace(q_scale=Tensor((256,), 'f32', dev), k_scale=Tensor((256,), 'f32', dev),
                             iq_scale=Tensor((128,), 'f32', dev), ik_scale=Tensor((128,), 'f32', dev))
    weights = SimpleNamespace(cfg=cfg, device=dev, mtp=None, inv_freq=Tensor((32,), 'f32', dev),
                              layers=[SimpleNamespace(linear=False, index=i, attn=scales) for i in range(2)])
    states, segments, offset = [], [], 0
    for stream, capacity in enumerate(case['capacities']):
        state = ns['State'](weights, capacity, 1, 'int8' if case['bits'] else 'bf16', limit=case['fixed'])
        state.pos = case['segments'][stream][0]
        for layer in range(2):
            fields = [state.kc[layer].k, state.kc[layer].v, state.kc[layer].ks, state.kc[layer].vs, state.ikc[layer], state.pooled[layer]]
            for field, tensor in enumerate(fields):
                address, size = case['loans'][stream][layer*6+field]
                if case['bits'] or field not in (2, 3):
                    assert tensor.nbytes == size
                else:
                    assert tensor.nbytes == 2 and address == size == 0
                # Input identity binding, not an original allocator claim.
                tensor.address = address
        count = case['segments'][stream][1]
        states.append(state)
        segments.append((state, offset, offset+count))
        offset += count

    def to_device(values, dtype, device):
        result = Tensor((len(values),), dtype, device)
        result.values = np.asarray(values, dtype=np.int32 if dtype == 'i32' else np.int64)
        return result

    calls = []
    ns.update(shared=SimpleNamespace(to_device=to_device),
              triton=SimpleNamespace(cdiv=lambda n, d: (n+d-1)//d),
              tl=SimpleNamespace(bfloat16='bf16', int8='i8', uint8='u8'))
    helper.execute(paths[3], ns, {'Step'}, {'layer', '_caches', '_rows_from'}, {'__init__'})
    for name in ('_prep_multi', '_pool_multi', '_chunks_multi', '_merge_multi', '_scores'):
        ns[name] = Kernel(name, calls)
    ns['_launch_select'] = lambda *args: calls.append({'name': '_select'})
    ns['attn_mod'] = SimpleNamespace(qsa_rows=ns['qsa_rows'])
    scratch = ns['AttnScratch'](offset, 24, 256, case['fixed'], dev)
    buffers = SimpleNamespace(attn=scratch, pa=Tensor((offset, 13952), 'bf16', dev),
                              q=Tensor((offset, 24, 256), 'bf16', dev), iq=Tensor((offset, 4, 128), 'bf16', dev),
                              attn_o=Tensor((offset, 24, 256), 'bf16', dev))
    step = ns['Step'](weights, segments, False)
    ns['layer'](weights.layers[1], weights, buffers, step, False, 1/16)
    ints = [*step.posr.values.tolist(), *step.sid.values.tolist(), *step.first.values.tolist(), *step.counts.values.tolist()]
    views = []
    for index, (state, begin, end) in enumerate(segments):
        sliced = ns['_rows_from'](scratch, begin) if scratch.qsa else None
        rows = end-begin
        views.append({'capacity': state.capacity, 'end': state.pos+rows, 'score_stride': scratch.nb,
                      'score_offset': sliced.scores.address-scratch.scores.address if sliced else 0,
                      'score_bytes': rows*scratch.nb*4 if sliced else 0,
                      'partial_offset': begin*scratch.nch*24*256*4, 'partial_bytes': rows*scratch.nch*24*256*4})
    expected_names = ['_prep_multi']+(['_pool_multi'] if scratch.qsa else [])
    for first, rows in case['segments']:
        if scratch.qsa and (first+rows)//4>512:
            expected_names += ['_scores', '_select']
    expected_names += ['_chunks_multi', '_merge_multi']
    assert [call['name'] for call in calls] == expected_names
    assert calls[0]['grid'] == [offset, 31]
    assert calls[-2]['options']['NCH'] == calls[-1]['options']['NCH'] == scratch.nch
    return {'ints': ints, 'pointers': step.ptrs.values.reshape(-1).tolist(), 'views': views}, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = ROOT/'third_party/tensorfold-v061-path'
    names = ['src/tensorfold/families/qwen4_exp/cuda/'+name for name in ('kvcache.py', 'state.py', 'attention.py', 'attn_multi.py')]
    manifest = json.loads((base/'manifest.json').read_text())
    hashes = {name: hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    proof = {'scope': 'Synthetic HOST multi tables/views and recorded original stage calls only; no CPU/GPU numerical forward or performance',
             'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
             'original_source_sha256': hashes, 'unchanged_original_bodies': True,
             'substitutions': 'Shape-only tensors, input address binding, recorded DEVICE copies/kernel calls; unused BF16 scale handles normalized to zero',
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
        assert len(cases) == 30
        for case in cases:
            expected, calls = original([base/name for name in names], case)
            actual = {name: case[name] for name in expected}
            proof['cases'].append({'inputs': {name: case[name] for name in ('bits', 'fixed', 'capacities', 'segments')},
                                   'original': expected, 'native': actual, 'original_calls': calls, 'equal': expected == actual})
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
