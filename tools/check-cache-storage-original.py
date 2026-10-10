# SPDX-License-Identifier: MIT
"""Unchanged-original cache resize byte/order oracle; synthetic HOST storage only."""
import argparse
import ast
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np


class Tensor:
    def __init__(self, owner, shape, dtype, device):
        self.owner, self.dtype, self.device = owner, dtype, device
        self.value = np.zeros(shape, dtype={'i8': np.uint8, 'u8': np.uint8, 'f16': np.uint16, 'bf16': np.uint16, 'f32': np.uint32, 'i32': np.uint32}[dtype])
        self.shape, self.nbytes = self.value.shape, self.value.nbytes
        owner.record(0, self.nbytes, id(self))
        owner.record(1, self.nbytes, id(self))

    def __del__(self):
        if hasattr(self, 'nbytes'):
            self.owner.record(6, self.nbytes, id(self))

    def __getitem__(self, index):
        return self.value[index]

    def __setitem__(self, index, value):
        self.value[index] = value
        self.owner.record(2, self.value[index].nbytes, id(self))


class BytesTorch:
    int8, uint8, float16, bfloat16, float32, int32 = 'i8', 'u8', 'f16', 'bf16', 'f32', 'i32'

    def __init__(self):
        self.trace, self.enabled = [], False

    def record(self, kind, size, storage):
        if self.enabled and size:
            # Integer identity only: logging must never retain a tensor loan.
            self.trace.append([kind, size, storage])

    def zeros(self, shape, dtype, device):
        return Tensor(self, shape, dtype, device)

    def zeros_like(self, tensor):
        return Tensor(self, tensor.shape, tensor.dtype, tensor.device)


def execute(path, namespace, classes, functions, methods):
    body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            body.append(node)
        if isinstance(node, ast.ClassDef) and node.name in classes:
            if methods:
                node.body = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in methods]
            body.append(node)
    assert len(body) == len(classes) + len(functions) + 1
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), 'exec'), namespace)


def fields(state):
    for index, cache in enumerate(state.kc):
        yield cache.k
        yield cache.v
        yield cache.ks
        yield cache.vs
        yield state.ikc[index]
        yield state.pooled[index]
    if hasattr(state, 'mtp_kc'):
        yield state.mtp_kc.k
        yield state.mtp_kc.v
        yield state.mtp_kc.ks
        yield state.mtp_kc.vs
        yield state.mtp_ikc
        yield state.mtp_pooled


def original(paths, dtype, initial, limit, keep, needed, step, layers, mode='ensure', auxiliary=False):
    torch = BytesTorch()
    ns = {'__name__': '__main__', 'torch': torch, 'GROUP': 32,
          'SCALE_DTYPE': 'f16', 'DTYPES': ('bf16', 'int8', 'int4'),
          'BITS_OF': {'bf16': 16, 'int8': 8, 'int4': 4}}
    execute(paths[0], ns, {'KVCache'}, {'check', 'row_bytes'}, None)
    kv = SimpleNamespace(**{name: ns[name] for name in ('KVCache', 'check', 'row_bytes')})
    ns.update(kvcache=kv, np=np, gdn_mod=SimpleNamespace())
    execute(paths[1], ns, {'State'}, {'_rows'}, {'__init__', 'cache_bytes', 'layer_bytes', 'ensure', 'resize'})
    cfg = SimpleNamespace(conv_kernel=4, conv_dim=0, nv=1, dv=1, dk=1,
                          index_ratio=4, index_dim=4, kv_heads=1, head_dim=32,
                          streams=1, hidden=1, ple_kernel=1, ngram_size=1, ple_layers=[])
    weights = SimpleNamespace(cfg=cfg, device='synthetic-host-bytes', mtp=SimpleNamespace() if auxiliary else None,
                              layers=[SimpleNamespace(linear=False, index=i) for i in range(layers)])
    torch.enabled = True
    state = ns['State'](weights, initial, 1, 'int8' if dtype == 'kv8' else 'bf16', limit=limit)
    owned = {id(tensor) for tensor in fields(state)}
    initial_operations = [entry[:2] for entry in torch.trace if entry[2] in owned]
    torch.trace.clear()
    torch.enabled = False
    for ordinal, tensor in enumerate(fields(state)):
        plane = ordinal % 6
        n = 0 if dtype == 'bf16' and plane in (2, 3) else (keep if plane != 5 else (keep + 3)//4)
        width = 64 if dtype == 'bf16' and plane in (0, 1) else (32 if plane in (0, 1) else (2 if plane in (2, 3) else 8))
        prefix = tensor.value.view(np.uint8).reshape(-1)[:n*width]
        prefix[:] = np.array([(17*(ordinal//6)+29*plane+7*i+3) & 255 for i in range(len(prefix))], dtype=np.uint8)
    # The fixture must not keep the last old pool alive across State.resize.
    # Neither the original body nor its allocator lifetime is altered here.
    del tensor, prefix
    state.pos = keep
    torch.enabled = True
    assert mode in ('ensure', 'resize')
    added = state.ensure(needed, step) if mode == 'ensure' else state.resize(needed)
    gc.collect()
    operations = [entry[:2] for entry in torch.trace]
    torch.enabled = False
    payload = b''.join(t.value.tobytes() for t in fields(state))
    live = sum(size for kind, size in initial_operations if kind == 0)
    peak, before = live, live
    for kind, size in operations:
        if kind == 0:
            live += size
            peak = max(peak, live)
        elif kind == 6:
            live -= size
            assert live >= 0
    assert live == len(payload) and added == live - before
    return dict(positions=state.capacity, version=state.version, live_bytes=len(payload), operations=operations,
                initial_operations=initial_operations, observed_peak_bytes=peak), payload, added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    base = root/'third_party/tensorfold-v061-path'
    names = ['src/tensorfold/families/qwen4_exp/cuda/kvcache.py',
             'src/tensorfold/families/qwen4_exp/cuda/state.py',
             'src/tensorfold/families/qwen4_exp/cuda/multi.py']
    manifest = json.loads((base/'manifest.json').read_text())
    hashes = {name: hashlib.sha256((base/name).read_bytes()).hexdigest() for name in names}
    proof = {'scope': 'Synthetic HOST byte allocations/copies/lifetimes only; no CPU model forward, GPU, memory fit or throughput',
             'source_pin': manifest['source_pin'], 'recipe_pin': manifest['recipe_pin'],
             'unchanged_original_bodies': True, 'original_source_sha256': hashes,
             'python': sys.version, 'numpy': np.__version__,
             'retirement_policy': 'Observed CPython3.14 HOST KV order K,KS,V,VS; not a qualified CUDA allocator order',
             'backend': 'Explicit zero/slice byte-array replacement for torch, not original tensor/CUDA runtime',
             'cases': [], 'exit_code': 1, 'errors': []}
    try:
        assert all(manifest['files'][name] == h for name, h in hashes.items())
        constants = {}
        for node in ast.parse((base/names[2]).read_text()).body:
            if not isinstance(node, ast.Assign):
                continue
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value
                elif isinstance(target, ast.Tuple) and isinstance(value, tuple):
                    assert len(target.elts) == len(value)
                    for name, item in zip(target.elts, value):
                        if isinstance(name, ast.Name):
                            constants[name.id] = item
        assert constants['FIRST'] == 256 and constants['STEP'] == 8192
        # Full allocated bytes and per-operation byte counts, including the
        # partial last pool block and newly zeroed slack. No model activations.
        growth_cases = [(256, 262151, 0, 0, 8192, 1), (256, 262151, 17, 256, 8192, 2),
                 (256, 262151, 17, 257, 8192, 2), (256, 8199, 255, 8193, 8192, 1),
                 (256, 262151, 128, 8192, 8192, 2), (256, 262151, 255, 8193, 8192, 2),
                 (17, 17, 17, 17, 8192, 1), (512, 262151, 511, 131079, 8192, 1),
                 (256, 262151, 17, 262151, 8192, 1), (256, 1048583, 17, 1048583, 8192, 1),
                 (17, 64, 17, 33, 8, 2), (256, 8199, 17, 257, 8192, 12)]
        resize_cases = [(8192, 262151, 17, 17, 8192, 2), (17, 64, 17, 17, 8, 2),
                        (256, 262151, 0, 0, 8192, 2), (0, 64, 0, 0, 8, 2),
                        (0, 64, 0, 17, 8, 2), (256, 262151, 17, 257, 8192, 2)]
        cases = [('ensure', *case) for case in growth_cases] + [('resize', *case) for case in resize_cases]
        for dtype in ('kv8', 'bf16'):
            for mode, initial, limit, keep, needed, step, layers in cases:
                ordinal = len(proof['cases'])
                prefix = args.output/str(ordinal)
                argv = [str(args.binary.resolve()), '--oracle-resize' if mode == 'resize' else '--oracle', dtype, str(initial), str(limit), str(keep), str(needed), str(step), str(layers), str(prefix)+'.native.bin']
                result = subprocess.run(argv, capture_output=True)
                Path(str(prefix)+'.stdout').write_bytes(result.stdout)
                Path(str(prefix)+'.stderr').write_bytes(result.stderr)
                case = {'mode': mode, 'dtype': dtype, 'initial': initial, 'limit': limit, 'keep': keep, 'needed': needed,
                        'step': step, 'layers': layers, 'argv': argv, 'command_exit_code': result.returncode}
                proof['cases'].append(case)
                assert result.returncode == 0
                expected, payload, added = original([base/n for n in names], dtype, initial, limit, keep, needed, step, layers, mode)
                actual = json.loads(result.stdout)
                Path(str(prefix)+'.original.json').write_text(json.dumps(expected, indent=2)+'\n')
                native_bytes = Path(str(prefix)+'.native.bin').read_bytes()
                case.update(expected=expected, actual=actual, original_cache_delta_bytes=added,
                            compared_bytes=len(payload), native_sha256=hashlib.sha256(native_bytes).hexdigest(),
                            original_sha256=hashlib.sha256(payload).hexdigest(),
                            metadata_and_operations_equal=actual == expected, bytes_equal=native_bytes == payload)
                assert case['metadata_and_operations_equal'], 'Original allocation/zero/copy/free order or byte counts differ'
                assert case['bytes_equal'], 'Complete original allocated cache bytes differ'
        assert all(hashlib.sha256((base/name).read_bytes()).hexdigest() == h for name, h in hashes.items())
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append({'type': type(error).__name__, 'message': str(error)})
    (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps({'scope': proof['scope'], 'exit_code': proof['exit_code'], 'cases': len(proof['cases']), 'errors': proof['errors']}), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
