# SPDX-License-Identifier: MIT
"""Compare actual C17 startup with unchanged original constructors, metadata only."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


def original(root):
    spec = importlib.util.spec_from_file_location('buffer_metadata', root/'tools/check-qwen-buffers-original.py')
    metadata = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metadata)
    metadata.DTYPE.update(float16=(6, 2), int8=(7, 1), uint8=(8, 1))
    allocations = []

    class Torch(metadata.Torch):
        Tensor = metadata.Tensor
        float16, int8, uint8 = 'float16', 'int8', 'uint8'

        @staticmethod
        def empty(shape, *, dtype, device=None, pin_memory=False):
            t = metadata.Torch.empty(shape, dtype=dtype, device=device, pin_memory=pin_memory)
            allocations.append(t)
            return t

        @staticmethod
        def zeros(shape, *, dtype, device=None, pin_memory=False):
            t = Torch.empty(shape, dtype=dtype, device=device, pin_memory=pin_memory)
            t.initialization = 1
            return t

        @staticmethod
        def zeros_like(t):
            return Torch.zeros(t.shape, dtype=t.dtype, device='cuda')

    family = root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda'
    files = [family/(name+'.py') for name in ('state', 'gdn', 'kvcache', 'multi', 'ngram')]
    namespace = dict(torch=Torch, DK=128, DV=128, NK=16, NV=48, GROUP=32, SCALE_DTYPE=Torch.float16,
                     DTYPES=('bf16', 'int8', 'int4'), BITS_OF={'bf16': 16, 'int8': 8, 'int4': 4})
    bodies = {}

    def function(path, name, cls=None):
        tree = ast.parse(path.read_text())
        body = tree.body if cls is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls).body
        node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), copy.deepcopy(node)], type_ignores=[])
        ast.fix_missing_locations(module)
        assert ast.dump(module.body[-1], include_attributes=False) == ast.dump(node, include_attributes=False)
        exec(compile(module, str(path), 'exec'), namespace)
        bodies[(cls+'.' if cls else '')+name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
        return namespace[name]

    check = function(family/'kvcache.py', 'check')
    row_bytes = function(family/'kvcache.py', 'row_bytes')
    cache, bodies['KVCache.__init__'] = metadata.compile_original(family/'kvcache.py', 'KVCache', namespace)
    scratch, bodies['GDNScratch.__init__'] = metadata.compile_original(family/'gdn.py', 'GDNScratch', namespace)
    namespace.update(kvcache=SimpleNamespace(check=check, row_bytes=row_bytes, KVCache=cache), gdn_mod=SimpleNamespace(GDNScratch=scratch))
    state, bodies['State.__init__'] = metadata.compile_original(family/'state.py', 'State', namespace)
    def full(shape, value, *, dtype):
        assert isinstance(shape, tuple) and len(shape) == 1 and dtype == 'int64'
        return [value]*shape[0]

    namespace.update(np=SimpleNamespace(int64='int64', full=full))
    initial_history = function(family/'ngram.py', 'initial_history', 'NGram')
    all_tensors = function(family/'multi.py', '_tensors')
    multi = next(n for n in ast.parse((family/'multi.py').read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MultiDecoder')
    init = next(n for n in multi.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    free = next(n for n in init.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == 'free' for t in n.targets))
    module = ast.Module(body=[copy.deepcopy(free)], type_ignores=[])
    ast.fix_missing_locations(module)
    assert ast.dump(module.body[0], include_attributes=False) == ast.dump(free, include_attributes=False)
    bodies['MultiDecoder.free'] = hashlib.sha256(ast.dump(free, include_attributes=False).encode()).hexdigest()
    construct = compile(module, str(family/'multi.py'), 'exec')
    return namespace, allocations, bodies, files, construct, initial_history, all_tensors


def flatten(st, tensor_type):
    records = []

    def append(t, name):
        r = t.record(name)
        records.append((t, dict(name=name, dtype=r['dtype'], zero=r['initialization'], bytes=r['bytes'], shape=r['shape'])))

    for name, value in vars(st).items():
        if isinstance(value, tensor_type):
            append(value, {'mtp_ikc': 'mtp.ik', 'mtp_pooled': 'mtp.pooled'}.get(name, name))
        elif name in ('scratch', 'kc', 'ikc', 'pooled'):
            for li, v in enumerate(value):
                if isinstance(v, tensor_type):
                    append(v, f'{name}.{li}.'+('ik' if name == 'ikc' else 'pooled'))
                else:
                    for field, t in vars(v).items():
                        if isinstance(t, tensor_type):
                            append(t, f'{name}.{li}.{field}')
        elif name == 'mtp_kc':
            for field, t in vars(value).items():
                if isinstance(t, tensor_type):
                    append(t, 'mtp.'+field)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    run = subprocess.run([str(args.binary), '--oracle'], capture_output=True, text=True)
    if args.output:
        (args.output/'original-cases.jsonl').write_text(run.stdout)
        (args.output/'stderr.log').write_text(run.stderr)
        (args.output/'command.json').write_text(json.dumps(dict(argv=[str(args.binary), '--oracle'], exit_code=run.returncode), indent=2)+'\n')
    assert run.returncode == 0, run.stderr
    records = [json.loads(line) for line in run.stdout.splitlines()]
    ns, allocations, bodies, files, construct, initial_history, all_tensors = original(args.source_root)
    states_checked = comparisons = 0
    for r in records:
        c = SimpleNamespace(**r['config'], nk=r['nk'], nv=r['nv'], dk=128, dv=128, conv_kernel=4,
                            conv_dim=(2*r['nk']+r['nv'])*128, ple_layers=[0])
        c.ngram = lambda index: SimpleNamespace(initial_history=lambda: initial_history(SimpleNamespace(context=c.ngram_size-1, eos=c.eos)))
        w = SimpleNamespace(cfg=c, device='cuda', layers=[SimpleNamespace(index=li, linear=kind == 1) for li, kind in enumerate(r['kinds'])], mtp=object() if r['has_mtp'] else None)
        allocations.clear()
        group = SimpleNamespace()
        env = dict(ns, self=group, w=w, slots=r['slots'], depth=6, FIRST=256, capacity=r['capacity'], kv_dtype={0:'bf16', 8:'int8', 4:'int4'}[r['kv_bits']])
        exec(construct, env)
        allocation_index = 0
        for st, actual in zip(group.free, r['states'], strict=True):
            flat = flatten(st, ns['torch'].Tensor)
            assert [value for _, value in flat] == actual['tensors'], next(((x, y) for (_, x), y in zip(flat, actual['tensors']) if x != y), (len(flat), len(actual['tensors'])))
            assert [tensor for tensor, _ in flat] == allocations[allocation_index:allocation_index+len(flat)], 'Original constructor allocation order differs'
            allocation_index += len(flat)
            assert actual['requests'] == sum(t['bytes'] > 0 for _, t in flat)
            assert st.cur == actual['cur'] and st.ple_history == actual['history']
            assert st.capacity == min(256, r['capacity']) and st.limit == r['capacity'] and st.version == st.pos == st.rope_delta == st.mtp_len == st.mtp_drafted == 0
            assert st.image_positions is None and st.image_rows == () and st.image_features is None and st.ple_last is None
            total = sum(t.record('')['bytes'] for t in all_tensors(st))
            assert total == r['initial_state_bytes']
            accounted = st.layers*(st.capacity*st.row_bytes+(-(-st.capacity//st.ratio))*st.index_dim*2)
            assert accounted == r['accounted_cache_bytes']
            comparisons += len(flat)
            states_checked += 1
        assert allocation_index == len(allocations)
    proof = dict(scope='Unchanged original constructors/initial history/free-list over inert allocation metadata; no model arithmetic',
                 cases=len(records), states=states_checked, tensor_comparisons=comparisons, method_ast_sha256=bodies,
                 original_source_sha256={str(p.relative_to(args.source_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                 actual_binary_exit=run.returncode, collective_model_selected=False, cuda_sdk_qualified=False,
                 gpu_model_qualified=False, full_algorithm_parity_accepted=False, matched_performance_accepted=False)
    if args.output:
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
