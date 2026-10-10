# SPDX-License-Identifier: MIT
"""Compare complete original constructors over inert tensor allocation metadata."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace


DTYPE = {'int32': (1, 4), 'int64': (2, 8), 'bfloat16': (3, 2),
         'float32': (4, 4), 'int16': (5, 2)}


class Tensor:
    """Shape, allocation and initialization descriptors; no numerical payload."""
    def __init__(self, shape, dtype, pinned=False, initialization=0):
        self.shape = tuple(shape)
        self.dtype, self.pinned, self.initialization = dtype, int(pinned), initialization

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        shape = iter(self.shape)
        result = [1 if at is None else next(shape) for at in index]
        result.extend(shape)
        return Tensor(result, self.dtype, self.pinned, self.initialization)

    def __add__(self, other):
        a, b = list(self.shape), list(other.shape)
        a = [1] * (len(b)-len(a)) + a
        b = [1] * (len(a)-len(b)) + b
        assert all(x == y or 1 in (x, y) for x, y in zip(a, b))
        return Tensor([max(x, y) for x, y in zip(a, b)], self.dtype, initialization=2)

    def contiguous(self):
        return self

    def record(self, name):
        tag, width = DTYPE[self.dtype]
        size = width
        for n in self.shape:
            size *= n
        return dict(name=name, dtype=tag, pinned=self.pinned,
                    initialization=self.initialization, bytes=size, shape=list(self.shape))


class Torch:
    bfloat16, float32, int32, int64, int16 = 'bfloat16', 'float32', 'int32', 'int64', 'int16'
    cuda = SimpleNamespace(is_available=lambda: True, Event=lambda: object())

    @staticmethod
    def empty(shape, *, dtype, device=None, pin_memory=False):
        assert device is None or device == 'cuda'
        return Tensor(shape, dtype, pin_memory)

    @staticmethod
    def zeros(shape, *, dtype, device=None, pin_memory=False):
        got = Torch.empty(shape, dtype=dtype, device=device, pin_memory=pin_memory)
        got.initialization = 1
        return got

    @staticmethod
    def arange(rows, *, dtype, device):
        assert device == 'cuda'
        return Tensor((rows,), dtype)


def compile_original(path, class_name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    selected = copy.deepcopy(node)
    selected.body = [copy.deepcopy(method)]
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), selected], type_ignores=[])
    ast.fix_missing_locations(module)
    assert ast.dump(selected.body[0], include_attributes=False) == ast.dump(method, include_attributes=False)
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[class_name], hashlib.sha256(ast.dump(method, include_attributes=False).encode()).hexdigest()


def original(root):
    family = root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda'
    cuda = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda'
    files = [family/'state.py', family/'attention.py', family/'gdn.py', cuda/'moe.py', cuda/'experts.py']
    namespace = dict(torch=Torch)
    constants = {}
    for path in files:
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    constants[node.targets[0].id] = value
                elif len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple) and isinstance(value, tuple):
                    constants.update((target.id, item) for target, item in zip(node.targets[0].elts, value))
    namespace.update(constants)
    bodies = {}
    for path, function in [(family/'gdn.py', 'widths'), (cuda/'experts.py', 'max_items')]:
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == function)
        module = ast.Module(body=[copy.deepcopy(node)], type_ignores=[])
        ast.fix_missing_locations(module)
        assert ast.dump(module.body[0], include_attributes=False) == ast.dump(node, include_attributes=False)
        exec(compile(module, str(path), 'exec'), namespace)
        bodies[function] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    plan, bodies['Plan.__init__'] = compile_original(cuda/'experts.py', 'Plan', namespace)
    namespace['grouped'] = SimpleNamespace(Plan=plan)
    moe, bodies['MoEBuffers.__init__'] = compile_original(cuda/'moe.py', 'MoEBuffers', namespace)
    attention, bodies['AttnScratch.__init__'] = compile_original(family/'attention.py', 'AttnScratch', namespace)
    cfg, bodies['_MoECfg.__init__'] = compile_original(family/'state.py', '_MoECfg', namespace)
    namespace.update(moe_mod=SimpleNamespace(MoEBuffers=moe), attn_mod=SimpleNamespace(AttnScratch=attention),
                     gdn_mod=SimpleNamespace(widths=namespace['widths'], DV=namespace['DV']), _MoECfg=cfg)
    buffers, bodies['Buffers.__init__'] = compile_original(family/'state.py', 'Buffers', namespace)
    return buffers, files, bodies


def tensors(obj, prefix=''):
    result = []
    for name, value in vars(obj).items():
        key = prefix+name
        if isinstance(value, Tensor):
            result.append(value.record(key))
        elif hasattr(value, '__dict__'):
            result.extend(tensors(value, key+'.'))
    return result


def weights(record):
    aliases = dict(hc_streams='streams', hc_lowrank='low', key_heads='nk', value_heads='nv', ngram_heads='heads_per_ngram')
    c = SimpleNamespace(**{aliases.get(key, key): value for key, value in record['config'].items()})
    return SimpleNamespace(cfg=c, device='cuda', head=SimpleNamespace(n=record['head_vocab']),
                           layers=[SimpleNamespace(linear=True) for _ in range(c.linear_layers)], meta={'world': record['world']})


def compare(record, b):
    observed = tensors(b)
    expected = [{k: value for k, value in t.items() if k != 'allocation_bytes'} for t in record['tensors']]
    assert observed == expected, next((pair for pair in zip(observed, expected) if pair[0] != pair[1]), (len(observed), len(expected)))
    assert all(t['allocation_bytes'] == t['bytes']+(4 if t['name'] == 'moe.plan.counts' else 0) for t in record['tensors'])
    device = sum(t['bytes'] for t in observed if not t['pinned'])
    pinned = sum(t['bytes'] for t in observed if t['pinned'])
    assert device == record['device_tensor_bytes'] and device+4 == record['device_allocation_bytes'] and pinned == record['pinned_bytes']
    assert b.moe.plan.tile == record['moe_tile']
    return dict(rows=record['rows'], capacity=record['capacity'], prefill=record['prefill'],
                moe_override=record['moe_override'], world=record['world'], tensors=observed,
                device_tensor_bytes=device, pinned_bytes=pinned, moe_tile=b.moe.plan.tile)


def group_constructor(root):
    path = root/'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/multi.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'MultiDecoder')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')

    def selected(target):
        if isinstance(target, ast.Name):
            return target.id == 'rows'
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self':
            return target.attr in ('converged', 'buf', 'mbuf', 'pbuf')
        if isinstance(target, ast.Tuple):
            return any(selected(t) for t in target.elts)
        return False

    nodes = [n for n in init.body if isinstance(n, ast.Assign) and any(selected(t) for t in n.targets)]
    assert len(nodes) == 5
    module = ast.Module(body=copy.deepcopy(nodes), type_ignores=[])
    assert all(ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False) for a, b in zip(nodes, module.body))
    ast.fix_missing_locations(module)
    return path, compile(module, str(path), 'exec'), hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.source_root.resolve()
    buffers, files, bodies = original(root)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    group_path, group_code, group_body = group_constructor(root)
    hashes[str(group_path.relative_to(root))] = hashlib.sha256(group_path.read_bytes()).hexdigest()
    native = subprocess.run([str(args.binary.resolve()), '--oracle'], capture_output=True, text=True)
    native_group = subprocess.run([str(args.binary.resolve()), '--oracle-group'], capture_output=True, text=True)
    records = [json.loads(line) for line in native.stdout.splitlines()] if native.returncode == 0 else []
    assert native.returncode == 0 and len(records) == 240, (native.returncode, native.stderr)
    groups = [json.loads(line) for line in native_group.stdout.splitlines()] if native_group.returncode == 0 else []
    assert native_group.returncode == 0 and len(groups) == 96, (native_group.returncode, native_group.stderr)
    original_records, matches = [], []
    for record in records:
        w = weights(record)
        override = None if record['moe_override'] == 2 else bool(record['moe_override'])
        b = buffers(w, record['rows'], record['capacity'], prefill=bool(record['prefill']), moe_prefill=override)
        observed = compare(record, b)
        original_records.append(observed)
        matches.append(dict(rows=record['rows'], capacity=record['capacity'], prefill=record['prefill'], moe_override=record['moe_override'],
                            world=record['world'], tensors=len(observed['tensors']), exact_logical_tensor_match=True,
                            explicit_counts_diagnostic_suffix_bytes=4))
    original_groups, group_matches = [], []
    for record in groups:
        w = weights(record['roles'][0])
        w.mtp = object() if record['has_mtp'] else None
        env = dict(w=w, self=SimpleNamespace(), slots=record['slots'], depth=record['depth'],
                   prefill_rows=record['prefill_rows'], capacity=record['capacity'], Buffers=buffers,
                   converges=lambda unused: bool(record['converged']))
        exec(group_code, env)
        observed = [env['self'].buf, env['self'].mbuf, env['self'].pbuf]
        roles = []
        for want, obj in zip(record['roles'], observed):
            assert (want is None) == (obj is None)
            roles.append(None if obj is None else compare(want, obj))
        device = sum(r['device_tensor_bytes'] for r in roles if r is not None)
        pinned = sum(r['pinned_bytes'] for r in roles if r is not None)
        present = sum(r is not None for r in roles)
        assert device == record['device_tensor_bytes'] and device+present*4 == record['device_allocation_bytes'] and pinned == record['pinned_bytes']
        original_groups.append(dict(slots=record['slots'], depth=record['depth'], prefill_rows=record['prefill_rows'],
                                    capacity=record['capacity'], has_mtp=record['has_mtp'], converged=record['converged'], roles=roles))
        group_matches.append(dict(slots=record['slots'], depth=record['depth'], prefill_rows=record['prefill_rows'],
                                  capacity=record['capacity'], has_mtp=record['has_mtp'], converged=record['converged'],
                                  tensors=sum(len(r['tensors']) for r in roles if r is not None), exact_logical_tensor_match=True,
                                  explicit_counts_diagnostic_suffix_bytes=present*4))
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest() == sha for name, sha in hashes.items())
    proof = dict(scope='Original constructor/control metadata only; no torch import, numerical CPU model or physical CUDA execution',
                 binary_exit_code=native.returncode, group_binary_exit_code=native_group.returncode, exit_code=0, source_sha256=hashes, original_method_body_sha256=bodies,
                 original_group_constructor_statements_sha256=group_body, original_group_statement_count=5,
                 original_bodies_unchanged=True, cases=matches, group_cases=group_matches, complete_algorithm_parity_accepted=False,
                 collective_graph_selected=False, gpu_sdk_qualified=False, performance_accepted=False)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'native.stdout').write_text(native.stdout)
        (args.output/'native.stderr').write_text(native.stderr)
        (args.output/'native-group.stdout').write_text(native_group.stdout)
        (args.output/'native-group.stderr').write_text(native_group.stderr)
        (args.output/'original.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in original_records))
        (args.output/'original-group.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in original_groups))
        (args.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(dict(exit_code=0, cases=len(matches), group_cases=len(group_matches),
                         tensor_comparisons=sum(c['tensors'] for c in matches+group_matches), original_bodies_unchanged=True)))


if __name__ == '__main__':
    main()
