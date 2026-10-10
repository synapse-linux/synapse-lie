# SPDX-License-Identifier: MIT
"""Compare bounded HOST capacity/live bytes against unchanged original methods."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

GIB = 1024**3
MAX = 2**64 - 1


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.source_root.resolve()
    source = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/capacity.py'
    gate_source = root/'third_party/tensorfold-v061-path/src/tensorfold/cuda/memory_gate.py'
    hashes = {str(p.relative_to(root)): sha(p) for p in (source, gate_source)}
    names = {'_meminfo', 'unified', 'reserve_bytes', 'available_bytes'}
    tree = ast.parse(source.read_text())
    methods = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in methods} == names
    original_bodies = {n.name: ast.dump(n, include_attributes=False) for n in methods}
    context = {}

    class FakePath:
        def __init__(self, name):
            assert name == '/proc/meminfo'

        def read_text(self):
            return context['meminfo']

    class Cuda:
        def mem_get_info(self):
            return context['free'], context['total']

        def get_device_properties(self, index):
            assert index == 0
            return SimpleNamespace(is_integrated=context['integrated'])

        def memory_reserved(self):
            return context['reserved']

        def memory_allocated(self):
            return context['allocated']

        def is_available(self):
            return True

    environ = {}
    namespace = {'Path': FakePath, 'os': SimpleNamespace(environ=environ), 'math': math, 'GIB': GIB}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), namespace)
    spec = importlib.util.spec_from_file_location('original_memory_live_gate', gate_source)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    torch = SimpleNamespace(cuda=Cuda())
    live = gate.torch_live(torch, namespace['available_bytes'])
    host = 'MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\nOther: 0 kB\n'
    hosts = [host, '', 'MemTotal: 1 kB\n', 'MemTotal: 10 kB\nMemAvailable: bad kB\n']
    reserves = ['', '2', '2.5', '  +2.25e0 \n', '1.999', 'nan', '129', '2_0']
    cases = []
    for total in (16*GIB, 40*GIB+1, 128*GIB+1, 2**53+7):
        for free in (0, total):
            for reserve in reserves:
                for integrated in (False, True):
                    for text in hosts:
                        cases.append(dict(total=total, free=free, reserved=2*GIB, allocated=GIB,
                                          integrated=integrated, reserve=reserve, meminfo=text))
    rng = random.Random(9186)
    for i in range(64):
        total = rng.randrange(8*GIB, 512*GIB)
        reserved = rng.randrange(0, total)
        cases.append(dict(total=total, free=rng.randrange(0, total+1), reserved=reserved,
                          allocated=rng.randrange(0, reserved+1), integrated=bool(i % 2),
                          reserve='', meminfo=host))
    # The pure byte ABI covers uint64. Python integer division rounds the
    # exact ratio to binary64; a cast-to-double before dividing differs here.
    for i in range(64):
        total = 9806342523898490004 if not i else rng.randrange(2**53, 2**64)
        cases.append(dict(total=total, free=total, reserved=MAX if i%8 == 0 else 2*GIB,
                          allocated=0 if i%8 == 0 else GIB, integrated=bool(i%2),
                          reserve='', meminfo=host))
    assert len(cases) == 640
    records = []
    invalid = overflow = 0
    for case in cases:
        context.clear()
        context.update(case)
        environ['TENSORFOLD_MEMORY_RESERVE_GIB'] = case['reserve']
        expected = None
        try:
            available = namespace['available_bytes'](torch)
            value = live()
            device_reserve = namespace['reserve_bytes'](case['total'])
            memory = namespace['_meminfo']()
            uses_host = memory is not None and case['integrated']
            selected = namespace['reserve_bytes'](memory['MemTotal'], host=True) if uses_host else device_reserve
            expected = dict(available=available, live=value, device_reserve=device_reserve,
                            selected_reserve=selected, uses_host=int(uses_host))
        except ValueError:
            invalid += 1
        argv = [str(args.binary.resolve()), '--oracle', str(case['free']), str(case['total']),
                str(case['reserved']), str(case['allocated']), str(int(case['integrated'])),
                case['reserve'], case['meminfo']]
        process = subprocess.run(argv, capture_output=True, text=True)
        assert process.returncode == 0, (argv, process.returncode, process.stdout, process.stderr)
        native = json.loads(process.stdout)
        if expected is None:
            assert native['status'] == 1, (case, native)
        elif any(n > MAX for n in expected.values()):
            overflow += 1
            assert native['status'] == 7, (case, expected, native)
        else:
            assert native == dict(status=0, **expected), (case, expected, native)
        records.append(dict(input=case, original=expected, native=native, binary_exit_code=process.returncode))
    assert all(sha(root/name) == digest for name, digest in hashes.items())
    assert original_bodies == {n.name: ast.dump(n, include_attributes=False) for n in methods}
    result = dict(exit_code=0, scope='HOST bounded Linux ASCII memory counters/options and actual original capacity/torch_live arithmetic; no GPU or CPU model forward',
                  source_sha256=hashes, original_bodies_unchanged=True, original_gate_module_loaded_unchanged=True,
                  binary_sha256=sha(args.binary.resolve()), cases=records, invalid_option_cases=invalid,
                  representational_refusals=overflow, physical_memory_fit_qualified=False,
                  whole_cohort_policy_selected=False, complete_algorithm_parity_accepted=False, performance_accepted=False)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(exit_code=0, cases=len(records), invalid_option_cases=invalid,
                         original_bodies_unchanged=True, gpu_forward=False, cpu_model_forward=False)))


if __name__ == '__main__':
    main()
