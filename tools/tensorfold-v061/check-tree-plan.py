# SPDX-License-Identifier: MIT
"""Compare C17 tree metadata with unchanged original host functions; no CUDA/model execution."""
from pathlib import Path
import argparse
import ast
import hashlib
import itertools
import json
import os
import random
import struct
import subprocess
import time
from typing import Sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    if not out.is_relative_to(root / 'evidence'):
        parser.error('Output must be a private worktree evidence directory')
    out.mkdir(exist_ok=False)
    proof = {'scope': 'CPU host scheduling metadata only; no model arithmetic, numerical '
             'forward, GPU/tree activation, context qualification or performance acceptance',
             'started_ns': time.time_ns(), 'exit_code': 125, 'errors': [], 'commands': [],
             'local_leak_detection': False, 'production_dispatch_selected': False}
    sources = ['include/lie/tree_plan.h', 'src/tree_plan.c', 'tests/test_tree_plan.c',
               'tools/tensorfold-v061/check-tree-plan.py']
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        original = root / 'third_party/tensorfold-v061-path'
        manifest = json.loads((original / 'manifest.json').read_text())
        name = 'src/tensorfold/cuda/kernels/gdn.py'; source = original / name
        if manifest['source_pin'] != '17c73e189f5e6a5304cda7ea37f086f9c49b4788' or digest(source) != manifest['files'][name]:
            raise RuntimeError('Pinned original planner differs')
        proof.update(original_engine_pin=manifest['source_pin'], original_planner_sha256=digest(source))
        tree = ast.parse(source.read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                     n.name in ('_order_slots', 'schedule', 'plan_host')]
        if len(functions) != 3:
            raise RuntimeError('Original host planner function inventory differs')
        oracle = {'Sequence': Sequence}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), oracle)
        rng = random.Random(1927); cases = []
        for n in range(1, 8):
            for parents in itertools.product(*(range(i) for i in range(1, n))):
                cases.append([[-1, *parents]])
        for _ in range(1200):
            n = rng.randint(1, 1024)
            cases.append([[-1, *(rng.randrange(i) for i in range(1, n))]])
        for _ in range(240):
            streams = []
            for _ in range(rng.randint(1, 12)):
                n = rng.randint(1, 128)
                streams.append([-1, *(rng.randrange(i) for i in range(1, n))])
            cases.append(streams)
        # Deep continuation-first combs compare depth-first and level choices.
        def comb(depth, length):
            parents = [-1]; spine = 0; sides = []
            for _ in range(depth):
                child = len(parents); parents.append(spine)
                sides.append(len(parents)); parents.append(spine); spine = child
            for leaf in sides:
                for _ in range(length):
                    parents.append(leaf); leaf = len(parents) - 1
            return parents
        for depth in (1, 2, 8, 16, 31, 32, 33, 34):
            for length in (0, 1, 8, 34):
                cases.append([comb(depth, length)])
        cases.extend([[[0]], [[-1, -1]], [[-1, 2, 0]], [[-1, -2]],
                      [[-1, 0], [-1, -1]], [[-1, 0], comb(34, 34)]])
        # Large chain metadata does not execute/admit these contexts on a GPU.
        for n in (8192, 65536, 262144, 1048576):
            cases.append([list(range(-1, n - 1))])
        fixture = out / 'original-host-plans.bin'
        valid = refused = fields = 0; statuses = {}
        with fixture.open('xb') as handle:
            handle.write(struct.pack('<II', 0x3150544c, len(cases)))
            for streams in cases:
                handle.write(struct.pack('<I', len(streams)))
                for parents in streams:
                    handle.write(struct.pack('<I', len(parents)))
                    handle.write(struct.pack('<' + 'i' * len(parents), *parents))
                try:
                    entries, starts, slots, most = oracle['plan_host'](streams)
                    handle.write(struct.pack('<III', 0, slots, most))
                    handle.write(struct.pack('<' + 'i' * len(entries), *entries))
                    handle.write(struct.pack('<' + 'i' * len(starts), *starts))
                    fields += len(entries) + len(starts); valid += 1
                except ValueError as error:
                    status = 7 if 'more than 32' in str(error) else 1
                    handle.write(struct.pack('<I', status)); refused += 1
                    statuses[str(status)] = statuses.get(str(status), 0) + 1
        proof.update(cases=len(cases), original_valid_cases=valid, original_refused_cases=refused,
                     original_refusal_statuses=statuses, original_int32_fields=fields,
                     fixture_sha256=digest(fixture), fixture_bytes=fixture.stat().st_size)
        env = dict(os.environ, LC_ALL='C', ASAN_OPTIONS='detect_leaks=0:halt_on_error=1',
                   UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
        for variant, compiler, extra in (('gcc', 'cc', []), ('clang', 'clang', []),
                                          ('asan-ubsan', 'cc', ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'])):
            executable = out / ('test-tree-plan-' + variant)
            commands = [[compiler, '-std=c17', '-O1', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
                         '-I' + str(root / 'include'), *extra, str(root / 'src/tree_plan.c'),
                         str(root / 'tests/test_tree_plan.c'), '-o', str(executable)],
                        [str(executable), str(fixture)]]
            for i, argv in enumerate(commands):
                with (out / f'{variant}-{i}.stdout.log').open('xb') as stdout, (out / f'{variant}-{i}.stderr.log').open('xb') as stderr:
                    result = subprocess.run(argv, stdout=stdout, stderr=stderr, env=env)
                proof['commands'].append({'variant': variant, 'argv': argv, 'exit_code': result.returncode})
                if result.returncode:
                    raise RuntimeError('Tree metadata fixture command failed: ' + variant + '-' + str(i))
            report = json.loads((out / f'{variant}-1.stdout.log').read_text())
            if (report['cases'], report['valid'], report['refused'], report['int32_fields_exact']) != (len(cases), valid, refused, fields):
                raise RuntimeError('C/original tree metadata coverage differs')
            proof.setdefault('completed_controls', {})[variant] = report
        # Keep the current production CMake/source snapshot frozen. This private
        # CTest registry runs the exact three already-built metadata fixtures.
        registry = out / 'ctest'; registry.mkdir()
        def cmake_literal(value):
            separator = '='
            while ']' + separator + ']' in value: separator += '='
            return '[' + separator + '[' + value + ']' + separator + ']'
        body = ['# SPDX-License-Identifier: MIT', 'cmake_minimum_required(VERSION 3.20)',
                'project(lie_tree_metadata_fixtures NONE)', 'enable_testing()']
        for variant in ('gcc', 'clang', 'asan-ubsan'):
            body.append('add_test(NAME tree-plan-' + variant + '-cpu COMMAND ' +
                        cmake_literal(str(out / ('test-tree-plan-' + variant))) + ' ' +
                        cmake_literal(str(fixture)) + ')')
        (registry / 'CMakeLists.txt').write_text('\n'.join(body) + '\n')
        for i, argv in enumerate((['cmake', '-S', str(registry), '-B', str(out / 'ctest-build')],
                                  ['ctest', '--test-dir', str(out / 'ctest-build'), '--output-on-failure'])):
            with (out / f'ctest-{i}.stdout.log').open('xb') as stdout, (out / f'ctest-{i}.stderr.log').open('xb') as stderr:
                result = subprocess.run(argv, stdout=stdout, stderr=stderr, env=env)
            proof['commands'].append({'variant': 'private-ctest', 'argv': argv, 'exit_code': result.returncode})
            if result.returncode:
                raise RuntimeError('Private focused CTest failed')
        proof['focused_ctest_suites_passed'] = 3
        if digest(source) != proof['original_planner_sha256']:
            raise RuntimeError('Pinned original source changed')
        proof['exit_code'] = 0
    except BaseException as error:
        proof['errors'].append({'type': type(error).__name__, 'message': str(error)})
    finally:
        proof['source_sha256'] = {name: digest(root / name) for name in sources}
        proof['ended_ns'] = time.time_ns(); (out / 'result.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof), flush=True)
    raise SystemExit(proof['exit_code'])


if __name__ == '__main__':
    main()
