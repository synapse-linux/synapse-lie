# SPDX-License-Identifier: MIT
"""Refuse missing/skipped CTests and altered actual link compilation records."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile

spec = importlib.util.spec_from_file_location('word_link', Path(__file__).with_name('indexer-word-operator-link.py'))
link = importlib.util.module_from_spec(spec)
spec.loader.exec_module(link)
refused = []


def reject(name, fn):
    try:
        fn()
    except (ValueError, KeyError):
        refused.append(name)
    else:
        raise AssertionError('Accepted defect: '+name)


with tempfile.TemporaryDirectory(prefix='indexer-word-link-method-') as temporary:
    root = Path(temporary)
    client = root/'build/client'
    client.mkdir(parents=True)
    path = client/'compile_commands.json'
    commands = []
    for name, count in link.COMPILES.items():
        source = (client/name if name == 'indexer-word-gpu.cpp' else
            root/'src/models'/name if name in ('qwen_indexer_pair.c', 'qwen_indexer.c', 'qwen_launch.c')
            else root/'tools/qualification'/name)
        args = ['cc', '-std=c17' if name.endswith('.c') else '-std=c++20', '-UNDEBUG',
                '-fno-fast-math', '-ffp-contract=off']
        if name == 'indexer-word-gpu.cpp':
            args.append('--offload-arch=gfx1151')
        commands.extend(dict(file=str(source), arguments=args[:]) for _ in range(count))
    def compile_check(rows):
        path.write_text(json.dumps(rows))
        return link.compiled(path, root)
    assert len(compile_check(commands)) == 22
    for i, row in enumerate(commands):
        bad = copy.deepcopy(commands)
        bad[i]['file'] = str(root/Path(row['file']).name)
        reject('compile-path-'+str(i), lambda: compile_check(bad))
        bad = copy.deepcopy(commands)
        bad[i]['arguments'] = [v for v in row['arguments'] if not v.startswith('-std=')]
        reject('compile-language-'+str(i), lambda: compile_check(bad))
    reject('missing compile', lambda: compile_check(commands[:-1]))
    reject('extra compile', lambda: compile_check(commands+[commands[0]]))
    for flag in ('--offload-arch=gfx1151', '-ffp-contract=off', '-fno-fast-math'):
        bad = copy.deepcopy(commands)
        bad[0]['arguments'].remove(flag)
        reject('host-fixture-'+flag, lambda: compile_check(bad))
    junit = root/'tests.xml'
    cases = [f'<testcase name="{name}"/>' for name in sorted(link.TESTS)]
    def test_check(rows):
        junit.write_text('<testsuite>'+''.join(rows)+'</testsuite>')
        return link.tests(junit)
    assert test_check(cases) == len(link.TESTS)
    reject('missing CTest', lambda: test_check(cases[:-1]))
    reject('duplicate CTest', lambda: test_check(cases+[cases[0]]))
    for i in range(len(cases)):
        for failure in ('failure', 'error', 'skipped'):
            bad = cases[:]
            bad[i] = bad[i].replace('/>', f'><{failure}/></testcase>')
            reject('CTest-'+str(i)+'-'+failure, lambda: test_check(bad))
print(json.dumps(dict(passed=True, refused_mutations=len(refused), actual_compile_records_fixture=22,
    numerical_objects_recompiled=False, GPU_used=False, performance_measured=False)))
