# SPDX-License-Identifier: MIT
"""Rebuild collective admission C17 units, retaining verified numerical objects."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

REPLACEMENTS = {'lie_cuda_qwen_collective': [
    'src/cuda_qwen_collective.c', 'src/cuda_qwen_collective_forward.c',
    'src/cuda_qwen_collective_policy.c'],
    'lie_cuda_sampling_contract': ['src/cuda_sampling_contract.c']}
ADDITIONS = {'lie_cache_policy': ['src/cache_policy.c'],
             'lie_memory_gate': ['src/memory_gate.c'],
             'lie_prompt_policy': ['src/prompt_policy.c']}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build(source, sdk, old_source, artifacts_path, output):
    output.mkdir(exist_ok=False)
    commands, compiled, dependencies = [], [], {}

    def run(argv):
        result = subprocess.run(argv, cwd=output)
        commands.append({'argv': argv, 'exit_code': result.returncode})
        (output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if result.returncode:
            raise SystemExit(result.returncode)

    artifacts = json.loads(artifacts_path.read_text())
    baseline = {Path(n).name: h for n, h in artifacts.items() if n.endswith('.a')}
    assert set(baseline) == {p.name for p in sdk.glob('*.a')}, 'SDK archive inventory differs'
    for name, h in artifacts.items():
        assert digest(sdk.parent/name) == h, 'Qualified artifact changed: '+name

    # Audit project dependencies for every retained archive/object. Header
    # changes must rebuild their C17 consumers too, even if their .c is equal.
    replaced_objects = {target: {Path(p).name+'.o' for p in paths}
                        for target, paths in REPLACEMENTS.items()}
    for archive in sorted(baseline):
        target = archive[3:-2]
        folder = sdk/'CMakeFiles'/(target+'.dir')
        depfiles = sorted(folder.rglob('*.o.d'))
        assert depfiles, 'Missing qualified dependency records: '+archive
        for depfile in depfiles:
            obj = depfile.name[:-2]
            if obj in replaced_objects.get(target, set()):
                continue
            found = 0
            for token in shlex.split(depfile.read_text().replace('\\\n', ' ')):
                p = Path(token)
                if p.is_absolute() and p.is_relative_to(old_source):
                    name = str(p.relative_to(old_source))
                    assert digest(p) == digest(source/name), 'Retained object dependency changed: '+name
                    dependencies[name] = digest(p)
                    found += 1
            assert found, 'No project dependencies for '+str(depfile)
    (output/'retained-dependencies.json').write_text(json.dumps(dependencies, indent=2, sort_keys=True)+'\n')

    def compile_object(target, name):
        flags_target = 'lie_memory_gate' if target == 'lie_prompt_policy' else target
        flag_file = sdk/'CMakeFiles'/(flags_target+'.dir')/'flags.make'
        fields = dict(line.split(' = ', 1) for line in flag_file.read_text().splitlines() if ' = ' in line)
        assert '-std=c17' in fields['C_FLAGS'], 'Expected qualified C17 compiler options'
        obj = output/'objects'/target/(Path(name).name+'.o')
        obj.parent.mkdir(parents=True, exist_ok=True)
        argv = ['/usr/bin/cc']
        for field in ('C_DEFINES', 'C_INCLUDES', 'C_FLAGS'):
            argv += shlex.split(fields[field].replace(str(old_source), str(source)))
        if target == 'lie_prompt_policy':
            argv += ['-fno-fast-math', '-ffp-contract=off']
        run(argv+['-c', str(source/name), '-o', str(obj)])
        compiled.append({'target': target, 'source': name, 'language': 'C17',
                         'flags_file_sha256': digest(flag_file), 'object_sha256': digest(obj)})
        return obj

    for name in baseline:
        shutil.copyfile(sdk/name, output/name)
    members = {}
    for target, paths in {**REPLACEMENTS, **ADDITIONS}.items():
        archive = output/('lib'+target+'.a')
        if target in ADDITIONS:
            assert not archive.exists(), 'New archive unexpectedly existed'
        before = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() if archive.exists() else []
        replaced = {Path(p).name+'.o' for p in paths}
        retained = {name: hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest()
                    for name in before if name not in replaced}
        expected = list(before)
        for path in paths:
            name = Path(path).name+'.o'
            assert before.count(name) in (0, 1), 'Duplicate archive member'
            obj = compile_object(target, path)
            run(['ar', 'r', str(archive), str(obj)])
            if name not in expected:
                expected.append(name)
        run(['ranlib', str(archive)])
        after = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
        assert after == expected, 'Archive member order differs'
        for name, h in retained.items():
            assert hashlib.sha256(subprocess.check_output(['ar', 'p', str(archive), name])).hexdigest() == h
        members[archive.name] = {'before': before, 'after': after, 'retained_member_sha256': retained}

    bench = compile_object('synapse-lie-bench', 'tools/cuda-bench.c')

    def expanded(items):
        for item in items:
            if item.startswith('@'):
                yield from expanded(shlex.split((sdk/item[1:]).read_text()))
            else:
                yield item

    old = list(expanded(shlex.split((sdk/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
    indices = [i for i, item in enumerate(old) if item.startswith('lib') and item.endswith('.a')]
    assert indices, 'Missing frozen benchmark link inventory'
    link, i, count = [], 0, 0
    while i < len(old):
        item = old[i]
        if item.startswith('-Wl,--dependency-file='):
            i += 1
            continue
        if item == '-o':
            link += ['-o', str(output/'synapse-lie-bench')]
            i += 2
            continue
        if i == indices[0]:
            link.append('-Wl,--start-group')
        if item.startswith('lib') and item.endswith('.a'):
            assert (output/item).is_file(), 'Missing linked archive: '+item
            link.append(str(output/item))
        elif item == 'CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':
            link.append(str(bench))
            count += 1
        elif item.startswith('CMakeFiles/') and item.endswith('.o'):
            assert (sdk/item).is_file()
            link.append(str(sdk/item))
        else:
            link.append(item)
        if i == indices[-1]:
            link += [str(output/('lib'+target+'.a')) for target in ADDITIONS]
            link.append('-Wl,--end-group')
        i += 1
    assert count == 1, 'Actual benchmark object was not replaced'
    run(link)
    current = {p.name: digest(p) for p in output.iterdir()
               if p.is_file() and (p.suffix == '.a' or p.name == 'synapse-lie-bench')}
    changed = sorted(n for n, h in baseline.items() if current[n] != h)
    assert changed == ['liblie_cuda_qwen_collective.a', 'liblie_cuda_sampling_contract.a'], 'Unexpected changed qualified archive'
    assert len(compiled) == 8, 'Unexpected C17 compilation inventory'
    summary = {'exit_code': 0, 'compiled': compiled, 'compiled_c17_units': len(compiled),
               'numerical_units_recompiled': 0, 'changed_archives': changed,
               'added_archives': sorted('lib'+target+'.a' for target in ADDITIONS),
               'retained_archives': sorted(set(baseline)-set(changed)),
               'retained_project_dependencies': len(dependencies), 'gpu_model_forward': False,
               'binary': str(output/'synapse-lie-bench'), 'binary_sha256': digest(output/'synapse-lie-bench')}
    for name, value in [('artifacts.json', current), ('members.json', members), ('summary.json', summary)]:
        (output/name).write_text(json.dumps(value, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'sdk', 'old-source', 'artifacts', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source, args.sdk, args.old_source, args.artifacts, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'compiled'}), flush=True)
