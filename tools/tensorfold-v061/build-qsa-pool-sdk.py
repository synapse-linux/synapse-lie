# SPDX-License-Identifier: MIT
"""Rebuild the separate prompt pool/rows stages into the qualified model SDK."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for key in ('source', 'sdk', 'archive-base', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
old_source = a.sdk.parent / 'source'
a.output.mkdir(exist_ok=False)
commands = []


def run(argv):
    code = subprocess.run(argv, cwd=a.output).returncode
    commands.append({'argv': argv, 'exit_code': code})
    (a.output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if code:
        raise SystemExit(code)


def compile_object(target, path, suffix='', sanitizer=False):
    fields = {}
    for line in (a.sdk / 'CMakeFiles' / (target + '.dir') / 'flags.make').read_text().splitlines():
        if ' = ' in line:
            k, v = line.split(' = ', 1)
            fields[k] = v.replace(str(old_source), str(a.source))
    lang = 'CUDA' if path.endswith('.cu') else 'C'
    includes = fields[lang + '_INCLUDES']
    if lang == 'CUDA':
        options = shlex.split(includes)
        if len(options) != 2 or options[0] != '--options-file':
            raise RuntimeError('Unexpected SDK CUDA include representation')
        includes = (a.sdk / options[1]).read_text().replace(str(old_source), str(a.source))
    obj = a.output / 'objects' / (target + suffix) / (Path(path).name + '.o')
    obj.parent.mkdir(parents=True, exist_ok=True)
    compiler = '/usr/local/cuda/bin/nvcc' if lang == 'CUDA' else '/usr/bin/cc'
    argv = [compiler] + shlex.split(fields[lang + '_DEFINES']) + shlex.split(includes)
    argv += shlex.split(fields[lang + '_FLAGS'])
    if sanitizer and lang == 'C':
        argv += ['-fsanitize=address,undefined', '-fno-omit-frame-pointer']
    if target.startswith('test-') and lang == 'C':
        argv += ['-UNDEBUG']
    run(argv + ['-c', str(a.source / path), '-o', str(obj)])
    return obj


def expanded(items):
    for item in items:
        if item.startswith('@'):
            yield from expanded(shlex.split((a.sdk / item[1:]).read_text()))
        else:
            yield item


def link(target, objects, output, sanitizer=False):
    old = list(expanded(shlex.split((a.sdk / 'CMakeFiles' / (target + '.dir') / 'link.txt').read_text())))
    argv = []
    used = set()
    i = 0
    while i < len(old):
        item = old[i]
        if item.startswith('-Wl,--dependency-file='):
            i += 1
            continue
        if item == '-o':
            argv += ['-o', str(a.output / output)]
            i += 2
            continue
        if item in objects:
            argv.append(str(objects[item]))
            used.add(item)
        elif item.startswith('CMakeFiles/') and item.endswith('.o'):
            if objects:
                raise RuntimeError('Unexpected diagnostic link object: ' + item)
            argv.append(str(a.sdk / item))
        elif item.startswith('lib') and item.endswith('.a'):
            if not (a.output / item).is_file():
                raise RuntimeError('Missing private SDK archive: ' + item)
            argv.append(str(a.output / item))
        else:
            argv.append(item)
        i += 1
    if used != set(objects):
        raise RuntimeError('Diagnostic link object inventory differs')
    if sanitizer:
        argv += ['-fsanitize=address,undefined']
    run(argv)


for path in sorted(a.archive_base.glob('*.a')):
    shutil.copyfile(path, a.output / path.name)
changed = {
    'lie_cuda_qsa': ['kernels/cuda/qsa_score.cu'],
    'lie_cuda_qsa_contract': ['src/cuda_qsa_score_contract.c'],
    'lie_cuda_attn_block': ['src/cuda_attn_block.c'],
}
for target, paths in changed.items():
    archive = a.output / ('lib' + target + '.a')
    members = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    for path in paths:
        if members.count(Path(path).name + '.o') != 1:
            raise RuntimeError('Original archive member differs')
        obj = compile_object(target, path)
        run(['ar', 'r', str(archive), str(obj)])
    if subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() != members:
        raise RuntimeError('Private archive member inventory changed')
    run(['ranlib', str(archive)])
link('synapse-lie-bench', {}, 'synapse-lie-bench')

for target, paths in {
    'test-cuda-qsa-score': ['tests/test_cuda_qsa_score.c', 'tests/cuda_qsa_score_reference.cu', 'tests/cuda_qsa_reference.cu'],
    'test-cuda-attn-tiles': ['tests/test_cuda_attn_tiles.c'],
}.items():
    reference = {path: compile_object(target, path) for path in paths if path.endswith('.cu')}
    for suffix, sanitizer in [('', False), ('-asan', True)]:
        objects = {}
        for path in paths:
            obj = reference[path] if path in reference else compile_object(target, path, suffix, sanitizer)
            objects['CMakeFiles/' + target + '.dir/' + path + '.o'] = obj
        link(target, objects, target + suffix, sanitizer)
artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in a.output.iterdir()
             if path.is_file() and (path.suffix == '.a' or path.name == 'synapse-lie-bench' or path.name.startswith('test-cuda-'))}
(a.output / 'artifacts.json').write_text(json.dumps(artifacts, indent=2) + '\n')
print(json.dumps({'exit_code': 0, 'replaced_archives': list(changed), 'compiled_production_units': 3,
                  'diagnostic_host_sanitizers': 'Test C objects only; full ARM64 contracts qualified separately',
                  'model_forward': False}), flush=True)
