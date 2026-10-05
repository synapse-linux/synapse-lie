# SPDX-License-Identifier: MIT
"""Recompile an explicit source delta; retain all other qualified SDK archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for key in ('source', 'sdk', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
a = p.parse_args()
old_source = a.sdk.parent / 'source'
a.output.mkdir(exist_ok=False)
changed = {
    'lie_cuda_linear_cycle_contract': ['src/cuda_linear_cycle_contract.c'],
    'lie_cuda_linear_cycle': ['src/cuda_linear_cycle.c'],
    'lie_cuda_attn_block_contract': ['src/cuda_attn_block_contract.c'],
    'lie_cuda_attn_block': ['src/cuda_attn_block.c', 'kernels/cuda/attn_check.cu'],
    'lie_cuda_attn_layer_contract': ['src/cuda_attn_layer_contract.c'],
    'lie_cuda_qwen_graph_contract': ['src/cuda_qwen_graph_contract.c'],
    'lie_cuda_qwen_graph': ['src/cuda_qwen_graph.c'],
}
commands = []


def run(argv):
    result = subprocess.run(argv, cwd=a.output)
    commands.append({'argv': argv, 'exit_code': result.returncode})
    (a.output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)


for path in sorted(a.sdk.glob('*.a')):
    shutil.copyfile(path, a.output / path.name)
for target, paths in changed.items():
    flags_dir = a.sdk / 'CMakeFiles' / (target + '.dir')
    fields = {}
    for line in (flags_dir / 'flags.make').read_text().splitlines():
        if ' = ' in line:
            k, v = line.split(' = ', 1)
            fields[k] = v.replace(str(old_source), str(a.source))
    archive = a.output / ('lib' + target + '.a')
    members = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    for path in paths:
        lang = 'CUDA' if path.endswith('.cu') else 'C'
        compiler = '/usr/local/cuda/bin/nvcc' if lang == 'CUDA' else '/usr/bin/cc'
        includes = fields[lang + '_INCLUDES']
        if lang == 'CUDA':
            options = shlex.split(includes)
            if len(options) != 2 or options[0] != '--options-file':
                raise RuntimeError('Unexpected SDK CUDA include representation')
            includes = (a.sdk / options[1]).read_text().replace(str(old_source), str(a.source))
        name = Path(path).name + '.o'
        if members.count(name) != 1:
            raise RuntimeError('Original archive member differs: ' + target + '/' + name)
        obj = a.output / 'objects' / target / name
        obj.parent.mkdir(parents=True, exist_ok=True)
        argv = [compiler] + shlex.split(fields[lang + '_DEFINES']) + shlex.split(includes)
        argv += shlex.split(fields[lang + '_FLAGS']) + ['-c', str(a.source / path), '-o', str(obj)]
        run(argv)
        run(['ar', 'r', str(archive), str(obj)])
    if subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines() != members:
        raise RuntimeError('Private archive member inventory changed')
    run(['ranlib', str(archive)])

link = a.sdk / 'CMakeFiles/synapse-lie-bench.dir'
objects = shlex.split((link / 'objects1.rsp').read_text())
objects = [str(a.sdk / item) if not Path(item).is_absolute() else item for item in objects]
libs = shlex.split((link / 'linkLibs.rsp').read_text())
# Relative archives resolve in the private output, in the original link order.
if any(item.startswith(str(a.sdk)) and item.endswith('.a') for item in libs):
    raise RuntimeError('Unexpected absolute SDK archive reference')
run(['/usr/bin/g++'] + objects + ['-o', str(a.output / 'synapse-lie-bench')] + libs +
    ['-L/usr/local/cuda/targets/sbsa-linux/lib/stubs', '-L/usr/local/cuda/targets/sbsa-linux/lib'])
artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in a.output.iterdir()
             if path.is_file() and (path.suffix == '.a' or path.name == 'synapse-lie-bench')}
(a.output / 'artifacts.json').write_text(json.dumps(artifacts, indent=2) + '\n')
print(json.dumps({'exit_code': 0, 'replaced_archives': list(changed),
                  'compiled_translation_units': sum(map(len, changed.values())),
                  'model_forward': False}), flush=True)
