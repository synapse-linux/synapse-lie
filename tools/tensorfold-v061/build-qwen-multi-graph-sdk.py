# SPDX-License-Identifier: MIT
"""Link original multi graph C17 ownership using unchanged qualified numerical archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for key in ('source', 'sdk', 'archive-base', 'output'):
    p.add_argument('--'+key, type=Path, required=True)
a = p.parse_args()
old_source = a.sdk.parent/'source'
a.output.mkdir(exist_ok=False)
commands = []
changes = {
    'lie_cuda_attn_multi_contract': [('src/cuda_attn_multi_contract.c', False)],
    'lie_cuda_attn_block_contract': [('src/cuda_attn_block_multi_contract.c', True)],
    'lie_cuda_attn_block': [('src/cuda_attn_block_multi.c', True)],
    'lie_cuda_attn_layer_contract': [('src/cuda_attn_layer_contract.c', False)],
    'lie_cuda_attn_layer': [('src/cuda_attn_layer_multi.c', True)],
    'lie_cuda_qwen_graph_contract': [('src/cuda_qwen_graph_contract.c', False), ('src/cuda_qwen_graph_tables.c', True)],
    'lie_cuda_qwen_graph': [('src/cuda_qwen_graph.c', False)],
    'lie_cuda_qwen_session': [('src/cuda_qwen_session.c', False)],
}


def run(argv):
    code = subprocess.run(argv, cwd=a.output).returncode
    commands.append(dict(argv=argv, exit_code=code))
    (a.output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    if code:
        raise SystemExit(code)


def compile_object(target, path):
    # The new multi contract archive has no predecessor CMake flags directory.
    # Its C17 contract options are the same attn-block contract options used by
    # the preceding source-bound build. No numerical unit is recompiled here.
    flags_target = 'lie_cuda_attn_block_contract' if target == 'lie_cuda_attn_multi_contract' else target
    fields = {}
    for line in (a.sdk/'CMakeFiles'/(flags_target+'.dir')/'flags.make').read_text().splitlines():
        if ' = ' in line:
            key, value = line.split(' = ', 1)
            fields[key] = value.replace(str(old_source), str(a.source))
    obj = a.output/'objects'/target/(Path(path).name+'.o')
    obj.parent.mkdir(parents=True, exist_ok=True)
    argv = ['/usr/bin/cc'] + shlex.split(fields['C_DEFINES']) + shlex.split(fields['C_INCLUDES'])
    argv += shlex.split(fields['C_FLAGS'])
    run(argv+['-c', str(a.source/path), '-o', str(obj)])
    return obj


def expanded(items):
    for item in items:
        if item.startswith('@'):
            yield from expanded(shlex.split((a.sdk/item[1:]).read_text()))
        else:
            yield item


for path in sorted(a.archive_base.glob('*.a')):
    shutil.copyfile(path, a.output/path.name)
member_proof = {}
for target, paths in changes.items():
    archive = a.output/('lib'+target+'.a')
    before = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    expected = list(before)
    for path, added in paths:
        name = Path(path).name+'.o'
        if before.count(name) != (0 if added else 1):
            raise RuntimeError('Unexpected original archive member: '+target+'/'+name)
        obj = compile_object(target, path)
        run(['ar', 'r', str(archive), str(obj)])
        if added:
            expected.append(name)
    after = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    if after != expected:
        raise RuntimeError('Private archive member inventory differs: '+target)
    run(['ranlib', str(archive)])
    member_proof[archive.name] = dict(before=before, after=after)

# Preserve the qualified bench's objects/compiler/runtime options. The frozen
# link description predates the three multi libraries; group static archives
# to resolve their new C-only composition dependencies without new kernels.
old = list(expanded(shlex.split((a.sdk/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
archive_indices = [i for i, item in enumerate(old) if item.startswith('lib') and item.endswith('.a')]
if not archive_indices:
    raise RuntimeError('Missing original static dependency inventory')
extras = ['liblie_cuda_attn_multi.a', 'liblie_cuda_attn_multi_contract.a', 'liblie_row_tables.a']
if any(item in old for item in extras):
    raise RuntimeError('Unexpected multi dependency in frozen link description')
link = []
i = 0
while i < len(old):
    item = old[i]
    if item.startswith('-Wl,--dependency-file='):
        i += 1
        continue
    if item == '-o':
        link += ['-o', str(a.output/'synapse-lie-bench')]
        i += 2
        continue
    if i == archive_indices[0]:
        link.append('-Wl,--start-group')
    if item.startswith('lib') and item.endswith('.a'):
        if not (a.output/item).is_file():
            raise RuntimeError('Missing private SDK dependency: '+item)
        link.append(str(a.output/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):
        link.append(str(a.sdk/item))
    else:
        link.append(item)
    if i == archive_indices[-1]:
        link += [str(a.output/item) for item in extras] + ['-Wl,--end-group']
    i += 1
run(link)

artifacts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir()
             if p.is_file() and (p.suffix == '.a' or p.name == 'synapse-lie-bench')}
(a.output/'artifacts.json').write_text(json.dumps(artifacts, indent=2)+'\n')
(a.output/'members.json').write_text(json.dumps(member_proof, indent=2)+'\n')
print(json.dumps(dict(exit_code=0, changed_archives=sorted(member_proof),
    compiled_production_units=sum(map(len, changes.values())), numerical_units_recompiled=0,
    linked_bench=True, gpu_model_forward=False)), flush=True)
