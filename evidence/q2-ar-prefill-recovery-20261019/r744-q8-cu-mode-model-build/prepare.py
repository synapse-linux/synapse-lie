# SPDX-License-Identifier: MIT
"""Pin selected linker inputs and package only C17/model glue plus qualified CU object."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r742-q8-cu-mode-build';N=E/'r718-attention-tagged-normal-preparation';C=E/'r743-q8-cu-mode-component'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert read(C/'verification.json')['passed'] and read(C/'verification.json')['full_array_CPU_replay']
plan=read(O/'masked-build-plan.json');qualified=O/plan['label']/'workspace';q=read(qualified/'build-receipt.json')
assert q['passed'] and read(O/'verification.json')['passed']
parent=read(N/'build-receipt.json')
original='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace'
refs=set()
for recipe in parent['link_commands'].values():
    for arg in recipe['argv']:
        if arg.endswith(('.o','.a')) and not arg.startswith('-'):
            path=Path(arg)if arg.startswith('/')else Path(recipe['cwd'])/arg
            assert str(path).startswith(original+'/');refs.add(str(path))
pins=[]
for name in sorted(refs):
    local=R/name.removeprefix(original+'/');assert local.is_file()
    pins.append(dict(path=name,bytes=local.stat().st_size,sha256=sha(local)))
label='lie-q8-cu-mode-model-build-20261105-r744'
source=(O/'build-controller.py').read_text().replace(plan['label'],label).replace(
    'synapse-lie.q8-cu-mode-build.v1','synapse-lie.q8-cu-mode-model-build.v1')
tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='INSTALLED'for t in n.targets))
installed=ast.literal_eval(node.value)+[p['path']for p in pins]
assert len(set(installed))==len(installed)
lines=source.splitlines(True);lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(installed)+'\n']
(H/'build-controller.py').write_text(''.join(lines))
for name in ('owned-build-helpers.py','helper-preservation.json','build-controller-base.py','test-build-method.py',
             'launch-build.py','drive-build.py','collect-build.py'):
    shutil.copyfile(O/name,H/name)
(H/'build-case.py').write_text((O/'build-case.py').read_text().replace('build-corrected.py','build-model.py'))
(H/'external-build-check.py').write_text((O/'external-build-check.py').read_text().replace(plan['label'],label))
names={'LICENSE','third_party/gufo-NOTICE','tools/qualification/q8-cu-mode-model-submit.c',
    'tools/qualification/q8-cu-mode-model-residency.hip','tools/qualification/test-q8-cu-mode-model.c',
    'tools/qualification/test-q8-cu-mode-model-key.cpp','tools/qualification/q8_cu_mode_model/CMakeLists.txt',
    'tools/qualification/q8-cu-mode-probe.h','tools/qualification/q8-compact-scales-binding.h',
    'tools/qualification/q8-k-row-pairs-binding.h','src/models/qwen_vector.c',
    'tools/qualification/hip_codeobjects.py','tools/qualification/amdgpu_function_isa.py'}
names.update(str(p.relative_to(R))for p in(R/'include').rglob('*.h'))
mapping={n:R/n for n in names};mapping.update({'build-model.py':H/'build-model.py',
    'candidate.o':qualified/'candidate.o','parent-build-receipt.json':N/'build-receipt.json'})
package=H/'package-inputs';package.mkdir(exist_ok=False)
for name,path in mapping.items():
    target=package/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
images=sorted((N/'automatic-model-images').glob('*.hsaco'));assert len(images)==38
contract=dict(parent_workspace=original,retained_link_inputs=pins,parent_image_sha256=[sha(x)for x in images],
    candidate_object_sha256=sha(qualified/'candidate.o'),candidate_image_sha256=q['contract']['images']['candidate']['sha256'],
    candidate_symbol=q['contract']['symbols']['candidate'],numerical_object_recompile=False,
    source_sha256={str(p.relative_to(R)):sha(p)for p in mapping.values()},
    exact_component_qualification_sha256=sha(C/'verification.json'))
(package/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
(H/'contract.json').write_bytes((package/'contract.json').read_bytes())
inventory={str(p.relative_to(package)):dict(bytes=p.stat().st_size,sha256=sha(p))for p in package.rglob('*')if p.is_file()}
(H/'workspace-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
with tarfile.open(H/'workspace.tar.gz','w:gz')as output:
    for name,pin in sorted(inventory.items()):
        info=tarfile.TarInfo(name);info.size=pin['bytes'];info.mode=0o644
        output.addfile(info,io.BytesIO((package/name).read_bytes()))
(H/'workspace-export.json').write_text(json.dumps(dict(passed=True,GPU_used=False,qualifier_link_planned=True,
    numerical_recompile_planned=False,native_control_recompile_planned=False,
    archive_sha256=sha(H/'workspace.tar.gz'),manifest_sha256=sha(H/'workspace-inputs.json'),
    source_sha256=contract['source_sha256'],input_files=len(inventory)),indent=2)+'\n')
print(json.dumps(dict(passed=True,input_files=len(inventory),existing_link_inputs=len(pins),GPU_used=False)))
