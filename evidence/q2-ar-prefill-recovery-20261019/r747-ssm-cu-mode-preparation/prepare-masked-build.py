# SPDX-License-Identifier: MIT
"""Local-only closed source/archive export; no admission, SSH or GPU build."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile

H=Path(__file__).resolve().parent
ROOT=H.parents[2];Q=ROOT/'tools/qualification';K=ROOT/'kernels/hip/qwen_flash'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
assert read(H/'qualification-archive-audit.json')['passed']
assert read(H/'build-audit-CPU-thermal/result.json')['exit_code']==0
seeds=['ssm-cu-mode-compose.py','ssm-grid4-fixed-compose.py','ssm-grid4-fixed-probe.hip',
    'ssm-grid4-fixed-entry.inc','test-ssm-grid4-fixed-entry.cpp','ssm-cu-mode-probe.hip',
    'ssm-cu-mode-probe.h','test-ssm-cu-mode-compose.py','ssm-cu-mode-audit.py',
    'test-ssm-cu-mode-audit.py','ssm-cu-mode-qualification-compose.py',
    'test-ssm-cu-mode-qualification.py','capture-loaded-main.cpp',
    'amdgpu_function_isa.py','hip_codeobjects.py']
pending=[Q/name for name in seeds]
for name in ('ssm_cu_mode','ssm_cu_mode_component'):
    pending.extend(p for p in(Q/name).iterdir()if p.is_file())
pending.extend([K/'f16_projection.hip',K/'f16_projection_body.inc',
    ROOT/'src/models/qwen_f16_projection.c',ROOT/'src/models/qwen_ssm_component.c'])
selected=set();missing=set()
generated={'ssm-cu-mode-preamble.inc','ssm-cu-mode-body.inc','ssm-cu-mode-kernel.inc',
    'ssm-cu-mode-entry.inc','ssm-full-tokens-symbols.h','ssm-grid4-fixed-body.inc',
    'ssm-grid4-fixed-entry.inc','ssm-grid4-fixed-kernel.inc'}
while pending:
    p=pending.pop().resolve()
    if p in selected:continue
    assert p.is_relative_to(ROOT)and p.is_file(),p
    raw=p.read_bytes();assert b'\0'not in raw and len(raw)<512*1024,p
    selected.add(p);text=raw.decode()
    for include in re.findall(r'^\s*#\s*include\s*"([^"\n]+)"',text,re.M):
        choices=[(base/include).resolve()for base in (p.parent,ROOT/'include',Q,K)]
        found=[f for f in choices if f.is_file()and f.is_relative_to(ROOT)]
        if found:pending.append(found[0])
        elif include not in generated and not (include.startswith('ssm-')and include.endswith('-symbols.h')):
            missing.add((str(p.relative_to(ROOT)),include))
    if p.suffix=='.py':
        for name in re.findall(r"['\"]([a-zA-Z0-9_./-]+\.(?:py|cpp|c|hip|hpp|h|inc|json))['\"]",text):
            choices=[(base/name).resolve()for base in (p.parent,Q,ROOT)]
            found=[f for f in choices if f.is_file()and f.is_relative_to(ROOT)]
            if found:pending.append(found[0])
assert not missing,sorted(missing)
selected.add(H/'build-ssm.py')
package=H/'masked-build-inputs';package.mkdir(exist_ok=True)
mapping={str(p.relative_to(ROOT)):p for p in selected if p!=H/'build-ssm.py'}
mapping['build-ssm.py']=H/'build-ssm.py'
archives=read(H/'qualification-archive-audit.json')['archives']
for old,new in [('libgufo_qwen38_flash_next.a','native-control.a'),('liblie_qwen_matrix.a','native-matrix.a')]:
    row=archives[old];p=ROOT/row['path'];assert sha(p)==row['sha256']
    mapping[new]=p
for name,p in mapping.items():
    out=package/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
sys.path.insert(0,str(Q))
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('ssm_native_roles',Q/'ssm-cu-mode-audit.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
image=H/'native-images/co00.hsaco'
roles=m.roles(m.metadata(image,'/usr/bin/llvm-readelf'),candidate=False)
member=next(x for x in read(H/'qualification-archive-audit.json')['selected_native_members']if x['member']=='f16_projection.hip.o')
contract=dict(schema='lie.ssm-cu-mode-masked-build-inputs.v1',target='gfx1151',wave=32,
    native_object_sha256=member['sha256'],native_image_sha256=sha(image),
    native_function_sha256={role:hashlib.sha256(function_extent(image,row['.name'])[2]).hexdigest()for role,row in roles.items()},
    native_symbols={role:row['.name']for role,row in roles.items()},
    native_archive=dict(path='native-control.a',sha256=sha(mapping['native-control.a'])),
    matrix_archive=dict(path='native-matrix.a',sha256=sha(mapping['native-matrix.a'])),
    input_sha256={name:sha(p)for name,p in mapping.items()},
    numerical_translation_units_to_compile=1,native_numerical_recompile=False,
    intended_CTests=6,GPU_workload_planned=False,normal_default_changed=False,
    GPU_admission=False,predecessor_pending='R746 strong closure/release and fresh live checks',future_grant=False)
(package/'input-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
inventory={str(p.relative_to(package)):dict(bytes=p.stat().st_size,sha256=sha(p))for p in package.rglob('*')if p.is_file()}
(H/'masked-build-inputs.json').write_text(json.dumps(inventory,indent=2)+'\n')
with tarfile.open(H/'masked-build-workspace.tar.gz','w:gz')as output:
    for name,row in sorted(inventory.items()):
        info=tarfile.TarInfo(name);info.size=row['bytes'];info.mode=0o644;info.mtime=0
        output.addfile(info,io.BytesIO((package/name).read_bytes()))
record=dict(passed=True,scope='Local-only masked build source/archive export',
    source_files=len(selected),input_files=len(inventory),input_bytes=sum(x['bytes']for x in inventory.values()),
    package_bytes=(H/'masked-build-workspace.tar.gz').stat().st_size,
    package_sha256=sha(H/'masked-build-workspace.tar.gz'),inventory_sha256=sha(H/'masked-build-inputs.json'),
    original_archive_hashes={name:sha(mapping[name])for name in ('native-control.a','native-matrix.a')},
    numerical_source_or_values_changed=False,native_numerical_recompile=False,
    candidate_HIP_compiled=False,GPU_tested=False,remote_stage=False,GPU_admission=False,
    six_CTests_planned_not_executed=True,R746_frozen_sources_unchanged=True,future_grant=False)
(H/'masked-build-export.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
