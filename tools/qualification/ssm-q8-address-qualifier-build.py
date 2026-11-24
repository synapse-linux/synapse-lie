# SPDX-License-Identifier: MIT
"""Link the unchanged R575/R576 device objects into complete qualification clients."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r577-ssm-q8-address-qualifier'
B=R/'build/q2-ssm-q8-address-qualifier-r577'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

prep=read(R/'docs/development/validation/qwen-ssm-q8-native-address-preparation-2026-10-29.json')
raw=read(R/'docs/development/validation/qwen-ssm-q8-address-preparation-2026-10-29.json')
num=prep['objects']['candidate'];copy=raw['object']
for entry in (num,copy):assert sha(R/entry['path'])==entry['sha256']
spec=importlib.util.spec_from_file_location('q8_link_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
metadata=isa.metadata([R/prep['images']['candidate']['path']])
bound=[row['.name'] for row in metadata if 'SsmConvBoundaryKernel' in row['.name']];assert len(bound)==1
symbols=dict(NATIVE=prep['resources']['matched-native64']['symbol'],GLOBAL=prep['resources']['global32']['symbol'],
    BUFFER=prep['resources']['buffer32']['symbol'],BOUNDARY=bound[0])
configure=['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_q8_address_component'),'-B',str(B),
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DLIE_SSM_NUMERICAL_OBJECT='+str(R/num['path']),'-DLIE_SSM_NUMERICAL_SHA256='+num['sha256'],
    '-DLIE_SSM_RAW_OBJECT='+str(R/copy['path']),'-DLIE_SSM_RAW_SHA256='+copy['sha256']]
configure+=['-DLIE_SSM_'+k+'_SYMBOL='+v for k,v in symbols.items()]
commands=[]
for name,argv in [('configure',configure),('build',['cmake','--build',str(B),'--parallel','2']),
    ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])]:
    with (H/(name+'.log')).open('xb') as log:
        p=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,cwd=R,timeout=600)
    commands.append(dict(label=name,argv=argv,actual_exit_code=p.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(name,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)
fixtures={}
for role,name in [('global32','lie-ssm-q8-address-1'),('buffer32','lie-ssm-q8-address-2'),('raw','lie-ssm-q8-transport')]:
    exe=B/name;p=subprocess.run([str(exe),'--build-info'],capture_output=True,timeout=20)
    (H/(role+'-masked-preflight.log')).write_bytes(p.stdout)
    assert p.returncode==0 and not json.loads(p.stdout)['performance_assessed']
    fixtures[role]=dict(path=str(exe.relative_to(R)),sha256=sha(exe),build_info=json.loads(p.stdout))
record=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,raw_probe_recompiled=False,
    numerical_object=num,raw_object=copy,symbols=symbols,fixtures=fixtures,commands=commands,
    actual_GPU_numerics_qualified=False,performance_assessed=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,fixtures={k:v['sha256'] for k,v in fixtures.items()})),flush=True)
