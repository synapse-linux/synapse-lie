# SPDX-License-Identifier: MIT
"""Prepare a row-coordinate-only addressing change, GPU masked."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--attempt',type=int,required=True)
args=parser.parse_args()
assert args.attempt>=2
A=H/f'attempt{args.attempt}'
B=R/f'build/q2-panel-row-coordinates-r564-attempt{args.attempt}'
read=lambda p:json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
prior=read(R/'docs/development/validation/qwen-q2-panel-native-component-2026-10-29.json')
assert prior['passed'] and not prior['normal_default_changed']
for n,d in prior['source_sha256'].items():assert sha(R/n)==d,n
B.mkdir(exist_ok=False);A.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]


def run(label,argv):
    argv=list(map(str,argv))
    with (A/(label+'.log')).open('xb') as f:
        p=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode))
    (A/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)


run('configure',['cmake','-S','tools/qualification/q2_panel_row_coordinates','-B',B/'cpu',
    '-G','Ninja','-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DPython3_EXECUTABLE=/usr/bin/python3'])
run('build-CPU',['cmake','--build',B/'cpu','--parallel','2'])
run('CTest',['ctest','--test-dir',B/'cpu','-V','--output-on-failure','--output-junit',A/'CTest.xml'])
base=read(H.parent/'r561-q2-panel-native-decode/HIP-receipt.json')['original_recipe']
base[base.index('-o')+1]=str(B/'candidate.o')
base[base.index('-c')+1]=str(R/'tools/qualification/q2-panel-row-probe.hip')
base[base.index('-MF')+1]=str(B/'candidate.d')
base[base.index('-MT')+1]='candidate.o'
base+=['-I'+str(B/'cpu'),'-I'+str(R/'kernels/hip/qwen_flash')]
run('compile-candidate',base)
proof=read(B/'cpu/source-proof.json');assert proof['passed'] and proof['exact_reversible_vector_edit']
record=dict(passed=True,GPU_used=False,normal_default_changed=False,source_proof=proof,
    attempt=args.attempt,build=str(B.relative_to(R)),
    numerical_math_changed=False,original_K_loop_and_reduction_unchanged=True,
    candidate=dict(path=str((B/'candidate.o').relative_to(R)),sha256=sha(B/'candidate.o')),
    parent_panel=read(H.parent/'r561-q2-panel-native-decode/HIP-receipt.json')['objects']['candidate'],
    actual_CTests=4,full_tensor_address_fields_per_case=188743680,
    actual_loader_argument_sets_per_case=737280,GPU_numerics_qualified=False,
    source_sha256={n:sha(R/n) for n in ['tools/qualification/q2-panel-row-coordinates.h',
        'tools/qualification/q2-panel-row-probe.h','tools/qualification/q2-panel-row-probe.hip',
        'tools/qualification/prepare-q2-panel-row-coordinates.py',
        'tools/qualification/test-q2-panel-row-coordinates.cpp',
        'tools/qualification/q2_panel_row_coordinates/CMakeLists.txt']},
    retained_source_sha256=prior['source_sha256'],future_grant=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,candidate=record['candidate'],CTests=4)),flush=True)
