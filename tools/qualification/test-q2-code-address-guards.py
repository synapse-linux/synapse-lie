# SPDX-License-Identifier: MIT
"""Actual compiler refusals for private Q2 transport envelopes; no GPU run."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
a=p.parse_args();build=a.build.resolve();out=a.output.resolve();out.mkdir(exist_ok=False)
obj,=list((build/'CMakeFiles/q2_global32.dir').rglob('q2_code_address.hip.o'))
command=subprocess.check_output(['ninja','-C',str(build),'-t','commands',str(obj.relative_to(build))],text=True).strip()
argv=shlex.split(command);assert argv[0].endswith('/clang++')
drop={'-o','-MF','-MT'};base=[];i=0
while i<len(argv):
    if argv[i] in drop:i+=2;continue
    if argv[i] in ('-c','-MD'):i+=1;continue
    base.append(argv[i]);i+=1
base.append('-fsyntax-only')
cases=[('missing_capability','-DLIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC=1',
        '-DLIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC=0','private qualification only'),
       ('invalid_mode','-DLIE_QWEN_Q2_CODE_ADDRESS_MODE=1',
        '-DLIE_QWEN_Q2_CODE_ADDRESS_MODE=0','Explicit global32 or buffer128'),
       ('wrong_target','--offload-arch=gfx1151','--offload-arch=gfx1100','requires gfx1151'),
       ('mixed_axis',None,'-DLIE_QWEN_Q2_PALETTE_STAGE_DIAGNOSTIC=1','Do not combine private Q2 code transport')]
records=[]
for name,old,new,needle in cases:
    args=base.copy()
    if old is None:args.insert(1,new)
    else:assert args.count(old)==1;args[args.index(old)]=new
    r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=60)
    (out/(name+'.stdout.log')).write_text(r.stdout)
    (out/(name+'.stderr.log')).write_text(r.stderr)
    assert r.returncode!=0 and needle in r.stderr,(name,r.returncode,r.stderr[-500:])
    records.append(dict(name=name,argv=args,actual_exit_code=r.returncode,
        required_diagnostic=needle,required_diagnostic_observed=True))
result=dict(passed=True,CPU_only=True,GPU_used=False,expected_compiler_refusals=records,
    numerical_GPU_qualification=False,performance_assessed=False)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,expected_compiler_refusals=len(records))))
