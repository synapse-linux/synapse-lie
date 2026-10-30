# SPDX-License-Identifier: MIT
"""Wrong numerical envelopes must fail the actual HIP template instantiation."""
import json
import os
from pathlib import Path
import shlex
import subprocess

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r614-ssm-input-buffer-preparation'
B=R/'build/q2-ssm-input-buffer-r614'
assert all(os.environ.get(k)=='-1' for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
source=R/'tools/qualification/ssm-input-buffer-probe.hip'
rows=json.loads((B/'compile_commands.json').read_text())
row=next(r for r in rows if Path(r['file'])==source)
args=shlex.split(row['command']);clean=[];i=0
while i<len(args):
    if args[i]in('-o','-MF','-MT','-MQ'):i+=2;continue
    if args[i]in('-c','-MD','-MMD'):i+=1;continue
    if args[i]!=str(source):clean.append(args[i])
    i+=1
clean+=['-I'+str(R/'tools/qualification'),'-fsyntax-only']
base=source.read_text()
base=base.replace('"../../kernels/hip/qwen_flash/attention_fixed_surface.hip"',
                  '"'+str(R/'kernels/hip/qwen_flash/attention_fixed_surface.hip')+'"')
base=base.replace('"../../kernels/hip/qwen_flash/f16_projection_body.inc"',
                  '"'+str(R/'kernels/hip/qwen_flash/f16_projection_body.inc')+'"')
mutants={
    'wrong_address':('constexpr int AddressMode=2;','constexpr int AddressMode=1;'),
    'wrong_feature_tile':('template<int BM=256,','template<int BM=128,'),
    'wrong_wave_partition':('int WM=8,int WN=1,','int WM=4,int WN=2,'),
    'not_private':('#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1',
                   '#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 0')}
out=[];directory=H/'guard-mutants-final';directory.mkdir()
for name,(old,new)in mutants.items():
    assert base.count(old)==1
    p=directory/(name+'.hip');p.write_text(base.replace(old,new))
    argv=clean+[str(p)]
    call=subprocess.run(argv,cwd=row['directory'],capture_output=True,timeout=90)
    (directory/(name+'.stdout')).write_bytes(call.stdout)
    (directory/(name+'.stderr')).write_bytes(call.stderr)
    assert call.returncode!=0 and (b'static assertion failed'in call.stderr or
        name=='not_private'and b'SSM Q8 addressing requires the private numerical qualifier'in call.stderr),(name,call.stderr)
    out.append(dict(defect=name,actual_exit_code=call.returncode,correctly_refused=True,argv=argv))
(H/'guard-tests-final.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
    real_HIP_instantiation_refusals=out,numerical_object_recompiled=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,wrong_envelopes_refused=len(out))))
