# SPDX-License-Identifier: MIT
"""Reject unowned/combined modes and preserve all established include modes."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'source-contract-result.json').exists()
current=R/'kernels/hip/qwen_flash/iq2_paired_owner.inc';parent=H/'parent-paired-owner.inc'
assert sha(parent)==read(H/'parent-source.raw.json')['sha256']
commands=read(H/'commands.json');sample=next(x['argv']for x in commands if x['label']=='compile-global32')
compiler=sample[0];checks=[]
for label,macros in [('normal',[]),('retained-wave-output',['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION=1']),('retained-half-stage',['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION=1'])]:
    outputs=[subprocess.run([compiler,'-E','-P','-x','c++',*macros,str(p)],cwd=R,capture_output=True,check=True).stdout for p in [parent,current]]
    assert outputs[0]==outputs[1],label
    checks.append(dict(test=label+'-original-token-identity',passed=True,sha256=hashlib.sha256(outputs[0]).hexdigest()))
args=[];i=0
while i<len(sample):
    if sample[i]in ['-o','-c']:i+=2;continue
    args.append(sample[i]);i+=1
probe=str(R/'tools/qualification/iq2-weight-address-probe.hip')
refusals=[('missing-private',[s for s in args if s!='-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1'],'private numerical qualifier only'),
    ('BN64',[s.replace('LIE_IQ2_FEATURE_WIDE_TILE_ROWS=128','LIE_IQ2_FEATURE_WIDE_TILE_ROWS=64')for s in args],'Only the reached BN128'),
    ('mode-zero',[s.replace('LIE_IQ2_WEIGHT_ADDRESS_MODE=1','LIE_IQ2_WEIGHT_ADDRESS_MODE=0')for s in args],'Select one private IQ2 address mode'),
    ('combined-output',[*args,'-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION=1'],'Do not combine IQ2 addressing'),
    ('combined-half-stage',[*args,'-DLIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION=1'],'Do not combine IQ2 addressing'),
    ('unsupported-target',[s.replace('--offload-arch=gfx1151','--offload-arch=gfx1100')for s in args],'Private IQ2 weight resources require gfx1151')]
for label,argv,message in refusals:
    call=subprocess.run([*argv,'-fsyntax-only',probe],cwd=R,capture_output=True,text=True,timeout=60)
    (H/(label+'.log')).write_text(call.stdout+call.stderr)
    assert call.returncode!=0 and message in call.stderr,(label,call.returncode)
    checks.append(dict(test=label,actual_exit_code=call.returncode,expected_refusal=True))
call=subprocess.run([compiler,'-E','-P','-x','c++','-DLIE_IQ2_FEATURE_ADDRESS_QUALIFICATION=1',str(current)],cwd=R,capture_output=True,text=True,timeout=30)
(H/'unowned-include.log').write_text(call.stdout+call.stderr)
assert call.returncode!=0 and 'isolated numerical qualifier only'in call.stderr
checks.append(dict(test='unowned-include',actual_exit_code=call.returncode,expected_refusal=True))
active=read(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.json')
for p,d in active['source_sha256'].items():assert sha(R/p)==d,p
record=dict(passed=True,CPU_only=True,GPU_used=False,checks=checks,native_and_retained_private_tokens_exact=True,
    normal_CMake_and_selected_model_unchanged=True,active_R580_protected_sources_unchanged=True,
    normal_default_changed=False,source_sha256=sha(Path(__file__)),future_grant=False)
(H/'source-contract-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,original_include_modes=3,compiler_refusals=7,active_R580_unchanged=True)),flush=True)
