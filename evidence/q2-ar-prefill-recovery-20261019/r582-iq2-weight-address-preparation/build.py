# SPDX-License-Identifier: MIT
"""Compile three isolated readers with retained flags; CPU checks, no GPU/model."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-iq2-weight-address-r582'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'commands.json').exists();B.mkdir(exist_ok=False)
history=[]
def run(label,argv,expect=0):
    with(H/(label+'.log')).open('xb')as stream:p=subprocess.run(argv,cwd=R,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
    history.append(dict(label=label,argv=list(map(str,argv)),actual_exit_code=p.returncode,expected_exit_code=expect))
    (H/'commands.json').write_text(json.dumps(history,indent=2)+'\n')
    assert p.returncode==expect,(label,p.returncode)
    print(json.dumps(dict(completed=label,actual_exit_code=p.returncode)),flush=True)
old=read(H.parent/'r521-iq2-feature-wave-output-preparation/commands.json')
argv=next(x['argv']for x in old if x['label']=='compile-current-control')
args=[];i=1
while i<len(argv):
    if argv[i]in ['-o','-c']:i+=2;continue
    args.append(argv[i]);i+=1
native=R/'kernels/hip/qwen_flash/iq2_feature_wide.hip'
probe=R/'tools/qualification/iq2-weight-address-probe.hip'
for role,source,extra in [('control',native,[]),('global32',probe,['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_WEIGHT_ADDRESS_MODE=1']),('buffer32',probe,['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_WEIGHT_ADDRESS_MODE=2'])]:
    run('compile-'+role,[argv[0],*args,*extra,'-o',str(B/(role+'.o')),'-c',str(source)])
run('configure-CPU',['cmake','-G','Ninja','-S',str(R/'tools/qualification/iq2_weight_address'),'-B',str(B/'cpu'),'-DCMAKE_BUILD_TYPE=Debug'])
run('build-CPU',['cmake','--build',str(B/'cpu'),'--parallel','2'])
run('CTest',['ctest','--test-dir',str(B/'cpu'),'-V','--output-on-failure'])
result=dict(passed=True,GPU_used=False,model_inference=False,normal_default_changed=False,
    normal_R580_inputs_unchanged=True,objects={role:dict(path=str((B/(role+'.o')).relative_to(R)),sha256=sha(B/(role+'.o')))for role in ['control','global32','buffer32']},
    source_sha256={str(p.relative_to(R)):sha(p)for p in [native,R/'kernels/hip/qwen_flash/iq2_paired_owner.inc',R/'include/lie/qwen_iq2_weight_address.h',R/'kernels/hip/qwen_flash/iq2_weight_buffer.hpp',probe,R/'tools/qualification/iq2-weight-address-probe.h',R/'tools/qualification/test-iq2-weight-address.c',R/'tools/qualification/iq2_weight_address/CMakeLists.txt',Path(__file__)]},
    native_control_equivalence_pending=True,actual_GPU_bytes_arrays_and_graphs_pending=True,mixed_route_timing_pending=True,future_grant=False)
active=read(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.json')
for name,d in active['source_sha256'].items():assert sha(R/name)==d,name
for name in ['qwen-control','qwen-candidate']:assert sha(R/active['local_inputs'][name])==active['staged_sha256'][name],name
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,objects=3,CPU_CTests=2,active_R580_unchanged=True)),flush=True)
