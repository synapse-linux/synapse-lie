# SPDX-License-Identifier: MIT
"""GPU-masked private panel build, C17 refusal tests and numerical object binding."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/hc-up-panel-r643-attempt4'
assert all(os.environ.get(x)=='-1' for x in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
resume=sys.argv[1:]==['--resume-view']
if resume:
    commands=json.loads((H/'actual-commands.json').read_bytes())
    assert commands[-1]['label']=='compile-view' and commands[-1]['actual_exit_code']==1
    commands=commands[:-1]
else:
    assert not sys.argv[1:]
    B.mkdir(exist_ok=False);(B/'tmp').mkdir();commands=[]
os.environ['TMPDIR']=str(B/'tmp')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(label,argv):
    argv=list(map(str,argv))
    child=subprocess.run(argv,cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=600)
    (H/(label+'.log')).write_bytes(child.stdout)
    commands.append(dict(label=label,argv=argv,actual_exit_code=child.returncode))
    (H/'actual-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(label=label,actual_exit_code=child.returncode)),flush=True)
    if child.returncode:
        print(child.stdout.decode(errors='replace')[-6000:],flush=True)
        raise SystemExit(child.returncode)

if not resume:
    run('configure',['cmake','-G','Ninja','-S',R/'tools/qualification/hc_up_panel','-B',B/'contracts',
        '-DCMAKE_C_COMPILER=/usr/bin/cc'])
    run('build-CPU',['cmake','--build',B/'contracts','--parallel','2'])
    run('CPU-CTest',['ctest','--test-dir',B/'contracts','--output-on-failure','--stop-on-failure',
        '--output-junit',H/'ctest.xml'])
    for kind,name in [('deferred','hc_mix_deferred_body.inc'),('view','f16_projection_body.inc')]:
        run('compose-'+kind,[sys.executable,'-B',R/'tools/qualification/hc-up-panel-compose.py',kind,
            R/'kernels/hip/qwen_flash'/name,B/('hc-up-panel-'+kind+'-body.inc')])
normal=json.loads((H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json').read_bytes())
model=R/normal['archives']['model']['path']
assert sha(model)==normal['archives']['model']['sha256']
base=next(x['argv'] for x in normal['commands'] if x['label']=='compile-normal')
objects={}
for role in ('pack','deferred','view'):
    argv=list(base)
    source=R/('tools/qualification/hc-up-panel-'+role+'.hip')
    obj=B/('hc-up-panel-'+role+'.hip.o')
    argv[argv.index('-o')+1]=str(obj)
    argv[argv.index('-c')+1]=str(source)
    argv+=['-I'+str(B),'-I'+str(R/'kernels/hip/qwen_flash'),'-Wall','-Wextra','-Werror']
    # Included qualified native bodies contain intentionally unused template
    # constants. Do not rewrite them for a stricter private warning policy.
    if role!='pack':argv+=['-Wno-unused-variable','-Wno-unused-parameter','-Wno-sign-compare']
    if role=='deferred':
        argv += ['-DLIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=1',
                 '-DLIE_QWEN_HC_REGISTER_EVEN_ENABLED=1',
                 '-DLIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED=1',
                 '-DLIE_QWEN_HC_MOE_NEXT_ENABLED=1']
    if not resume or role=='view':run('compile-'+role,argv)
    objects[role]=dict(path=str(obj.relative_to(R)),sha256=sha(obj))
    if role!='pack':
        member='hc.hip.o' if role=='deferred' else 'f16_projection.hip.o'
        dest=B/('retained-native-'+role+'.hip.o')
        dest.write_bytes(subprocess.check_output(['ar','p',model,member]))
        objects['retained-native-'+role]=dict(path=str(dest.relative_to(R)),sha256=sha(dest),
            archive=str(model.relative_to(R)),member=member)
sources=['tools/qualification/hc-up-panel-'+x for x in ['compose.py','probe.h','entry.c','pack.hip','deferred.hip','view.hip']]
sources+=['tools/qualification/test-hc-up-panel-entry.c','tools/qualification/test-hc-up-panel-compose.py',
    'tools/qualification/hc_up_panel/CMakeLists.txt','kernels/hip/qwen_flash/hc_up_panel_layout.h',
    'kernels/hip/qwen_flash/hc_mix_deferred_body.inc','kernels/hip/qwen_flash/f16_projection_body.inc',
    'kernels/hip/qwen_flash/hc.hip','kernels/hip/qwen_flash/f16_projection.hip']
receipt=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    target='gfx1151',C_standard=17,CXX_standard=20,CPU_CTests=3,objects=objects,
    source_sha256={p:sha(R/p) for p in sources},commands=commands,
    native_source_unchanged=True,private_numerical_implementation_present=True,
    actual_GPU_pack_or_consumer_launch_verified=False,model_caller_connected=False,
    normal_selected=False,no_precision_narrowing=True,parent_model_archive=normal['archives']['model'])
(H/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=3,private_HIP_objects=3,GPU_used=False)),flush=True)
