# SPDX-License-Identifier: MIT
"""Check changed qualification/shared-owner clients and full retained GPU text."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-ssm-lds-layout-normal-r627'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
commands=[]
for name,source in [('numerical-qualifier','ssm_lds_colour'),('historical-owner','ssm_tap_cache_model')]:
    out=B/name
    configure=['cmake','-G','Ninja','-S',R/'tools/qualification'/source,'-B',out,'-DCMAKE_BUILD_TYPE=Release']
    if name=='numerical-qualifier':configure+=['-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++']
    for step,args in [('configure',configure),('build',['cmake','--build',out,'--parallel','2']),('ctest',['ctest','--test-dir',out,'--output-on-failure','-j','2'])]:
        args=list(map(str,args));label=name+'-'+step
        with (H/(label+'.log')).open('xb') as log:
            code=subprocess.run(args,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=300).returncode
        commands.append(dict(label=label,argv=args,actual_exit_code=code))
        (H/'compatibility-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        print(json.dumps(commands[-1]),flush=True)
        if code:raise SystemExit(code)
assert '100% tests passed out of 5' in (H/'numerical-qualifier-ctest.log').read_text()
assert '100% tests passed out of 20' in (H/'historical-owner-ctest.log').read_text()
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('ssm_compat_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
obj=B/'numerical-qualifier/CMakeFiles/ssm_lds_colour.dir'/str(R/'tools/qualification/ssm-lds-colour-probe.hip').lstrip('/')
obj=Path(str(obj)+'.o')
images=extract_codeobjects(obj,H/'compatibility-images');assert len(images)==1
prior=json.loads((H.parent/'r622-ssm-lds-colour-model8k/build-receipt.json').read_bytes())
reference=R/prior['numerical_image']['path']
before={m['.name']:m for m in isa.metadata([reference])}
after={m['.name']:m for m in isa.metadata(images)}
assert before==after and len(before)==26
for name in before:assert function_extent(reference,name)[1:]==function_extent(images[0],name)[1:],name
record=dict(passed=True,GPU_used=False,model_inference=False,
    CPU_CTests=25,shared_C17_historical_clients_preserved=True,
    qualifier_uses_same_canonical_kernel_definition=True,
    qualifier_all26_full_GPU_functions_and_metadata_exact=True,
    numerical_object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
    numerical_image_sha256=hashlib.sha256(images[0].read_bytes()).hexdigest())
(H/'compatibility-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
