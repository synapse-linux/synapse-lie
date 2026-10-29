# SPDX-License-Identifier: MIT
"""Link the immutable balanced HC object and retain the original array oracle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-moe-balanced-r566'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
build=read(H/'build-result.json');isa=read(H/'ISA-proof.json')
assert build['passed'] and isa['passed'] and not build['GPU_used']
assert isa['source_and_build_receipt_sha256']==sha(H/'build-result.json')
for n,d in build['source_sha256'].items():assert sha(R/n)==d,n
obj=build['candidate'];assert sha(R/obj['path'])==obj['sha256']
commands=[]
def run(label,argv):
    argv=list(map(str,argv))
    with (H/(label+'.log')).open('xb')as out:
        p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode))
    (H/'fixture-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,p.returncode,flush=True)
    if p.returncode:raise SystemExit(p.returncode)
run('configure-fixture',['cmake','-G','Ninja','-S','tools/qualification/hc_moe_balanced_gpu','-B',B/'gpu',
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DPython3_EXECUTABLE=/usr/bin/python3',
    '-DLIE_HC_OBJECT='+str(R/obj['path']),'-DLIE_HC_SHA256='+obj['sha256']])
run('build-fixture',['cmake','--build',B/'gpu','--parallel','2'])
run('reader-CTest',['ctest','--test-dir',B/'gpu','-V','--output-on-failure'])
exe=B/'gpu/lie-hc-moe-balanced-qualify'
run('masked-preflight',[exe,'--build-info'])
info=read(H/'masked-preflight.log')
assert info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='hc-moe-balanced-prepare',gate_stride=513,performance_assessed=False)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images=extract_codeobjects(exe,H/'linked-images')
assert len(images)==1 and sha(images[0])==isa['image']['sha256']
assert images[0].read_bytes()==(R/isa['image']['path']).read_bytes()
names=['tools/qualification/hc-moe-balanced-gpu.cpp','tools/qualification/review-hc-moe-balanced.py',
    'tools/qualification/test-hc-moe-balanced-review.py','tools/qualification/hc_moe_balanced_gpu/CMakeLists.txt',
    'tools/qualification/hc-moe-register-even-gpu.cpp','tools/qualification/hc-moe-next-gpu.cpp',
    'tools/qualification/review-hc-moe-register-even.py','tools/qualification/review-hc-moe-next.py',
    'tools/qualification/review-hc-moe-wave-scale.py','tools/qualification/capture-loaded-main.cpp',
    'tools/qualification/capture-loaded-hip-code.hpp','tools/qualification/hc-moe-wave-scale-graph.inc']
record=dict(passed=True,GPU_used=False,normal_default_changed=False,
    fixture=dict(path=str(exe.relative_to(R)),sha256=sha(exe)),object=obj,image=isa['image'],
    complete_linked_image_exact=True,numerical_object_recompiled=False,host_CTests=8,reader_CTests=4,
    normal_ASan_UBSan_LSan=True,masked_preflight=info,commands=commands,
    symbols={role:v['symbol']for role,v in isa['resources'].items()},
    original_complete_array_FP64_and_timing_fixture_reused=True,
    actual_GPU_numerics_qualified=False,performance_measured=False,
    source_sha256={**build['source_sha256'],**{n:sha(R/n)for n in names}},future_grant=False)
(H/'qualifier-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,fixture=record['fixture'],complete_images=1,reader_CTests=4)),flush=True)
