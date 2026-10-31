# SPDX-License-Identifier: MIT
"""Link immutable numerical objects into a complete HC qualifier; CPU only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

R=Path(__file__).resolve().parents[3]
H=Path(__file__).resolve().parent
E=H.parent
B=R/'build/hc-down-packed-component-r680'
assert all(os.environ.get(k)=='-1' for k in
    ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects,verify_expected_codeobjects
from amdgpu_function_isa import function_extent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def meta(p):
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(p)],text=True)
    return {x['.name']:x for x in yaml.safe_load(text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']}
active=read(E/'r677-iq2-header-reuse-model8k/window-plan.json')
def frozen():
    for group in ('source_sha256','analysis_source_sha256'):
        for name,want in active[group].items():assert sha(R/name)==want,name
frozen()
numeric=read(E/'r679-hc-down-packed-preparation/build-result.json')['object']
audit=read(E/'r679-hc-down-packed-preparation/ISA-audit.json')
fallback=read(E/'r497-hc-down-reuse-component/build-result.json')['exact_native_fallback_object']
for x in (numeric,fallback):assert sha(R/x['path'])==x['sha256']
fallback_images=extract_codeobjects(R/fallback['path'],H/'fallback-images')
assert len(fallback_images)==1
fallback_image=fallback_images[0]
current=E/'r654-ssm-grid4-normal-preparation/normal-complete-images/co17.hsaco'
old,new=meta(current),meta(fallback_image)
assert len(old)==len(new)==2 and old==new
for name in old:assert function_extent(current,name)[2]==function_extent(fallback_image,name)[2],name
commands=[]
steps=[('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/hc_down_packed_component'),
    '-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DLIE_NUMERICAL_OBJECT='+str(R/numeric['path']),'-DLIE_NUMERICAL_SHA256='+numeric['sha256'],
    '-DLIE_FALLBACK_OBJECT='+str(R/fallback['path']),'-DLIE_FALLBACK_SHA256='+fallback['sha256']]),
    ('build',['cmake','--build',str(B),'--parallel','2']),
    ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1'])]+[('preflight-'+str(i),[str(B/('lie-hc-down-packed-'+str(i)+'-qualify')),'--build-info'])for i in (0,1)]
for label,argv in steps:
    with (H/(label+'.log')).open('xb') as stream:
        result=subprocess.run(argv,cwd=R,stdout=stream,stderr=subprocess.STDOUT,timeout=900)
    commands.append(dict(label=label,argv=argv,actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,result.returncode,flush=True)
    if result.returncode:raise SystemExit(result.returncode)
frozen()
binaries={}
for ref in (0,1):
    binary=B/('lie-hc-down-packed-'+str(ref)+'-qualify')
    roles={k:dict(path=str(R/audit['image']['path']),symbol=audit['resources'][v]['symbol'],
        function_sha256=audit['resources'][v]['ISA']['code_sha256'])for k,v in
        [('parent','native'if ref==0 else'matched'),('candidate','wide')]}
    fallback_symbol,=[x for x in old if 'HcDownSiluHalfKernel'in x]
    roles['fallback']=dict(path=str(fallback_image),symbol=fallback_symbol,
        function_sha256=hashlib.sha256(function_extent(fallback_image,fallback_symbol)[2]).hexdigest())
    linked=verify_expected_codeobjects(binary,H/('linked-images-'+str(ref)),roles)
    binaries[str(ref)]=dict(binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary)),
        expected_loaded_images=roles,exact_linked_images=linked,
        function_symbols={k:roles[k]['symbol']for k in ('parent','candidate')},
        build_info=read(H/('preflight-'+str(ref)+'.log')))
record=dict(passed=True,GPU_used=False,numerical_object_rebuilt=False,
    exact_numerical_object=numeric,exact_native_fallback_object=fallback,
    native_fallback_current_R654_functions_exact=2,native_fallback_current_R654_metadata_exact=True,
    binaries=binaries,CPU_CTests=4,commands=commands,
    fixture_composition=read(B/'hc-down-packed-fixture-body.composition.json'),
    reader_composition=read(B/'review-hc-down-packed-base.composition.json'),
    independent_reader=dict(path=str((B/'review-hc-down-packed.py').relative_to(R)),sha256=sha(B/'review-hc-down-packed.py')),
    independent_base_reader=dict(path=str((B/'review-hc-down-packed-base.py').relative_to(R)),sha256=sha(B/'review-hc-down-packed-base.py')),
    full_GPU_numerics_qualified=False,performance_measured=False,new_GPU_scope_admitted=False,
    R677_frozen_sources_unchanged=True,selected='R654',normal_default_changed=False,MTP_paused=True)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=4,numerical_object_rebuilt=False,all_loaded_images_pinned=True)))
