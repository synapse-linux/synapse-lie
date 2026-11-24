# SPDX-License-Identifier: MIT
"""Reuse the exact R657 numerical objects; link full-image capture and checks."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r657-q2-grid4-preparation'
B=R/'build/q2-grid4-component-r658';OLD=R/'build/q2-grid4-r657'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
prep_path=R/'docs/development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json'
prep=read(prep_path);audit=read(P/'static-audit.json')
assert prep['passed']and not prep['GPU_used']and read(P/'verification.json')['passed']
for section in ['source_sha256','test_and_fixture_source_sha256']:
    for name,want in prep[section].items():assert sha(R/name)==want,name
native,=OLD.rglob('routed.hip.o');candidate,=OLD.rglob('q2-grid4-probe.hip.o')
assert sha(native)==audit['original_object_sha256'] and sha(candidate)==audit['candidate_object_sha256']
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q2_grid4_component'),'-B',str(B),
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DLIE_Q2_NATIVE_OBJECT='+str(native),'-DLIE_Q2_CANDIDATE_OBJECT='+str(candidate)],
    ['cmake','--build',str(B),'--parallel','1']]
results=[]
for i,cmd in enumerate(commands):
    with(H/('build-'+str(i)+'.log')).open('x')as log:
        child=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
    results.append(dict(argv=cmd,actual_exit_code=child.returncode))
    (H/'build-commands.json').write_text(json.dumps(results,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)
assert sha(native)==audit['original_object_sha256'] and sha(candidate)==audit['candidate_object_sha256']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
from amdgpu_function_isa import function_extent
old=read(P.parent/'r656-selected-kernel-intake/q2-current.json')
pins={};contracts={}
for role,path,symbol in [('parent',R/audit['original_image'],old['symbol']),
                         ('candidate',R/audit['candidate_image'],audit['candidate_symbol'])]:
    _,_,body=function_extent(path,symbol)
    pins[role]=dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size,
        symbol=symbol,display_name=subprocess.check_output(['c++filt',symbol],text=True).strip())
    contracts[role]=dict(path=str(path),symbol=symbol,function_sha256=hashlib.sha256(body).hexdigest())
binary=B/'lie-q2-grid4-component'
embedded=verify_expected_codeobjects(binary,H/'composed-images',contracts)
spec=importlib.util.spec_from_file_location('grid4_fixture',R/'tools/qualification/q2-grid4-compose.py')
composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
fixture=B/'q2-grid4-component.cpp'
assert fixture.read_bytes()==composer.fixture((R/'tools/qualification/q2-wave-gpu.cpp').read_bytes())
preflight=subprocess.run([str(binary),'--build-info'],capture_output=True,text=True,timeout=30)
(H/'masked-preflight.json').write_text(preflight.stdout)
assert preflight.returncode==0 and not preflight.stderr
info=json.loads(preflight.stdout)
assert info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='q2-grid4',
    timing_conditioning_calls=2,timing_repeats=8,performance_assessed=False)
source_files=['tools/qualification/q2_grid4_component/CMakeLists.txt',
    'tools/qualification/review-q2-grid4.py','tools/qualification/review-q2-grid4-window.py',
    'tools/qualification/test-q2-grid4-review.py','tools/qualification/review-q2-code-reuse.py',
    'tools/qualification/q2-array-oracle.py','tools/qualification/review-attention-mask-union-run.py',
    'tools/qualification/capture-loaded-main.cpp','tools/qualification/capture-loaded-hip-code.hpp']
out=dict(passed=True,GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,
    client=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size,
        build_info=info,images=pins,embedded_images=embedded,composed_source_sha256=sha(fixture),parent_kind='native'),
    numerical_objects_reused_exact=True,original42_functions_preserved=True,
    objects=dict(native=dict(path=str(native.relative_to(R)),sha256=sha(native)),
        candidate=dict(path=str(candidate.relative_to(R)),sha256=sha(candidate))),
    prior_preparation_sha256=sha(prep_path),source_sha256={n:sha(R/n)for n in source_files},
    prior_source_sha256=prep['source_sha256'],commands=results,
    actual_loaded_module_capture=False,normal_default_changed=False,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,clients=1,numerical_objects_reused_exact=True,
    complete_image_roles_verified=2,typed_descriptor_capture_check=True)))
