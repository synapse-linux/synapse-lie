# SPDX-License-Identifier: MIT
"""Build one allocation-origin fixture over the exact qualified numerical object."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/output-origin-r686'
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
a=read(E/'r682-output-fixed-preparation/ISA-audit.json');old=read(E/'r683-output-fixed-component/build-result.json')['binaries']['0']
assert sha(R/a['object']['path'])==a['object']['sha256']
assert sha(R/old['binary']['path'])==old['binary']['sha256']
args=['cmake','-G','Ninja','-S',str(R/'tools/qualification/output_origin_component'),'-B',str(B),
 '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3','-DLIE_NUMERICAL_OBJECT='+str(R/a['object']['path'])]
for role in ['native','full']:args+=['-DLIE_OUTPUT_'+role.upper()+'_SYMBOL='+a['resources'][role]['symbol']]
commands=[]
for label,argv in [('configure',args),('build',['cmake','--build',str(B),'-j','2']),
 ('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1']),
 ('preflight',[str(B/'lie-output-origin-qualify'),'--build-info'])]:
 with(H/(label+'.log')).open('xb')as f:run=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=900)
 commands.append(dict(label=label,argv=argv,actual_exit_code=run.returncode));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,run.returncode,flush=True)
 if run.returncode:raise SystemExit(run.returncode)
binary=B/'lie-output-origin-qualify'
roles={role:dict(path=str(R/a['image']['path']),symbol=a['resources'][body]['symbol'],function_sha256=a['resources'][body]['ISA']['code_sha256'])for role,body in [('parent','native'),('candidate','full')]}
images=verify_expected_codeobjects(binary,H/'linked-images',roles)
composition=read(B/'output-origin-gpu.composition.json')
assert composition['reverse_projection_exact']and composition['host_generators_logical_values_guard_counts_and_archives_unchanged']
source={str(f.relative_to(R)):sha(f)for f in [R/'tools/qualification'/x for x in ['output-origin.h','output-origin-compose.py','test-output-origin.c','test-output-origin-compose.py','output_origin_component/CMakeLists.txt','output-fixed-fixture-compose.py','output-q8-address-gpu.cpp','plain-output-gpu.cpp']]}
record=dict(passed=True,GPU_used=False,CPU_CTests=3,numerical_object_rebuilt=False,
 exact_numerical_object=a['object'],binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary)),
 original_fixture=old,function_symbols=old['function_symbols'],exact_linked_images=images,
 build_info=read(H/'preflight.log'),composition=composition,source_sha256=source,commands=commands,
 hypothesis='Only the guarded allocation view changes;logical W/X/generator,three banks,48calls/event,500msidle/192conditioning calls and complete oracles remain exact. Test whether the isolated benefit survives payload origins aligned to256 bytes. Actual model pointers are not captured;no hardware or model cause claimed.',
 original_prefix_bytes=dict(weights=544,input=32,output=64),new_payload_modulo256=0,
 all_numerical_guard_phases_preserved=[0,2,14],complete_saved_output_reader_unchanged=True,
 model_PP_TG_measured=False,performance_assessed=False,normal_default_changed=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_CTests=3,exact_images=True,GPU_used=False)))
