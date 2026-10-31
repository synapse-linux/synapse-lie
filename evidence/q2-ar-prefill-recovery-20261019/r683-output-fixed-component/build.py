# SPDX-License-Identifier: MIT
"""Link three complete operator comparisons from the immutable R682 object."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/output-fixed-component-r683'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=read(E/'r682-output-fixed-preparation/ISA-audit.json');assert a['passed'] and not a['GPU_used']
numeric=a['object'];assert sha(R/numeric['path'])==numeric['sha256']
args=['cmake','-G','Ninja','-S',str(R/'tools/qualification/output_fixed_component'),'-B',str(B),
 '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3','-DLIE_NUMERICAL_OBJECT='+str(R/numeric['path']),'-DLIE_NUMERICAL_SHA256='+numeric['sha256']]
for role in ['native','shape','full']:args+=['-DLIE_OUTPUT_'+role.upper()+'_SYMBOL='+a['resources'][role]['symbol']]
args+=['-DLIE_OUTPUT_NATIVE_ORIGINAL_SYMBOL='+a['resources']['native']['symbol']]
commands=[]
steps=[('configure',args),('build',['cmake','--build',str(B),'-j','2']),('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure','-j','1'])]
steps += [('preflight-'+str(i),[str(B/('lie-output-fixed-'+str(i)+'-qualify')),'--build-info']) for i in range(3)]
for label,argv in steps:
 with (H/(label+'.log')).open('xb') as f:result=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=900)
 commands.append(dict(label=label,argv=argv,actual_exit_code=result.returncode));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,result.returncode,flush=True)
 if result.returncode:raise SystemExit(result.returncode)
assert sha(R/numeric['path'])==numeric['sha256']
binaries={}
for i,pair in enumerate([['native','full'],['shape','full'],['native','shape']]):
 binary=B/('lie-output-fixed-'+str(i)+'-qualify')
 roles={role:dict(path=str(R/a['image']['path']),symbol=a['resources'][body]['symbol'],function_sha256=a['resources'][body]['ISA']['code_sha256']) for role,body in zip(['parent','candidate'],pair)}
 images=verify_expected_codeobjects(binary,H/('linked-images-'+str(i)),roles)
 binaries[str(i)]=dict(binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary)),function_symbols={k:v['symbol'] for k,v in roles.items()},exact_linked_images=images,build_info=read(H/('preflight-'+str(i)+'.log')))
record=dict(passed=True,GPU_used=False,numerical_object_rebuilt=False,exact_numerical_object=numeric,binaries=binaries,CPU_CTests=3,commands=commands,
 fixture_composition=read(B/'output-fixed-gpu.composition.json'),normal_default_changed=False,full_GPU_numerics_qualified=False,performance_measured=False)
(H/'build-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=3,exact_images=True)))
