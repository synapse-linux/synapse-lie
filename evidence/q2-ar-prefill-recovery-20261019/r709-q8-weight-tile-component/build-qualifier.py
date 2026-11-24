# SPDX-License-Identifier: MIT
import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
a=json.loads((E/'r708-q8-weight-tile-preparation/static-audit.json').read_bytes());assert a['passed']
pin=a['objects']['tile'];obj=R/pin['path'];assert hashlib.sha256(obj.read_bytes()).hexdigest()==pin['sha256']
B=R/'build/q8-weight-tile-qualifier-r709'
commands=[['cmake','-G','Ninja','-S',str(R/'tools/qualification/q8_weight_tile_component'),'-B',str(B),
 '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
 '-DLIE_VECTOR_OBJECT='+str(obj),'-DLIE_VECTOR_OBJECT_SHA256='+pin['sha256'],
 '-DLIE_Q8_WEIGHT_TILE_NATIVE_SYMBOL='+a['symbols']['native'],'-DLIE_Q8_WEIGHT_TILE_CANDIDATE_SYMBOL='+a['symbols']['candidate']],
 ['cmake','--build',str(B),'-j','1']]
records=[]
for i,cmd in enumerate(commands):
 with(H/f'qualifier-build-r2-{i}.log').open('xb')as log:p=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT)
 records.append(dict(argv=cmd,actual_exit_code=p.returncode));(H/'qualifier-build-r2-commands.json').write_text(json.dumps(records,indent=2)+'\n')
 if p.returncode:raise SystemExit(p.returncode)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
from amdgpu_function_isa import function_extent
image=R/a['images']['tile']['path']
roles={role:dict(path=str(image),symbol=symbol,function_sha256=hashlib.sha256(function_extent(image,symbol)[2]).hexdigest())for role,symbol in [('parent',a['symbols']['native']),('candidate',a['symbols']['candidate'])]}
binary=B/'lie-q8-weight-tile-qualify';linked=verify_expected_codeobjects(binary,H/'binary-images',roles)
info=subprocess.run([str(binary),'--build-info'],capture_output=True,check=True)
(H/'masked-build-info.json').write_bytes(info.stdout)
sources=['tools/qualification/q8-weight-tile-gpu.cpp','tools/qualification/q8_weight_tile_component/CMakeLists.txt','tools/qualification/q8-qualification-common.hpp','tools/qualification/capture-loaded-main.cpp','tools/qualification/capture-loaded-hip-code.hpp','src/models/qwen_vector.c','src/models/qwen_q8_weight_tile.c','include/lie/qwen_q8_weight_tile.h','include/lie/qwen_q8_weight_tile_layout.h']
receipt=dict(passed=True,GPU_used=False,numerical_object_recompiled=False,object=pin,
 image=dict(path=str(image.relative_to(R)),sha256=hashlib.sha256(image.read_bytes()).hexdigest(),bytes=image.stat().st_size),
 binary=dict(path=str(binary.relative_to(R)),sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),bytes=binary.stat().st_size,build_info=json.loads(info.stdout)),
 graph_symbols={k:a['symbols'][k]for k in ['native','candidate']},exact_linked_images=linked,
 source_sha256={name:hashlib.sha256((R/name).read_bytes()).hexdigest()for name in sources},
 actual_GPU_numerics_qualified=False,operator_performance_measured=False,model_inference=False,future_grant=False)
(H/'build-result.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binary=receipt['binary'],exact_linked_roles=list(linked))))
