# SPDX-License-Identifier: MIT
"""Compile only the host qualifier, importing both frozen numerical objects."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
W=Path(__file__).resolve().parent;B=W/'build'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
c=read(W/'contract.json')
for name,digest in c['objects_sha256'].items():assert sha(W/name)==digest
commands=[['/usr/bin/cmake','-S',str(W/'tools/qualification/attention_chunk2048_qualification'),'-B',str(B),'-G','Ninja',
 '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3',
 '-DLIE_PARENT_OBJECT='+str(W/'control-tagged.o'),'-DLIE_CANDIDATE_OBJECT='+str(W/'candidate.o')],
 ['/usr/bin/cmake','--build',str(B),'--parallel','2'],
 ['/usr/bin/ctest','--test-dir',str(B),'--output-on-failure'],
 [str(B/'lie-attention-chunk2048-qualify-normal'),'--build-info']]
rows=[]
for i,argv in enumerate(commands):
 with(W/f'command-{i}.stdout').open('xb')as out,(W/f'command-{i}.stderr').open('xb')as err:
  child=subprocess.run(argv,cwd=W,stdout=out,stderr=err,timeout=600)
 rows.append(dict(argv=argv,actual_exit_code=child.returncode));(W/'commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 if child.returncode:raise SystemExit(child.returncode)
assert read(W/'command-3.stdout')==c['expected_build_info']
sys.path.insert(0,str(W/'tools/qualification'));from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
proof={}
for mode in ['normal','sanitized']:
 binary=B/('lie-attention-chunk2048-qualify-'+mode)
 images=extract_codeobjects(binary,W/('images-'+mode));assert len(images)==2
 assert {sha(p)for p in images}==set(c['expected_image_sha256'].values())
 for role,digest in c['expected_image_sha256'].items():
  image=next(p for p in images if sha(p)==digest)
  for function,want in c['expected_function_sha256'][role].items():
   assert hashlib.sha256(function_extent(image,function)[2]).hexdigest()==want
 proof[mode]=dict(path=str(binary.relative_to(W)),sha256=sha(binary),images={role:row for role,row in c['expected_image_sha256'].items()})
for name,digest in c['objects_sha256'].items():assert sha(W/name)==digest
result=dict(passed=True,GPU_used=False,model_inference=False,numerical_objects_recompiled=False,
 actual_CTests=7,build_info=read(W/'command-3.stdout'),binaries=proof,source_compilation_only_host_fixture_and_C17=True,
 imported_numerical_images_exact=True,actual_GPU_numerics=False,operator_timing=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,actual_CTests=7)))
