# SPDX-License-Identifier: MIT
"""One masked HIP compile and exact-image host qualifier over selected parent."""
import hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys
from pathlib import Path
import xml.etree.ElementTree as ET
W=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=read(W/'contract.json');assert sha(W/'control-tagged.o')==c['selected_parent_object_sha256']
commands=[]
def run(name,argv):
 with(W/(name+'.stdout')).open('xb')as out,(W/(name+'.stderr')).open('xb')as err:
  q=subprocess.run(argv,cwd=W,stdout=out,stderr=err,timeout=600)
 commands.append(dict(name=name,argv=argv,actual_exit_code=q.returncode))
 (W/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 if q.returncode:raise SystemExit(q.returncode)
def configure(source,build):
 return ['/usr/bin/cmake','-S',str(W/source),'-B',str(W/build),'-G','Ninja',
  '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
  '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
  '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3']
def ctest(build,name,count):
 run(name,['/usr/bin/ctest','--test-dir',str(W/build),'--output-on-failure','--output-junit',str(W/(name+'.xml'))])
 rows=ET.parse(W/(name+'.xml')).getroot().findall('testcase')
 assert len(rows)==count and all(r.get('status','run')=='run'and not any(r.find(k)is not None for k in ('failure','error','skipped'))for r in rows)
 return len(rows)
run('numerical-configure',configure('tools/qualification/attention_uniform_keys','numerical-build')+['-DLIE_COMPILE_HIP=ON'])
run('numerical-build',['/usr/bin/cmake','--build',str(W/'numerical-build'),'--parallel','2'])
a=ctest('numerical-build','numerical-CTest',3)
objects=list((W/'numerical-build').rglob('attention-uniform-keys.hip.o'));assert len(objects)==1
shutil.copyfile(objects[0],W/'candidate.o')
sys.path.insert(0,str(W/'tools/qualification'))
spec=importlib.util.spec_from_file_location('private_isa',W/'tools/qualification/attention-uniform-keys-audit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
audit=m.audit(W,W/'numerical-images')
run('qualifier-configure',configure('tools/qualification/attention_uniform_keys_qualification','client-build')+[
 '-DLIE_PARENT_OBJECT='+str(W/'control-tagged.o'),'-DLIE_CANDIDATE_OBJECT='+str(W/'candidate.o')])
run('qualifier-build',['/usr/bin/cmake','--build',str(W/'client-build'),'--parallel','2'])
b=ctest('client-build','qualifier-CTest',7)
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
images={r:dict(sha256=v['image_sha256'],bytes=v['bytes'])for r,v in audit['objects'].items()}
for role in images:shutil.copyfile(W/('numerical-images/'+role+'/co00.hsaco'),W/('expected-'+role+'.hsaco'))
binaries={}
for mode in ('normal','sanitized'):
 binary=W/('client-build/lie-attention-uniform-keys-qualify-'+mode)
 found=extract_codeobjects(binary,W/('linked-images-'+mode));assert len(found)==2
 assert {sha(p)for p in found}=={v['sha256']for v in images.values()}
 for role,v in audit['objects'].items():
  image=next(p for p in found if sha(p)==v['image_sha256'])
  for row in v['functions'].values():assert hashlib.sha256(function_extent(image,row['symbol'])[2]).hexdigest()==row['code_sha256']
 binaries[mode]=dict(path=str(binary.relative_to(W)),sha256=sha(binary),bytes=binary.stat().st_size)
binary=W/binaries['normal']['path'];info=subprocess.run([str(binary),'--build-info'],cwd=W,capture_output=True,timeout=30)
(W/'masked-build-info.stdout').write_bytes(info.stdout);(W/'masked-build-info.stderr').write_bytes(info.stderr)
assert info.returncode==0
build_info=json.loads(info.stdout);assert build_info['operator']=='attention-tagged-uniform-keys'and build_info['records']==29 and build_info['graph_replays']==9
for path in ('numerical-build','client-build'):
 compile_rows=read(W/path/'compile_commands.json')
 for row in compile_rows:
  cmd=shlex.split(row['command'])if'command'in row else row['arguments'];assert '-mcumode'not in cmd
assert sha(W/'control-tagged.o')==c['selected_parent_object_sha256']
receipt=dict(passed=True,GPU_used=False,GPU_masked=True,model_inference=False,
 actual_CTests=a+b,numerical_translation_units_compiled=1,selected_control_recompiled=False,
 candidate_object_sha256=sha(W/'candidate.o'),parent_object_sha256=sha(W/'control-tagged.o'),
 static_audit=audit,loaded_images=images,binaries=binaries,build_info=build_info,
 commands=commands,actual_GPU_numerics=False,actual_operator_timing=False,
 normal_default_changed=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_CTests=a+b,GPU_used=False)))
