# SPDX-License-Identifier: MIT
"""Link the complete-chain client to exact existing selected numerical objects."""
from pathlib import Path
import hashlib,importlib.util,json,os,subprocess,sys
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-hc-register-chain-qualifier-r541'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
B.mkdir(exist_ok=False);(B/'tmp').mkdir();(B/'native-objects').mkdir();os.environ['TMPDIR']=str(B/'tmp');os.environ['PYTHONDONTWRITEBYTECODE']='1'
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
prep=read(R/'docs/development/validation/qwen-hc-register-epilogue-preparation-2026-10-28.json')
for path,digest in prep['source_sha256'].items():assert sha(R/path)==digest,path
obj=prep['objects']['candidate'];assert sha(R/obj['path'])==obj['sha256']
archive=R/'build/q2-hc-moe-normal-candidate-r509/libgufo_qwen38_flash_next.a';members=subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()
objects={'HC':dict(path=obj['path'],sha256=obj['sha256'])}
for role,name in [('DOWN','hc_down_f16.hip.o'),('ACTIVATIONS','activations.hip.o'),('Q8_STAGE','q8_stage.hip.o')]:
 assert members.count(name)==1
 path=B/'native-objects'/name;path.write_bytes(subprocess.check_output(['ar','p',str(archive),name]))
 objects[role]=dict(path=str(path.relative_to(R)),sha256=sha(path))
sys.path.insert(0,str(R/'tools/qualification'));from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py');isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
images={};metas={}
for role,pin in objects.items():
 images[role]=extract_codeobjects(R/pin['path'],H/('input-'+role+'-images'));assert len(images[role])==1
 metas[role]=isa.metadata(images[role]);assert metas[role]
symbols={}
for role,module,needle in [('PRODUCER','HC','HcMoeHalfIssueFenceKernel'),('NATIVE','HC','HcMixDeferredNormKernel'),('CANDIDATE','HC','HcMixRegisterEpilogueKernel'),('DOWN','DOWN','HcDownSiluHalfKernel')]:
 names=[x['.name']for x in metas[module]if needle in x['.name']];assert len(names)==1
 symbols[role]=names[0]
commands=[]
def run(label,argv,expected=0):
 argv=list(map(str,argv))
 with(H/(label+'.log')).open('x')as out:
  p=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=argv,actual_exit_code=p.returncode,expected_exit_code=expected));(H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n');print(label,p.returncode,flush=True)
 if p.returncode!=expected:raise SystemExit(p.returncode or 1)
config=['cmake','-G','Ninja','-S','tools/qualification/hc_register_chain','-B',B,'-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_C_COMPILER=/usr/bin/cc','-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/home/paperboy/.local/bin/python3.11']
for role,pin in objects.items():config+=['-DLIE_HCR_'+role+'_OBJECT='+str(R/pin['path']),'-DLIE_HCR_'+role+'_SHA256='+pin['sha256']]
for role,name in symbols.items():config+=['-DLIE_HCR_'+role+'_SYMBOL='+name]
run('configure',config);run('build',['cmake','--build',B,'--parallel','2'])
run('CTest',['ctest','--test-dir',B,'--output-on-failure','--parallel','1'])
exe=B/'lie-hc-register-chain-qualify';run('masked-preflight',[exe,'--build-info'])
for mode in ['normal','sanitized']:run('CPU-'+mode,[B/('hc-register-chain-'+mode)])
for role,pin in objects.items():assert sha(R/pin['path'])==pin['sha256']
loaded=extract_codeobjects(exe,H/'linked-images')
expected={sha(v[0]):v[0]for v in images.values()}
assert len(expected)==len(loaded)==4 and set(expected)=={sha(p)for p in loaded}
for path in loaded:
 original=expected[sha(path)];assert path.read_bytes()==original.read_bytes()
assert sum(len(x)for x in metas.values())==sum(len(isa.metadata([p]))for p in loaded)
proofs={}
for role,name in symbols.items():
 module='DOWN'if role=='DOWN'else'HC';image=images[module][0];body=function_extent(image,name)[2]
 for linked in loaded:
  if sha(linked)==sha(image):assert function_extent(linked,name)[2]==body
 proofs[role]=dict(symbol=name,module=module,image_path=str(image.relative_to(R)),image_sha256=sha(image),image_bytes=image.stat().st_size,function_sha256=hashlib.sha256(body).hexdigest(),function_bytes=len(body))
result=dict(passed=True,GPU_used=False,numerical_objects_recompiled=False,objects=objects,symbols=symbols,functions=proofs,all_four_complete_linked_images_exact=True,linked_function_count=sum(len(x)for x in metas.values()),fixture=dict(path=str(exe.relative_to(R)),sha256=sha(exe)),masked_preflight=read(H/'masked-preflight.log'),CPU_CTests=5,commands=commands)
(H/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,fixture=result['fixture'],numerical_objects_recompiled=False,full_images=4)),flush=True)
