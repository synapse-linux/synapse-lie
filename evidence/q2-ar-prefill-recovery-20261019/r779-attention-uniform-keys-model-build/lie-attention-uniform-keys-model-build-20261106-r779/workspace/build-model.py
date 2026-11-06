# SPDX-License-Identifier: MIT
"""Import the GPU-qualified leaf; preserve current R757 model/executor/other kernels."""
from collections import Counter
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
import xml.etree.ElementTree as ET
W=Path(__file__).resolve().parent;B=W/'build/model';B.mkdir(parents=True,exist_ok=False)
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
c=read(W/'contract.json');parent=read(W/'parent-build-receipt.json')
for row in c['retained_link_inputs']:assert Path(row['path']).stat().st_size==row['bytes']and sha(row['path'])==row['sha256'],row['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']and sha(W/'control-tagged.o')==c['control_object_sha256']
commands=[]
def run(label,argv,cwd=W):
 argv=list(map(str,argv))
 with(W/(label+'.stdout')).open('xb')as out,(W/(label+'.stderr')).open('xb')as err:q=subprocess.run(argv,cwd=cwd,stdout=out,stderr=err,timeout=600)
 commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=q.returncode));(W/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 if q.returncode:raise SystemExit(q.returncode)
 return argv
sys.path.insert(0,str(W/'tools/qualification'));from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
bound=B/'attention-uniform-keys-qualified.o'
renames=[]
for phase in ('early','late'):renames+=['--redefine-sym',c['candidate_symbols'][phase]+'=lie_attn_uniform_keys_'+phase+'_handle']
run('bind-exact-device-handle-objects',['/usr/bin/objcopy',*renames,W/'candidate.o',bound])
images=extract_codeobjects(bound,W/'bound-images');assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
for symbol,want in c['candidate_function_sha256'].items():assert hashlib.sha256(function_extent(images[0],symbol)[2]).hexdigest()==want
symbols=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-sW',str(bound)],text=True)
for phase in ('early','late'):
 alias='lie_attn_uniform_keys_'+phase+'_handle';rows=[s.split()for s in symbols.splitlines()if s.split()and s.split()[-1]==alias]
 assert len(rows)==1 and rows[0][2]=='8'and rows[0][3]=='OBJECT'and rows[0][6]!='UND',alias
contract=B/'contract'
run('configure-host-contract',['/usr/bin/cmake','-S',W/'tools/qualification/attention_uniform_keys_model','-B',contract,'-G','Ninja',
 '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
 '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3',
 '-DLIE_UNIFORM_BOUND_OBJECT='+str(bound),'-DLIE_TAGGED_OBJECT='+str(W/'control-tagged.o')])
run('build-host-contract',['/usr/bin/cmake','--build',contract,'--parallel','2'])
run('ctest-host-contract',['/usr/bin/ctest','--test-dir',contract,'--output-on-failure','--output-junit',W/'host-contract.xml'])
ctests=ET.parse(W/'host-contract.xml').getroot().findall('testcase')
assert len(ctests)==19 and all(a.get('status','run')=='run'and not any(a.find(k)is not None for k in ('failure','error','skipped'))for a in ctests)
compiled=read(contract/'compile_commands.json');objects={};actual_public={}
for role,filename,name,target in [('submit','attention-uniform-keys-model-submit.c','qwen_attention_tagged_submit.c.o','uniform_model_normal.dir'),
 ('residency','attention-uniform-keys-model-residency.hip','uniform-keys-model-residency.hip.o','uniform_residency_linked_normal.dir'),
 ('proxy','attention-uniform-keys-plan.c','attention-uniform-keys-plan.c.o','uniform_residency_linked_normal.dir')]:
 matches=[a for a in compiled if Path(a['file']).name==filename and target in a.get('command','')]
 assert len(matches)==1,(role,len(matches));row=matches[0];argv=shlex.split(row['command'])
 assert '-fsanitize=address,undefined'not in argv
 argv=[a for a in argv if a!='-UNDEBUG']
 for flag in ('-MT','-MF'):
  if flag in argv:i=argv.index(flag);del argv[i:i+2]
 if '-MD'in argv:argv.remove('-MD')
 argv[argv.index('-o')+1]=str(B/name);argv.insert(1,'-DNDEBUG')
 assert ('--offload-host-only'in argv)if role=='residency'else('-std=c17'in argv)
 run('compile-private-'+role,argv,cwd=row['directory']);objects[role]=B/name
 actual_public[role]=dict(source=row['file'],argv=argv,cwd=row['directory'])
sections=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(objects['residency'])],text=True);assert'.hip_fatbin'not in sections
original=Path(c['parent_archive_path']);archive=B/original.name
run('copy-owned-model-archive',['/usr/bin/cp','--reflink=auto',original,archive])
additions=[objects['submit'],objects['residency'],objects['proxy'],bound]
run('bind-shared-C17-and-imported-device',['/usr/bin/ar','r',archive,*additions])
before=subprocess.check_output(['/usr/bin/ar','t',str(original)],text=True).splitlines();after=subprocess.check_output(['/usr/bin/ar','t',str(archive)],text=True).splitlines()
assert before.count(objects['submit'].name)==1 and after==before+[a.name for a in additions if a.name not in before]
for name in before:
 if name!=objects['submit'].name:assert subprocess.check_output(['/usr/bin/ar','p',str(original),name])==subprocess.check_output(['/usr/bin/ar','p',str(archive),name]),name
binaries={};links={};fatbins={};image_proof={}
parent_output=Path(c['parent_archive_path']).parent
for role,recipe in parent['link_commands'].items():
 argv=list(recipe['argv']);out_index=argv.index('-o')+1
 for i,a in enumerate(argv):
  if a==str(original):argv[i]=str(archive)
  elif i==out_index or a.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):argv[i]=a.replace(str(parent_output),str(B))
 # The selected current core/matrix, executor and front-end objects are read-only.
 assert str(archive)in argv and str(original)not in argv
 run('link-private-'+role,argv,cwd=recipe['cwd']);binary=Path(argv[out_index])
 run('masked-private-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 actual=extract_codeobjects(binary,W/('model-images-'+role));assert len(actual)==40
 assert Counter(sha(p)for p in actual)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 raw=B/(role+'-fatbin.bin');run('extract-complete-fatbin-'+role,['/usr/bin/objcopy','-O','binary','--only-section=.hip_fatbin',binary,raw]);fatbins[role]=sha(raw)
 assert b'LIE_DIAG_ATTENTION_UNIFORM_KEYS\0'in binary.read_bytes()
 mapfile=B/(role+'-link.map');text=mapfile.read_text();assert str(archive)in text and bound.name in text and objects['submit'].name in text
 binaries[role]=dict(path=str(binary.relative_to(W)),sha256=sha(binary),bytes=binary.stat().st_size)
 links[role]=dict(argv=argv,cwd=recipe['cwd']);image_proof[role]=[dict(bytes=p.stat().st_size,sha256=sha(p))for p in actual]
assert len(set(fatbins.values()))==1
for row in c['retained_link_inputs']:assert sha(row['path'])==row['sha256'],row['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']and sha(W/'control-tagged.o')==c['control_object_sha256']
record=dict(passed=True,GPU_used=False,model_inference=False,numerical_objects_recompiled=False,executor_object_unchanged=True,
 current_selected_parent='R757',all_other_model_members_exact=True,only_replaced_member=objects['submit'].name,
 additional_members=[a.name for a in additions if a.name not in before],actual_CTests=19,C17_phase_view_sticky_error_owner=True,
 shared_bench_server_captured_composition=True,all39_selected_images_exact=True,qualified_candidate_image_exact=True,
 shared_fatbin_sha256=next(iter(fatbins.values())),actual_public_compile_commands=actual_public,
 imported_object_sha256=c['candidate_object_sha256'],bound_object=dict(path=str(bound.relative_to(W)),sha256=sha(bound)),
 archives=dict(model=dict(path=str(archive.relative_to(W)),sha256=sha(archive))),binaries=binaries,link_commands=links,model_images=image_proof,
 normal_default_changed=False,actual_model_GPU_execution=False,model_performance_measured=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,binaries=binaries,actual_CTests=19,GPU_used=False)))
