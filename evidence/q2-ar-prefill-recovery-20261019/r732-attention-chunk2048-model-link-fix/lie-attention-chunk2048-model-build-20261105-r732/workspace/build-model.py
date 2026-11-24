# SPDX-License-Identifier: MIT
"""Import the qualified device object and change only the shared C17 entry."""
from collections import Counter
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
W=Path(__file__).resolve().parent;B=W/'build/model';B.mkdir(parents=True,exist_ok=False)
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
c=read(W/'contract.json');old=read(W/'parent-build-receipt.json');original_root=c['parent_workspace'];parent_build=original_root+'/build/attention-tagged-normal-r718'
for row in c['retained_link_inputs']:assert Path(row['path']).stat().st_size==row['bytes']and sha(row['path'])==row['sha256'],row['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']and sha(W/'control-tagged.o')==c['control_object_sha256']
commands=[]
def run(label,argv,cwd=W):
 argv=list(map(str,argv))
 with(W/(label+'.stdout')).open('xb')as out,(W/(label+'.stderr')).open('xb')as err:child=subprocess.run(argv,cwd=cwd,stdout=out,stderr=err,timeout=600)
 commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=child.returncode));(W/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert child.returncode==0,label
 print(json.dumps(dict(label=label,actual_exit_code=child.returncode)),flush=True)
 return argv
sys.path.insert(0,str(W/'tools/qualification'));from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
bound=B/'attention-chunk2048-qualified.o'
renames=['--redefine-sym',c['candidate_symbols']['early']+'=lie_attn_chunk2048_early_handle','--redefine-sym',c['candidate_symbols']['late']+'=lie_attn_chunk2048_late_handle']
run('bind-exact-device-handle-objects',['/usr/bin/objcopy',*renames,W/'candidate.o',bound])
images=extract_codeobjects(bound,W/'bound-images');assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
for symbol,want in c['candidate_function_sha256'].items():assert hashlib.sha256(function_extent(images[0],symbol)[2]).hexdigest()==want
symbols=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-sW',str(bound)],text=True)
for alias in ['lie_attn_chunk2048_early_handle','lie_attn_chunk2048_late_handle']:
 rows=[line.split()for line in symbols.splitlines()if line.split()and line.split()[-1]==alias];assert len(rows)==1 and rows[0][2]=='8'and rows[0][3]=='OBJECT'and rows[0][6]!='UND',alias
run('configure-host-contract',['/usr/bin/cmake','-S',W/'tools/qualification/attention_chunk2048_model','-B',B/'contract','-G','Ninja','-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DLIE_CHUNK_BOUND_OBJECT='+str(bound),'-DLIE_TAGGED_OBJECT='+str(W/'control-tagged.o')])
run('build-host-contract',['/usr/bin/cmake','--build',B/'contract','--parallel','2'])
run('ctest-host-contract',['/usr/bin/ctest','--test-dir',B/'contract','--output-on-failure'])
ct=(W/'ctest-host-contract.stdout').read_text();assert'100% tests passed out of 18'in ct
objects={}
for role,source,name in [('submit','tools/qualification/attention-chunk2048-model-submit.c','qwen_attention_tagged_submit.c.o'),('residency','tools/qualification/attention-chunk2048-model-residency.hip','chunk2048-model-residency.hip.o'),('proxy','tools/qualification/attention-chunk2048-plan.c','attention-chunk2048-plan.c.o')]:
 row=old['actual_public_compile_commands'][role];argv=[a.replace(original_root,str(W))for a in shlex.split(row['command'])]
 for flag in ['-MT','-MF']:
  if flag in argv:at=argv.index(flag);del argv[at:at+2]
 if '-MD'in argv:argv.remove('-MD')
 argv[argv.index('-c')+1]=str(W/source);argv[argv.index('-o')+1]=str(B/name);argv[1:1]=['-DLIE_QWEN_ATTENTION_CHUNK2048_MODEL_SCREEN=1']
 if role=='residency':assert'--offload-host-only'in argv
 else:assert'-std=c17'in argv
 run('compile-private-'+role,argv);objects[role]=B/name
sections=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(objects['residency'])],text=True);assert'.hip_fatbin'not in sections
original=Path(parent_build)/'libgufo_qwen38_flash_next.a';archive=B/original.name
run('copy-owned-model-archive',['/usr/bin/cp','--reflink=auto',original,archive])
additions=[objects['submit'],objects['residency'],objects['proxy'],bound]
run('bind-shared-C17-and-imported-device',['/usr/bin/ar','r',archive,*additions])
before=subprocess.check_output(['/usr/bin/ar','t',original],text=True).splitlines();after=subprocess.check_output(['/usr/bin/ar','t',archive],text=True).splitlines()
assert after==before+[x.name for x in additions if x.name not in before]
for name in before:
 if name==objects['submit'].name:continue
 assert subprocess.check_output(['/usr/bin/ar','p',original,name])==subprocess.check_output(['/usr/bin/ar','p',archive,name]),name
binaries={};links={};fatbins={};image_proof={}
for role,recipe in old['link_commands'].items():
 argv=list(recipe['argv'])
 for i,a in enumerate(argv):
  if a==str(original):argv[i]=str(archive)
  elif i==argv.index('-o')+1 or a.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):argv[i]=a.replace(parent_build,str(B))
 run('link-private-'+role,argv,cwd=recipe['cwd']);binary=Path(argv[argv.index('-o')+1])
 run('masked-private-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 actual=extract_codeobjects(binary,W/('model-images-'+role));assert len(actual)==39
 assert Counter(sha(p)for p in actual)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 raw=B/(role+'-fatbin.bin');run('extract-complete-fatbin-'+role,['/usr/bin/objcopy','-O','binary','--only-section=.hip_fatbin',binary,raw]);fatbins[role]=sha(raw)
 assert b'LIE_DIAG_ATTENTION_CHUNK2048\0'in binary.read_bytes()
 mapfile=B/(role+'-link.map');text=mapfile.read_text();assert str(archive)in text and 'attention-chunk2048-qualified.o'in text and 'qwen_attention_tagged_submit.c.o'in text
 binaries[role]=dict(path=str(binary.relative_to(W)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd']);image_proof[role]=[dict(bytes=p.stat().st_size,sha256=sha(p))for p in actual]
assert len(set(fatbins.values()))==1
for row in c['retained_link_inputs']:assert sha(row['path'])==row['sha256'],row['path']
assert sha(W/'candidate.o')==c['candidate_object_sha256']and sha(W/'control-tagged.o')==c['control_object_sha256']
record=dict(passed=True,GPU_used=False,model_inference=False,numerical_objects_recompiled=False,executor_object_unchanged=True,
 all_other_model_members_exact=True,only_replaced_member=objects['submit'].name,additional_members=[x.name for x in additions if x.name not in before],
 actual_CTests=18,C17_phase_view_sticky_error_owner=True,shared_bench_server_captured_composition=True,
 all38_selected_images_exact=True,qualified_candidate_image_exact=True,shared_fatbin_sha256=next(iter(fatbins.values())),
 imported_object_sha256=c['candidate_object_sha256'],bound_object=dict(path=str(bound.relative_to(W)),sha256=sha(bound)),
 archives=dict(model=dict(path=str(archive.relative_to(W)),sha256=sha(archive))),binaries=binaries,link_commands=links,
 model_images=image_proof,normal_default_changed=False,actual_model_GPU_execution=False,model_performance_measured=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,binaries=binaries,actual_CTests=18,GPU_used=False)))
