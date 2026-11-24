# SPDX-License-Identifier: MIT
"""Private shared model binding; host compilation only,qualified numerical object reused."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from collections import Counter
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-panel-short-policy-r558';SOURCE=R/'build/q2-indexer-carry-normal-r406/provider-source'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert load(H/'CPU-thermal/result.json')['exit_code']==0
parent=load(E/'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
for pin in list(parent['binaries'].values())+[parent[k]for k in ('model_archive','core_archive','matrix_archive')]:assert sha(R/pin['path'])==pin['sha256']
old_executor=R/'build/attention-fixed-surface-normal-tests-r482/executor.cpp'
attn=load(E/'r482-attention-normal-delivery/build-receipt.json')
assert sha(old_executor)==attn['compiled_executor_sha256']
assert subprocess.check_output(['ar','p',str(R/parent['model_archive']['path']),'executor.cpp.o'])==(R/'build/attention-fixed-surface-normal-r482/executor.cpp.o').read_bytes()
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp');commands=[]
def run(label,args,cwd=R):
 args=list(map(str,args))
 with(H/('bound-'+label+'.log')).open('x')as f:p=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=p.returncode));save(H/'bound-build-commands.json',commands);print(label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
from time import time_ns
build_started_ns=time_ns()
manifest=load(R/'adapters/gufo-state/qwen-q2-weight-panel-model-candidate-edits.json')
texts={};old={}
for edit in manifest['edits']:
 name=edit['path']
 if name not in texts:
  texts[name]=(old_executor if name.endswith('/executor.cpp')else SOURCE/name).read_text();old[name]=texts[name]
 assert texts[name].count(edit['old'])==edit.get('count',1),name
 texts[name]=texts[name].replace(edit['old'],edit['new'])
for name,text in texts.items():
 path=B/'source'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
 recovered=text
 for edit in reversed([x for x in manifest['edits']if x['path']==name]):
  assert recovered.count(edit['new'])==1;recovered=recovered.replace(edit['new'],edit['old'])
 assert recovered==old[name]
save(H/'bound-source-delta.json',dict(parent_sha256={k:hashlib.sha256(v.encode()).hexdigest()for k,v in old.items()},compiled_sha256={k:sha(B/'source'/k)for k in texts},all_changes_reverse_exact=True,normal_numerical_sources_unchanged=True,overlay_files=len(texts),full_source_tree_not_copied=True))
provider=R/'build/q2-indexer-carry-normal-r406/provider-build';product=R/'build/q2-product-recovery-r372'
def recipe(cwd,target,suffix):
 lines=subprocess.check_output(['ninja','-t','commands',target],cwd=cwd,text=True).splitlines()
 found=[shlex.split(x)for x in lines if ' -c 'in x and shlex.split(x)[-1].endswith(suffix)]
 assert len(found)==1,(target,len(found));return found[0]
def compile_cpp(label,args,source):
 args=args.copy();args[1:1]=['-DLIE_QWEN_Q2_WEIGHT_PANEL_MODEL_DIAGNOSTIC=1','-DLIE_QWEN_Q2_PANEL_SHORT_DEFAULT=1','-I'+str(B/'source'),'-I'+str(SOURCE)]
 for flag,value in [('-o',B/(label+'.o')),('-c',source),('-MF',B/(label+'.d')),('-MT',B/(label+'.o'))]:
  if flag in args:args[args.index(flag)+1]=str(value)
 if '-MD'not in args and '-MMD'not in args:args.append('-MD')
 if '-MF'not in args:args+=['-MF',str(B/(label+'.d'))]
 if '-MT'not in args:args+=['-MT',str(B/(label+'.o'))]
 args.append('-std=c++20');run('compile-'+label,args,provider)
 return B/(label+'.o')
objects=[]
for unit in ('device_model','executor','batch'):
 target='src/models/qwen38_flash_next/CMakeFiles/gufo_qwen38_flash_next.dir/kernels/rocm/'+unit+'.cpp.o'
 args=attn['compiler_commands']['executor'] if unit=='executor'else recipe(provider,target,'/'+unit+'.cpp')
 source=B/'source/src/models/qwen38_flash_next/kernels/rocm'/(unit+'.cpp')
 if not source.exists():source=SOURCE/'src/models/qwen38_flash_next/kernels/rocm'/(unit+'.cpp')
 objects.append(compile_cpp(unit+'.cpp',args,source))
args=recipe(provider,'src/models/qwen38_flash_next/CMakeFiles/gufo_qwen38_flash_next.dir/engine.cpp.o','/engine.cpp')
objects.append(compile_cpp('engine.cpp',args,B/'source/src/models/qwen38_flash_next/engine.cpp'))
args=recipe(product,'CMakeFiles/lie_gufo.dir/adapters/gufo.cpp.o','/adapters/gufo.cpp')
adapter=compile_cpp('gufo.cpp',args,R/'adapters/gufo.cpp')
for unit,source in [('gpu_resources','src/gpu_resources.c'),('qwen_q2_panel_owner','src/models/qwen_q2_panel_owner.c'),('qwen_q2_panel_model','src/models/qwen_q2_panel_model.c')]:
 run('compile-C17-'+unit,['cc','-std=c17','-O2','-g','-DNDEBUG','-fPIC','-Wall','-Wextra','-Werror','-I'+str(R/'include'),'-c',R/source,'-o',B/(unit+'.c.o')])
qualified=load(E/'r549-q2-weight-panel-preparation/ISA-proof.json')['objects']['candidate']
assert sha(R/qualified['path'])==qualified['sha256']
# Give the reused exact object a unique archive member name;no numerical compile.
run('copy-qualified-numerical',['cp','--reflink=auto',R/qualified['path'],B/'q2-weight-panel-candidate.o'])
def members(path):
 names=subprocess.check_output(['ar','t',str(path)],text=True).splitlines();assert len(names)==len(set(names))
 return {n:hashlib.sha256(subprocess.check_output(['ar','p',str(path),n])).hexdigest()for n in names}
archives={}
for key,source,updates in [('model_archive',R/parent['model_archive']['path'],objects+[B/'q2-weight-panel-candidate.o']),('core_archive',R/parent['core_archive']['path'],[B/(u+'.c.o')for u in ('gpu_resources','qwen_q2_panel_owner','qwen_q2_panel_model')]),('matrix_archive',R/parent['matrix_archive']['path'],[B/(u+'.c.o')for u in ('gpu_resources','qwen_q2_panel_owner','qwen_q2_panel_model')]),('adapter_archive',product/'liblie_gufo.a',[adapter])]:
 target=B/source.name;before=members(source);run('copy-'+key,['cp','--reflink=auto',source,target]);run('replace-'+key,['ar','r',target,*updates]);after=members(target)
 changed={n for n in before if before[n]!=after[n]};added=set(after)-set(before)
 expected={p.name for p in updates}
 assert not((changed|added)-expected),(key,changed,added,expected)
 for obj in updates:assert after[obj.name]==sha(obj),(key,obj.name)
 archives[key]=dict(path=str(target.relative_to(R)),sha256=sha(target),changed_members=sorted(changed),added_members=sorted(added),unchanged_members=len(before)-len(changed))
replacements={str(R/parent[k]['path']):str(R/archives[k]['path'])for k in ('model_archive','core_archive','matrix_archive')}
links={};binaries={};fatbins={};identities={}
for role,row in parent['link_commands'].items():
 args=[replacements.get(x,str(B/'liblie_gufo.a')if x=='liblie_gufo.a'else x.replace(str(R/'build/q2-hc-moe-normal-candidate-r509'),str(B)))for x in row['argv']]
 args.append(str(R/'build/q2-product-recovery-r372/liblie_memory_live.a'))
 run('link-'+role,args,Path(row['cwd']));binary=Path(args[args.index('-o')+1]);mapping=(B/(role+'-link.map')).read_text()
 for symbol in ['LiePrepareQ2Panels','LieBindQ2Panels','LieQ2PanelDown','lie_qwen_q2_panel_model_mode_resolve','lie_qwen_q2_panel_model_context_allowed','lie_qwen_q2_panel_budget_make','lie_qwen_q2_panel_prepare','lie_qwen_q2_panel_lookup','lie_qualify_q2_weight_panel_pack','lie_qualify_q2_weight_panel','q2-weight-panel-candidate.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o']:
  assert symbol in mapping,(role,symbol)
 for unit in ('device_model','executor','engine','batch'):assert str(B/Path(archives['model_archive']['path']).name)+'('+unit+'.cpp.o)'in mapping,(role,unit)
 assert str(B/'liblie_gufo.a')+'(gufo.cpp.o)'in mapping
 run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 if role!='server':identities[role]=load(H/('bound-masked-'+role+'.log'));assert identities[role]==parent['masked_preflight_identities'][role]
 with binary.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=args,cwd=row['cwd'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'));from hip_codeobjects import extract_codeobjects
old_images=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-images')
new_images=extract_codeobjects(R/binaries['bench']['path'],H/'private-images')
expected_image=extract_codeobjects(R/qualified['path'],H/'qualified-images');assert len(expected_image)==1
before=Counter(sha(p)for p in old_images);after=Counter(sha(p)for p in new_images)
assert len(old_images)==36 and len(new_images)==37 and after==before+Counter([sha(expected_image[0])])
for pin in parent['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
record=dict(passed=True,C17_short_prefill_policy=True,candidate_default='short-prefill',candidate_context_frontier=[2048,8192],model_comparison_pending=True,immutable_model_graph_lifetime_preserved=True,matched_prepared_native_control=True,C17_load_once_mode=True,parent='R509',binaries=binaries,archives=archives,compiler_commands=[c for c in commands if c['label'].startswith('compile-')],link_commands=links,all36_parent_numerical_images_byte_exact=True,additional_image_sha256=sha(expected_image[0]),saved_R549_numerical_object_sha256=qualified['sha256'],numerical_objects_rebuilt=0,CPP_class_users_recompiled=['device_model.cpp','executor.cpp','batch.cpp','engine.cpp','adapters/gufo.cpp'],shared_bench_server_captured=True,hip_fatbin_sha256=fatbins['bench'],masked_preflight_identities=identities,actual_host_symbols_linked=True,actual_GPU_launch_verified=False,model_memory_fit_qualified=False,model_performance_assessed=False,normal_default_changed=False,GPU_used=False,MTP_optimization_paused=True,future_grant=False)

# Every class user was recompiled against one immutable source/header set.
import shlex
owned={}
for name in ('device_model.cpp','executor.cpp','batch.cpp','engine.cpp','gufo.cpp'):
 text=(B/(name+'.d')).read_text().replace('\\\n',' ')
 for item in shlex.split(text)[1:]:
  p=Path(item)
  if p.is_file()and str(p).startswith(str(R)+'/'):
   if str(p).startswith(str(B/'source')+'/'):assert str(p.relative_to(B/'source'))in texts
   else:assert p.stat().st_mtime_ns<=build_started_ns,('Source changed during compile',str(p))
   owned[str(p.relative_to(R))]=sha(p)
for path in ['src/models/qwen_q2_panel_model.c','src/models/qwen_q2_panel_owner.c','src/gpu_resources.c','include/lie/qwen_q2_panel_model.h','include/lie/qwen_q2_panel_owner.h','include/lie/gpu_resources.h','include/lie/memory_live.h','include/lie/kernel_plan.h','adapters/hip/qwen-q2-panel-model.inc','adapters/hip/qwen-q2-panel-executor.inc','adapters/gufo-state/qwen-q2-weight-panel-model-candidate-edits.json']:
 assert (R/path).stat().st_mtime_ns<=build_started_ns;owned[path]=sha(R/path)
record.update(source_dependency_sha256=owned,all_five_CPP_class_users_recompiled_with_current_headers=True,stored_K768_logical_K640_explicit=True,logical_physical_source_binding_corrected_before_GPU=True,shared_memory_reserve_reused=True)
save(H/'bound-build-receipt.json',record);print('R558 private automatic short-prefill clients built;all36 old images and one reused qualified image exact;no GPU/model run',flush=True)
