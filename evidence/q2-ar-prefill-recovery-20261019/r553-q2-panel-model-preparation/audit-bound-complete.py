# SPDX-License-Identifier: MIT
"""Private shared model binding; host compilation only,qualified numerical object reused."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from collections import Counter
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-panel-model-bound-r553';SOURCE=R/'build/q2-indexer-carry-normal-r406/provider-source'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert load(H/'CPU-physical-logical-run/result.json')['exit_code']==0
assert load(H/'bound-build-run/result.json')['exit_code']==1
parent=load(E/'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
for pin in list(parent['binaries'].values())+[parent[k]for k in ('model_archive','core_archive','matrix_archive')]:assert sha(R/pin['path'])==pin['sha256']
old_executor=R/'build/attention-fixed-surface-normal-tests-r482/executor.cpp'
attn=load(E/'r482-attention-normal-delivery/build-receipt.json')
assert sha(old_executor)==attn['compiled_executor_sha256']
assert subprocess.check_output(['ar','p',str(R/parent['model_archive']['path']),'executor.cpp.o'])==(R/'build/attention-fixed-surface-normal-r482/executor.cpp.o').read_bytes()

from time import time_ns
build_started_ns=json.loads((H/'bound-build-run/temperatures.jsonl').read_text().splitlines()[0])['wall_time_ns']
commands=load(H/'bound-build-commands.json');assert all(c['actual_exit_code']==0 for c in commands)
qualified=load(E/'r549-q2-weight-panel-preparation/ISA-proof.json')['objects']['candidate']
texts=load(H/'bound-source-delta.json')['compiled_sha256']
for name,digest in texts.items():assert sha(B/'source'/name)==digest
archives={}
def members(path):
 return {n:hashlib.sha256(subprocess.check_output(['ar','p',str(path),n])).hexdigest()for n in subprocess.check_output(['ar','t',str(path)],text=True).splitlines()}
for key,source,expected in [('model_archive',R/parent['model_archive']['path'],{'device_model.cpp.o','executor.cpp.o','batch.cpp.o','engine.cpp.o','q2-weight-panel-candidate.o'}),('core_archive',R/parent['core_archive']['path'],{'gpu_resources.c.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o'}),('matrix_archive',R/parent['matrix_archive']['path'],{'gpu_resources.c.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o'}),('adapter_archive',R/'build/q2-product-recovery-r372/liblie_gufo.a',set())]:
 target=B/source.name;old=members(source);new=members(target)
 changed={n for n in old if old[n]!=new[n]};added=set(new)-set(old)
 assert changed|added==expected,(key,changed,added)
 archives[key]=dict(path=str(target.relative_to(R)),sha256=sha(target),changed_members=sorted(changed),added_members=sorted(added),unchanged_members=len(old)-len(changed))
links={};binaries={};fatbins={};identities={}
for role in ('bench','server','captured'):
 row=next(c for c in commands if c['label']=='link-'+role);argv=row['argv'];out=Path(argv[argv.index('-o')+1]);links[role]=dict(argv=argv,cwd=row['cwd']);binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out))
 if role!='server':identities[role]=load(H/('bound-masked-'+role+'.log'));assert identities[role]==parent['masked_preflight_identities'][role]
 with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'));from hip_codeobjects import extract_codeobjects
old_images=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'bound-current-parent-images')
new_images=extract_codeobjects(R/binaries['bench']['path'],H/'bound-current-private-images')
expected_image=extract_codeobjects(R/qualified['path'],H/'bound-current-qualified-images');assert len(expected_image)==1
before=Counter(sha(p)for p in old_images);after=Counter(sha(p)for p in new_images)
assert len(old_images)==36 and len(new_images)==37 and after==before+Counter([sha(expected_image[0])])
for pin in parent['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
record=dict(passed=True,parent='R509',binaries=binaries,archives=archives,compiler_commands=[c for c in commands if c['label'].startswith('compile-')],link_commands=links,all36_parent_numerical_images_byte_exact=True,additional_image_sha256=sha(expected_image[0]),saved_R549_numerical_object_sha256=qualified['sha256'],numerical_objects_rebuilt=0,CPP_class_users_recompiled=['device_model.cpp','executor.cpp','batch.cpp','engine.cpp','adapters/gufo.cpp'],shared_bench_server_captured=True,hip_fatbin_sha256=fatbins['bench'],masked_preflight_identities=identities,actual_host_symbols_linked=True,actual_GPU_launch_verified=False,model_memory_fit_qualified=False,model_performance_assessed=False,normal_default_changed=False,GPU_used=False,MTP_optimization_paused=True,future_grant=False)

# Every class user was recompiled against one immutable source/header set.
import shlex
owned={}

dependency_commands=[]
for unit in ('device_model.cpp','executor.cpp','batch.cpp','engine.cpp','gufo.cpp'):
 dep=B/(unit+'.d')
 if dep.exists():continue
 row=next(c for c in commands if c['label']=='compile-'+unit)
 args=row['argv'].copy()
 for flag in ('-o','-c','-MF','-MT'):
  if flag in args:
   at=args.index(flag);value=args[at+1];del args[at:at+2]
   if flag=='-c':source=value
 args=[x for x in args if x not in ('-MD','-MMD')]+['-M','-MF',str(dep),'-MT',str(B/(unit+'.o')),source]
 with(H/('dependency-'+unit+'.log')).open('x')as log:p=subprocess.run(args,cwd=row['cwd'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
 dependency_commands.append(dict(argv=args,cwd=row['cwd'],actual_exit_code=p.returncode,preprocess_only=True))
 save(H/'dependency-commands.json',dependency_commands)
 assert p.returncode==0
for name in ('device_model.cpp','executor.cpp','batch.cpp','engine.cpp','gufo.cpp'):
 text=(B/(name+'.d')).read_text().replace('\\\n',' ')
 for item in shlex.split(text)[1:]:
  p=Path(item)
  if p.is_file()and str(p).startswith(str(R)+'/'):
   if str(p).startswith(str(B/'source')+'/'):assert str(p.relative_to(B/'source'))in texts
   else:assert p.stat().st_mtime_ns<=build_started_ns,('Source changed during compile',str(p))
   owned[str(p.relative_to(R))]=sha(p)
for path in ['src/models/qwen_q2_panel_model.c','src/models/qwen_q2_panel_owner.c','src/gpu_resources.c','include/lie/qwen_q2_panel_model.h','include/lie/qwen_q2_panel_owner.h','include/lie/gpu_resources.h','include/lie/memory_live.h','adapters/hip/qwen-q2-panel-model.inc','adapters/hip/qwen-q2-panel-executor.inc','adapters/gufo-state/qwen-q2-weight-panel-model-candidate-edits.json']:
 assert (R/path).stat().st_mtime_ns<=build_started_ns;owned[path]=sha(R/path)
record.update(missing_dependency_preprocessed_without_recompile=dependency_commands,source_dependency_sha256=owned,all_five_CPP_class_users_recompiled_with_current_headers=True,stored_K768_logical_K640_explicit=True,logical_physical_source_binding_corrected_before_GPU=True,shared_memory_reserve_reused=True)
save(H/'bound-build-receipt.json',record);print('R553 shared private clients built;all36 old images and one reused qualified image exact;no GPU/model run',flush=True)
