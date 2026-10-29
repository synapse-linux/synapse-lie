# SPDX-License-Identifier: MIT
"""Private shared model binding; host compilation only,qualified numerical object reused."""
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from collections import Counter
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-panel-model-r553';SOURCE=R/'build/q2-indexer-carry-normal-r406/provider-source'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert load(H/'CPU-accepted-run/result.json')['exit_code']==0
assert load(H/'build-run/result.json')['exit_code']==1
parent=load(E/'r509-hc-moe-normal-delivery-preparation/build-receipt.json')
for pin in list(parent['binaries'].values())+[parent[k]for k in ('model_archive','core_archive','matrix_archive')]:assert sha(R/pin['path'])==pin['sha256']
old_executor=R/'build/attention-fixed-surface-normal-tests-r482/executor.cpp'
attn=load(E/'r482-attention-normal-delivery/build-receipt.json')
assert sha(old_executor)==attn['compiled_executor_sha256']
assert subprocess.check_output(['ar','p',str(R/parent['model_archive']['path']),'executor.cpp.o'])==(R/'build/attention-fixed-surface-normal-r482/executor.cpp.o').read_bytes()

commands=load(H/'build-commands.json');assert all(x['actual_exit_code']==0 for x in commands)
for name,digest in load(H/'source-delta.json')['compiled_sha256'].items():assert sha(B/'source'/name)==digest
os.environ['TMPDIR']=str(B/'tmp')
def run(label,args,cwd=R):
 args=list(map(str,args))
 with(H/(label+'.log')).open('x')as f:p=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=p.returncode));save(H/'link-stage-commands.json',commands);print(label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
def members(path):
 names=subprocess.check_output(['ar','t',str(path)],text=True).splitlines();assert len(names)==len(set(names))
 return {n:hashlib.sha256(subprocess.check_output(['ar','p',str(path),n])).hexdigest()for n in names}
archives={};product=R/'build/q2-product-recovery-r372'
for key,source,names in [('model_archive',R/parent['model_archive']['path'],['device_model.cpp.o','executor.cpp.o','batch.cpp.o','engine.cpp.o','q2-weight-panel-candidate.o']),('core_archive',R/parent['core_archive']['path'],['gpu_resources.c.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o']),('matrix_archive',R/parent['matrix_archive']['path'],['gpu_resources.c.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o']),('adapter_archive',product/'liblie_gufo.a',['gufo.cpp.o'])]:
 target=B/source.name;before=members(source);after=members(target)
 changed={n for n in before if before[n]!=after[n]};added=set(after)-set(before)
 assert changed|added<=set(names)
 for name in names:assert after[name]==sha(B/name),(key,name)
 if key!='adapter_archive':assert changed|added==set(names),(key,changed,added)
 else:assert not changed and not added,'Recompiled unchanged adapter unexpectedly drifted'
 archives[key]=dict(path=str(target.relative_to(R)),sha256=sha(target),changed_members=sorted(changed),added_members=sorted(added),unchanged_members=len(before)-len(changed))
dep=(B/'gufo.cpp.d').read_text()
for name in ['device_model.hpp','executor.hpp']:assert str(B/'source/src/models/qwen38_flash_next/kernels/rocm'/name)in dep
qualified=load(E/'r549-q2-weight-panel-preparation/ISA-proof.json')['objects']['candidate']
assert sha(R/qualified['path'])==qualified['sha256']==sha(B/'q2-weight-panel-candidate.o')
replacements={str(R/parent[k]['path']):str(R/archives[k]['path'])for k in ('model_archive','core_archive','matrix_archive')}
links={};binaries={};fatbins={};identities={}
for role,row in parent['link_commands'].items():
 args=[replacements.get(x,str(B/'liblie_gufo.a')if x=='liblie_gufo.a'else x.replace(str(R/'build/q2-hc-moe-normal-candidate-r509'),str(B)))for x in row['argv']]
 run('link-'+role,args,Path(row['cwd']));binary=Path(args[args.index('-o')+1]);mapping=(B/(role+'-link.map')).read_text()
 for symbol in ['LiePrepareQ2Panels','LieBindQ2Panels','LieQ2PanelDown','lie_qwen_q2_panel_budget_make','lie_qwen_q2_panel_prepare','lie_qwen_q2_panel_lookup','lie_qualify_q2_weight_panel_pack','lie_qualify_q2_weight_panel','q2-weight-panel-candidate.o','qwen_q2_panel_owner.c.o','qwen_q2_panel_model.c.o']:
  assert symbol in mapping,(role,symbol)
 for unit in ('device_model','executor','engine','batch'):assert str(B/Path(archives['model_archive']['path']).name)+'('+unit+'.cpp.o)'in mapping,(role,unit)
 assert str(B/'liblie_gufo.a')+'(gufo.cpp.o)'in mapping
 run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 if role!='server':identities[role]=load(H/('masked-'+role+'.log'));assert identities[role]==parent['masked_preflight_identities'][role]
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
record=dict(passed=True,parent='R509',binaries=binaries,archives=archives,compiler_commands=[c for c in commands if c['label'].startswith('compile-')],link_commands=links,all36_parent_numerical_images_byte_exact=True,additional_image_sha256=sha(expected_image[0]),saved_R549_numerical_object_sha256=qualified['sha256'],numerical_objects_rebuilt=0,CPP_class_users_recompiled=['device_model.cpp','executor.cpp','batch.cpp','engine.cpp','adapters/gufo.cpp'],shared_bench_server_captured=True,hip_fatbin_sha256=fatbins['bench'],masked_preflight_identities=identities,actual_host_symbols_linked=True,actual_GPU_launch_verified=False,model_memory_fit_qualified=False,model_performance_assessed=False,normal_default_changed=False,GPU_used=False,MTP_optimization_paused=True,future_grant=False)
save(H/'build-receipt.json',record);print('R553 shared private clients built;all36 old images and one reused qualified image exact;no GPU/model run',flush=True)
