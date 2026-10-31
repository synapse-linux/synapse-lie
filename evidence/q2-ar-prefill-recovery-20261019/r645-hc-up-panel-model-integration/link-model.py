# SPDX-License-Identifier: MIT
"""Link all clients from one common owner and byte-identical qualified GPU objects."""
from collections import Counter
import hashlib,json,os,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/hc-up-panel-model-r645'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
parent=read(H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
qualified=read(H.parent/'r643-hc-up-panel-implementation/build-receipt.json')
assert read(H/'host-compile-receipt.json')['passed']
assert read(H.parent/'r644-hc-up-panel-component/result.json')['passed']
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
def run(label,argv,cwd=R):
 cwd=Path(cwd).resolve();assert cwd.exists() and cwd.is_relative_to(R)
 if (H/(label+'.log')).exists():
  saved=[c for c in read(H/'actual-commands.json') if c['label']==label]
  assert len(saved)==1 and saved[0]['argv']==list(map(str,argv)) and saved[0]['actual_exit_code']==0
  assert Path(saved[0].get('cwd',R))==cwd
  return
 p=subprocess.run([sys.executable,'-B',str(H/'run-command.py'),'--cwd',str(cwd),label,*map(str,argv)],cwd=R)
 if p.returncode:raise SystemExit(p.returncode)
archives={}
for role in ('core','matrix','model'):
 oldarchive=R/parent['archives'][role]['path'];archive=B/oldarchive.name
 run('copy-'+role,['cp','--reflink=auto',oldarchive,archive])
 if role=='model':
  changed=[B/(name+'.cpp.o')for name in ('device_model','executor','engine')]
  for srcrole,name in [('deferred','hc.hip.o'),('view','f16_projection.hip.o'),('pack','hc-up-panel-pack.hip.o')]:
   pin=qualified['objects'][srcrole];src=R/pin['path'];assert sha(src)==pin['sha256']
   dst=B/name;run('retain-'+srcrole,['cp','--reflink=auto',src,dst]);assert sha(dst)==pin['sha256'];changed.append(dst)
  changed.append(B/'hc-up-panel-entry.c.o')
 else:changed=sorted((B/role).glob('*.o'));assert len(changed)==6
 names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines()
 run('replace-final-'+role,['ar','r',archive,*changed])
 after=subprocess.check_output(['ar','t',archive],text=True).splitlines()
 assert len(after)==len(set(after)),('duplicate member',role)
 expected=names+[p.name for p in changed if p.name not in names]
 assert after==expected,(role,after,expected)
 replacements=set(p.name for p in changed)
 # Compare every untouched member, not just its name or the combined image.
 for member in names:
  if member not in replacements:
   assert subprocess.check_output(['ar','p',archive,member])==subprocess.check_output(['ar','p',oldarchive,member]),(role,member)
 archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),
  changed_members=[n for n in names if n in replacements],added_members=[p.name for p in changed if p.name not in names])
replacements={str(R/parent['archives'][role]['path']):str(R/pin['path'])for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
 a=[replacements.get(x,x.replace(str(R/'build/q2-ssm-lds-layout-normal-r627'),str(B)))for x in recipe['argv']]
 run('link-final-'+role,a,Path(recipe['cwd']));out=Path(a[a.index('-o')+1]);m=(B/(role+'-link.map')).read_text()
 for needle in ['gpu_weight_mirror_owner.c.o','gpu_weight_mirror_budget.c.o','qwen_hc_up_panel_model.c.o',
                'lie_gpu_weight_mirror_find','lie_qwen_hc_up_panel_lookup','lie_qualify_hcp_submit',
                'lie_qualify_hcp_launch_deferred','lie_qualify_hcp_launch_view','lie_qualify_hcp_launch_pack',
                'hc-up-panel-pack.hip.o','hc-up-panel-entry.c.o']:
  assert needle in m,(role,needle)
 for name in ('gpu_weight_mirror_owner.c.o','gpu_weight_mirror_budget.c.o','qwen_hc_up_panel_model.c.o'):
  assert str(R/archives['core']['path'])+'('+name+')' in m
  assert str(R/archives['matrix']['path'])+'('+name+')' not in m
 with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=a,cwd=recipe['cwd'])
 run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
old=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
new=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
expected=Counter(sha(x)for x in old)
image_inputs={}
for srcrole in ('deferred','view','pack','retained-native-deferred','retained-native-view'):
 pin=qualified['objects'][srcrole];assert sha(R/pin['path'])==pin['sha256']
 images=extract_codeobjects(R/pin['path'],H/(srcrole+'-complete-images'));assert len(images)==1
 digest=sha(images[0]);image_inputs[srcrole]=digest
 if srcrole.startswith('retained-native'):expected[digest]-=1
 else:expected[digest]+=1
assert +expected==Counter(sha(x)for x in new),(expected,Counter(sha(x)for x in new))
assert len(old)==36 and len(new)==37
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
(H/'linked-model-receipt.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
 model_inference=False,performance_assessed=False,normal_default_changed=False,selected_R627_unchanged=True,
 MTP_paused=True,numerical_GPU_objects_recompiled=False,all_untouched_archive_members_exact=True,
 original_tensor_adapter_ABI_unchanged=True,actual_shared_model_executor_engine_compiled=True,
 common_C17_owner_budget_and_source_policy_linked_once=True,shared_bench_server_captured_fatbin=True,
 old_complete_images=36,new_complete_images=37,all_unchanged_images_exact=True,
 all_three_qualified_images_exact=True,image_inputs=image_inputs,hip_fatbin_sha256=next(iter(fatbins.values())),
 archives=archives,binaries=binaries,link_commands=links,model_launch_verified=False,
 actual_model_memory_fit_qualified=False,future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,binaries=binaries,numerical_GPU_objects_recompiled=False)),flush=True)
