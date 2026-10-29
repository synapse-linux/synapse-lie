# SPDX-License-Identifier: MIT
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-panel-model-final-r553'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
assert load(H/'CPU-shared-reserve-run/result.json')['exit_code']==0
parent=load(H/'build-receipt.json');assert parent['passed']
for p in list(parent['binaries'].values())+list(parent['archives'].values()):assert sha(R/p['path'])==p['sha256']
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp');commands=[]
def run(label,args,cwd=R):
 args=list(map(str,args))
 with(H/('shared-reserve-'+label+'.log')).open('x')as f:p=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
 commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=p.returncode));save(H/'shared-reserve-build-commands.json',commands);print(label,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
run('compile-C17-policy',['cc','-std=c17','-O2','-g','-DNDEBUG','-fPIC','-Wall','-Wextra','-Werror','-I'+str(R/'include'),'-c',R/'src/models/qwen_q2_panel_model.c','-o',B/'qwen_q2_panel_model.c.o'])
def members(p):
 return {n:hashlib.sha256(subprocess.check_output(['ar','p',str(p),n])).hexdigest()for n in subprocess.check_output(['ar','t',str(p)],text=True).splitlines()}
archives=dict(parent['archives']);replacements={}
for key in ('core_archive','matrix_archive'):
 old=R/parent['archives'][key]['path'];target=B/old.name;before=members(old)
 run('copy-'+key,['cp','--reflink=auto',old,target]);run('update-'+key,['ar','r',target,B/'qwen_q2_panel_model.c.o']);after=members(target)
 assert before.keys()==after.keys()and[n for n in before if before[n]!=after[n]]==['qwen_q2_panel_model.c.o']
 archives[key]=dict(path=str(target.relative_to(R)),sha256=sha(target),previous_path=str(old.relative_to(R)),changed_members=['qwen_q2_panel_model.c.o'],other_members_byte_exact=True)
 replacements[str(old)]=str(target)
binaries={};links={};identities={};fatbins={}
old_build=(R/parent['binaries']['bench']['path']).parent
for role,row in parent['link_commands'].items():
 args=[]
 for x in row['argv']:
  if x in replacements:x=replacements[x]
  elif x==str(R/parent['binaries'][role]['path'])or ('-link.'in x and str(old_build)in x):x=x.replace(str(old_build),str(B))
  args.append(x)
 # Explicit late dependency;normal CMake owns the same transitive link.
 args.append(str(R/'build/q2-product-recovery-r372/liblie_memory_live.a'))
 run('link-'+role,args,Path(row['cwd']));out=Path(args[args.index('-o')+1]);mapping=(B/(role+'-link.map')).read_text()
 for symbol in ('lie_qwen_q2_panel_budget_make','lie_memory_live_calculate','LiePrepareQ2Panels','LieQ2PanelDown','q2-weight-panel-candidate.o'):
  assert symbol in mapping,(role,symbol)
 run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
 if role!='server':identities[role]=load(H/('shared-reserve-masked-'+role+'.log'));assert identities[role]==parent['masked_preflight_identities'][role]
 with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 assert fatbins[role]==parent['hip_fatbin_sha256']
 binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=args,cwd=row['cwd'])
assert len(set(fatbins.values()))==1
record=dict(parent);record.update(binaries=binaries,archives=archives,link_commands=links,masked_preflight_identities=identities,compiler_commands=parent['compiler_commands']+[c for c in commands if c['label'].startswith('compile')],shared_default_host_reserve_reused=True,shared_reserve_library=dict(path='build/q2-product-recovery-r372/liblie_memory_live.a',sha256=sha(R/'build/q2-product-recovery-r372/liblie_memory_live.a')),CPP_and_numerical_objects_recompiled_in_final_update=0,all37_private_numerical_images_byte_exact=True,hip_fatbin_sha256=fatbins['bench'],previous_preparation_receipt_sha256=sha(H/'build-receipt.json'))
save(H/'final-build-receipt.json',record)
print('R553 final shared-reserve clients ready;all37 numerical images exact;no GPU/model inference',flush=True)
