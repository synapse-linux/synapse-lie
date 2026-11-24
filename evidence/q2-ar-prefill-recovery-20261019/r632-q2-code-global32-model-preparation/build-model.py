# SPDX-License-Identifier: MIT
"""Build a shared ordinary-prefill caller; preserve every qualified GPU byte."""
from collections import Counter
import hashlib,json,os,shlex,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-code-global32-model-r632'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert read(H/'CPU-thermal/result.json')['exit_code']==0
assert all(x['actual_exit_code']==0 for x in read(H/'CPU-commands.json'))
parent=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
prior=read(E/'r482-attention-normal-delivery/build-receipt.json')
qualified=read(E/'r630-q2-code-address-preparation/complete-ISA-final/audit.json')
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
assert read(E/'r631-q2-code-address-component/result.json')['passed']
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,args,cwd=R):
 args=list(map(str,args))
 with (H/(label+'.log')).open('xb')as f:code=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
 commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code));(H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 print(label,code,flush=True)
 if code:raise SystemExit(code)
def clean(a,src,out):
 a=list(a)
 for f in ['-MT','-MF']:
  if f in a:i=a.index(f);del a[i:i+2]
 if '-MD'in a:a.remove('-MD')
 a[a.index('-c')+1]=str(src);a[a.index('-o')+1]=str(out);return a
base=prior['compiler_commands']['executor'];original=Path(base[base.index('-c')+1])
assert (R/'build/attention-fixed-surface-normal-r482/executor.cpp.o').read_bytes()==subprocess.check_output(['ar','p',str(R/parent['archives']['model']['path']),'executor.cpp.o'])
s=original.read_text();manifest=read(R/'adapters/gufo-state/qwen-q2-code-address-model-entry-edits.json')
for e in manifest['edits']:
 assert s.count(e['old'])==1,e['old'];s=s.replace(e['old'],e['new'])
(H/'model-executor.cpp').write_text(s)
# The manifest is the same shared provider recipe checked independently by CMake.
recipe=R/'build/q2-code-model-tests-r632/executor.cpp'
canonical=recipe.read_text()
for e in reversed(manifest['edits']):
 assert canonical.count(e['new'])==1;canonical=canonical.replace(e['new'],e['old'])
# Source snapshots intentionally retain exact accepted historical executor text.
# Any other canonical source differences are preserved and printed for inspection.
if canonical!=original.read_text():
 import difflib
 (H/'canonical-parent-diff.txt').write_text(''.join(difflib.unified_diff(original.read_text().splitlines(True),canonical.splitlines(True))))
 raise AssertionError('Current provider normal source differs from accepted executor; inspect before building')
a=clean(base,H/'model-executor.cpp',B/'executor.cpp.o')
a[1:1]=['-DLIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC=1','-DLIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC=1','-I'+str(R/'kernels/hip/qwen_flash')]
run('compile-shared-executor',a)
hip=shlex.split(subprocess.check_output(['ninja','-C',str(R/'build/q2-code-address-r630'),'-t','commands','q2_global32'],text=True).strip())
hip=clean(hip,R/'kernels/hip/qwen_flash/q2_code_address.hip',B/'q2_code_address.hip.o');hip.insert(1,'-DLIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC=1')
run('compile-private-HIP',hip,R/'build/q2-code-address-r630')
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
private=extract_codeobjects(B/'q2_code_address.hip.o',H/'private-images');assert len(private)==1
assert sha(private[0])==qualified['images']['global32']['sha256'],'Full qualified GPU image changed'
archives={}
for role in ['core','matrix']:
 d=B/role;d.mkdir();obj=d/'qwen_routed.c.o'
 old=next(x for x in parent['commands'] if x['label']=='compile-C17-'+role)
 a=clean(old['argv'],R/'src/models/qwen_routed.c',obj);run('compile-C17-'+role,a,old['cwd'])
 oldarchive=R/parent['archives'][role]['path'];archive=B/oldarchive.name
 run('copy-'+role,['cp','--reflink=auto',oldarchive,archive]);run('replace-'+role,['ar','r',archive,obj])
 names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines();assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names
 for n in names:
  if n!=obj.name:assert subprocess.check_output(['ar','p',oldarchive,n])==subprocess.check_output(['ar','p',archive,n]),(role,n)
 archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=[obj.name])
oldarchive=R/parent['archives']['model']['path'];archive=B/oldarchive.name
run('copy-model',['cp','--reflink=auto',oldarchive,archive]);run('add-private-entry',['ar','r',archive,B/'executor.cpp.o',B/'q2_code_address.hip.o'])
names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines();assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names+['q2_code_address.hip.o']
for n in names:
 if n!='executor.cpp.o':assert subprocess.check_output(['ar','p',oldarchive,n])==subprocess.check_output(['ar','p',archive,n]),n
archives['model']=dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members=['executor.cpp.o'],added_members=['q2_code_address.hip.o'])
replacements={str(R/parent['archives'][role]['path']):str(R/pin['path']) for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
 a=[replacements.get(x,x.replace(str(R/'build/q2-ssm-lds-layout-normal-r627'),str(B)))for x in recipe['argv']]
 run('link-'+role,a,recipe['cwd']);out=Path(a[a.index('-o')+1]);m=(B/(role+'-link.map')).read_text()
 for needle in [str(archive)+'(executor.cpp.o)',str(archive)+'(q2_code_address.hip.o)','LieQ2CodeModelEnqueue','lie_hip_qwen_q2_code_global32_resident','lie_qwen_routed_code_global32_eligible']:assert needle in m,needle
 assert str(R/archives['core']['path'])+'(qwen_routed.c.o)' in m
 assert str(R/archives['matrix']['path'])+'(qwen_routed.c.o)' not in m
 with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=a,cwd=recipe['cwd'])
 run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
assert len(set(fatbins.values()))==1
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
assert len(before)==36 and len(after)==37
assert Counter(sha(p)for p in after)==Counter(sha(p)for p in before)+Counter([sha(private[0])])
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
sources=['include/lie/qwen_routed.h','src/models/qwen_routed.c','include/lie/hip_qwen_q2_code_address.h','kernels/hip/qwen_flash/q2_code_address.hip','kernels/hip/qwen_flash/q2_code_model_entry.hpp','adapters/gufo-state/qwen-q2-code-address-model-entry-edits.json','cmake/provider/Source.cmake','cmake/provider/Build.cmake','cmake/gufo-runtime/CMakeLists.txt','cmake/qwen-matrix.cmake','tests/test_qwen_q2_code_model.cpp','tests/qwen_q2_code_model_recipe.cmake','tools/qualification/q2_code_model/CMakeLists.txt']
out=dict(passed=True,GPU_used=False,model_inference=False,normal_default_changed=False,selected_R627_unchanged=True,shared_C17_phase_owner=True,shared_bench_server_captured_fatbin=True,all36_selected_GPU_images_exact=True,qualified_R631_global32_full_image_exact=True,normal_AR_unchanged=True,actual_model_launch_verified=False,model_performance_assessed=False,residency_query_both_arms_source_verified=True,actual_loaded_module_residency_verified=False,source_delta_is_three_shared_executor_edits=True,borrowed_bindings_unchanged=True,source_sha256={n:sha(R/n)for n in sources},commands=commands,archives=archives,binaries=binaries,link_commands=links,hip_fatbin_sha256=next(iter(fatbins.values())),candidate_image=dict(path=str(private[0].relative_to(R)),sha256=sha(private[0])),native_image=qualified['images']['selected'],source_parent_sha256=sha(original),qualified_R631_receipt_sha256=sha(E/'r631-q2-code-address-component/result.json'),CPU_CTests=3,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries)),flush=True)
