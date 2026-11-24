# SPDX-License-Identifier: MIT
"""Resume after auditing source-derived code-object identity/debug differences."""
from collections import Counter
import ast,hashlib,json,os,subprocess,sys,importlib.util
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/q2-code-global32-model-r632'
read=lambda p:json.loads(Path(p).read_bytes())
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert read(H/'CPU-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert 'Full qualified GPU image changed' in (H/'build-thermal/command.log').read_text()
parent=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
prior=read(E/'r482-attention-normal-delivery/build-receipt.json')
qualified=read(E/'r630-q2-code-address-preparation/complete-ISA-final/audit.json')
source=(H/'build-model.py').read_text();nodes=ast.parse(source).body
for name in ['sha','run','clean']:
 node=next(n for n in nodes if isinstance(n,ast.FunctionDef)and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),'<same-build-helper>','exec'))
commands=read(H/'build-commands.json')
assert len(commands)==2 and all(x['actual_exit_code']==0 for x in commands)
private=[H/'private-images/co00.hsaco']
original=Path(prior['compiler_commands']['executor'][prior['compiler_commands']['executor'].index('-c')+1])
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py');isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
reference=R/qualified['images']['global32']['path']
a=isa.metadata([reference]);b=isa.metadata(private);assert a==b and len(a)==1
name=a[0]['.name'];assert function_extent(reference,name)[1:]==function_extent(private[0],name)[1:]
with reference.open('rb')as f,private[0].open('rb')as g:
 old=ELFFile(f);new=ELFFile(g);changed=[]
 assert [s.name for s in old.iter_sections()]==[s.name for s in new.iter_sections()]
 for s in old.iter_sections():
  t=new.get_section_by_name(s.name)
  if s.data()!=t.data():changed.append(s.name)
 assert set(changed)=={'.gnu.hash','.hash','.dynstr','.debug_line','.strtab'}
 for label in ['.dynstr','.strtab']:
  x=old.get_section_by_name(label).data();y=new.get_section_by_name(label).data()
  import re
  x=re.sub(b'__hip_cuid_[0-9a-f]{16}',b'__hip_cuid_IDENTITY',x)
  y=re.sub(b'__hip_cuid_[0-9a-f]{16}',b'__hip_cuid_IDENTITY',y)
  assert x==y
proof=dict(passed=True,GPU_used=False,full_image_exact=False,numerical_function_and_full_metadata_exact=True,all_text_data_sections_exact=True,changed_sections=changed,reference_sha256=sha(reference),actual_sha256=sha(private[0]),function_name=name,function_sha256=hashlib.sha256(function_extent(private[0],name)[2]).hexdigest(),reason='Added host-only residency query changes CUID/hash/debug sections; no numerical instruction/data/metadata change',initial_exit1_preserved=True)
(H/'GPU-image-identity-audit.json').write_text(json.dumps(proof,indent=2)+'\n')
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
out=dict(passed=True,GPU_used=False,model_inference=False,normal_default_changed=False,selected_R627_unchanged=True,shared_C17_phase_owner=True,shared_bench_server_captured_fatbin=True,all36_selected_GPU_images_exact=True,qualified_R631_global32_full_function_and_metadata_exact=True,qualified_R631_global32_full_image_exact=False,GPU_image_identity_audit=proof,normal_AR_unchanged=True,actual_model_launch_verified=False,model_performance_assessed=False,residency_query_both_arms_source_verified=True,actual_loaded_module_residency_verified=False,source_delta_is_three_shared_executor_edits=True,borrowed_bindings_unchanged=True,source_sha256={n:sha(R/n)for n in sources},commands=commands,archives=archives,binaries=binaries,link_commands=links,hip_fatbin_sha256=next(iter(fatbins.values())),candidate_image=dict(path=str(private[0].relative_to(R)),sha256=sha(private[0])),native_image=qualified['images']['selected'],source_parent_sha256=sha(original),qualified_R631_receipt_sha256=sha(E/'r631-q2-code-address-component/result.json'),CPU_CTests=3,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries)),flush=True)
