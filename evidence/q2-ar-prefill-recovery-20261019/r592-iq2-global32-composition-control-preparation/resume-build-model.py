# SPDX-License-Identifier: MIT
"""Build one host-default axis over matched numerical images; GPU masked."""
from pathlib import Path
from collections import Counter
import ast,hashlib,importlib.util,json,os,struct,subprocess,sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/q2-iq2-global32-composition-r592'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
host=read(H/'host-final-checks.json');assert host['passed']and host['unique_CTests_passed']==58
assert len(host['private_header_compile_refusals'])==5
parent=read(E/'r590-iq2-global32-normal-preparation/build-receipt.json')
for name,want in parent['source_sha256'].items():
 if name not in ['tests/test_iq2_global32_model_entry.cpp','tools/qualification/iq2_global32_model/CMakeLists.txt']:
  assert sha(R/name)==want,name
pins=[*parent['binaries'].values(),*parent['archives'].values(),*parent['objects'].values(),*parent['images'].values()]
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin
assert read(H/'build-thermal/result.json')['exit_code']==1
assert (B/'tmp').is_dir();os.environ['TMPDIR']=str(B/'tmp');commands=read(H/'commands.json')
def run(label,args,cwd=R):
 argv=list(map(str,args))
 with(H/(label+'.log')).open('xb')as f:
  code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=600).returncode
 commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
 (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n');print(json.dumps(commands[-1]),flush=True)
 if code:raise SystemExit(code)
recipe=next(x['argv']for x in parent['commands']if x['label']=='compile-normal')
args=[];i=1
while i<len(recipe):
 if recipe[i]in ['-c','-o']:i+=2;continue
 args.append(recipe[i]);i+=1
with (R/parent['images']['normal']['path']).open('rb')as f:
 symbols=[x.name for x in ELFFile(f).get_section_by_name('.dynsym').iter_symbols()if x.name.startswith('__hip_cuid_')]
assert len(symbols)==1
cuid=symbols[0].removeprefix('__hip_cuid_');assert len(cuid)==16 and all(x in '0123456789abcdef'for x in cuid)
with (R/parent['images']['global32']['path']).open('rb')as f:
 assert symbols[0]not in[x.name for x in ELFFile(f).get_section_by_name('.dynsym').iter_symbols()]
objects={}
for name,arm in [('control',0),('candidate',1)]:
 obj=B/(name+'-stable-cuid.o');objects[name]=obj
 run('compile-'+name+'-stable-cuid',[recipe[0],*args,'-include',R/'tools/qualification/iq2-global32-composition-control.hpp',
  '-DLIE_IQ2_PRIVATE_MODEL_COMPOSITION_QUALIFICATION=1','-DLIE_IQ2_GLOBAL32_COMPOSITION_ARM='+str(arm),'-cuid='+cuid,
  '-c',R/'kernels/hip/qwen_flash/iq2_feature_wide.hip','-o',obj])
 assert b'LIE_DIAG_IQ2_WEIGHT_GLOBAL32'not in obj.read_bytes()
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py');isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
images={}
for role,obj in objects.items():
 found=extract_codeobjects(obj,H/(role+'-stable-cuid-images'));assert len(found)==1
 images[role]=found[0]
metadata={role:{x['.name']:x for x in isa.metadata([image])}for role,image in images.items()}
reference=R/parent['images']['normal']['path']
assert metadata['control']==metadata['candidate']==parent['metadata']['normal']
for name in metadata['control']:
 assert function_extent(images['control'],name)[1:]==function_extent(images['candidate'],name)[1:]==function_extent(reference,name)[1:],name
assert sha(images['control'])==sha(images['candidate']),'Numerical images differ between host-default arms'
tree=ast.parse((E/'r521-iq2-feature-wave-output-preparation/audit.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='tables')
ns=dict(ELFFile=ELFFile,hashlib=hashlib);exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-table-reader','exec'),ns)
assert ns['tables'](images['control'])==ns['tables'](images['candidate'])==ns['tables'](reference)
tree=ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='functions')
ns=dict(struct=struct);exec(compile(ast.Module(body=[node],type_ignores=[]),'retained-host-reader','exec'),ns)
entry='lie_hip_qwen_iq2_feature_wide128'
normal_host=ns['functions'](R/parent['objects']['normal']['path'])
control_host=ns['functions'](objects['control']);candidate_host=ns['functions'](objects['candidate'])
assert candidate_host[entry]==normal_host[entry],'Qualified ON host binding differs from canonical normal entry'
assert control_host[entry]!=candidate_host[entry]
assert set(control_host)==set(candidate_host)
assert all(control_host[k]==candidate_host[k]for k in control_host if k!=entry),'An unrelated host function changed'
canonical_host_all_exact=(candidate_host==normal_host)
for role,obj in objects.items():run(role+'-host-disassembly',['objdump','-dr','--disassemble='+entry,obj])
for role in ['control','candidate']:
 text=(H/(role+'-host-disassembly.log')).read_text()
 assert text.count('R_X86_64_PLT32\tlie_qwen_iq2_commit_enabled-0x4')==1
 assert text.count('R_X86_64_PLT32\tlie_hip_qwen_iq2_weight_global32-0x4')==1
 assert 'getenv'not in text
 assert ('xor    %edi,%edi'in text)if role=='control'else('mov    $0x1,%edi'in text)
source=R/parent['archives']['model']['path'];members=subprocess.check_output(['ar','t',str(source)],text=True).splitlines();member='iq2_feature_wide.hip.o'
archives={};binaries={};links={};fatbins={};canonical_sections={}
for role,obj in objects.items():
 folder=B/role;folder.mkdir(exist_ok=False);archive=folder/source.name
 run(role+'-copy-model',['cp','--reflink=auto',source,archive])
 replacement=folder/member;replacement.write_bytes(obj.read_bytes());run(role+'-replace-entry',['ar','r',archive,replacement])
 assert subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()==members
 for name in members:
  if name!=member:assert subprocess.check_output(['ar','p',str(source),name])==subprocess.check_output(['ar','p',str(archive),name]),(role,name)
 archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive));binaries[role]={};links[role]={}
 old_root=str(R/'build/q2-iq2-global32-normal-r590')
 for client,link in parent['link_commands'].items():
  argv=[x.replace(old_root,str(folder))for x in link['argv']]
  run(role+'-link-'+client,argv,Path(link['cwd']))
  out=Path(argv[argv.index('-o')+1]);mapfile=(folder/(client+'-link.map')).read_text()
  assert str(archive)+'('+member+')'in mapfile
  assert str(archive)+'(iq2_weight_global32.hip.o)'in mapfile
  binaries[role][client]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role][client]=dict(argv=argv,cwd=link['cwd'])
  with out.open('rb')as f:fatbins[role+'-'+client]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
  run(role+'-masked-'+client,[out,'--help']if client=='server'else[out,'--suite','core','--build-info'])
assert len(set(fatbins.values()))==1,'Full fatbins differ across arms/clients'
for client,pin in binaries['candidate'].items():
 with (R/pin['path']).open('rb')as left,(R/parent['binaries'][client]['path']).open('rb')as right:
  a,b=ELFFile(left),ELFFile(right);canonical_sections[client]={}
  for name in ['.text','.rodata','.data','.hip_fatbin']:
   x,y=a.get_section_by_name(name),b.get_section_by_name(name)
   assert (x is None)==(y is None)
   canonical_sections[client][name]=(x is None or x.data()==y.data())
parent_images=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
expected=Counter(sha(x)for x in parent_images);old_hash=parent['images']['normal']['sha256'];assert expected[old_hash]==1
expected[old_hash]-=1
if not expected[old_hash]:del expected[old_hash]
expected[sha(images['candidate'])]+=1
for role in ['control','candidate']:
 found=extract_codeobjects(R/binaries[role]['bench']['path'],H/(role+'-complete-images'))
 assert len(found)==37 and Counter(sha(x)for x in found)==expected
for pin in pins:assert sha(R/pin['path'])==pin['sha256'],pin
paths=[*parent['source_sha256'],'tools/qualification/iq2-global32-composition-control.hpp']
record=dict(passed=True,GPU_used=False,original_model_inference=False,
 stable_compilation_unit_id=cuid,stable_ID_is_existing_R590_same_TU=True,original_default_hash_CUID_failure_preserved=True,
 single_axis='Qualified host C17 default false/true;no private environment and no numerical-source modification.',
 complete_GPU_images_identical_between_arms=True,shared_6_product_fatbin=True,
 source_math_and_phase_scope_unchanged=True,native_functions_full_metadata_tables_exact=True,
 qualified_ON_host_entry_exact_to_normal_R590=True,qualified_ON_all_host_functions_exact_to_R590=canonical_host_all_exact,other_host_function_bytes_equal_between_arms=True,canonical_R590_candidate_section_equal=canonical_sections,other35_complete_images_and_global32_exact=True,
 all_other_model_archive_members_and_C17_owners_exact=True,
 parent_R590_complete_native_image_equal=(sha(images['candidate'])==parent['images']['normal']['sha256']),
 parent_R590_full_fatbin_equal=(next(iter(fatbins.values()))==parent['shared_fatbin_sha256']),
 source_sha256={x:sha(R/x)for x in paths},objects={k:dict(path=str(v.relative_to(R)),sha256=sha(v))for k,v in objects.items()},
 images={k:dict(path=str(v.relative_to(R)),sha256=sha(v))for k,v in images.items()},
 global32_image=parent['images']['global32'],shared_fatbin_sha256=next(iter(fatbins.values())),
 binaries=binaries,archives=dict(models=archives,core=parent['archives']['core'],matrix=parent['archives']['matrix']),
 link_commands=links,commands=commands,CPU_CTests=58,private_header_compile_refusals=5,
 actual_GPU_launch_verified=False,matched_model_performance_assessed=False,
 actual_composition_matched_model_scope_pending=True,selected_normal_changed=False,selected_normal_R584_retained=True,
 MTP_optimization_paused=True,causal_AR_guard_explanation_established=False,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,full_fatbin=record['shared_fatbin_sha256'],same_as_R590=record['parent_R590_full_fatbin_equal'],binaries=binaries)),flush=True)
