# SPDX-License-Identifier: MIT
"""Correct only host module residency; keep exact model/kernel objects."""
from collections import Counter
import hashlib,json,os,subprocess,sys,resource
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r674-iq2-header-reuse-model-preparation';B=R/'build/iq2-header-reuse-model-r676'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
old=read(P/'build-receipt.json');failure=read(E/'r675-iq2-header-reuse-model8k/failure-analysis.json')
assert failure['passed']and failure['external_retirement_passed']and not failure['model_PP_TG_measured']
for name,want in old['source_sha256'].items():
 if name!='kernels/hip/qwen_flash/iq2_header_reuse_residency.hip':assert sha(R/name)==want,name
for pin in [*old['archives'].values(),*old['binaries'].values(),old['qualified_object'],old['candidate_image']]:assert sha(R/pin['path'])==pin['sha256']
assert B.is_dir()and(B/'tmp').is_dir();os.environ['TMPDIR']=str(B/'tmp')
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
for name,want in read(H/'retained-build-bytes.json').items():assert sha(R/name)==want,name
commands=[x for x in read(H/'commands-initial.json')if x['actual_exit_code']==x['expected_exit_code']]
def run(label,argv,expected=0,cwd=R):
 argv=list(map(str,argv));assert Path(cwd).is_relative_to(R)
 prior=[x for x in commands if x['label']==label]
 if prior:
  assert len(prior)==1 and prior[0]['argv']==argv and prior[0]['actual_exit_code']==expected
  return
 with(H/(label+'.log')).open('xb')as out:child=subprocess.run(argv,cwd=cwd,stdout=out,stderr=subprocess.STDOUT,timeout=300)
 row=dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=child.returncode,expected_exit_code=expected);commands.append(row)
 (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
 assert child.returncode==expected,(label,child.returncode)
 print(json.dumps(dict(completed=label,actual_exit_code=child.returncode)),flush=True)
recipe=next(x['argv']for x in old['commands']if x['label']=='compile-host-only-residency')
resident=B/'iq2_header_reuse_residency.hip.o';argv=list(recipe);argv[argv.index('-o')+1]=str(resident)
run('compile-host-only-residency',argv)
with resident.open('rb')as f:
 s=ELFFile(f).get_section_by_name('.hip_fatbin');assert s is None or s.data_size==0
symbols=subprocess.check_output(['nm','--undefined-only',resident],text=True);(H/'undefined-symbols.txt').write_text(symbols)
q=read(E/'r671-iq2-feature-header-reuse/build-result.json')
for role in ['selected_current','candidate']:assert q[role]['symbol']in symbols,role
old_archive=R/old['archives']['model']['path'];archive=B/old_archive.name
run('copy-private-model',['cp','--reflink=auto',old_archive,archive]);run('replace-host-residency',['ar','r',archive,resident])
names=subprocess.check_output(['ar','t',old_archive],text=True).splitlines();assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names
for name in names:
 if name!=resident.name:assert subprocess.check_output(['ar','p',old_archive,name])==subprocess.check_output(['ar','p',archive,name]),name
archives={**old['archives'],'model':dict(path=str(archive.relative_to(R)),sha256=sha(archive),changed_members_from_R674=[resident.name])}
binaries={};links={};fatbins={};old_build=R/'build/iq2-header-reuse-model-r674'
for role,recipe_row in old['link_commands'].items():
 argv=[x.replace(str(old_build),str(B))for x in recipe_row['argv']]
 run('link-'+role,argv,cwd=recipe_row['cwd']);binary=Path(argv[argv.index('-o')+1])
 run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
 with binary.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
 assert fatbins[role]==old['hip_fatbin_sha256']
 binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe_row['cwd'])
# Intercept the real compiled API bridge. No mock numerical body is introduced:
# both actual retained kernels provide only their linked host symbol identity.
test=B/'test-residency.o';argv=list(recipe);argv[argv.index('-c')+1]=str(R/'tools/qualification/test-iq2-header-reuse-residency.cpp');argv[argv.index('-o')+1]=str(test);argv.insert(argv.index('-c'),'-UNDEBUG')
run('compile-CPU-interceptor',argv)
link=[recipe[0],'--hip-link','--offload-arch=gfx1151','-Wl,--wrap=hipFuncGetAttributes',test,resident,archive,R/archives['matrix']['path'],R/archives['core']['path'],'-L/opt/rocm/lib','-Wl,-rpath,/opt/rocm/lib','-lamdhip64','-ldl','-lpthread','-o',B/'test-residency']
run('link-CPU-interceptor',link);run('CPU-two-module-residency',[B/'test-residency'])
oldresident=B/'old-single-module-residency.o';oldresident.write_bytes(subprocess.check_output(['ar','p',old_archive,resident.name]))
mutant=[oldresident if x==resident else old_archive if x==archive else B/'test-single-module-mutant'if x==B/'test-residency'else x for x in link]
run('link-actual-old-single-module-mutant',mutant)
run('reject-actual-old-single-module-mutant',[B/'test-single-module-mutant'],expected=-6)
for pin in [*old['archives'].values(),*old['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
assert sha(R/old['qualified_object']['path'])==old['qualified_object']['sha256']
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
 source_has_uncommitted_host_residency_fix=True,source_delta='Host-only bridge queries both native wide128 and exact candidate, not only candidate',
 shared_C17_model_owner_unchanged=True,canonical_executor_and_phase_scope_unchanged=True,
 all_other_archive_members_exact=True,all38_GPU_images_and_same_fatbin_exact=True,
 numerical_GPU_objects_recompiled=False,normal_default_changed=False,model_loaded_image_fix_GPU_verified=False,
 actual_CPU_interceptor_passed=True,actual_old_single_module_mutant_rejected=True,
 original_three_C17_CTests_reused_unchanged=True,original_C17_test_receipt_sha256=sha(P/'integration-tests.json'),
 commands=commands,source_sha256={name:sha(R/name)for name in [*old['source_sha256'],'tools/qualification/test-iq2-header-reuse-residency.cpp']},
 archives=archives,binaries=binaries,link_commands=links,hip_fatbin_sha256=old['hip_fatbin_sha256'],
 candidate_image=old['candidate_image'],qualified_object=old['qualified_object'],
 predecessor_failure_strong_sha256=failure['strong_sha256'],predecessor_failure_release_sha256=failure['release_sha256'],
 MTP_paused=True,future_grant=False,goal_complete=False)
(H/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,clients_linked=3,numerical_rebuild=False,actual_model_GPU_fix_verified=False)))
