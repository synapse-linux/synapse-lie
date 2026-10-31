# SPDX-License-Identifier: MIT
"""Link a private shared model caller over the exact GPU-qualified IQ2 object."""
from collections import Counter
import hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/iq2-header-reuse-model-r674';T=R/'build/iq2-header-reuse-model-contract-r674'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
tests=read(H/'integration-tests.json');assert tests['passed']and len(tests['tests'])==3
for name,want in tests['source_sha256'].items():
    if name!='kernels/hip/qwen_flash/iq2_header_reuse_residency.hip':assert sha(R/name)==want,name
parent=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
oldhost=read(E/'r648-hc-up-panel-normal-preparation/build-receipt.json')
component=read(E/'r673-iq2-header-reuse-component/analysis.json')
assert component['passed']and read(E/'r673-iq2-header-reuse-component/publication-verification.json')['passed']
assert component['decision']=='RETAIN_FOR_MATCHED_MODEL_QUALIFICATION'
qualified=read(E/'r671-iq2-feature-header-reuse/build-result.json')
numerical=R/qualified['objects']['candidate']['path'];assert sha(numerical)==qualified['objects']['candidate']['sha256']
for name in ['kernels/hip/qwen_flash/iq2_paired_owner.inc','kernels/hip/qwen_flash/iq2_feature_wide.hip','tools/qualification/iq2-feature-header-reuse-probe.hip']:
    assert sha(R/name)==qualified['source_sha256'][name],name
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
oldcmd=next(x['argv']for x in oldhost['commands']if x['label']=='compile-normal-executor')
oldsource=Path(oldcmd[oldcmd.index('-c')+1]);native=(T/'executor.cpp.native').read_text()
assert oldsource.read_text()==native,'Current normal source differs from retained R654 executor'
source=native
manifest=read(R/'adapters/gufo-state/qwen-iq2-header-reuse-model-entry-edits.json')
for edit in manifest['edits']:
    assert source.count(edit['old'])==1;source=source.replace(edit['old'],edit['new'],1)
assert source==(T/'executor.cpp').read_text()
assert B.exists()and(B/'tmp').exists();os.environ['TMPDIR']=str(B/'tmp')
(H/'model-executor.cpp').write_text(source)
commands=[x for x in read(H/'build-commands-initial.json')if x['actual_exit_code']==0]
retained_host=read(H/'retained-host-compiles.json')
def run(label,argv,cwd=R):
    argv=list(map(str,argv));cwd=Path(cwd);assert cwd.is_relative_to(R)
    if label in retained_host:
        pin=retained_host[label];assert sha(R/pin['path'])==pin['sha256']
        assert any(x['label']==label and x['argv']==argv and x['actual_exit_code']==0 for x in commands)
        return
    with(H/(label+'.log')).open('xb')as f:
        code=subprocess.run(argv,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,timeout=900).returncode
    commands.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-4500:],flush=True);raise SystemExit(code)
def clean(argv,src,out):
    argv=list(argv)
    for flag in ['-MT','-MF']:
        if flag in argv:i=argv.index(flag);del argv[i:i+2]
    if '-MD'in argv:argv.remove('-MD')
    argv[argv.index('-c')+1]=str(src);argv[argv.index('-o')+1]=str(out)
    return argv
argv=clean(oldcmd,H/'model-executor.cpp',B/'executor.cpp.o')
argv.insert(1,'-DLIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=1');run('compile-shared-executor',argv)
c17=next(x for x in parent['commands']if x['label']=='compile-C17-core')
owner=B/'qwen_iq2_header_reuse_submit.c.o'
argv=clean(c17['argv'],R/'src/models/qwen_iq2_header_reuse_submit.c',owner)
argv.insert(1,'-DLIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=1');run('compile-C17-submit',argv,c17['cwd'])
# Host-only symbol residency; the exact numerical object is never rebuilt.
recipe=next(x['argv']for x in read(E/'r671-iq2-feature-header-reuse/commands.json')if x['label']=='compile-candidate')
resident=B/'iq2_header_reuse_residency.hip.o'
argv=clean(recipe,R/'kernels/hip/qwen_flash/iq2_header_reuse_residency.hip',resident)
argv.remove('-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1')
argv[1:1]=['--offload-host-only','-DLIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=1']
run('compile-host-only-residency',argv)
with resident.open('rb')as f:
    section=ELFFile(f).get_section_by_name('.hip_fatbin')
    assert section is None or section.data_size==0,'Residency wrapper introduced another device module'
undefined=subprocess.check_output(['nm','--undefined-only',resident],text=True)
assert qualified['candidate']['symbol']in undefined,'Residency bridge does not reference the qualified specialization'
(H/'residency-undefined-symbols.txt').write_text(undefined)
retained=B/'iq2-header-reuse-qualified.o';run('retain-qualified-IQ2',['cp','--reflink=auto',numerical,retained])
assert sha(retained)==qualified['objects']['candidate']['sha256']
archive=B/Path(parent['archives']['model']['path']).name;oldarchive=R/parent['archives']['model']['path']
run('copy-model',['cp','--reflink=auto',oldarchive,archive])
extra=[owner,resident,retained]
run('add-private-caller',['ar','r',archive,B/'executor.cpp.o',*extra])
names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines()
assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names+[x.name for x in extra]
for name in names:
    if name!='executor.cpp.o':assert subprocess.check_output(['ar','p',oldarchive,name])==subprocess.check_output(['ar','p',archive,name]),name
archives={**parent['archives'],'model':dict(path=str(archive.relative_to(R)),sha256=sha(archive),
    changed_members=['executor.cpp.o'],added_members=[x.name for x in extra])}
mapping={str(R/parent['archives'][role]['path']):str(R/pin['path'])for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
    argv=[mapping.get(x,x.replace(str(R/'build/ssm-grid4-normal-r654'),str(B)))for x in recipe['argv']]
    run('link-'+role,argv,recipe['cwd']);binary=Path(argv[argv.index('-o')+1]);linkmap=(B/(role+'-link.map')).read_text()
    for name in ['executor.cpp.o',owner.name,resident.name,retained.name]:assert str(archive)+'('+name+')'in linkmap,(role,name)
    for symbol in ['lie_qwen_iq2_header_reuse_model_submit','lie_hip_qwen_iq2_header_reuse_resident','lie_qualify_iq2_feature_header_reuse']:
        assert symbol in linkmap,(role,symbol)
    with binary.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    run('masked-'+role,[binary,'--help']if role=='server'else[binary,'--suite','core','--build-info'])
    binaries[role]=dict(path=str(binary.relative_to(R)),sha256=sha(binary));links[role]=dict(argv=argv,cwd=recipe['cwd'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
private,=extract_codeobjects(retained,H/'private-complete-images')
assert sha(private)==qualified['candidate']['image']['sha256']
assert Counter(sha(x)for x in after)==Counter(sha(x)for x in before)+Counter([sha(private)])
assert len(before)==37 and len(after)==38
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name,want in tests['source_sha256'].items():
    if name!='kernels/hip/qwen_flash/iq2_header_reuse_residency.hip':assert sha(R/name)==want,name
result=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    normal_default_changed=False,selected_R654_unchanged=True,
    private_C17_submit_owner=True,shared_bench_server_captured_fatbin=True,
    all37_current_GPU_images_exact=True,qualified_R671_R673_candidate_full_image_exact=True,
    numerical_GPU_object_recompiled=False,no_extra_residency_device_module=True,
    native_AR_dispatch_unchanged=True,actual_model_launch_verified=False,
    residency_query_both_arms_source_verified=True,actual_loaded_module_residency_verified=False,
    source_delta_is_two_shared_executor_edits=True,borrowed_bindings_unchanged=True,
    source_sha256={name:sha(R/name)for name in tests['source_sha256']},commands=commands,archives=archives,binaries=binaries,
    link_commands=links,hip_fatbin_sha256=next(iter(fatbins.values())),
    candidate_image=dict(path=str(private.relative_to(R)),sha256=sha(private)),
    qualified_object=dict(path=str(retained.relative_to(R)),sha256=sha(retained)),
    normal_source_parent_sha256=sha(oldsource),CPU_CTests=3,MTP_paused=True,future_grant=False,goal_complete=False)
(H/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries,model_GPU_gate='pending')),flush=True)
