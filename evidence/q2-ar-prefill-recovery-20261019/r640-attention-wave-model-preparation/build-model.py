# SPDX-License-Identifier: MIT
"""Compose the private shared caller over retained, unchanged GPU objects."""
from collections import Counter
import hashlib,json,os,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
B=R/'build/attention-wave-model-r640';T=R/'build/attention-wave-model-contract-r640'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
tests=read(H/'integration-tests.json');assert tests['passed'] and len(tests['tests'])==5
assert read(H/'source-retry-thermal/result.json')['exit_code']==0
assert read(H/'residency-proof.json')['passed']
parent=read(E/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
prior=read(E/'r482-attention-normal-delivery/build-receipt.json')
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
for p,digest in tests['source_sha256'].items():assert sha(R/p)==digest
for pin in [T/'executor.cpp',T/'executor.cpp.native']:
    assert pin.exists()
assert sha(T/'executor.cpp.native')=='c14002eef37472c8581ad8f295dee99cdaa3831c0151e03d4b32ce7d5547a201'
old=Path(prior['compiler_commands']['executor'][prior['compiler_commands']['executor'].index('-c')+1])
assert old.read_bytes()==(T/'executor.cpp.native').read_bytes()
assert sha(T/'executor.cpp')==tests['canonical_private_executor_sha256']
manifest=read(R/'adapters/gufo-state/qwen-attention-wave-model-entry-edits.json')
s=old.read_text()
for e in manifest['edits']:
    assert s.count(e['old'])==1;s=s.replace(e['old'],e['new'])
assert s==(T/'executor.cpp').read_text()
qualified=R/'build/attention-wave-staging-r638/CMakeFiles/attention_wave_staging.dir'/R.relative_to('/').as_posix()/'tools/qualification/attention-wave-staging.hip.o'
assert sha(qualified)=='f6c2387c49dd8859df1d2d1fe4f211372f1e1cd1821a76ee08823db6c1d94a63'
resident=H/'attention_wave_residency.hip.o'
assert sha(resident)==read(H/'residency-proof.json')['object_sha256']
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
(H/'model-executor.cpp').write_text(s)
commands=[]
def run(label,args,cwd=R):
    args=list(map(str,args))
    with (H/(label+'.log')).open('xb')as log:
        code=subprocess.run(args,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=600).returncode
    commands.append(dict(label=label,argv=args,cwd=str(cwd),actual_exit_code=code))
    (H/'build-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,code,flush=True)
    if code:
        print((H/(label+'.log')).read_text()[-2500:]);raise SystemExit(code)
def clean(a,src,out):
    a=list(a)
    for flag in ('-MT','-MF'):
        if flag in a:i=a.index(flag);del a[i:i+2]
    if '-MD'in a:a.remove('-MD')
    a[a.index('-c')+1]=str(src);a[a.index('-o')+1]=str(out);return a
a=clean(prior['compiler_commands']['executor'],H/'model-executor.cpp',B/'executor.cpp.o')
a.insert(1,'-DLIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC=1')
run('compile-shared-executor',a)
archives={}
for role in ('core','matrix'):
    d=B/role;d.mkdir();objects=[]
    old_command=next(x for x in parent['commands']if x['label']=='compile-C17-'+role)
    for name in ('qwen_attention_view','qwen_attention_wave_model'):
        obj=d/(name+'.c.o');a=clean(old_command['argv'],R/'src/models'/(name+'.c'),obj)
        run('compile-'+role+'-'+name,a,old_command['cwd']);objects.append(obj)
    oldarchive=R/parent['archives'][role]['path'];archive=B/oldarchive.name
    run('copy-'+role,['cp','--reflink=auto',oldarchive,archive]);run('add-'+role,['ar','r',archive,*objects])
    names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines()
    assert not set(x.name for x in objects).intersection(names)
    assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names+[x.name for x in objects]
    for name in names:
        assert subprocess.check_output(['ar','p',oldarchive,name])==subprocess.check_output(['ar','p',archive,name]),(role,name)
    archives[role]=dict(path=str(archive.relative_to(R)),sha256=sha(archive),
        changed_members=[],added_members=[x.name for x in objects])
extra=[]
for name,source in [('qwen_attention_wave_submit.c.o',R/'src/models/qwen_attention_wave_submit.c'),
                    ('attention-query-group-plan.c.o',R/'tools/qualification/attention-query-group-plan.c')]:
    obj=B/name;a=clean(next(x for x in parent['commands']if x['label']=='compile-C17-core')['argv'],source,obj)
    a.insert(1,'-DLIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC=1')
    run('compile-'+name,a);extra.append(obj)
for source in (qualified,resident):
    dest=B/source.name;run('retain-'+source.name,['cp','--reflink=auto',source,dest]);assert sha(dest)==sha(source);extra.append(dest)
oldarchive=R/parent['archives']['model']['path'];archive=B/oldarchive.name
run('copy-model',['cp','--reflink=auto',oldarchive,archive])
run('add-private-entry',['ar','r',archive,B/'executor.cpp.o',*extra])
names=subprocess.check_output(['ar','t',oldarchive],text=True).splitlines()
assert subprocess.check_output(['ar','t',archive],text=True).splitlines()==names+[x.name for x in extra]
for name in names:
    if name!='executor.cpp.o':
        assert subprocess.check_output(['ar','p',oldarchive,name])==subprocess.check_output(['ar','p',archive,name]),name
archives['model']=dict(path=str(archive.relative_to(R)),sha256=sha(archive),
    changed_members=['executor.cpp.o'],added_members=[x.name for x in extra])
replacements={str(R/parent['archives'][role]['path']):str(R/pin['path'])for role,pin in archives.items()}
binaries={};links={};fatbins={}
for role,recipe in parent['link_commands'].items():
    a=[replacements.get(x,x.replace(str(R/'build/q2-ssm-lds-layout-normal-r627'),str(B)))for x in recipe['argv']]
    run('link-'+role,a,recipe['cwd']);out=Path(a[a.index('-o')+1]);m=(B/(role+'-link.map')).read_text()
    for needle in [str(archive)+'(executor.cpp.o)',str(archive)+'(attention-wave-staging.hip.o)',
        str(archive)+'(qwen_attention_wave_submit.c.o)',str(archive)+'(attention_wave_residency.hip.o)',
        'lie_qwen_attention_wave_model_submit','lie_hip_qwen_attention_wave_staging_resident']:
        assert needle in m,needle
    for name in ('qwen_attention_view.c.o','qwen_attention_wave_model.c.o'):
        assert str(R/archives['core']['path'])+'('+name+')'in m
        assert str(R/archives['matrix']['path'])+'('+name+')'not in m
    with out.open('rb')as f:fatbins[role]=hashlib.sha256(ELFFile(f).get_section_by_name('.hip_fatbin').data()).hexdigest()
    binaries[role]=dict(path=str(out.relative_to(R)),sha256=sha(out));links[role]=dict(argv=a,cwd=recipe['cwd'])
    run('masked-'+role,[out,'--help']if role=='server'else[out,'--suite','core','--build-info'])
assert len(set(fatbins.values()))==1
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
before=extract_codeobjects(R/parent['binaries']['bench']['path'],H/'parent-complete-images')
after=extract_codeobjects(R/binaries['bench']['path'],H/'candidate-complete-images')
private=extract_codeobjects(qualified,H/'private-complete-images');assert len(private)==1
assert sha(private[0])=='189d2d0b0da924d898e20fbd2f5eb8e817f94748c6c6ab965795b9befe2f4f51'
assert len(before)==36 and len(after)==37
assert Counter(sha(p)for p in after)==Counter(sha(p)for p in before)+Counter([sha(private[0])])
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
result=dict(passed=True,GPU_used=False,model_inference=False,normal_default_changed=False,
 selected_R627_unchanged=True,shared_C17_phase_owner=True,shared_bench_server_captured_fatbin=True,
 all36_selected_GPU_images_exact=True,qualified_R639_full_image_exact=True,numerical_GPU_object_recompiled=False,
 native_AR_dispatch_unchanged=True,actual_model_launch_verified=False,model_performance_assessed=False,
 residency_query_both_arms_source_verified=True,actual_loaded_module_residency_verified=False,
 source_delta_is_two_shared_executor_edits=True,borrowed_bindings_unchanged=True,
 source_sha256=tests['source_sha256'],commands=commands,archives=archives,binaries=binaries,
 link_commands=links,hip_fatbin_sha256=next(iter(fatbins.values())),
 candidate_image=dict(path=str(private[0].relative_to(R)),sha256=sha(private[0])),
 source_parent_sha256=sha(old),CPU_CTests=5,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,binaries=binaries)),flush=True)
