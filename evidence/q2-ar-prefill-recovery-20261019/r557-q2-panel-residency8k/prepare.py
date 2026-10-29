# SPDX-License-Identifier: MIT
"""Prepare bounded three-state causal residency diagnostic,without GPU use."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
P=E/'r555-q2-panel-model256k';B=E/'r556-q2-panel-residency-control'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(n,v):(H/n).write_text(json.dumps(v,indent=2)+'\n')
def function(s,name,body):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name);lines=s.splitlines(keepends=True)
 return ''.join(lines[:n.lineno-1])+body+'\n\n'+''.join(lines[n.end_lineno:])
assert not(H/'method-draft.json').exists()
receipt=R/'docs/development/validation/qwen-q2-panel-residency-control-2026-10-29.json';b=read(receipt);build=read(B/'bound-build-receipt.json');old=read(P/'window-plan.json')
assert b['passed']and b['actual_body_CPU_normal_ASan_UBSan_LSan_passed']and b['all37_saved_GPU_images_byte_exact']
for n,v in b['implementation_sha256'].items():assert sha(R/n)==v,n
for n,v in build['source_dependency_sha256'].items():assert sha(R/n)==v,n
for v in b['binaries'].values():assert sha(R/v['path'])==v['sha256']
assert read(P/'verification.json')['passed']and read(P/'independent-exact-CPU-replay.json')['passed']
label='lie-q2-panel-residency8k-20261029-r557';modes=['baseline','resident-native','resident-panel'];setting=dict(zip(modes,['0','prepared-native','1']))
specs=[]
def spec(name,mode,profile=False,warm=False):
 return dict(name=name,mode=mode,resident=mode!='baseline',candidate=mode=='resident-panel',binary='qwen-candidate',profiled=profile,start=8192 if profile else 2048,maximum=8192,tg=1 if profile else 128,warmup=warm,measured=not(profile or warm))
for mode in modes:specs.append(spec('profile-'+mode+'-8192',mode,profile=True))
for mode in modes:specs.append(spec(mode+'-warmup',mode,warm=True))
for epoch in range(3):
 order=modes if epoch%2==0 else list(reversed(modes))
 for mode in order:specs.append(spec(mode+'-e'+str(epoch)+'-a',mode))
 for mode in reversed(order):specs.append(spec(mode+'-e'+str(epoch)+'-b',mode))
for n in ['walk-review.py','created-storage.json','storage-inspect.py','window_progress.py','launch-window.py','drive-window.py','collect.py','external-check.py','replay.py','observe.py','test-freeze.py']:
 (H/n).write_text((P/n).read_text().replace(old['label'],label))
reference=read(P/'reference-frontiers.json');reference['points']=reference['points'][:4]
write('reference-frontiers.json',reference)
for role in ['parent','candidate']:
 source=P/('expected-'+role+'.hsaco');assert sha(source)==old['expected_image'][role]['sha256'];(H/source.name).write_bytes(source.read_bytes())
keys=['boot_id','registry_path','model_path','model_assets','normal_cache','expected_source_storage','fixed_environment','expected_identity','expected_event_counts','profiler_path','profiler_sha256','installed_files','ports','leases','lease_policy','cpu_limit_mc','runtime_min_memory_available_kib','min_disk_free_bytes','graph_symbols','kernel_names','mirror_bytes','slots','expected_image','selector','normal_selected','no_remote_build','no_install','no_tuning','no_foreign_cleanup','no_model_hash','no_model_mutation']
p={k:old[k]for k in keys}
p.update(schema='synapse-lie.q2-panel-residency8k.v1',label=label,method_only_draft=True,
 predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),source_has_frozen_uncommitted_qualification_updates=True,
 case_specs=specs,cases=[s['name']for s in specs],execute_case_indices=list(range(24)),case_seconds={s['name']:450 for s in specs},per_command_seconds=450,whole_seconds=2400,
 context=262273,chunk=2048,tg=128,depths=[2048,4096,6144,8192],profile_depths=[8192],new_model_processes=24,fresh_process_warmups=3,profile_tg=1,
 same_binary=True,same_executable_path=True,normal_default_changed=False,candidate_is_normal_default=False,MTP_optimization_paused=True,future_grant=False,
 mode_environment=setting,loaded_image_sources_by_mode={'baseline':{'parent':'parent','candidate':'parent'},'resident-native':{'parent':'parent','candidate':'candidate'},'resident-panel':{'parent':'parent','candidate':'candidate'}},
 min_memory_available_kib=64*1024*1024,expected_build_info={n:build['masked_preflight_identities']['captured']for n in ['qwen-control','qwen-candidate']},
 control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],build_receipt_sha256=sha(receipt),hip_fatbin_sha256=b['hip_fatbin_sha256'],
 source_sha256=b['implementation_sha256'],source_dependencies_sha256=build['source_dependency_sha256'],
 hypothesis='One residency-control axis:compare baseline original down,prepared-native with identical48packs/mirror/budget/loan,and prepared-panel consumer. Separate model mirror footprint from numerical consumer choice before further full-curve decisions.',
 isolation='Same R556 executable/path,physical corpus,262273capacity,AR/chunk2048/TG128/cache0. Three separate8K/TG1 diagnostic traces,three full-process warmups and eighteen unprofiled2K/4K/6K/8K walks in three balanced palindromic cycles ABCCBA/CBAABC/ABCCBA. This diagnostic does not requalify the full256K curve.',
 source_policy=old['source_policy'],memory_measurement=old['memory_measurement'],authorization=old['authorization'],performance_assessed=True,quality_assessed=False,
 reference_prefix_projection=dict(source_sha256=sha(P/'reference-frontiers.json'),points=4,source_scope='Same capacity/source qualified in full R555;exact first4golden vectors retained'))
p['expected_identity']=dict(p['expected_identity'],ctx_max=8192,frontier_count=4)
p['expected_event_counts']={k:4 if k in ['input','job','walk_point','sample']else v for k,v in p['expected_event_counts'].items()}
write('binding.json',dict(passed=True,shared_frontends=True,private_model_caller_bound=True,matched_prepared_native_control=True,normal_default_changed=False,build_receipt_sha256=sha(receipt),binary_sha256=p['candidate_binary_sha256'],all36_parent_GPU_images_byte_exact=True,numerical_or_shader_rebuilds=0,new_precision_narrowing=False,new_quantization=False,**{k:p[k]for k in ['graph_symbols','kernel_names','expected_image','slots','mirror_bytes']}))
case=(P/'core-case.py').read_text().replace("env[p['selector']]='1'if spec['candidate']else'0'","env[p['selector']]=p['mode_environment'][spec['mode']]")
case=case.replace("same_binary=True,profiled=s['profiled']","same_binary=True,residency_mode=s['mode'],profiled=s['profiled']")
case=case.replace("sources=p['loaded_image_sources_by_arm']['ON'if spec['candidate']else'OFF']","sources=p['loaded_image_sources_by_mode'][spec['mode']]")
(H/'core-case.py').write_text(case)
review=(P/'review.py').read_text().replace('DEPTHS=list(range(2048,262145,2048))','DEPTHS=[2048,4096,6144,8192]')
review=function(review,'expected_specs','def expected_specs():\n return '+repr(specs))
review=review.replace("LIE_DIAG_Q2_WEIGHT_PANEL='1'if s['candidate']else'0'","LIE_DIAG_Q2_WEIGHT_PANEL=p['mode_environment'][s['mode']]")
review=review.replace("assert v['candidate']is s['candidate']and", "assert v['residency_mode']==s['mode']\n assert v['candidate']is s['candidate']and")
for node in ast.parse((H/'review-bodies.py').read_text()).body:
 if isinstance(node,ast.FunctionDef):review=function(review,node.name,ast.get_source_segment((H/'review-bodies.py').read_text(),node))
(H/'review.py').write_text(review)
profile=(P/'profile-review.py').read_text()
profile=profile.replace('def trace_check(path,candidate,plan,depth):\n assert type(candidate)is bool and type(depth)is int and depth==262144','def trace_check(path,mode,plan,depth):\n assert type(mode)is str and mode in ["baseline","resident-native","resident-panel"]\n assert type(depth)is int and depth==8192\n candidate=mode=="resident-panel";resident=mode!="baseline"')
profile=profile.replace('len(packs)==(48 if candidate else 0)','len(packs)==(48 if resident else 0)')
profile=profile.replace('return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,','return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,mode=mode,')
profile=profile.replace("assert not control['candidate']and candidate['candidate']and control['depth']==candidate['depth']==262144", "assert control['mode']!=candidate['mode']and control['depth']==candidate['depth']==8192")
profile=profile.replace("assert control['one_time_pack_calls']==0 and candidate['one_time_pack_calls']==48", "assert all(x['one_time_pack_calls']==(0 if x['mode']=='baseline'else 48)for x in [control,candidate])")
profile=profile.replace('return dict(depth=262144,','return dict(depth=8192,control_mode=control["mode"],candidate_mode=candidate["mode"],')
(H/'profile-review.py').write_text(profile)
names=['binding.json','core-case.py','created-storage.json','expected-candidate.hsaco','expected-parent.hsaco','profile-review.py','reference-frontiers.json','review.py','storage-inspect.py','walk-review.py','window_progress.py']
p['local_inputs']={n:str((H/n).relative_to(R))for n in names};p['local_inputs'].update({'qwen-control':b['binaries']['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],'tokens.json':old['local_inputs']['tokens.json']})
p['staged_sha256']={n:sha(R/v)for n,v in p['local_inputs'].items()};p['staged_sizes']={n:(R/v).stat().st_size for n,v in p['local_inputs'].items()}
runner=(P/'window-runner.py').read_text();runner=function(runner,'expected_specs','def expected_specs():\n return '+repr(specs))
node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope');scope=ast.get_source_segment(runner,node);assign=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
lines=scope.splitlines(keepends=True);fixed={k:v for k,v in p.items()if k not in ['method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs','staged_sha256','staged_sizes','source_commit','source_has_frozen_uncommitted_qualification_updates','source_sha256','source_dependencies_sha256']};lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr(fixed)+'\n'];runner=function(runner,'validate_scope',''.join(lines));(H/'window-runner.py').write_text(runner)
for k,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[k]=sha(H/n)
write('method-draft.json',p)
for path in H.glob('*.py'):compile(path.read_text(),str(path),'exec')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=24,measured_frontiers=72,warmup_frontiers=12,diagnostic_frontiers=3,capacity=262273,balanced='ABCCBA/CBAABC/ABCCBA',samples_per_state=6)))
