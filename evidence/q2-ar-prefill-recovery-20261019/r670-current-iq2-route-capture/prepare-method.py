# SPDX-License-Identifier: MIT
"""Bind the existing current-model observer to a single bounded diagnostic."""
import ast,copy,hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r668-q8-paired-transport-component';C=E/'r347-iq2-real-route-capture'
LABEL='lie-current-iq2-route-capture-20261031-r670'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,value):
    old=function(s,name);assert s.count(old)==1
    return s.replace(old,value.rstrip()+'\n')
def put(n,s):
    with(H/n).open('x')as f:f.write(s)
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'method-draft.json').exists()
b=read(E/'r669-current-fixed-path-route-intake/build-receipt.json')
assert b['passed']and not b['GPU_used']and b['identical_complete_GPU_fatbin']
assert sha(R/b['binary']['path'])==b['binary']['sha256']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for n,w in b['original_link_inputs_sha256'].items():assert sha(Path(n))==w,n
for pin in b['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
(H/'build-result.json').write_bytes((E/'r669-current-fixed-path-route-intake/build-receipt.json').read_bytes())
for n in ['launch-window.py','drive-window.py','replay.py']:(H/n).write_bytes((O/n).read_bytes())
(H/'storage-inspect.py').write_bytes((C/'storage-inspect.py').read_bytes())
case=(C/'core-case.py').read_text().replace("r/'qwen-candidate'","r/'fixture-bench'")
needle="  with(r/(stem+'.log')).open('xb')as out:"
assert needle in case
case=case.replace(needle,"  masked=dict(env,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')\n  subprocess.run([sys.executable,'-B',str(r/'storage-inspect.py'),str(r),'created'],env=masked,check=True,timeout=30)\n"+needle)
put('core-case.py',case)
review=(C/'review.py').read_text().replace("r/'qwen-candidate'","r/'fixture-bench'")
review=review.replace("route=Q.review_log(log,48)","route=Q.review_log(log,48,replay=r/'fixture-route-replay')")
old=" assert [s['tail_tiles']for s in route]==p['expected_tail_grids'], 'actual route differs from saved same-input normal grid'\n"
assert old in review;review=review.replace(old,'')
review=review.replace("  assert(images/('expected-'+role+'.hsaco')).read_bytes()==(images/('loaded-'+role+'-storage.hsaco')).read_bytes()==expected", "  storage=(images/('loaded-'+role+'-storage.hsaco')).read_bytes()\n  target=next(t for t in loaded['targets']if t['name']==role)\n  assert target['expected_prefix_bytes']==len(expected)and target['loaded_storage_bytes']==len(storage)\n  assert len(expected)<=len(storage)<=67108864 and storage[:len(expected)]==expected\n  assert (images/('expected-'+role+'.hsaco')).read_bytes()==expected")
review=review.replace("p['schema']=='synapse-lie.iq2-real-route-capture.v1'","p['schema']=='synapse-lie.current-iq2-route-capture.v1'")
review=review.replace("p['staged_sha256']['qwen-candidate']","p['staged_sha256']['fixture-bench']")
review=review.replace("b['hip_fatbin_sha256']==p['hip_fatbin_sha256']","b['hip_fatbin']['sha256']==p['hip_fatbin_sha256']")
review=review.replace("metadata_events=48,normal_default_changed", "metadata_events=48,independent_Python_and_original_C17_replay=True,normal_default_changed")
put('review.py',review)
prior=read(O/'window-plan.json');old=read(C/'window-plan.json');current=read(E/'r662-q2-reuse4-model8k/window-plan.json')
p=copy.deepcopy(old)
for k in ['expected_tail_grids','previous_registry_event','previous_registry_sha256','previous_release_sha256','previous_strong_sha256','source_policy','source_sha256','scope_source_sha256','in_place_full_model_sha256','in_place_verification_sha256','candidate_binary_sha256','control_binary_sha256','parent_binary_sha256','parent_hip_fatbin_sha256','profiler_path','profiler_sha256','qualification','scope_delta','retained_normal_reader_owned_bytes']:p.pop(k,None)
image=E/'r667-q8-paired-transport-preparation/selected-normal-images/co09.hsaco'
local={'fixture-bench':b['binary']['path'],'fixture-route-replay':'build/current-route-capture-r669/route_capture_replay_normal',
    'expected-parent.hsaco':str(image.relative_to(R)),'expected-candidate.hsaco':str(image.relative_to(R)),
    'binding.json':str((H/'build-result.json').relative_to(R)),
    'tokens.json':'evidence/q2-ar-prefill-recovery-20261019/r317-original-aa8k/tokens.json',
    'route-review.py':'tools/qualification/review-qwen-route-capture.py'}
for n in ['core-case.py','review.py','storage-inspect.py']:local[n]=str((H/n).relative_to(R))
identity=copy.deepcopy(current['expected_identity']);identity.update(ctx_max=2048,frontier_count=1,output_limit=1)
preflight=subprocess.run([str(R/b['binary']['path']),'--build-info'],capture_output=True,check=True,timeout=20)
(H/'masked-build-info.json').write_bytes(preflight.stdout)
p.update(schema='synapse-lie.current-iq2-route-capture.v1',label=LABEL,method_only_draft=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    cases=['route-capture'],case_seconds={'route-capture':900},per_command_seconds=900,whole_seconds=2400,
    leases=[],ports=[],lease_policy='owner-waived-five-fds',future_grant=False,
    authorization=prior['authorization'],model_assets=prior['model_assets'],model_path=prior['model_path'],
    min_disk_free_bytes=12884901888,min_memory_available_kib=16777216,runtime_min_memory_available_kib=8388608,
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    fixture_names=['fixture-bench'],preflight_identities={'fixture-bench':json.loads(preflight.stdout)},
    installed_files=[],CPU_review_requires=['numpy'],model_inference=True,
    expected_identity=identity,expected_event_counts={k:1 for k in current['expected_event_counts']},
    expected_reader_owned_bytes=5703936,expected_route_events=48,
    expected_source_storage=current['expected_source_storage'],normal_cache=current['normal_cache'],
    output_witness=[current['output_witness'][0][:1]],fixed_environment=current['fixed_environment'],
    hip_fatbin_sha256=b['hip_fatbin']['sha256'],build_receipt_sha256=sha(H/'build-result.json'),
    prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
    source_sha256=b['source_sha256'],performance_assessed=False,operator_performance_planned=False,
    quality_assessed=False,production_default_changed=False,MTP_optimization_paused=True,
    hypothesis='Capture all48actual current normal R654 PP2048 host route counts/state/maps at existing counts_ready boundary;Python independent encoder and original C17 replay must agree exactly. Current routing need not equal historical R347. Serialization invalidates throughput;no numerical change or activation/weight capture.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
s=replace(s,'stage_bundle',f[:i]+'    if set(expected) != '+repr(set(local))+f[z:])
f=function(s,'validate_scope');i=f.index('    expected=');z=f.index('\n',i)
excluded={'source_commit','method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','analysis_source_sha256','runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256'}
expected={k:v for k,v in p.items()if k not in excluded}
s=replace(s,'validate_scope',f[:i]+'    expected='+repr(expected)+f[z:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
s=s.replace('Two bounded HC token-width qualifications; native and matched controls, no model inference.','One bounded current-model route diagnostic; owned lifecycle retained.')
s=s.replace('frozen original-Q8 output scope differs','frozen current-model route scope differs')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(prior['label'],LABEL))
test=(O/'test-method.py').read_text().replace("OLD=H.parent/'r665-ssm-k32-loop-component'","OLD=H.parent/'r668-q8-paired-transport-component'")
i=test.index("    for n in set(plan['case_image_files'].values())");z=test.index('\nresult=',i)
test=test[:i]+'''    for role in ['parent','candidate']:(failed/('expected-'+role+'.hsaco')).write_bytes(b'CPU-only-no-GPU-image')
    dummy=failed/'fixture-bench';dummy.write_text('#!'+sys.executable+'\\nraise SystemExit(7)\\n');dummy.chmod(0o500)
    (failed/'storage-inspect.py').write_text('raise SystemExit(0)\\n')
    child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
    assert child.returncode==7,(child.returncode,child.stderr)
    exit_record=json.loads((failed/'0-route-capture-exit.json').read_bytes())
    assert exit_record['actual_exit_code']==exit_record['model_exit_code']==7
'''+test[z:]
test=test.replace("for k,v in [('operator','wrong'),('target','gfx1201'),('model_inference',True),('performance_assessed',True),('extra',0)]:","for k,v in [('suite','wrong'),('schema','wrong'),('synthetic',True),('mode','mtp'),('extra',0)]:")
test=test.replace('else:raise AssertionError(key)',"elif value is None:wrong[key]='unexpected'\n        else:raise AssertionError(key)")
put('test-method.py',test);put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r665-ssm-k32-loop-component'","P = H.parent / 'r668-q8-paired-transport-component'")
freeze=freeze.replace("==32","==29").replace("method-thermal/result.json","method-corrected-thermal/result.json")
freeze=freeze.replace("    assert checks['unchanged_owned_helpers']","    assert checks['unchanged_owned_helpers']\n    assert read(H/'review-method-checks.json')['passed']")
put('freeze-plan.py',freeze)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),route_events=48,new_numerical_build=False)))
