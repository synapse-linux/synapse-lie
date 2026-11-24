# SPDX-License-Identifier: MIT
"""Freeze a current-parent numerical comparison over the existing owned keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r670-current-iq2-route-capture'
C=E/'r536-iq2-feature-half-stage-component';Q=E/'r672-iq2-header-reuse-qualifier'
LABEL='lie-iq2-header-reuse-20261031-r673'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,name):
    n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,new):return s.replace(function(s,name),new.rstrip()+'\n')
def put(n,s):
    with(H/n).open('x')as f:f.write(s)
b=read(Q/'build-result.json');assert b['passed']and not b['GPU_used']and not b['numerical_objects_recompiled']
assert read(Q/'build-thermal/result.json')['exit_code']==0
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
assert sha(R/b['fixture']['path'])==b['fixture']['sha256']
(H/'build-result.json').write_bytes((Q/'build-result.json').read_bytes())
for n in ['launch-window.py','drive-window.py','replay.py']:(H/n).write_bytes((O/n).read_bytes())
case=(C/'core-case.py').read_text().replace('index not in range(4)','index not in range(2)').replace("['gather0','gather1','profile0','profile1']","['gather0','gather1']").replace("work/'fixture'","work/'fixture-numerical'")
put('core-case.py',case)
local={'fixture-numerical':b['fixture']['path'],'review.py':str((H/'review.py').relative_to(R)),
    'core-case.py':str((H/'core-case.py').relative_to(R)),
    'real-routes.json':b['real_route_source']['path'],
    'oracle-grid.json':read(C/'window-plan.json')['local_inputs']['oracle-grid.json'],
    'route-review.py':'tools/qualification/review-qwen-route-capture.py',
    'stage-review.py':'tools/qualification/review-iq2-feature-header-reuse.py'}
for role in ['parent','candidate','carry']:local['expected-'+role+'.hsaco']=str((Q/('expected-'+role+'.hsaco')).relative_to(R))
for name in ['review-iq2-feature-wave-output.py','review-iq2-feature-wide.py','review-iq2-halfwave.py','review-iq2-real-route.py']:
    local[name]='tools/qualification/'+name
old=read(O/'window-plan.json');base=read(E/'r668-q8-paired-transport-component/window-plan.json')
legacy=read(C/'window-plan.json');p=copy.deepcopy(base)
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope',
    'child_plans','child_plan_sha256','case_image_files','fixture_argv','array_archive_uncompressed_bytes','graph_symbols','numerical_contract','expected_image_sha256']:
    p.pop(k,None)
images={k:{f:b['expected_images'][k][f]for f in ['bytes','sha256']}for k in ['parent','carry','candidate']}
p.update(schema='synapse-lie.iq2-feature-header-reuse-mixed.v1',label=LABEL,method_only_draft=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    cases=['gather0','gather1'],case_gather_modes={'gather0':0,'gather1':1},case_seconds={'gather0':900,'gather1':900},
    per_command_seconds=900,whole_seconds=4800,cpu_limit_mc=100000,leases=[],ports=[],lease_policy='owner-waived-five-fds',future_grant=False,
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    fixture_names=['fixture-numerical'],preflight_identities={'fixture-numerical':b['fixture']['build_info']},
    loaded_images=images,image_role_purpose={'parent':'Unchanged current native64 tail','carry':'Unchanged current128feature BN128 producer','candidate':'Exact R671 header-reuse body'},
    symbols={'native64':b['numerical_symbols']['NATIVE64'],'native128':b['numerical_symbols']['CONTROL'],'candidate':b['numerical_symbols']['CANDIDATE']},
    operation_contract=legacy['operation_contract'],comparison_contract=legacy['comparison_contract'],
    qualification={k:v for k,v in legacy['qualification'].items()if not k.startswith('profile')},
    array_encoding=legacy['array_encoding'],real_route_data_sha256=b['real_route_source']['sha256'],
    control_features=128,candidate_features=128,candidate_tile_rows=128,
    prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),build_proof_sha256=sha(H/'build-result.json'),
    source_sha256=b['source_sha256'],installed_files=[],fixed_environment={},CPU_review_requires=['numpy'],
    model_inference=False,quality_assessed=False,performance_assessed=False,operator_performance_planned=True,
    production_default_changed=False,MTP_optimization_paused=True,
    raw_array_collection='Full gzip arrays remain remote and are hash-verified/replayed there with GPU masked after release;all metadata and actual images local.',
    hypothesis='Current128feature compact-prefetch owner retains rawF16 IQ2 header bits over four BK2stages. Only header lifetime changes;current original full images and unchanged native64tails. Historical generic widened-F32scale model regression retained. No source/ISA speed prediction.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
s=replace(s,'stage_bundle',f[:i]+'    if set(expected) != '+repr(set(local))+f[z:])
f=function(s,'validate_scope');i=f.index('    expected=');z=f.index('\n',i)
exclude={'source_commit','method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','source_has_frozen_uncommitted_qualification_updates',
    'runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256'}
s=replace(s,'validate_scope',f[:i]+'    expected='+repr({k:v for k,v in p.items()if k not in exclude})+f[z:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s);put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL))
test=(O/'test-method.py').read_text().replace("OLD=H.parent/'r668-q8-paired-transport-component'","OLD=H.parent/'r670-current-iq2-route-capture'")
i=test.index("    for role in ['parent','candidate']:");z=test.index('\nresult=',i)
test=test[:i]+'''    dummy=failed/'fixture-numerical';dummy.write_text('#!'+sys.executable+'\\nraise SystemExit(7)\\n');dummy.chmod(0o500)
    for n in plan['staged_sha256']:
        if not(failed/n).exists():(failed/n).write_bytes(b'CPU-only-no-GPU-fixture')
    child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
    assert child.returncode==7,(child.returncode,child.stderr)
    assert json.loads((failed/'gather0/fixture-exit.json').read_bytes())['actual_exit_code']==7
'''+test[z:]
test=test.replace("for k,v in [('suite','wrong'),('schema','wrong'),('synthetic',True),('mode','mtp'),('extra',0)]:","for k,v in [('operator','wrong'),('target','gfx1201'),('synthetic',False),('model_inference',True),('extra',0)]:")
put('test-method.py',test);put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r668-q8-paired-transport-component'","P = H.parent / 'r670-current-iq2-route-capture'")
freeze=freeze.replace("method-corrected-thermal/result.json","method-thermal/result.json").replace("    assert read(H/'review-method-checks.json')['passed']\n",'')
freeze=freeze.replace("remote-full-array-replay.json","independent-exact-CPU-replay.json").replace("remote-full-array-replay-exit.json","independent-exact-CPU-replay-exit.json")
freeze=freeze.replace("verified['full_array_CPU_replay']","verified['exact_CPU_replay']").replace('==29','==34')
put('freeze-plan.py',freeze)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],staged_files=len(local))))
