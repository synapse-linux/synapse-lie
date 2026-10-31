# SPDX-License-Identifier: MIT
"""One private SSM tile comparison over the unchanged owned component lifecycle."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
O=H.parent/'r621-ssm-lds-colour-component';P=H.parent/'r695-current-ssm-stage-component'
LABEL='lie-ssm-grid8-20261031-r697'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,value):return s.replace(function(s,name),value.rstrip()+'\n')
def put(n,s):(H/n).write_text(s)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']
b['source_sha256'].update(read(H.parent/'r696-ssm-grid8-preparation/static-audit.json')['source_sha256'])
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for x in(b['binary'],b['object'],b['image']):assert sha(R/x['path'])==x['sha256']
for n in('launch-window.py','drive-window.py','replay.py'):(H/n).write_bytes((O/n).read_bytes())
case=(O/'core-case.py').read_text().replace("p['cases']==['raw','numerical'] and 0<=index<2","p['cases']==['numerical'] and index==0")
put('core-case.py',case)
local={'fixture-numerical':b['binary']['path'],'expected-numerical.hsaco':b['image']['path'],
    'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
for n in('review-ssm-grid8.py','review-ssm-register-b.py','review-ssm-wave16.py'):local[n]='tools/qualification/'+n
child=dict(schema='synapse-lie.ssm-grid8-component.v1',cases=['fixture'],comparison_id=1,performance_assessed=False,
    operator_performance_planned=True,array_encoding='interleaved-16k-v1',staged_sha256={},
    function_symbols=dict(parent=b['symbols']['NATIVE'],candidate=b['symbols']['CANDIDATE'],boundary=b['symbols']['BOUNDARY']),
    loaded_images={role:{k:b['image'][k]for k in('sha256','bytes')}for role in('parent','candidate')})
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for k in('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope'):p.pop(k,None)
p.update(schema='synapse-lie.ssm-grid8-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=read(P/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    cases=['numerical'],case_seconds=dict(numerical=900),whole_seconds=2400,
    fixture_argv=dict(numerical=['../fixture-numerical','--qualify','arrays.bin.gz']),
    fixture_names=['fixture-numerical'],preflight_identities={'fixture-numerical':b['binary']['build_info']},
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    child_plans=dict(numerical=child),child_plan_sha256=dict(numerical=hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()),
    case_image_files=dict(numerical='expected-numerical.hsaco'),
    operation_contract=dict(full_output_pairs=22,FP64_witness_pairs=44,changed_input_graph_replays=3,
        numerical_cases=11,invalid_bindings_refused=25,private_full_array_pairs=10,private_rows=[2048],native_tail_control_cases=6,captured_graphs=3,captured_nodes=16,captured_edges=13,
        graph_argument_values=152,timed_complete_array_comparisons=48,timing_rounds=8,warmup_rounds=2,
        measured_pairs=6,complete_calls_per_arm=3,conditioning_complete_calls_per_arm=24,
        distinct_timing_weight_banks=3,original_model_inference=False),
    numerical_contract=dict(operator='SSM original-Q8 input projection and fused convolution',m=16384,k=2560,channels=10240,taps=4,
        parent_tile=[256,128,2,8,1],candidate_tile=[256,128,2,8,1],both_weight_buffer_mode=2,activation_addressing=['flat64','flat64'],token_tile=[128,128],
        threads=[256,256],original_kernel_argument_bytes=160,same_K16_WMMA_F32_accumulation=True,
        original_Q8_0_bytes_and_F16_reconstruction=True,convolution_history_tail_unchanged=True,numerical_object_recompiled=False),
    comparison_contract=dict(rows=2048,timing_rounds=8,warmup_rounds=2,measured_pairs=6,
        calls_per_timing_arm=3,distinct_weight_banks=3,conditioning_complete_calls_per_arm=24,
        discard_slow_samples=False,minimum_gain_threshold=None,
        timing_scope='Same-process GPU events over complete projection plus boundary;3distinct-weight-bank calls per arm,24equal conditioning calls per round;copies/archive/oracles outside events;not model PP/TG'),
    array_archive_uncompressed_bytes=11*(64+8*((2049*16384+32)+(2049*10240+32))),
    loaded_images=dict(numerical=child['loaded_images']),
    image_role_purpose=dict(numerical='exactR696whole29functionmodule;all28 current native functions preserved;current normal group4 control and private group8 coordinates'),
    graph_symbols=child['function_symbols'],expected_image_sha256={'expected-numerical.hsaco':b['image']['sha256']},
    source_sha256=b['source_sha256'],build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
    min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=8*1024**2,
    hypothesis='Change only fixed feature-group width4to8 over the exact current R654 body. All1024 coordinates form the same complete grid;960 block ownership coordinates differ. Preserve original Q8/F16/F32 operands, all per-output K16 order, global loads, LDS colouring, tails and CTA barriers. Current compiled metadata remains211VGPR/48KiB LDS/zero spills/64static WMMA/3551static packets. The first16 blocks cover4features x4tokens in the parent versus8features x2tokens in the candidate. This changes intended cache working set, not logical operand requests, and no hardware cache or bandwidth cause is claimed. Complete numerical/graph/image/both-order operator gate only; no model PP/TG or SSM model pointer-origin claim.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');a=f.index('    if set(expected) != ');z=f.index(':\n',a)
f=f[:a]+'    if set(expected) != '+repr(set(local))+f[z:];s=replace(s,'stage_bundle',f)
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};a=f.index('    expected=');z=f.index('\n',a)
f=f[:a]+'    expected='+repr(expected)+f[z:];s=replace(s,'validate_scope',f)
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL))
s=(O/'test-method.py').read_text().replace("OLD=H.parent/'r605-q8-ar-weight-address-component'","OLD=H.parent/'r621-ssm-lds-colour-component'")
s=s.replace("dummy=failed/'fixture-raw'","dummy=failed/'fixture-numerical'").replace("failed/'raw/fixture-exit.json'","failed/'numerical/fixture-exit.json'")
put('test-method.py',s)
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r619-ssm-buffer-stage-component'", "P = H.parent / 'r695-current-ssm-stage-component'")
closed=function((H.parent/'r695-current-ssm-stage-component/freeze-plan.py').read_text(),'closed_predecessor')
a=closed.index("    replay=");z=closed.index("    for name,want in strong",a)
closed=closed[:a]+"""    replay=read(P/'independent-exact-CPU-replay.json')
    assert read(P/'independent-exact-CPU-replay-exit.json')['actual_exit_code']==0
    assert replay['passed']and replay['identical_to_frozen_review']
    assert replay['artifact_hashes_reverified_after_replay']and replay['artifact_hashes_verified']==strong['artifact_hashes']
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==48
"""+closed[z:]
put('freeze-plan.py',replace(freeze,'closed_predecessor',closed))
put('test-freeze.py',(O/'test-freeze.py').read_text())
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=p['cases'],array_bytes=p['array_archive_uncompressed_bytes'])))
