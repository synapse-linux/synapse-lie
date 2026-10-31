# SPDX-License-Identifier: MIT
"""Specialize only the frozen experiment scope over the current owned keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r665-ssm-k32-loop-component';LABEL='lie-q8-k-paired-transport-20261031-r668'
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,value):return s.replace(function(s,name),value.rstrip()+'\n')
def put(n,s):
    with(H/n).open('x')as f:f.write(s)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in [b['binary'],b['object'],b['image']]:assert sha(R/pin['path'])==pin['sha256']
for n in ['launch-window.py','drive-window.py','replay.py']:(H/n).write_bytes((O/n).read_bytes())
case=(O/'core-case.py').read_text()
case=case.replace("images=case/'loaded-images';images.mkdir()","images=case")
case=case.replace("    shutil.copyfile(source,case/('expected-'+role+'.hsaco'))\n",'')
case=case.replace("case/'fixture.jsonl'","case/'fixture.stdout.jsonl'")
put('core-case.py',case)
local={'fixture-numerical':b['binary']['path'],'expected-numerical.hsaco':b['image']['path'],
    'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
for n in ['review-q8-compact-scales.py','review-q8-k-row-pairs.py','review-q8-fixed-k.py']:local[n]='tools/qualification/'+n
images={role:{k:b['image'][k]for k in ['bytes','sha256']}for role in ['parent','candidate']}
child=dict(schema='synapse-lie.q8-k-paired-transport-component.v1',performance_assessed=False,
    staged_sha256={},graph_symbols=b['graph_symbols'],loaded_images=images)
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope']:p.pop(k,None)
p.update(schema='synapse-lie.q8-k-paired-transport-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),method_only_draft=True,
    predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    preflight_identities={'fixture-numerical':b['binary']['build_info']},child_plans={'numerical':child},
    child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
    loaded_images={'numerical':images},image_role_purpose={'numerical':'Exact R667 complete97function image:96current native functions and the private paired-LDS entry'},
    graph_symbols=b['graph_symbols'],expected_image_sha256={'expected-numerical.hsaco':b['image']['sha256']},
    array_archive_uncompressed_bytes=8+103*64+19*(80+32)*36+(11*(16384*80+32)+8*(13312*80+32))*34+103*2*(16384+32)*4,
    operation_contract=dict(full_output_pairs=103,encoded_operand_cases=19,FP64_witnesses=76,
        timed_complete_arrays=168,graph_replays=3,captured_graphs=5,captured_nodes=14,captured_edges=9,
        actual_graph_argument_values=42,numerical_cases=13,invalid_bindings_refused=21,
        timing_pairs_per_shape=14,predeclared_warmup_pairs=2,measured_pairs_per_shape=12,
        calls_per_timing_arm=96,conditioning_graph_replays_per_arm=8,distinct_timing_weight_banks_per_shape=3,original_model_inference=False),
    numerical_contract=dict(operator='q8-k-paired-transport',target='gfx1151',m=[16384,13312],k=2560,rows=1,
        native_threads=64,candidate_threads=64,native_rows_per_CTA=1,candidate_rows_per_CTA=1,
        original_Q8_0_weights=True,original_Q8_1_input=True,new_quantization=False,
        paired_values='originalF32product_and_originalF32scale',native_and_candidate_LDS_bytes=2560,
        identical_ordered_FMA_and_butterfly=True,numerical_object_recompiled=False),
    comparison_contract=dict(shapes=[16384,13312],k=2560,rounds_per_shape=14,predeclared_warmups=2,
        measured_pairs_per_shape=12,calls_per_timing_arm=96,distinct_weight_banks_per_shape=3,
        conditioning_graph_replays_per_arm=8,discard_slow_samples=False,minimum_gain_threshold=None,
        timing_scope='Same-process GPU event interval over32three-bank graph replays/96complete Q8calls per arm,equal8graph conditioning.Copies/archive/oracle/graph construction excluded;not modelPP/TG'),
    source_sha256=b['source_sha256'],build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
    hypothesis='Interleave original F32 product/scale in one aligned LDS64bit slot;actual175to154packets,36to35VGPR,10stores20loads32bit to5stores10loads64bit,2560LDS/onebarrier.Original Q8bytes,global reads,two-wave ownership,ordered products/FMA/butterfly and output unchanged.Static resource counts do not establish speed;complete current-parent operator and numerical gate required.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
f=f[:i]+'    if set(expected) != '+repr(set(local))+f[z:];s=replace(s,'stage_bundle',f)
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};i=f.index('    expected=');z=f.index('\n',i)
f=f[:i]+'    expected='+repr(expected)+f[z:];s=replace(s,'validate_scope',f)
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL))
put('test-method.py',(O/'test-method.py').read_text().replace("OLD=H.parent/'r621-ssm-lds-colour-component'","OLD=H.parent/'r665-ssm-k32-loop-component'"))
put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r662-q2-reuse4-model8k'","P = H.parent / 'r665-ssm-k32-loop-component'")
closed=function(freeze,'closed_predecessor')
closed=closed.replace("sha(P/'external-check.py')==verified['external_checker_sha256']==prior['external_checker_sha256']","sha(P/'external-check.py')==prior['external_checker_sha256']")
i=closed.index("    replay=read(P/'independent-exact-CPU-replay.json')")
z=closed.index("    assert plan['predecessor_pending']",i)
closed=closed[:i]+'''    replay=read(P/'remote-full-array-replay.json')
    assert read(P/'remote-full-array-replay-exit.json')['actual_exit_code']==0
    assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']
    assert verified['full_array_CPU_replay']and verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==32
    for name,want in strong['artifact_hashes'].items():
        if Path(name).name=='arrays.bin.gz':assert replay['artifact_hashes_verified'][name]==want
        else:assert sha(root/name)==want,name
'''+closed[z:]
put('freeze-plan.py',replace(freeze,'closed_predecessor',closed))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),array_bytes=p['array_archive_uncompressed_bytes'])))
