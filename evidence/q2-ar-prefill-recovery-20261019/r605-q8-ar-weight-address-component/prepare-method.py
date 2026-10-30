# SPDX-License-Identifier: MIT
"""Bind the two audited Q8 AR clients to the retained component keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
O=H.parent/'r598-output-q8-address-component'
P=H.parent/'r601-output-q8-address-model256k'
Q=H.parent/'r604-q8-ar-weight-address-qualifier'
LABEL='lie-q8-ar-weight-address-20261030-r605'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,value):return s.replace(function(s,name),value.rstrip()+'\n')
def put(n,s):(H/n).write_text(s)
assert not(H/'method-draft.json').exists()
build=read(Q/'build-result.json');assert build['passed']and not build['actual_GPU_run']
assert read(Q/'CPU-raw-protocol.json')['passed']
for n,w in build['source_sha256'].items():assert sha(R/n)==w,n
for b in build['binaries'].values():
    assert sha(R/b['path'])==b['sha256']and sha(R/b['image']['path'])==b['image']['sha256']
for n in('launch-window.py','drive-window.py','replay.py','core-case.py'):(H/n).write_bytes((O/n).read_bytes())
local={'fixture-'+k:v['path']for k,v in build['binaries'].items()}
local.update({'expected-'+k+'.hsaco':v['image']['path']for k,v in build['binaries'].items()})
local.update({'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))})
for n in('review-q8-k-row-pairs.py','review-q8-fixed-k.py','review-q8-ar-weight-raw.py'):local[n]='tools/qualification/'+n
review='''# SPDX-License-Identifier: MIT
"""Exact saved raw bytes, arrays, FP64 witnesses, graph and timing review."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
def module(root,name):
    s=importlib.util.spec_from_file_location(name.replace('-','_'),root/(name+'.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def check(root,want):
    root=Path(root);data=(root/'plan.json').read_bytes();assert hashlib.sha256(data).hexdigest()==want
    p=json.loads(data);assert p['schema']=='synapse-lie.q8-ar-weight-address-window.v1'
    assert p['cases']==['raw','numerical']and p['performance_assessed']is False
    for n,w in p['staged_sha256'].items():
        with(root/n).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==w,n
    for n in p['cases']:
        raw=(root/n/'plan.json').read_bytes()
        assert raw==(json.dumps(p['child_plans'][n],sort_keys=True,indent=2)+'\\n').encode()
        assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256'][n]
        ex=json.loads((root/n/'fixture-exit.json').read_bytes())
        assert ex['actual_exit_code']==0 and ex['timed_out']is False
    numeric=module(root,'review-q8-k-row-pairs');raw_reader=module(root,'review-q8-ar-weight-raw')
    logs=[json.loads(x)for x in(root/'raw/fixture.jsonl').read_text().splitlines()]
    assert len(logs)==9
    for i,x in enumerate(logs[:-1]):
        assert x==dict(raw_case=i,m=16384 if i<4 else 13312,base_offset=(32,34,38,46)[i%4],packets=328000,integer_transport_only=True)
    assert logs[-1]==dict(raw_complete=True,cases=8,closed=True,archive_closed=True,model_inference=False)
    raw=raw_reader.check(root/'raw/arrays.bin.gz')
    raw['loaded_codeobjects']=numeric.loaded(root/'raw',p['child_plans']['raw'])
    q=numeric.check(root/'numerical',p['child_plan_sha256']['numerical'],component_schema='synapse-lie.q8-ar-weight-address-component.v1',candidate_threads=64,candidate_rows=1,conditioned=True)
    assert raw['cases']==8 and raw['integer_packets']==2624000 and raw['code_words']==5248000
    assert q['full_output_pairs']==103 and q['fp64_witnesses']==76
    assert q['graph_contract']['explicit_pointer_arguments']==42
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,original_Q8_bytes_exact=True,
        raw_byte_cases=8,full_array_pairs=103,encoded_FP64_witnesses=76,changed_input_graph_replays=3,
        case_results=dict(raw=raw,numerical=q),model_inference=False,model_performance_assessed=False,
        quality_assessed=False,performance_assessed=False,operator_performance_assessed=True,normal_default_changed=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
'''
put('review.py',review)
children={}
for k,b in build['binaries'].items():
    children[k]=dict(schema='synapse-lie.q8-ar-weight-address-component.v1',kind=k,staged_sha256={},performance_assessed=False,
        loaded_images={a:{n:b['image'][n]for n in('sha256','bytes')}for a in('parent','candidate')})
children['numerical']['graph_symbols']=build['graph_symbols']
operation=dict(raw_cases=8,raw_integer_packets=2624000,raw_code_words=5248000,raw_scale_patterns_per_case=65536,
    full_output_pairs=103,encoded_operand_cases=19,FP64_witnesses=76,timed_complete_arrays=168,
    graph_replays=3,captured_graphs=5,captured_nodes=14,captured_edges=9,actual_graph_argument_values=42,
    numerical_cases=13,invalid_bindings_refused=21,timing_pairs_per_shape=14,predeclared_warmup_pairs=2,
    measured_pairs_per_shape=12,calls_per_timing_arm=96,conditioning_graph_replays_per_arm=8,
    distinct_timing_weight_banks_per_shape=3,original_model_inference=False)
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for k in('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope'):p.pop(k,None)
archive=8+103*64+19*(80+32)*36+(11*(16384*80+32)+8*(13312*80+32))*34+103*2*(16384+32)*4
archive+=8+sum(64+m*80*34+128+(328000+32)*16 for m in(16384,)*4+(13312,)*4)
p.update(schema='synapse-lie.q8-ar-weight-address-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=read(P/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    cases=['raw','numerical'],case_seconds=dict(raw=180,numerical=900),whole_seconds=2400,
    fixture_argv={n:['../fixture-'+n,'--qualify','arrays.bin.gz']for n in children},
    fixture_names=['fixture-raw','fixture-numerical'],preflight_identities={'fixture-'+k:v['build_info']for k,v in build['binaries'].items()},
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    child_plans=children,child_plan_sha256={k:hashlib.sha256((json.dumps(v,sort_keys=True,indent=2)+'\n').encode()).hexdigest()for k,v in children.items()},
    case_image_files=dict(raw='expected-raw.hsaco',numerical='expected-numerical.hsaco'),operation_contract=operation,
    numerical_contract=dict(operator='original-Q8 cooperative AR projection',m=[16384,13312],k=2560,rows=1,
        native_threads=64,candidate_threads=64,original_AoS_Q8_0_weights=True,original_Q8_1_input=True,
        same_DP4A_F32_products_ordered_FMA_butterfly_LDS_barrier=True,no_precision_or_layout_change=True,
        maximum_resource_bytes=44564480,smaller_actual_tensor_bytes=36208640,numerical_object_recompiled=False),
    comparison_contract=dict(shapes=[16384,13312],k=2560,rounds_per_shape=14,predeclared_warmups=2,
        measured_pairs_per_shape=12,calls_per_timing_arm=96,distinct_weight_banks_per_shape=3,
        conditioning_graph_replays_per_arm=8,discard_slow_samples=False,minimum_gain_threshold=None,
        timing_scope='Same-process GPU events over 32 three-bank graph replays per arm, equal8graph conditioning.96complete calls;copies/archive/oracles/graph construction outside events;not model PP/TG.'),
    array_archive_uncompressed_bytes=archive,loaded_images={k:v['loaded_images']for k,v in children.items()},
    image_role_purpose=dict(raw='integer original-Q8 code/scale address transport only',numerical='immutableR603whole97functionmodule;full original-Q8 AR math'),
    graph_symbols=build['graph_symbols'],expected_image_sha256={n:sha(R/local[n])for n in('expected-raw.hsaco','expected-numerical.hsaco')},
    source_sha256=build['source_sha256'],build_proof_sha256=sha(Q/'build-result.json'),prior_CPU_static_preparation_sha256=sha(Q/'build-result.json'),
    min_disk_free_bytes=12*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=8*1024**2,
    hypothesis='Only Q8 AR weight address delivery changes. Exact retainedR603object/97functionmodule reused;96nativefunctions unchanged.175to182packets,36VGPR,2560LDS,zero spills;actual component decides benefit. No encoding/math change.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');a=f.index('    if set(expected) != ');z=f.index(':\n',a)
f=f[:a]+'    if set(expected) != '+repr(set(local))+f[z:];s=replace(s,'stage_bundle',f)
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};a=f.index('    expected=');z=f.index('\n',a)
f=f[:a]+'    expected='+repr(expected)+f[z:];s=replace(s,'validate_scope',f)
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL))
c=(O/'collect.py').read_text().replace('raw_byte_cases\']==16','raw_byte_cases\']==8').replace("result['full_array_pairs']==84 and result['encoded_FP64_witnesses']==1344","result['full_array_pairs']==103 and result['encoded_FP64_witnesses']==76")
c=c.replace("q['numerical_cases']==39 and q['graph_replays']==3 and len(q['timing']['pairs'])==14","q['full_output_pairs']==103 and len(q['timing'])==2 and all(len(t['all_pairs'])==14 for t in q['timing'].values())")
c=c.replace("input=(H/'external-check.py').read_bytes()","input=(H/'external-check.py').read_bytes().replace(b'SYSSHA',sha(H/'window-plan.json').encode())") if False else c
# The retained external checker takes the frozen plan hash as its sole argv.
c=c.replace("ssh+['python3 -B -'],input=(H/'external-check.py').read_bytes()","ssh+['python3 -B - '+sha(H/'window-plan.json')],input=(H/'external-check.py').read_bytes()")
put('collect.py',c)
put('test-method.py',(O/'test-method.py').read_text().replace("OLD=H.parent/'r578-ssm-q8-address-component'","OLD=H.parent/'r598-output-q8-address-component'"))
freezer=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r593-iq2-global32-composition8k'","P = H.parent / 'r601-output-q8-address-model256k'")
freezer=freezer.replace("R / 'docs/development/validation/qwen-output-q8-address-qualifier-2026-10-30.json'","H.parent / 'r604-q8-ar-weight-address-qualifier/build-result.json'")
put('freeze-plan.py',freezer);put('test-freeze.py',(O/'test-freeze.py').read_text())
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),cases=p['cases'],array_bytes=archive)))
