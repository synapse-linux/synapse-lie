# SPDX-License-Identifier: MIT
"""Bind two diagnostic actual-model traces to the qualified C17 link."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r842-indexer-word-model-route';B=E/'r863-q8-weight-hint-model-build'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_bytes())
assert read(B/'verification.json')['passed']and read(B/'verification.json')['external_passed']
bp=read(B/'masked-build-plan.json');w=B/bp['label']/'workspace';proof=read(w/'build/build-receipt.json')
assert proof['passed']and proof['actual_CTests']==31 and proof['model_numerical_HIP_units_compiled']==0
old=read(O/'window-plan.json');label='lie-q8-weight-hint-model-route-20261107-r864'
for name in ['launch-window.py','drive-window.py','collect.py','safe-extraction.py','replay.py','observe-live.py']:
 if(O/name).exists():(H/name).write_bytes((O/name).read_bytes())
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(old['label'],label))
s=(O/'core-case.py').read_text().replace("LIE_DIAG_INDEXER_WORD_MARK='1'if spec['candidate']else'0'","LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',\n        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='1'")
s=s.replace("[p['profiler_path'],'--kernel-trace','--output-format'","[p['profiler_path'],'--kernel-trace','--hip-trace','--output-format'")
(H/'core-case.py').write_text(s)
s=(O/'review.py').read_text().replace("argv[:7]","argv[:8]").replace("argv=argv[7:]","argv=argv[8:]")
s=s.replace("[p['profiler_path'],'--kernel-trace','--output-format'","[p['profiler_path'],'--kernel-trace','--hip-trace','--output-format'")
s=s.replace("LIE_DIAG_INDEXER_WORD_MARK='1'if spec['candidate']else'0'","LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',\n        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='1'")
a=s.index("    oracle=load('word_model_trace'");z=s.index('\n\ndef check(',a)
s=s[:a]+'''    oracle=load('q8_hint_model_trace',root/'q8-weight-hint-model-trace.py')
    raw_rows=oracle.shared.load(traces[0])
    proof=oracle.check(raw_rows,spec['candidate'])
    assert oracle.normalized(proof)==read(root/'reference-census.json')
    apis=list((root/(stem+'-profile')).rglob('*_hip_api_trace.csv'));assert len(apis)==1
    graph=oracle.graph_api(apis[0],raw_rows,spec['candidate'])
    submissions=[json.loads(line)for line in(root/(stem+'.log')).read_text(errors='replace').splitlines()
        if line.startswith('{"event":"q8_weight_cache_hint_model"')]
    assert len(submissions)==1
    submission=submissions[0];assert submission['selected']is spec['candidate'] and submission['failed_submissions']==0
    assert submission['hint_submissions']>0 if spec['candidate']else submission['hint_submissions']==0
    assert submission['native_submissions']==0 if spec['candidate']else submission['native_submissions']>0
    return dict(passed=True,case=spec['name'],depth=depth,tg=tg,candidate=spec['candidate'],
        physical_input_verified=True,output_ids=j['output_ids'],loaded_images=loaded_proof,
        trace=proof,graph_API=graph,host_submissions=submission,
        host_submission_counts_are_not_GPU_replay_counts=True,
        original_weight_storage_unchanged=True,performance_assessed=False,quality_assessed=False)
''' +s[z:]
a=s.index('def check(');z=s.index("\n\nif __name__",a)
s=s[:a]+'''def check(root,want):
    assert sha(root/'plan.json')==want;p=read(root/'plan.json')
    assert p['schema']=='synapse-lie.q8-weight-hint-model-route.v1'and p['model_inference']is True
    assert p['performance_assessed']is False and p['normal_default_changed']is False
    results=[case(root,i,p)for i in range(2)]
    oracle=load('q8_hint_model_trace',root/'q8-weight-hint-model-trace.py')
    pair=oracle.compare(results[0]['trace'],results[1]['trace'])
    return dict(passed=True,plan_sha256=want,case_results=results,profile_pair=pair,
        actual_model_hint_launch_verified=True,exact_hint_calls=192,
        actual_prefill_native_fallback_verified=True,
        exact_target_loaded_images_verified=True,all_other_kernel_counts_geometry_unchanged=True,
        actual_capture_replay_API_verified=all(x['graph_API']['passed']for x in results),
        actual_eager_Q8_observed=all(x['graph_API']['actual_eager_Q8_observed']for x in results),
        Q8_after_graph_replay_API_observed=all(x['graph_API']['actual_graph_replay_and_Q8_observed']for x in results),
        exact_graph_node_membership_verified=False,
        physical_original_inputs_verified=True,
        output_ID_equality_diagnostic=results[0]['output_ids']==results[1]['output_ids'],
        output_ID_gate=False,quality_assessed=False,model_inference=True,
        performance_assessed=False,normal_default_changed=False,future_grant=False)
''' +s[z:]
(H/'review.py').write_text(s)
local={name:path for name,path in old['local_inputs'].items()if name in ['storage-inspect.py','tokens.json']}
local.update({'fixture-model':str((w/proof['binaries']['captured']['path']).relative_to(R)),
 'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R)),
 'q8-weight-hint-model-trace.py':'tools/qualification/q8-weight-hint-model-trace.py',
 'indexer-word-model-trace.py':'tools/qualification/indexer-word-model-trace.py',
 'reference-census.json':str((H/'reference-census.json').relative_to(R))})
expected={'cu': 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c','hint':proof['candidate_image_sha256']}
for role,digest in expected.items():
 images=[p for p in(w/'build/images-captured').glob('*.hsaco')if sha(p)==digest];assert len(images)==1
 local['expected-'+role+'.hsaco']=str(images[0].relative_to(R))
spec=importlib.util.spec_from_file_location('trace_reader',R/'tools/qualification/q8-weight-hint-model-trace.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
trace=next((O/old['label']/'0-profile-control-8192-profile').rglob('*_kernel_trace.csv'))
reference=m.normalized(m.check(m.shared.load(trace),False));(H/'reference-census.json').write_text(json.dumps(reference,indent=2)+'\n')
p=copy.deepcopy(old)
for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','source_commit','runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256']:p.pop(key,None)
cases=[dict(name='profile-'+role+'-8192',candidate=role=='candidate',start=8192,maximum=8192,tg=4,
 profiled=True,performance_assessed=False,loaded_roles=dict(parent='cu',candidate='hint'))for role in ['control','candidate']]
sdk={x['path']:x for x in bp['installed_files']}
for row in old['installed_files']:
 if row['path']in ['/opt/rocm/bin/rocprofv3','/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0']:sdk[row['path']]=row
p.update(schema='synapse-lie.q8-weight-hint-model-route.v1',label=label,method_only_draft=True,
 predecessor_pending=bp['label'],cases=[s['name']for s in cases],case_specs=cases,
 case_seconds={s['name']:900 for s in cases},per_command_seconds=900,whole_seconds=2400,
 installed_files=list(sdk.values()),local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 preflight_identities={'fixture-model':read(w/'build/metadata-captured.stdout')},
 expected_images={role:dict(sha256=dig,bytes=(R/local['expected-'+role+'.hsaco']).stat().st_size)for role,dig in expected.items()},
 expected_identity={'8192':old['expected_identity']['8192']},input_prefix_sha256={'8192':old['input_prefix_sha256']['8192']},
 numerical_contract='GPU-qualified original Q8 weight-cache hints only;existing C17 ordinary-AR caller,exact native arithmetic and original weights. No numerical build or other default change.',
 hypothesis='Witness192selected CU versus192hinted Q8 kernel executions at8K,144/48shape counts,unchanged original prefill and all other GPU counts/geometry;retain HIP API capture/replay and full module records. Profile is not throughput.',
 authorization='Standing owner .157 authorization,CPU100C,GLM off,owner-waived FDs/ports. Two original-Q2 diagnostic C1 8K/TG4 profiles with kernel/HIP API traces and optional host counts,then collection/review/strong closure/release/external check. No build/install/tuning/model hash/conversion/cleanup/deployment/default/future grant.',
 source_sha256={f:sha(R/f)for f in local.values()if Path(f).suffix=='.py'},build_proof_sha256=sha(w/'build/build-receipt.json'))
def function(s,name):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
 return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
s=(O/'window-runner.py').read_text();body=function(s,'stage_bundle');a=body.index('    if set(expected) != ');z=body.index(':\n',a);s=s.replace(body,body[:a]+'    if set(expected) != '+repr(set(local))+body[z:])
body=function(s,'validate_preflight');s=s.replace(body,'def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("model client identity differs")\n')
body=function(s,'validate_scope');a=body.index('    expected=');z=body.index('\n',a);expected_scope={k:v for k,v in p.items()if k not in ['predecessor_pending','method_only_draft']};s=s.replace(body,body[:a]+'    expected='+repr(expected_scope)+body[z:])
s=s.replace('LIE_DIAG_INDEXER_WORD_MARK=str(preflight_index)','LIE_DIAG_Q8_WEIGHT_CACHE_HINT=str(preflight_index)')
(H/'window-runner.py').write_text(s)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
for f in H.glob('*.py'):ast.parse(f.read_text())
print(json.dumps(dict(passed=True,GPU_used=False,model_processes=2,reference_trace_reconciled=True,stage_files=len(local))))
