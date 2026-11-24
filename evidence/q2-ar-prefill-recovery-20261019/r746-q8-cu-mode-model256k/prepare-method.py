# SPDX-License-Identifier: MIT
"""Extend the qualified Q8 CU screen to256K using its exact executable."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E/'r745-q8-cu-mode-model8k-r2'
FULL = E/'r735-attention-chunk2048-model256k'
LABEL = 'lie-q8-cu-mode-model256k-20261105-r746'
SCHEMA = 'synapse-lie.q8-cu-mode-model256k.v1'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def function(text,name):
    node = next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(text.splitlines(True)[node.lineno-1:node.end_lineno])


def replace_function(text,name,new):
    old = function(text,name)
    assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)


assert not (H/'method-draft.json').exists()
old = read(OLD/'window-plan.json')
result = read(OLD/'result.json')
assert result['passed'] and result['integer_time_publication_verified']
assert read(OLD/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert result['aggregate']['AR']['delta_percent']>0
assert all(x['AR']['delta_percent']>0 for x in result['whole_curve_orders'].values())
for name,path in old['local_inputs'].items():
    assert sha(ROOT/path)==old['staged_sha256'][name],name
for name,wanted in old['source_sha256'].items():
    assert sha(ROOT/name)==wanted,name
full = read(FULL/'window-plan.json')
assert read(FULL/'verification.json')['passed']
assert read(FULL/'independent-exact-CPU-replay.json')['passed']
reference_path = ROOT/full['local_inputs']['reference-frontiers.json']
assert sha(reference_path)==full['staged_sha256']['reference-frontiers.json']
reference = read(reference_path)
assert [x['context'] for x in reference['points']]==list(range(2048,262145,2048))
assert all(len(x['native_output_ids'])==128 for x in reference['points'])
short = read(OLD/'reference-frontiers.json')
assert [x['native_output_ids']for x in reference['points'][:4]]==[x['native_output_ids']for x in short['points']]
assert old['staged_sha256']['tokens.json']==full['staged_sha256']['tokens.json']

p = copy.deepcopy(old)
for spec in p['case_specs']:
    spec['maximum']=262144
    if spec['profiled']:
        spec['start']=262144
        spec['name']=spec['name'].replace('8192','262144')
for key in ('predecessor','previous_registry_event','previous_registry_sha256',
            'analysis_source_sha256','method_checks_sha256'):
    p.pop(key,None)
p.update(label=LABEL,schema=SCHEMA,method_only_draft=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    binary_or_kernel_rebuilt=False,numerical_GPU_objects_recompiled=False,
    depths=list(range(2048,262145,2048)),walk_ctx_max=262144,profile_depths=[262144],
    cases=[s['name']for s in p['case_specs']],expected_rows_by_point=[2048]*128,
    case_seconds={s['name']:900 if s['profiled'] else 1500 for s in p['case_specs']},
    per_command_seconds=1500,whole_seconds=12000,review_seconds=300,
    hypothesis='Qualify the same CU-mode ordinary-AR Q8 path through all128 physical frontiers. Exact R744/R745 executable, original arithmetic and formats; no new kernel or context-fitted selector.',
    isolation='Same saved binary/path/fatbin, sole LIE_DIAG_Q8_CU_MODE OFF/ON;two256K TG1 traces,two complete process warmups,four2K..256K C1AR ABBA walks;PP2048/chunk2048/TG128,same IDs/capacity/Yarn2/cache/checkpoint protocol.',
    base_acceptance_receipt='docs/development/validation/qwen-q8-cu-mode-model8k-r745-2026-11-05.json',
    prior_short_model_qualification=dict(receipt_sha256=sha(ROOT/'docs/development/validation/qwen-q8-cu-mode-model8k-r745-2026-11-05.json'),
        AR_delta_percent=result['aggregate']['AR']['delta_percent'],
        both_whole_curve_AR_orders_positive=True,all_context_order_AR_pairs_positive=False,
        unchanged_prefill_dispatch=True,model_quality_assessed=False),
    output_witness=[x['native_output_ids']for x in reference['points']],
    reference_output_contract='All128 complete128-ID vectors;first4 match R745. Current control warmup independently establishes every frontier;all arms must match. No historical timing reuse.',
    predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(OLD/'window-plan.json'),
    predecessor_artifact_hashes=read(OLD/old['label']/'strong-closure.json')['artifact_hashes'],
    predecessor_workload_failed_and_retired=False,
    qualification='R743 complete arrays/FP64/graphs/images and all24pairs improve;R744 shared C17link13CTests;R745 original-model ABBA147hashes/exact replay,AR positive bothorders. Require all768full output streams,128prefixes,48ordinary-AR targetcalls/profile and unchanged other geometry.')
p['expected_identity'].update(ctx_max=262144,frontier_count=128)
for key in ('input','job','sample','walk_point'):
    p['expected_event_counts'][key]=128
body = 'def expected_specs():\n return '+repr(p['case_specs'])
for name in ('core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py',
             'window_progress.py','created-storage.json','binding.json','launch-window.py',
             'drive-window.py','replay.py','collect.py','external-check.py','window-runner.py',
             'test-method.py','test-freeze.py'):
    source=OLD/name
    if not source.exists():
        source=ROOT/old['local_inputs'][name]
    text=source.read_text().replace(old['label'],LABEL).replace(old['schema'],SCHEMA)
    if name in ('review.py','window-runner.py'):
        text=replace_function(text,'expected_specs',body)
    if name=='review.py':
        text=text.replace('range(2048,8193,2048)','range(2048,262145,2048)')
        text=text.replace("p['profile_depths']==[8192]","p['profile_depths']==[262144]")
        text=text.replace('actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8',
            'actual_original_model_frontiers=770,measured_frontiers=512,predeclared_warmup_frontiers=256')
    if name=='profile-review.py':
        text=text.replace('==8192','==262144').replace('len(chunks)==4','len(chunks)==128')
        text=text.replace('actual_prefill_chunks=4','actual_prefill_chunks=128')
        text=text.replace('dict(depth=8192,','dict(depth=262144,')
    if name=='test-method.py':
        text=text.replace('ctx_start=8192,ctx_max=8192','ctx_start=262144,ctx_max=262144')
        text=text.replace('tokens[:8192]','tokens[:262144]')
        text=text.replace('prompt_tokens=8192,prefill_tokens=8192','prompt_tokens=262144,prefill_tokens=262144')
        text=text.replace("result['actual_original_model_frontiers']==26","result['actual_original_model_frontiers']==770")
    (H/name).write_text(text)
(H/'reference-frontiers.json').write_bytes(reference_path.read_bytes())
inputs=dict(old['local_inputs'])
for name in inputs:
    if (H/name).exists():inputs[name]=str((H/name).relative_to(ROOT))
p.update(local_inputs=inputs,staged_sha256={n:sha(ROOT/path)for n,path in inputs.items()},
    staged_sizes={n:(ROOT/path).stat().st_size for n,path in inputs.items()})
runner=(H/'window-runner.py').read_text()
scope=function(runner,'validate_scope')
fixed=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and
    any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
values={key:p[key]for key in ast.literal_eval(fixed.value)}
values['prior_short_model_qualification']=p['prior_short_model_qualification']
lines=scope.splitlines(True)
lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n']
(H/'window-runner.py').write_text(replace_function(runner,'validate_scope',''.join(lines)))
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:
    p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')

freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r744-q8-cu-mode-model-build'",
    "P = H.parent / 'r745-q8-cu-mode-model8k-r2'")
assert "P = H.parent / 'r745-q8-cu-mode-model8k-r2'"in freeze
freeze=freeze.replace("sha(P/'masked-build-plan.json')","sha(P/'window-plan.json')")
freeze=freeze.replace("sha(P / 'masked-build-plan.json')","sha(P / 'window-plan.json')")
closed=function((E/'r702-ssm-group8-model256k/freeze-plan.py').read_text(),'closed_predecessor')
closed=closed.replace("assert read(P/'publication-verification.json')['passed']",
    "assert result['integer_time_publication_verified']")
freeze=replace_function(freeze,'closed_predecessor',closed)
(H/'freeze-plan.py').write_text(freeze)
(H/'preparation.json').write_text(json.dumps(dict(passed=True,GPU_used=False,
    previous_goal_turn='progress:actual R745 original-model comparison,147hashes/replay/publication and commitf9ae849de complete',
    exact_binary_sha256=p['control_binary_sha256'],source_reference=str(reference_path.relative_to(ROOT)),
    reference_sha256=sha(reference_path),physical_frontiers=128,complete_output_streams=768,
    target_calls_per_profile=48,whole_seconds=12000,CPU_limit_C=100,
    binary_or_kernel_rebuilt=False,normal_default_changed=False),indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,new_binary_or_kernel=False,
    physical_frontiers=128,complete_output_streams=768,target_calls_per_profile=48,cases=p['cases'])))
