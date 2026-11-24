# SPDX-License-Identifier: MIT
"""Reconcile a closed task and replay unchanged client predicates, CPU only."""
import ast
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys

H=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve();receipt_path=root/'partial-read-receipt.json'
receipt=json.loads(receipt_path.read_bytes())
for entry in receipt['files']:
    p=root/'original'/entry['path'];raw=p.read_bytes()
    assert len(raw)==entry['bytes']and hashlib.sha256(raw).hexdigest()==entry['sha256']
result_path=next(p for p in(root/'original').glob('*__*/result.json'))
native=json.loads(result_path.read_bytes());task=receipt['first_task']
assert native['task_name']=='terminal-bench/break-filter-js-from-html'
assert hashlib.sha256(result_path.read_bytes()).hexdigest()==task['result_sha256']
assert native['exception_info']==task['exception_info']
assert ((native.get('verifier_result')or{}).get('rewards')or{})==task['rewards']=={}
assert task['passed']is False
assert task['exception_info']['exception_type']=='BadRequestError'
assert 'context_budget_exceeded'in task['exception_info']['exception_message']
a,b=map(datetime.datetime.fromisoformat,(native['started_at'],native['finished_at']))
assert a.tzinfo==b.tzinfo
wall=(b-a).total_seconds();assert wall==task['diagnostics']['task_wall_seconds']
payloads=[]
for line in native['exception_info']['exception_traceback'].splitlines():
    if'Error code: 400 - 'in line:
        value=ast.literal_eval(line.split('Error code: 400 - ',1)[1])
        if value.get('error',{}).get('message')=='context_budget_exceeded':payloads.append(value)
assert len(payloads)>=1 and all(p==payloads[0]for p in payloads)
payload=payloads[0]
assert payload==dict(error=dict(type='invalid_request_error',param=None,code='invalid_request',message='context_budget_exceeded'))

trajectory_path=next((root/'original').rglob('trajectory.json'))
trajectory=json.loads(trajectory_path.read_bytes());runs=[];identities=[];current=[];previous=None
def finish():
    if len(current)>1:
        runs.append(dict(first_step=current[0]['step_id'],last_step=current[-1]['step_id'],turns=len(current),
            identity_sha256=previous,turns_with_all_recorded_tool_results=sum(s['complete_observations']for s in current)))
for step in trajectory['steps']:
    if step.get('source')!='agent':finish();current=[];previous=None;continue
    calls=step.get('tool_calls')or[]
    normalized=[{k:v for k,v in c.items()if k!='tool_call_id'}for c in calls]
    identity=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=normalized),sort_keys=True).encode()).hexdigest()
    identities.append(identity)
    results=(step.get('observation')or{}).get('results',[])
    ids={c['tool_call_id']for c in calls}
    observed={r.get('source_call_id')for r in results}
    row=dict(step_id=step['step_id'],complete_observations=bool(ids and ids<=observed))
    if identity!=previous:finish();current=[];previous=identity
    current.append(row)
finish()
phases=task['diagnostics']['canonical_phase_deltas'];recorded_ns=0
for name,value in phases.items():
    assert name in('prefill','decode')and type(value['duration_ns'])is int and value['duration_ns']>0
    assert value['failed_calls']==0
    assert math.isclose(value['tokens']*1e9/value['duration_ns'],value['tokens_per_second'],rel_tol=1e-10)
    recorded_ns+=value['duration_ns']
recorded_seconds=recorded_ns/1e9;assert recorded_seconds<=wall

reference=H/'context-protocol-reference'
ref=json.loads((reference/'reference-read-receipt.json').read_bytes())
assert ref['original_pinned_Harbor_files_unchanged']and not ref['harness_patched']
for entry in ref['files']:
    raw=(reference/'original'/entry['path']).read_bytes()
    assert len(raw)==entry['bytes']and hashlib.sha256(raw).hexdigest()==entry['sha256']
def predicate(relative,name):
    path=reference/'original'/relative;tree=ast.parse(path.read_bytes())
    nodes=[n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name==name]
    assert len(nodes)==1
    node=nodes[0]
    # Keep the exact function/decorator/body AST. The future import postpones
    # its dependency-only annotations; no package, network, or GPU is imported.
    future=ast.parse('from __future__ import annotations\n').body[0]
    module=ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[]))
    namespace={'re':re};exec(compile(module,str(path),'exec'),namespace)
    value=namespace[name]
    if isinstance(value,staticmethod):value=value.__func__
    return value,dict(file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exact_function_AST_sha256=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest())
harbor,harbor_source=predicate('harbor/llms/lite_llm.py','_is_context_length_error')
litellm,litellm_source=predicate('litellm/litellm_core_utils/exception_mapping_utils.py','is_error_str_context_window_exceeded')
class ErrorFixture(Exception):
    def __init__(self,payload):
        self.body=payload;self.error=payload['error'];self.message=self.error['message']
        super().__init__('litellm.BadRequestError: OpenAIException - '+self.message)
replays=[]
for label,code,message in (
    ('recorded-original','invalid_request','context_budget_exceeded'),
    ('canonical-code-only','context_length_exceeded','context_budget_exceeded'),
    ('canonical-code-and-message','context_length_exceeded',
     'Context length exceeded: request exceeds the available context size (context_budget_exceeded).'),
    ('unrelated-invalid-tool','invalid_request','invalid_tool_choice'),
    ('unrelated-output-validation','invalid_tool_output','output does not match the tool schema')):
    value=dict(error=dict(type='invalid_request_error',param=None,code=code,message=message))
    if label=='recorded-original':assert value==payload
    fixture=ErrorFixture(value)
    replays.append(dict(case=label,harbor_context_recognized=harbor(None,fixture),
        litellm_context_text_recognized=litellm(str(fixture)),
        original_SDK_response=label=='recorded-original',counterfactual=label.startswith('canonical-')))
assert replays[0]['harbor_context_recognized']is False and replays[0]['litellm_context_text_recognized']is False
assert replays[1]['harbor_context_recognized']is True
assert replays[2]['harbor_context_recognized']is True and replays[2]['litellm_context_text_recognized']is True
assert all(not r['harbor_context_recognized']and not r['litellm_context_text_recognized']for r in replays[3:])
out=dict(partial_task_reconciliation_passed=True,full_suite_complete=False,read_only=True,
    original_reward=task['rewards'],original_exception=task['exception_info']['exception_type'],
    original_message=task['exception_info']['exception_message'],original_task_wall_seconds=wall,
    original_runner_exit=task['runner_exit'],agent_turns=len(identities),distinct_normalized_agent_turns=len(set(identities)),
    identical_consecutive_message_and_tool_runs=runs,
    normalization='All native steps retain ordering/boundaries; remove only generated tool_call_id fields from complete calls.',
    reasoning_tokens=task['diagnostics']['reasoning_tokens'],MTP=task['diagnostics']['mtp'],core_phases=phases,
    recorded_core_phase_seconds=recorded_seconds,recorded_core_phase_fraction_of_wall=recorded_seconds/wall,
    wall_outside_recorded_core_phases_seconds=wall-recorded_seconds,
    remaining_wall_attribution='Unassigned; not a GPU idle, CPU utilization or harness-defect measurement.',
    actual_error_response_from_native_SDK_traceback=payload,independent_traceback_occurrences=len(payloads),
    predicate_replays=replays,predicate_source=dict(harbor=harbor_source,litellm=litellm_source),
    whole_client_integration_or_recovery_replayed=False,live_harness_patched=False,
    semantic_loop_cause_proven=False,kernel_MTP_or_KV_cause_proven=False,
    timestamp_policy='Native offset-free timestamps retained; elapsed time uses their common clock, not inferred UTC.',
    raw_timestamps=dict(started_at=native['started_at'],finished_at=native['finished_at']),
    source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in(receipt_path,result_path,trajectory_path)},GPU_work=False,new_task=False,future_grant=False)
with(root/'first-task-reconciliation.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k not in('core_phases','source_sha256','raw_timestamps')},indent=2))
