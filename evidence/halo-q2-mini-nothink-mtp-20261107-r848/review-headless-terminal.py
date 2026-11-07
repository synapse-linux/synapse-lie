# SPDX-License-Identifier: MIT
"""Read original headless verdict and generated-source AST; execute no task code."""
import ast
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
receipt = json.loads((root/'partial-read-receipt.json').read_bytes())
assert receipt['actual_exit_code'] == 0 and receipt['read_only']
assert not receipt['new_GPU_scope'] and not receipt['full_suite_collected']
for row in receipt['files']:
    p = root/'original'/row['path'];raw=p.read_bytes()
    assert len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256']
trial, = (root/'original').glob('*__*')
native = json.loads((trial/'result.json').read_bytes())
record = receipt['selected_terminal_task']
assert record['task'] == 'headless-terminal' and record['passed'] is False
assert record['rewards'] == native['verifier_result']['rewards'] == {'reward':0.0}
assert record['exception_info'] is native['exception_info'] is None
ctrf = json.loads((trial/'verifier/ctrf.json').read_bytes())['results']
assert ctrf['summary']['tests'] == 7 and ctrf['summary']['passed'] == 6 and ctrf['summary']['failed'] == 1
assert not ctrf['summary']['skipped'] and not ctrf['summary']['pending']
failed, = [x for x in ctrf['tests'] if x['status'] == 'failed']
assert failed['name'] == 'test_outputs.py::test_background_commands'
assert failed['raw_status'] == 'call_failed' and failed['retries'] == 0
stdout = (trial/'verifier/test-stdout.txt').read_text()
assert 'terminal.send_keystrokes("python -m http.server 8000 --directory /server &")' in stdout
assert 'terminal.send_keystrokes("\\n", wait_sec=5)' in stdout
assert 'response = requests.get("http://localhost:8000")' in stdout
assert '[Errno 111] Connection refused' in stdout
assert 0 < failed['duration'] < 5

trajectory = json.loads((trial/'agent/trajectory.json').read_bytes())
codes=[];runs=[];current=[];previous=None;agent_turns=0;latest=None
def finish():
    if len(current)>1:runs.append(dict(first_step=current[0],last_step=current[-1],turns=len(current)))
for step in trajectory['steps']:
    if step.get('source')!='agent':finish();current=[];previous=None;continue
    calls=step.get('tool_calls')or[];agent_turns+=1
    for call in calls:
        command=call.get('arguments',{}).get('keystrokes','')
        marker="cat > /app/headless_terminal.py << 'EOF'\n"
        if command.startswith(marker):
            assert command.endswith('\nEOF\n')
            codes.append(command[len(marker):-len('EOF\n')])
    normalized=[{k:v for k,v in c.items()if k!='tool_call_id'}for c in calls]
    key=hashlib.sha256(json.dumps(dict(message=step.get('message'),calls=normalized),sort_keys=True).encode()).hexdigest()
    if key!=previous:finish();current=[];previous=key
    current.append(step['step_id']);latest=key
finish()
assert len(codes)==1
code=codes[0];tree=ast.parse(code)
prior_path=root/'headless-review.json'
prior=json.loads(prior_path.read_bytes())
assert code.endswith('\n')
assert hashlib.sha256(code[:-1].encode()).hexdigest()==prior['generated_method_findings']['exact_source_sha256']
classes=[n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='HeadlessTerminal'];assert len(classes)==1
methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef)and n.name=='send_keystrokes'];assert len(methods)==1
method=methods[0];calls=[n for n in ast.walk(method)if isinstance(n,ast.Call)]
assert len(calls)==2
expect=[c for c in calls if isinstance(c.func,ast.Attribute)and c.func.attr=='expect'];assert len(expect)==1
assert any(k.arg=='timeout'and isinstance(k.value,ast.Name)and k.value.id=='wait_sec'for k in expect[0].keywords)
assert not any(isinstance(c.func,ast.Attribute)and c.func.attr=='sleep'for c in calls)
output=dict(passed=True,review_schema_revision=2,CPU_only=True,original_verdict='FAIL',original_reward=record['rewards'],
    original_exception=None,original_task_wall_seconds=record['diagnostics']['task_wall_seconds'],
    native_verifier_summary=ctrf['summary'],native_failed_check=failed['name'],
    native_failed_call_duration_seconds=failed['duration'],original_verifier_retries=0,
    actual_failure='Connection refused to task-created background HTTP server at localhost:8000/',
    failure_target='Server started by generated HeadlessTerminal solution; not an inference API request.',
    generated_method_findings=dict(recorded_heredoc_body_sha256=hashlib.sha256(code.encode()).hexdigest(),
        recorded_heredoc_final_newline_preserved=True,actual_generated_file_hash_captured=False,
        prior_source_hash_scope='Recorded heredoc body with its final newline removed; not captured container-file bytes.',
        exact_method_AST_sha256=hashlib.sha256(ast.dump(method,include_attributes=False).encode()).hexdigest(),
        wait_sec_used_as_prompt_expect_timeout=True,explicit_minimum_sleep_present=False),
    readiness_race_hypothesis='Prompt expectation can end before a background HTTP server is ready.',
    original_background_process_readiness_or_exit_observed=False,
    precise_readiness_race_cause_proven=False,
    native_agent_turns=agent_turns,identical_consecutive_message_and_tool_runs=runs,
    repetition_scope='Complete native trajectory; remove only generated tool_call_id, preserve step boundaries.',
    MTP=record['diagnostics']['mtp'],reasoning_tokens=record['diagnostics']['reasoning_tokens'],
    task_phase_counters=record['diagnostics']['canonical_phase_deltas'],
    engine_kernel_MTP_or_cache_cause_proven=False,new_numerical_candidate_in_this_Mini=False,
    generated_solution_executed_by_this_review=False,original_task_or_harness_patched=False,
    new_GPU_scope=False,new_task=False,full_suite_complete=False,source_sha256={
        str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in
        [root/'partial-read-receipt.json',trial/'result.json',trial/'agent/trajectory.json',trial/'verifier/ctrf.json',trial/'verifier/test-stdout.txt',prior_path]},
    reviewer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with(root/'headless-review-v2.json').open('x')as f:json.dump(output,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in output.items()if k not in('task_phase_counters','source_sha256')},indent=2))
