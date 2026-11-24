# SPDX-License-Identifier: MIT
"""Read-only native recording analysis; no inferred response reconstruction."""
import ast
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calls(node, attribute):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute) and n.func.attr == attribute]


def analyze(snapshot):
    snapshot = Path(snapshot).resolve()
    assert snapshot.resolve().parent == H.resolve() and snapshot.is_dir()
    receipt_path = snapshot / 'read-only-receipt.json'
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt['actual_exit_code'] == 0 and receipt['read_only']
    observed = receipt['observed']
    assert observed['task'] == 'overfull-hbox' and observed['new_GPU_work'] is False
    assert observed['new_serving_request'] is False and observed['full_suite_collected'] is False
    assert observed['plan_sha256'] == sha(H / 'window-plan.json')
    assert observed['keeper'] == dict(pid=292953, start_ticks=134940193, group=292953)
    local = {}
    for entry in observed['files']:
        path = snapshot / 'original' / entry['path']
        assert path.resolve().is_relative_to((snapshot / 'original').resolve())
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        local[path.name] = path
    trajectory = json.loads(local['trajectory.json'].read_bytes())
    steps = trajectory['steps']
    agents = [s for s in steps if s['source'] == 'agent']
    identities = []
    for step in agents:
        selected = dict(message=step.get('message'), calls=[
            {k: v for k, v in row.items() if k not in ('tool_call_id', 'id')}
            for row in step.get('tool_calls', [])])
        identities.append(hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest())
    assert len(steps) == 19 and len(agents) == len(set(identities)) == 18
    lines = local['trial.log'].read_text().splitlines()
    warnings = Counter(line for line in lines if line.startswith('Parser warnings: '))
    limits = [line for line in lines if line.startswith('Output length exceeded: ')]
    last = agents[-1]
    assert last['step_id'] == 19 and last['timestamp'] == '2026-11-06T13:23:52.792340+00:00'
    gap = (datetime.datetime.fromisoformat(observed['observed_at']) -
           datetime.datetime.fromisoformat(last['timestamp'])).total_seconds()
    plan = json.loads((H / 'window-plan.json').read_bytes())
    relative = 'agents/terminus_2/terminus_2.py'
    source_path = H / 'harbor-source-read-only' / relative
    assert sha(source_path) == plan['harbor_original_sources'][relative]
    tree = ast.parse(source_path.read_bytes())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Terminus2')
    loop = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == '_run_agent_loop')
    episode = next(n for n in loop.body if isinstance(n, ast.For))
    failed, = [n for n in episode.body if isinstance(n, ast.If)
               and ast.unparse(n.test) == "feedback and 'ERROR:' in feedback"]
    assert isinstance(failed.body[-1], ast.Continue)
    assert calls(failed, 'append') and not calls(failed, '_dump_trajectory')
    append, = [n for n in calls(failed, 'append')
               if ast.unparse(n.func.value) == 'self._trajectory_steps']
    assert 'llm_response.content' in ast.unparse(append)
    index = episode.body.index(failed)
    next_command = episode.body[index + 1]
    assert calls(next_command, '_execute_commands')
    dumps = calls(episode, '_dump_trajectory')
    assert len(dumps) == 1 and dumps[0].lineno > next_command.lineno
    return dict(schema='lie.mini.native-recording-analysis.v1',
        source_sha256=sha(Path(__file__)), observed_at=observed['observed_at'],
        task='overfull-hbox', snapshot=str(snapshot.relative_to(H.parent.parent)),
        snapshot_receipt_sha256=sha(receipt_path),
        original_plan_sha256=observed['plan_sha256'], native_source_sha256=sha(source_path),
        native_source_path=relative, source_analysis=dict(function='_run_agent_loop',
            parser_error_branch_line=failed.lineno, in_memory_step_append_line=append.lineno,
            continue_before_command_execution=True, no_immediate_disk_dump_in_error_branch=True,
            later_normal_dump_line=dumps[0].lineno),
        recorded_steps=len(steps), recorded_agent_turns=len(agents),
        recorded_unique_normalized_turns=len(set(identities)),
        recorded_tool_calls=sum(len(s.get('tool_calls', [])) for s in agents),
        last_recorded_agent_timestamp=last['timestamp'],
        seconds_between_last_saved_agent_step_and_snapshot=gap,
        parser_warning_counts=dict(warnings), output_length_limit_log_messages=len(limits),
        trajectory_sha256=sha(local['trajectory.json']), trial_log_sha256=sha(local['trial.log']),
        final_task_result_available=False, full_current_chat_or_HTTP_requests_available=False,
        invalid_response_text_reconstructed=False, model_generation_stopped_inferred=False,
        MTP_or_cache_or_template_or_kernel_cause_proven=False,
        snapshot_is_not_complete_current_agent_history=True, native_harness_patched=False,
        new_GPU_work=False, new_task=False, quality_assessed=False, future_grant=False)


if __name__ == '__main__':
    assert len(sys.argv) == 2
    result = analyze(sys.argv[1])
    out = H / 'task18-native-recording-analysis.json'
    with out.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(result))
