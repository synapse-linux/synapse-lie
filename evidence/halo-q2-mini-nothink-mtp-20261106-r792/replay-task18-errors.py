# SPDX-License-Identifier: MIT
"""Replay the read-only installed parser on real final error turns; no commands run."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snapshot = H / 'native-task-overfull-hbox-20261106T145944926712Z'
    receipt = json.loads((snapshot / 'read-only-receipt.json').read_bytes())
    assert receipt['actual_exit_code'] == 0 and receipt['observed']['task'] == 'overfull-hbox'
    for row in receipt['observed']['files']:
        assert sha(snapshot / 'original' / row['path']) == row['sha256']
    file, = (snapshot / 'original').rglob('trajectory.json')
    native = json.loads(file.read_bytes())
    assert native['agent']['extra']['parser'] == 'json'
    source = H / 'harbor-source-read-only/agents/terminus_2/terminus_json_plain_parser.py'
    intake = json.loads(source.with_suffix('.read-only-intake.json').read_bytes())
    assert sha(source) == intake['sha256']
    spec = importlib.util.spec_from_file_location('readonly_native_Mini_JSON_parser', source)
    parser_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parser_module; spec.loader.exec_module(parser_module)
    parser = parser_module.TerminusJSONPlainParser()
    agents = [s for s in native['steps'] if s['source'] == 'agent']
    errors, signatures = [], []
    for step in agents:
        feedback = '\n'.join(row.get('content', '') for row in (step.get('observation') or {}).get('results', []))
        if not feedback.startswith('Previous response had parsing errors:'):
            continue
        response = step['message']; parsed = parser.parse_response(response)
        assert parsed.error and not parsed.commands and not parsed.is_task_complete
        assert 'ERROR: ' + parsed.error in feedback
        signature = hashlib.sha256(response.encode()).hexdigest(); signatures.append(signature)
        errors.append(dict(step=step['step_id'], timestamp=step['timestamp'],
            characters=len(response), response_sha256=signature, error=parsed.error, warning=parsed.warning))
    counts = Counter(signatures)
    assert len(agents) == 111 and len(errors) == 81 and counts.most_common(1)[0][1] == 65
    largest = 0; run = 0; previous = None
    for signature in signatures:
        run = run + 1 if signature == previous else 1
        largest = max(largest, run); previous = signature
    assert agents[-1]['tool_calls'][-1]['function_name'] == 'mark_task_complete'
    out = dict(schema='lie.mini.terminal-task-error-replay.v1', task='overfull-hbox',
        source_sha256=sha(Path(__file__)), native_trajectory_sha256=sha(file),
        snapshot_receipt_sha256=sha(snapshot / 'read-only-receipt.json'),
        parser_source_sha256=sha(source), parser_identity='observed installed source; unchanged local copy',
        total_steps=len(native['steps']), agent_turns=len(agents), real_error_turns_replayed=len(errors),
        all_real_errors_independently_reproduced=True, distinct_error_messages=len(counts),
        largest_identical_response_count=counts.most_common(1)[0][1],
        largest_consecutive_identical_error_run=largest, final_agent_declared_completion=True,
        original_final_metrics=native['final_metrics'], error_turns=errors,
        full_suite_collected=False, original_grader_verdict_not_recomputed=True,
        exact_HTTP_request_history_not_reconstructed=True, model_cause_proven=False,
        CPU_only=True, original_harness_changed=False, GPU_work=False, future_grant=False)
    with (H / 'task18-final-error-replay.json').open('x') as stream:
        json.dump(out, stream, indent=2); stream.write('\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'error_turns'}))


if __name__ == '__main__':
    main()
