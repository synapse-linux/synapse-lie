# SPDX-License-Identifier: MIT
"""Read the 38 collected primary trajectories; export counts, never private text."""
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
sys.path.insert(0, str(R / 'tools/qualification'))
import mini_trajectory_audit as trajectory_audit
import mini_periodic_fingerprints as periods

PINS = {
    'mini_trajectory_audit.py': 'a0c48baab9a8b9a16a4f0dcc2570911470246bf25785efa2b8c96e252b6a273a',
    'mini_periodic_fingerprints.py': '402c99cc33e831d689eafc75963f153f78415eef2bb8afb128519a8febb51ea6',
}
FIRST = 'halo-q2-mini-nothink-mtp-20261108-r891'
OFF = 'halo-q2-mini-nothink-mtp-20261108-r893'
ON = 'halo-q2-mini-thinking-mtp-20261108-r895'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    assert path.is_file() and not path.is_symlink() and path.stat().st_size <= 32 * 1024**2
    return json.loads(path.read_bytes())


for name, pin in PINS.items():
    assert sha(R / 'tools/qualification' / name) == pin
comparison_path = HERE / 'thinking-off-vs-on.json'
assert sha(comparison_path) == '226c8474379e4673295fdd87a09221c3dd4b619316610d2ca59f3faf206d6765'
comparison = read(comparison_path)
off_path = HERE.parent / OFF / 'combined-native-results.json'
assert sha(off_path) == '0a43583b10f803b69f76c4449786e4c35dd3121e553d98bbc0b9f1a251bed1d8'
off = read(off_path)
off_plan = read(HERE.parent / OFF / 'window-plan.json')
strong_pins = {
    FIRST: off_plan['previous_strong_sha256'],
    OFF: comparison['off_source_receipts']['final_strong_sha256'],
    ON: comparison['on_source_receipts']['strong_sha256'],
}
windows = {}
for label, pin in strong_pins.items():
    folder = HERE.parent / label
    root = folder / label
    assert sha(root / 'strong-closure.json') == pin
    assert sha(root / 'plan.json') == sha(folder / 'window-plan.json')
    windows[label] = (root, read(root / 'plan.json'), read(root / 'strong-closure.json'))


def owned(root, strong, path):
    assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
    name = path.relative_to(root).as_posix()
    assert name in strong['artifact_hashes'] and sha(path) == strong['artifact_hashes'][name]
    return read(path), strong['artifact_hashes'][name]


rows = []
for pair, old in zip(comparison['tasks'], off['tasks']):
    assert pair['task'] == old['task']
    for mode, label in (('off', old['window']), ('on', ON)):
        root, plan, strong = windows[label]
        job = next(j for j in plan['evaluation']['jobs'] if j['task'] == pair['task'])
        job_root = root / 'q2/benchmark/jobs' / job['job_name']
        native_paths = list(job_root.glob('*__*/result.json'))
        assert len(native_paths) == 1
        _, native_sha = owned(root, strong, native_paths[0])
        assert native_sha == pair[mode + '_receipt_sha256']
        inputs, input_pins = {}, {}
        for suffix in ('before', 'after'):
            path = root / 'q2' / (pair['task'] + '-' + suffix + '.json')
            inputs[suffix], input_pins[suffix] = owned(root, strong, path)
        counters = {}
        for owner, names in {
            'scheduler': ('completed', 'cancelled', 'failed', 'output_validation_errors',
                          'reasoning_tokens', 'reasoning_only_stops', 'length_in_reasoning',
                          'length_in_answer', 'forced_reasoning_tokens'),
            'completions': ('retired_jobs', 'empty_open', 'empty_closed', 'empty_no_reasoning',
                            'stop_token_known', 'stop_token_unknown', 'whitespace_only'),
            'token_loops': ('detected_jobs', 'episodes', 'stopped_jobs', 'reasoning_episodes',
                            'answer_episodes'),
        }.items():
            counters[owner] = {}
            for key in names:
                a, b = (inputs[s][owner][key] for s in ('before', 'after'))
                assert type(a) is type(b) is int and 0 <= a <= b
                counters[owner][key] = b - a
        assert counters['scheduler']['reasoning_tokens'] == pair[mode + '_reasoning_tokens']
        paths = list(job_root.glob('*__*/agent/trajectory.json'))
        assert len(paths) <= 1
        row = dict(task=pair['task'], mode=mode, native_passed=pair[mode + '_passed'],
                   native_receipt_sha256=native_sha, snapshot_sha256=input_pins,
                   counters=counters, primary_trajectory_available=bool(paths))
        if paths:
            trajectory, digest = owned(root, strong, paths[0])
            summary = trajectory_audit.summarize(trajectory)
            keys = []
            for step in trajectory['steps']:
                if step['source'] != 'agent':
                    continue
                actions = [trajectory_audit.fingerprint(dict(function=c.get('function_name'),
                            arguments=c['arguments'])) for c in (step.get('tool_calls') or [])]
                feedback = [r['content'] for r in (step.get('observation') or {}).get('results', [])]
                keys.append(trajectory_audit.fingerprint(dict(message=step.get('message'),
                            actions=actions, feedback=feedback)))
            counts = collections.Counter(keys)
            seen = summary['exact_message_action_observation_roundtrips']
            assert seen['total'] == len(keys) and seen['distinct'] == len(counts)
            assert seen['most_frequent'] == [dict(sha256=k, count=v) for k, v in counts.most_common(5)]
            row.update(trajectory_sha256=digest, primary_trajectory=summary,
                       periodic_roundtrips=periods.periodic_runs(keys))
        rows.append(row)

assert len(rows) == 38 and len({(r['mode'], r['task']) for r in rows}) == 38
totals = {}
for mode in ('off', 'on'):
    selected = [r for r in rows if r['mode'] == mode]
    totals[mode] = dict(primary_trajectories_available=sum(r['primary_trajectory_available'] for r in selected),
        exact_periodic_roundtrip_tasks=sum(r.get('periodic_roundtrips', {}).get('strongest_observed_period') is not None for r in selected),
        observation_text_marker_occurrences=dict(sum((collections.Counter(r.get('primary_trajectory', {}).get('observation_text_marker_occurrences', {})) for r in selected), collections.Counter())))
    totals[mode]['counters'] = {owner: {key: sum(r['counters'][owner][key] for r in selected)
                                      for key in selected[0]['counters'][owner]}
                               for owner in ('scheduler', 'completions', 'token_loops')}
out = dict(schema='lie.original-mini-complete-native-diagnostics.v1',
    comparison_sha256=sha(comparison_path), source_sha256=sha(Path(__file__)),
    method_source_sha256=PINS, strong_sha256=strong_pins, tasks=rows, totals=totals,
    scope='Collected primary trajectories and complete per-task scalar counter deltas; not complete response text, semantic-loop exclusion or a numerical-cause proof',
    raw_private_text_exported=False, raw_token_ID_values_exported=False, raw_job_ID_values_exported=False,
    primary_cause_proven=False, quality_verdict_changed=False, new_GPU_work=False, future_grant=False)
outputs = [HERE / 'native-diagnostics-off-vs-on.json', HERE / 'native-diagnostics-off-vs-on.csv']
assert not any(p.exists() for p in outputs)
table = io.StringIO()
columns = ['task', 'mode', 'native_passed', 'agent_turns', 'exact_periodic_roundtrips',
           'token_repeat_episodes', 'empty_open', 'reasoning_only_stops', 'length_in_reasoning',
           'length_in_answer', 'traceback_text_markers']
writer = csv.DictWriter(table, fieldnames=columns, lineterminator='\n')
writer.writeheader()
for row in rows:
    t = row.get('primary_trajectory', {})
    writer.writerow(dict(task=row['task'], mode=row['mode'], native_passed=row['native_passed'],
        agent_turns=t.get('agent_steps'),
        exact_periodic_roundtrips=row.get('periodic_roundtrips', {}).get('strongest_observed_period'),
        token_repeat_episodes=row['counters']['token_loops']['episodes'],
        empty_open=row['counters']['completions']['empty_open'],
        reasoning_only_stops=row['counters']['scheduler']['reasoning_only_stops'],
        length_in_reasoning=row['counters']['scheduler']['length_in_reasoning'],
        length_in_answer=row['counters']['scheduler']['length_in_answer'],
        traceback_text_markers=t.get('observation_text_marker_occurrences', {}).get('traceback_marker')))
for path, content in zip(outputs, (json.dumps(out, indent=2, allow_nan=False) + '\n', table.getvalue())):
    with path.open('x') as target:
        target.write(content)
print(json.dumps(totals))
