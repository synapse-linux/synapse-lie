# SPDX-License-Identifier: MIT
"""Reconcile saved task19 trajectory metadata with saved core samples, offline."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
native_path = HERE / 'task19-native-metadata-20261107T151502875326Z.json'
native = read(native_path)
assert native['actual_exit_code'] == 0
assert native['reader_source_sha256'] == sha(HERE / 'task19-native-metadata-reader.py')
n = native['observed']
assert n['task'] == 'mteb-retrieve' and n['serialized_snapshot_only'] is True
assert n['all_present_segments_covered'] is True
start = max(x['last_new_agent_timestamp'] for x in n['read_segments'])
cutoff = '2026-11-07T15:16:35.015141+00:00'
rows, sources = [], {}
for path in sorted(HERE.glob('status-20261107T15*.json')):
    value = read(path)
    if value.get('actual_exit_code') != 0:
        continue
    status = value['observed']
    when = status['observed_at']
    if not datetime.fromisoformat(start) <= datetime.fromisoformat(when) <= datetime.fromisoformat(cutoff):
        continue
    assert status['plan_sha256'] == '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
    assert status['server_live']['pid'] == 1102433 and status['server_live']['start_ticks'] == 145214101
    core = status['live_core']
    scheduler, loops = core['scheduler'], core['token_loops']
    row = dict(at=when, **{k: scheduler[k] for k in ['completed', 'failed', 'generated_tokens', 'active', 'queued']},
               **{k: loops[k] for k in ['observed_tokens', 'detected_jobs']})
    assert all(type(v) is int and v >= 0 for k, v in row.items() if k != 'at')
    rows.append(row)
    sources[path.name] = sha(path)
assert len(rows) == 12
elapsed = (datetime.fromisoformat(rows[-1]['at']) - datetime.fromisoformat(rows[0]['at'])).total_seconds()
result = dict(schema='lie.terminal-serialized-core-sampled-reconciliation.v1', passed=True,
              source_sha256=sha(Path(__file__)), native_metadata_sha256=sha(native_path),
              source_status_sha256=sources, task='mteb-retrieve', samples=len(rows),
              native_snapshot_observed_at=n['observed_at'], serialized_last_agent_turn_at=start,
              serialized_agent_turns=n['new_agent_turns'], serialized_parsing_error_turns=n['parsing_error_turns'],
              serialized_warning_turns=n['warning_turns'],
              serialized_maximum_exact_repeat=n['maximum_exact_repeat_within_segment'],
              first_core_sample=rows[0], last_core_sample=rows[-1], sampled_span_seconds=elapsed,
              active_sample_counts=dict(Counter(str(r['active']) for r in rows)),
              queued_sample_counts=dict(Counter(str(r['queued']) for r in rows)),
              counter_deltas={k: rows[-1][k] - rows[0][k] for k in
                              ['completed', 'failed', 'generated_tokens', 'observed_tokens', 'detected_jobs']},
              continuous_idle_proven=False, exact_executor_or_transport_wait_identified=False,
              live_unserialized_agent_history_verified=False, task_quality_assessed=False,
              read_only=True, remote_calls=0, new_model_request=False, GPU_used=False,
              raw_interaction_transferred=False, future_grant=False)
with (HERE / 'task19-serialized-core-reconciliation.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
print(json.dumps({k: v for k, v in result.items() if k != 'source_status_sha256'}))
