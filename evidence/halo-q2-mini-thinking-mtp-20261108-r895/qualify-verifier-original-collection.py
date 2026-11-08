# SPDX-License-Identifier: MIT
"""Replay the new postprocessor on a real retired original task, CPU only."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sys.path.insert(0, str(ROOT/'tools/qualification'))
import mini_combined_report as original
import mini_verifier_evidence as verifier

off = HOME.parent/original.retirement.LABEL
first = HOME.parent/original.retirement.FIRST_LABEL
reader_path = off/'predecessor.py'
assert original.sha(reader_path) == original.retirement.FIRST_READER_SHA256
reader = original.load('actual_retired_first_task_reader', reader_path)
binding = reader.bind_collected(first)
summary = original.read(first/'task-summary.json')
assert len(summary['tasks']) == 1
row = original.task_row(summary['tasks'][0], original.retirement.FIRST_LABEL)
before = dict(row)
records = verifier.annotate(first, [row], {original.retirement.FIRST_LABEL: binding['strong_sha256']})
assert all(row[key] == value for key, value in before.items())
assert row['passed'] is False and row['reward'] == 0
assert row['exception_type'] == 'AgentTimeoutError'
assert row['verifier_evidence'] == 'NATIVE_AGENT_OR_SERVICE_EXCEPTION'
assert row['verifier_comparison_eligible'] is True
assert len(records) == 1

outputs = [HOME/name for name in ('thinking-off-vs-on.json', 'thinking-off-vs-on.csv')]
assert not any(path.exists() for path in outputs)
argv = [sys.executable, '-B', 'tools/qualification/mini_thinking_comparison.py',
        str(off.relative_to(ROOT)), str(HOME.relative_to(ROOT))]
result = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=60)
assert result.returncode == 75 and not result.stderr
waiting = json.loads(result.stdout)
assert waiting == dict(state='WAITING_FOR_BOTH_ACTUAL_ORIGINAL_MINI_COLLECTIONS',
                       comparison_published=False, new_GPU_work=False)
assert not any(path.exists() for path in outputs)
record = dict(actual_original_collection_replayed=True,
    actual_retirement_reader_sha256=original.sha(reader_path),
    actual_first_strong_sha256=binding['strong_sha256'],
    actual_first_native_receipt_sha256=row['native_receipt_sha256'],
    original_reward_zero_timeout_preserved=True, row=row, evidence=records,
    incomplete_comparison_argv=argv, incomplete_comparison_actual_exit_code=result.returncode,
    incomplete_comparison_stdout=waiting, final_comparison_files_absent=True,
    source_sha256={name: original.sha(ROOT/'tools/qualification'/name) for name in
        ('mini_verifier_evidence.py', 'mini_thinking_comparison.py')},
    new_GPU_work=False, new_model_request=False, harness_or_runtime_modified=False,
    raw_private_text_exported=False, quality_promoted=False, future_grant=False)
with (HOME/'original-collected-verifier-replay.json').open('x') as stream:
    json.dump(record, stream, indent=2); stream.write('\n')
print(json.dumps(dict(actual_retired_task_replayed=True, original_timeout_preserved=True,
    incomplete_comparison_actual_exit_code=result.returncode, final_report_published=False)))
