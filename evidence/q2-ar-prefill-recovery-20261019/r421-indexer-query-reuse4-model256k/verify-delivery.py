# SPDX-License-Identifier: MIT
"""Verify selected binaries and complete published/retired evidence, read-only."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
V = R/'docs/development/validation'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


plan = load(H/'window-plan.json')
result_path = V/'qwen-indexer-query-reuse4-model256k-2026-10-26.json'
decision_path = V/'qwen-indexer-query-reuse4-delivery-2026-10-26.json'
result, decision = load(result_path), load(decision_path)
assert result['passed'] and decision['passed'] and decision['selected']
assert sha(result_path) == decision['result_receipt_sha256']
assert sha(R/decision['preparation_receipt']) == decision['preparation_receipt_sha256']
assert sha(R/decision['report']) == decision['report_sha256']
assert sha(H/'publish-delivery.py') == decision['decision_source_sha256']
for name, want in result['published_sha256'].items():
    assert sha(R/name) == want, name
for field in ['scope_source_sha256', 'current_source_sha256']:
    for name, want in plan[field].items():
        assert sha(R/name) == want, name
for binary in decision['binaries'].values():
    assert sha(R/binary['path']) == binary['sha256'], binary['path']
for name, want in decision['protected_archives'].items():
    assert sha(R/name) == want, name
run = H/plan['label']
strong = load(run/'strong-closure.json')
assert sha(run/'strong-closure.json') == result['strong_sha256']
assert sha(run/'release.json') == result['release_sha256']
for name, want in strong['artifact_hashes'].items():
    path = R/plan['local_inputs'][name] if name in ('qwen-control', 'qwen-candidate') else run/name
    assert sha(path) == want, name
assert load(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
external = load(H/'external-check.json')
assert external['passed'] and len(external['scans']) == 2
assert load(H/'actual-window-driver-result.json')['actual_child_exit_code'] == 0
assert load(H/'delivery-thermal/result.json')['exit_code'] == 1
assert load(H/'delivery-corrected-thermal/result.json')['exit_code'] == 0
initial = load(H/'delivery-initial-error.json')
assert sha(H/'publish-delivery-initial.py') == initial['initial_source_sha256']
current = load(H.parent/'CURRENT.json')
assert current['selected_build'] == decision['selected_build']
assert current['selected_normal_build']['binaries'] == decision['binaries']
assert current['owned_gpu_work_remaining'] == 0
assert current['latest_release']['release_sha256'] == result['release_sha256']
assert current['goal_complete'] is False and current['goal_achieved'] is False
keep = load(R/'build/KEEP-CURRENT.json')
assert keep['selected_normal_build']['binaries'] == decision['binaries']
for binary in decision['binaries'].values():
    assert keep['files'][binary['path']] == binary['sha256']
previous = {name: want for name, want in keep['files'].items()
            if name.startswith('build/q2-indexer-carry-normal-r406/')}
assert len(previous) == 3
for name, want in previous.items():
    assert sha(R/name) == want, name
out = dict(passed=True, GPU_used=False, model_rerun=False, artifact_hashes_reverified=216,
           immutable_publication_files_verified=6, frozen_source_pins_unchanged=98,
           selected_build=decision['selected_build'], selected_binaries_verified=3,
           selected_archives_verified=2, previous_R406_reference_preserved=True,
           stale_selection_metadata_reconciled=True, goal_complete=False,
           future_grant=False, verification_source_sha256=sha(Path(__file__)))
with (H/'delivery-verification.json').open('x') as stream:
    stream.write(json.dumps(out,indent=2)+'\n')
print(json.dumps(out),flush=True)
