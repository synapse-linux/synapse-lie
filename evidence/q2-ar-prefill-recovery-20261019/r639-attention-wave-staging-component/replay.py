# SPDX-License-Identifier: MIT
"""Replay the unchanged saved counter reviewer and complete archive on CPU."""
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


plan = json.loads((H/'window-plan.json').read_text())
want = (H/'window-plan.sha256').read_text().strip()
assert sha(H/'window-plan.json') == want
verified = json.loads((H/'verification.json').read_text())
assert verified['passed'] and verified['external_passed']
root = H/plan['label']
strong = json.loads((root/'strong-closure.json').read_text())
assert sha(root/'strong-closure.json') == verified['strong_sha256']
assert sha(root/'release.json') == verified['release_sha256']


def inventory():
    for name,digest in strong['artifact_hashes'].items():
        assert sha(root/name) == digest,name


inventory()
source = root/'review-attention-query-group-run.py'
assert sha(source) == plan['staged_sha256'][source.name]
spec = importlib.util.spec_from_file_location('unchanged_counter_review',source)
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)
actual = reviewer.check(root,want,wave_staging=True)
saved = json.loads((root/'independent-review.json').read_text())
assert actual == saved,'Frozen reviewer not reproduced exactly'
assert actual['passed'] and actual['actual_GPU_launch_proven']
assert actual['complete_array_records'] == 23 and actual['operator_performance_assessed'] is True
assert not actual['performance_assessed'] and not actual['model_inference']
inventory()
result = dict(passed=True,saved_review_exactly_reproduced=True,actual_CPU_replay=True,
    GPU_used=False,model_inference=False,performance_assessed=False,model_overlap_assessed=False,
    artifact_hashes_verified=len(strong['artifact_hashes']),artifact_hashes_reverified_after_replay=True,
    complete_array_records=23,complete_elements_checked=actual['complete_elements_checked'],operator_performance_assessed=True,frozen_reviewer_changed=False,
    reviewer_sha256=sha(source),plan_sha256=want,strong_sha256=verified['strong_sha256'],future_grant=False)
with (H/'independent-exact-CPU-replay.json').open('x')as stream:
    stream.write(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
