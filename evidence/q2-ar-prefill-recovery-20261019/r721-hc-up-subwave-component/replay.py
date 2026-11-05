# SPDX-License-Identifier: MIT
"""Replay the unchanged staged numerical reviewer on all locally collected bytes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


verification = read(H / 'verification.json')
assert verification['passed'] and verification['external_passed'] and verification['raw_arrays_collected_locally']
p = read(H / 'window-plan.json')
root = H / p['label']
want = (H / 'window-plan.sha256').read_text().strip()
assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == want
strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code'] == 0
assert sha(root / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == verification['release_sha256']
assert strong['commands'] == [dict(case='numerical', index=0, actual_exit_code=0)]
assert release['future_grant'] is False


def inventory():
    for name, digest in strong['artifact_hashes'].items():
        assert sha(root / name) == digest, name


inventory()
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location('unchanged_staged_hcu_reviewer', root / 'review.py')
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)
actual = dict(passed=False, plan_sha256=want)
actual.update(reviewer.check(root, want))
assert actual == read(root / 'independent-review.json'), 'CPU replay differs from frozen GPU-window reviewer'
inventory()
case = actual['case_results']['numerical']
assert case['full_output_pairs'] == 263 and case['FP64_rows_by_destination'] == [99840, 1480, 215040]
result = dict(passed=True, GPU_used=False, exact_saved_CPU_replay=True,
              frozen_reviewer_changed=False, artifact_hashes_reverified_after_replay=True,
              artifact_hashes_verified=len(strong['artifact_hashes']),
              plan_sha256=want, full_array_CPU_replay=actual,
              model_inference=False, quality_assessed=False, future_grant=False)
with (H / 'independent-exact-CPU-replay.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
print(json.dumps(dict(passed=True, artifact_hashes_verified=result['artifact_hashes_verified'],
                      full_output_pairs=263, GPU_used=False)), flush=True)
