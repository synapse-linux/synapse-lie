# SPDX-License-Identifier: MIT
"""Require the new frozen reviewer to reject actual prior unused-kernel evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r817-q8-selective-model256k'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


spec = importlib.util.spec_from_file_location('actual_model_reviewer', H / 'profile-review.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
p, old = read(H / 'method-draft.json'), read(OLD / 'window-plan.json')
root = OLD / old['label']
strong = read(root / 'strong-closure.json')
assert sha(root / 'strong-closure.json') == read(OLD / 'verification.json')['strong_sha256']
refused, refs = [], {}
for i, candidate in enumerate((False, True)):
    stem = str(i) + '-' + old['cases'][i]
    traces = list((root / (stem + '-profile')).glob('**/*kernel_trace.csv'))
    assert len(traces) == 1
    rows_file = root / (stem + '.jsonl')
    for f in (traces[0], rows_file):
        name = str(f.relative_to(root))
        assert sha(f) == strong['artifact_hashes'][name]
        refs[str(f.relative_to(H.parents[2]))] = sha(f)
    checks = {
        'actual_trace': lambda: m.trace_check(traces[0], candidate, p, 8192),
        'actual_catalog': lambda: m.catalog_check([json.loads(line) for line in rows_file.read_text().splitlines()], candidate, read(H / 'binding.json')),
    }
    for name, check in checks.items():
        if not candidate:
            assert check()['passed'] if name == 'actual_catalog' else check()['actual_CU_mode_calls'] == 0
        else:
            try:
                check()
            except (AssertionError, KeyError, ValueError):
                refused.append(name)
            else:
                raise AssertionError('Accepted prior candidate with zero actual CU calls: ' + name)
assert refused == ['actual_trace', 'actual_catalog']
result = dict(passed=True, CPU_only=True, GPU_used=False, prior_actual_control_accepted=True,
              prior_failed_candidate_refused=refused, source_artifacts=refs,
              previous_failure_preserved=True, new_model_launch_verified=False)
(H / 'retained-failure-checks.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
