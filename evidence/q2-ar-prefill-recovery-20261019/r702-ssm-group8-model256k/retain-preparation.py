# SPDX-License-Identifier: MIT
"""Checkpoint frozen preparation only; exclude the running workload's files."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
p = json.loads((H / 'window-plan.json').read_text())
v = json.loads((R / 'docs/development/validation/qwen-ssm-group8-full256k-preparation-r702-2026-11-01.json').read_text())
assert v['preparation_passed'] and v['full_model_qualification'] == 'in_progress'
assert not v['final_model_PP_TG_available'] and not v['goal_complete']
assert hashlib.sha256((H / 'window-plan.json').read_bytes()).hexdigest() == v['plan_sha256']
assert hashlib.sha256((R / v['observation_receipt']).read_bytes()).hexdigest() == v['active_observation_sha256']
paths = [x for x in H.iterdir() if x.is_file() and
         x.suffix in {'.py', '.json', '.sha256'} and
         not x.name.startswith(('actual-window-', p['label'])) and
         x.name not in {'active-observation.json', 'preparation-commit-paths.json'}]
for directory in ['preparation-thermal', 'method-thermal', 'freeze-check-thermal', 'freeze-thermal']:
    paths.extend(x for x in (H / directory).iterdir() if x.is_file())
retained, wrapped = [], []
for path in sorted(paths):
    if path.name.endswith('.raw.json'):
        continue
    assert not path.is_symlink()
    raw = path.read_bytes()
    assert b'\0' not in raw and path.suffix not in {'.o', '.a', '.hsaco', '.zst', '.bin'}
    text = raw.decode('utf-8')
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
                           cwd=R, capture_output=True)
    assert check.returncode in [0, 1, 2, 3] and not check.stderr
    if check.stdout:
        dest = path.with_name(path.name + '.raw.json')
        digest = hashlib.sha256(raw).hexdigest()
        dest.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=str(path.relative_to(R)), sha256=digest, utf8=text,
            unchanged_frozen_source=True), indent=2) + '\n')
        assert json.loads(dest.read_text())['utf8'].encode('utf-8') == raw
        retained.append(str(dest.relative_to(R)))
        wrapped.append(dict(path=str(path.relative_to(R)), sha256=digest,
                            wrapper=str(dest.relative_to(R))))
    else:
        retained.append(str(path.relative_to(R)))
receipt = dict(passed=True, scope='Frozen preparation and immutable live-process observation only',
    files=len(retained), lossless_wrappers=wrapped, original_frozen_bytes_unchanged=True,
    active_workload_files_excluded=True, model_result_claimed=False, observer_uses_GPU=False,
    plan_sha256=v['plan_sha256'], future_grant=False)
dest = H / 'preparation-retention.json'
dest.write_text(json.dumps(receipt, indent=2) + '\n')
retained.append(str(dest.relative_to(R)))
(H / 'preparation-commit-paths.json').write_text(json.dumps(sorted(set(retained)), indent=2) + '\n')
print(json.dumps(dict(passed=True, text_files=len(retained), lossless_wrappers=len(wrapped),
    total_text_bytes=sum((R / path).stat().st_size for path in retained),
    running_workload_untouched=True, model_result_claimed=False)))
