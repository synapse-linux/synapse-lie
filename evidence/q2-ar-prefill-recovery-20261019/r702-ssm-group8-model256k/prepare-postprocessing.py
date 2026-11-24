# SPDX-License-Identifier: MIT
"""Prepare CPU-only full-range analysis; never edit a frozen workload/oracle."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
F = E / 'r653-ssm-grid4-fixed-model256k'
S = E / 'r701-ssm-group8-model8k'
read = lambda p: json.loads(p.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
p = read(H / 'window-plan.json')
assert sha(H / 'window-plan.json') == '2bd471df6bbf9c484ce919916fd0bb5aea5554d5f1d918c516afe0b2ce8d51d6'
assert not (H / 'actual-window-driver-result.json').exists()
before = {name: sha(H / name) for name in ['window-plan.json', 'window-runner.py', 'core-case.py', 'review.py', 'profile-review.py', 'walk-review.py']}
sources = {}
for name in ['analyze-result.py', 'context-orders.py']:
    source = F / name
    assert sha(source) == read(F / 'postprocessing-rate-checks.json')['source_sha256'][name]
    sources[str(source.relative_to(R))] = sha(source)
    text = source.read_text()
    if name == 'analyze-result.py':
        text = text.replace('actual_grid4_fixed_launches_verified', 'actual_SSM_group8_launches_verified').replace('actual_grid4_fixed_calls', 'actual_group8_calls')
    assert not (H / name).exists()
    (H / name).write_text(text)

for name in ['per-call-attribution.py', 're-attribute.py']:
    source = S / name
    committed = subprocess.check_output(['git', 'show', '06995adc1:' + str(source.relative_to(R))], cwd=R)
    assert source.read_bytes() == committed
    sources[str(source.relative_to(R))] = sha(source)
    text = source.read_text()
    if name == 'per-call-attribution.py':
        text = text.replace('len(chunks) == 4', 'len(chunks) == 128').replace('len(samples) == 144', 'len(samples) == 4608')
        text = text.replace('actual_target_dispatches_per_arm=144', 'actual_target_dispatches_per_arm=4608')
    else:
        text = text.replace('chunks==4', 'chunks==128').replace('divisor=4 if phase', 'divisor=128 if phase')
    assert not (H / name).exists()
    (H / name).write_text(text)

# Replay the full128-row arithmetic against an independently qualified saved
# campaign. That validates the calculator, not the new active model workload.
source = F / 'test-postprocessing-rates.py'
committed = subprocess.check_output(['git', 'show', '06995adc1:' + str(source.relative_to(R))], cwd=R)
assert source.read_bytes() == committed
sources[str(source.relative_to(R))] = sha(source)
text = source.read_text().replace("P=H.parent/'r623-ssm-lds-colour-model256k'", "P=H.parent/'r653-ssm-grid4-fixed-model256k'")
text = text.replace('R653', 'R702')
(H / 'test-postprocessing-rates.py').write_text(text)
assert {name: sha(H / name) for name in before} == before
out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
    actual_R702_qualification=False, frozen_workload_and_oracles_unchanged=True,
    frozen_sha256=before, reference_sources_sha256=sources,
    prepared=['analyze-result.py', 'context-orders.py', 'per-call-attribution.py',
              're-attribute.py', 'test-postprocessing-rates.py'],
    final_model_result_available=False, future_grant=False)
(H / 'postprocessing-preparation.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
