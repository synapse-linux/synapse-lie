# SPDX-License-Identifier: MIT
"""Before closure, reporting must refuse to consume a live partial campaign.

This is a CPU-only refusal check. It does not qualify R715 measurements or
exercise the successful publication path; that needs the actual closed data.
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


plan = json.loads((H / 'window-plan.json').read_bytes())
assert not (H / 'actual-window-driver-result.json').exists(), 'This check is only for the pre-closure state'
for field in ('source_sha256', 'analysis_source_sha256'):
    for name, digest in plan[field].items():
        assert sha(R / name) == digest, name
files = ['analyze-result.py', 'per-call-attribution.py', 'publish-result.py', 'verify-result.py']
for name in files:
    ast.parse((H / name).read_text(), filename=str(H / name))
policy_source = H.parent / 'r702-ssm-group8-model256k/publish-result.py'
policy_checks = json.loads(policy_source.with_name('postprocessing-decision-checks.json').read_bytes())
assert policy_checks['passed'] and policy_checks['new_model_requests'] == 0
assert policy_checks['tested_source_sha256'] == sha(policy_source)
spec = importlib.util.spec_from_file_location('qualified_policy_readiness', policy_source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert callable(module.decision)
expected = {
    'analyze-result.py': 'actual-window-driver-result.json',
    'per-call-attribution.py': 'analysis.json',
    'publish-result.py': 'verification.json',
    'verify-result.py': 'result.json',
}
output = H / 'postprocessing-before-release'
output.mkdir(exist_ok=False)
refused = []
for name, missing in expected.items():
    child = subprocess.run([sys.executable, '-B', str(H / name)], cwd=R,
                           capture_output=True, timeout=30)
    (output / (name + '.stdout')).write_bytes(child.stdout)
    (output / (name + '.stderr')).write_bytes(child.stderr)
    assert child.returncode == 1 and b'FileNotFoundError' in child.stderr and missing.encode() in child.stderr, name
    refused.append(dict(source=name, actual_exit_code=child.returncode, missing_gate=missing))
for name in ('analysis.json', 'context-orders.json', 'per-call-attribution.json', 'result.json', 'publication-verification.json'):
    assert not (H / name).exists(), name
record = dict(passed=True, CPU_only=True, GPU_used=False, active_campaign_results_read=False,
    current_R715_successful_publication_tested=False, premature_report_refusals=refused,
    reused_unchanged_policy_sha256=sha(policy_source), frozen_workload_or_reviewer_changed=False,
    sources_sha256={str((H / name).relative_to(R)): sha(H / name) for name in [*files, Path(__file__).name]},
    future_grant=False)
(H / 'publication-readiness.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
