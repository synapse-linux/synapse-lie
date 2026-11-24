# SPDX-License-Identifier: MIT
"""Record CPU analysis readiness without publishing model performance."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(pid, start, program):
    proc = Path('/proc') / str(pid)
    actual = int((proc / 'stat').read_text().rsplit(') ', 1)[1].split()[19])
    assert actual == start and proc.stat().st_uid == os.getuid()
    cwd = (proc / 'cwd').resolve()
    assert cwd == R
    argv = (proc / 'cmdline').read_bytes().split(b'\0')
    assert any((cwd / os.fsdecode(arg)).resolve() == H / program
               for arg in argv if arg and not arg.startswith(b'-'))


assert all(os.environ.get(k) == '-1' for k in
           ['ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
assert not (H / 'actual-window-driver-result.json').exists()
assert not (H / 'result.json').exists()
assert not (H / 'completion-error.json').exists()
start = read(H / 'completion-start.json')
assert sha(H / 'window-plan.json') == start['plan_sha256']
identity(start['pid'], start['start_ticks'], 'finish-after-driver.py')
identity(start['original_launcher_pid'], start['original_launcher_start'], 'launch-window.py')
for name, digest in start['sources_sha256'].items():
    assert sha(H / name) == digest
    ast.parse((H / name).read_text(), filename=name)
rates = read(H / 'postprocessing-rate-checks.json')
policy = read(H / 'postprocessing-decision-checks.json')
assert rates['passed'] and not rates['actual_R702_qualification']
assert rates['points'] == 128 and rates['measured_samples'] == 512
assert rates['independent_Fraction_comparisons'] == 1288
for name, digest in rates['source_sha256'].items():
    assert sha(H / name) == digest
assert policy['passed'] and not policy['actual_model_result_published']
assert len(policy['checked_cases']) == len(policy['invalid_inputs_rejected']) == 8
assert policy['tested_source_sha256'] == sha(H / 'publish-result.py')
for directory in ['postprocessing-preparation-thermal', 'postprocessing-rate-checks-thermal',
                  'publication-decision-checks-thermal', 'publication-verifier-preparation-thermal']:
    thermal = read(H / directory / 'result.json')
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert thermal['reason'] is None
out = dict(schema='lie.ssm-group8-analysis-preparation.v1', passed=True,
    observed_at=datetime.now(timezone.utc).isoformat(), CPU_only=True, GPU_used=False,
    new_model_requests=0, plan_sha256=start['plan_sha256'],
    analysis_sources_sha256=start['sources_sha256'],
    source_scripts_syntax_checked=True, independent_Fraction_comparisons=1288,
    arithmetic_test_source='Historical R653 raw review; not new R702 timings',
    decision_cases=8, malformed_decisions_rejected=8,
    CPU_completion_worker=dict(pid=start['pid'], start_ticks=start['start_ticks'],
        live_identity_verified=True, original_model_will_not_be_restarted=True),
    original_launcher_identity_verified=True, actual_R702_qualification=False,
    full_model_qualification='in_progress', final_model_PP_TG_available=False,
    normal_default_changed=False, goal_complete=False, future_grant=False)
dest = H / 'postprocessing-preparation-verification.json'
dest.write_text(json.dumps(out, indent=2) + '\n')
validation = R / 'docs/development/validation/qwen-ssm-group8-full256k-analysis-preparation-r702-2026-11-01.json'
validation.write_text(json.dumps(out, indent=2) + '\n')
current = R / 'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'
state = read(current)
state['latest_postprocessing_preparation'] = dict(label='R702',
    validation=str(validation.relative_to(R)), passed=True, CPU_only=True,
    arithmetic_comparisons=1288, actual_R702_qualification=False,
    final_model_PP_TG_available=False)
state['active_CPU_completion_worker'] = dict(out['CPU_completion_worker'],
    observed_at=out['observed_at'], local_tool_session_id=32498,
    sources_sha256=start['sources_sha256'])
current.write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_only=True, arithmetic_comparisons=1288,
    live_original_launcher=start['original_launcher_pid'],
    live_CPU_completion_worker=start['pid'], final_model_PP_TG_available=False)))
