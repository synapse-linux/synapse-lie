# SPDX-License-Identifier: MIT
"""Bind the executed CPU kit checks; do not infer a HIP/GPU qualification."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


commands = {}
for name, expected in [('prepare-thermal', 0), ('transport-thermal', 0),
                       ('artifact-thermal', 0), ('bridge-thermal', 0), ('early-freeze-thermal', 75)]:
    result = read(H / name / 'result.json')
    assert type(result['child_exit_code']) is int and result['child_exit_code'] == expected
    assert type(result['exit_code']) is int and result['exit_code'] == expected
    assert result['reason'] is None and max(result['peak_c'].values()) < 98
    commands[name] = dict(actual_child_exit_code=result['child_exit_code'],
        actual_wrapper_exit_code=result['exit_code'], result_sha256=sha(H / name / 'result.json'),
        command_log_sha256=sha(H / name / 'command.log'), peak_sensor_c=max(result['peak_c'].values()))
preparation = read(H / 'preparation.json')
for name, pin in preparation['source_sha256'].items():
    assert sha(H / name) == pin, name
for name in ('masked-build-method-checks.json', 'artifact-checks.json', 'bridge-checks.json'):
    checks = read(H / name)
    assert checks['passed'] is True
    for source, pin in checks['source_sha256'].items():
        assert sha(H / source) == pin, source
transport = read(H / 'masked-build-method-checks.json')
bridge = read(H / 'bridge-checks.json')
artifact = read(H / 'artifact-checks.json')
assert transport['refused_mutations'] == 48 and transport['exact_reused_lifecycle_helpers'] == 18
assert artifact['actual_CPU_unittest_cases'] == 5 and bridge['tests_run'] == 9
assert bridge['refused_mutations'] == 56 and bridge['current_R891_qualified'] is False
assert bridge['canonical_refused_mutations'] == 4
assert bridge['canonical_actual_replay'] == 'lie-q8-normal-delivery-model256k-20261108-r888'
assert bridge['requested_Mini_plan_sha256'] == preparation['requested_Mini_plan_sha256']
assert preparation['normal_build_hashes_reverified'] == 7662
assert preparation['installed_system_SDK_pins'] == 31
assert preparation['inherited_unused_remote_LIE_code_pins_removed'] == 110
assert preparation['four_imported_code_artifacts_remain_fully_capsule_hash_bound'] is True
wait = read(H / 'early-freeze-thermal/command.log')
assert wait['state'] == 'WAITING_FOR_REQUESTED_MINI_RETIREMENT'
assert wait['remote_action'] is wait['new_GPU_work'] is wait['admitted'] is False
for name in ('masked-build-plan.json', 'masked-build-plan.sha256', 'launcher-inputs.json', 'verified-predecessor.json'):
    assert not (H / name).exists(), name
for path in H.glob('*.py'):
    compile(path.read_bytes(), str(path), 'exec')
names = sorted(p.name for p in H.glob('*.py')) + ['validation-fixture.json', 'normal-build-binding.json',
    'helper-preservation.json', 'preparation.json', 'masked-build-method-checks.json', 'artifact-checks.json', 'bridge-checks.json']
record = dict(passed=True, actual_CPU_unittest_cases=14, actual_refused_transport_mutations=48,
    actual_refused_Mini_scope_retirement_mutations=56, actual_canonical_walk_refusals=4,
    actual_canonical_replay=bridge['canonical_actual_replay'],
    requested_Mini_plan_sha256=bridge['requested_Mini_plan_sha256'], historical_Mini_replay=True,
    historical_Mini_label=bridge['historical_Mini_replayed_label'],
    historical_Mini_reward_one=bridge['historical_reward_one'],
    historical_Mini_exceptions=bridge['historical_exceptions'], current_R891_qualified=False,
    actual_wait_exit_code=75, commands=commands, exact_lifecycle_helpers=18,
    system_SDK_file_pins=31, obsolete_remote_LIE_code_prerequisites_removed=110,
    numerical_inputs_bound_to_unchanged_source_capsule=True, source_capsule_duplicated=False,
    normal_build_artifact='lie-q8-weight-hint-normal-build-20261108-r886',
    required_immediate_retired_predecessor='halo-q2-mini-nothink-mtp-20261108-r891',
    preceding_canonical_campaign_also_required='lie-q8-normal-delivery-model256k-20261108-r888',
    source_sha256={n: sha(H / n) for n in names}, scope_frozen=False, admitted=False,
    remote_access=False, actual_CMake_CTest_HIP=False, actual_GPU_used=False, model_inference=False,
    numerical_GPU_qualification=False, performance_measured=False, normal_default_changed=False,
    automatic_build_start=False, future_grant=False)
with (H / 'qualification.json').open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
print(json.dumps(dict(passed=True, actual_CPU_unittest_cases=14, actual_wait_exit_code=75,
    actual_GPU_build=False, performance_measured=False, future_grant=False)))
