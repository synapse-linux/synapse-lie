# SPDX-License-Identifier: MIT
"""Bind the actual CPU integration checks; build/numerical/timing gates stay open."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R,E=H.parents[2],H.parent
OLD=E/'r892-ssm-weight-stream-build-kit'
read=lambda p:json.loads(p.read_bytes())


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


commands={}
for name,expected in [('prepare-thermal',0),('transport-thermal',0),('bridge-thermal',0),('early-freeze-thermal',75)]:
    result=read(H/name/'result.json')
    assert type(result['child_exit_code'])is int and result['child_exit_code']==expected
    assert type(result['exit_code'])is int and result['exit_code']==expected
    assert result['reason']is None and max(result['peak_c'].values())<98
    commands[name]=dict(actual_child_exit_code=expected,actual_wrapper_exit_code=expected,
        result_sha256=sha(H/name/'result.json'),command_log_sha256=sha(H/name/'command.log'),
        peak_sensor_c=max(result['peak_c'].values()))
preparation=read(H/'preparation.json')
for name,pin in preparation['source_sha256'].items():assert sha(H/name)==pin,name
for name in ('masked-build-method-checks.json','artifact-checks.json','bridge-checks.json'):
    checks=read(H/name);assert checks['passed']is True
    for source,pin in checks['source_sha256'].items():assert sha(H/source)==pin,source
assert preparation['normal_build_hashes_reverified']==7662
assert preparation['installed_system_SDK_pins']==31
assert preparation['automatic_build_start']is preparation['target_access']is preparation['GPU_used']is False
transport=read(H/'masked-build-method-checks.json')
bridge=read(H/'bridge-checks.json')
assert transport['refused_mutations']==48 and transport['exact_reused_lifecycle_helpers']==18
assert bridge['actual_CPU_unittest_cases']==3 and len(bridge['ancestor_mutation_refusals'])==11
assert bridge['actual_R891_collected_hashes_replayed']==308
assert bridge['actual_R888_collected_hashes_replayed']==109
assert bridge['synthetic_R893_completion_is_not_actual_evidence']is True
assert bridge['remote_contact']is bridge['GPU_used']is bridge['current_Mini_qualified']is False
reused=read(H/'reused-artifact-checks.json')
assert reused['passed'] and reused['new_unittest_run']is False
assert reused['original_record_sha256']==sha(OLD/'artifact-checks.json')==sha(H/'artifact-checks.json')
assert sha(H/'mini-predecessor.py')==sha(R/'tools/qualification/mini_continuation_retirement.py')
assert sha(H/'mini_executor_outcomes.py')==sha(R/'tools/qualification/mini_executor_outcomes.py')
wait=read(H/'early-freeze-thermal/command.log')
assert wait['state']=='WAITING_FOR_REQUESTED_MINI_RETIREMENT'
assert wait['remote_action']is wait['new_GPU_work']is wait['admitted']is False
for name in ('masked-build-plan.json','masked-build-plan.sha256','launcher-inputs.json','verified-predecessor.json'):
    assert not(H/name).exists(),name
for path in H.glob('*.py'):compile(path.read_bytes(),str(path),'exec')
names=sorted(p.name for p in H.glob('*.py'))+['validation-fixture.json','normal-build-binding.json',
    'helper-preservation.json','preparation.json','masked-build-method-checks.json',
    'artifact-checks.json','reused-artifact-checks.json','bridge-checks.json']
record=dict(passed=True,actual_new_CPU_unittest_cases=3,actual_ancestor_chain_refusals=11,
    actual_transport_scope_refusals=48,unchanged_artifact_reader_tests_reused=5,
    actual_R891_collected_hashes_replayed=308,actual_R888_collected_hashes_replayed=109,
    shared_reader_wired_to_actual_freezer=True,actual_early_freeze_exit_code=75,
    requested_remaining18_plan_sha256=preparation['requested_Mini_plan_sha256'],
    original_first_failed_review_preserved=True,single_continuous19_task_run_claimed=False,
    synthetic_tail_not_R893_completion=True,current_R893_qualified=False,
    exact_reused_lifecycle_functions=18,system_SDK_pins=31,
    numerical_source_and_code_capsule_duplicated=False,commands=commands,
    source_sha256={n:sha(H/n)for n in names},scope_frozen=False,admitted=False,
    remote_access=False,actual_CMake_CTest_HIP=False,actual_GPU_used=False,
    model_inference=False,numerical_GPU_qualification=False,performance_measured=False,
    normal_default_changed=False,automatic_build_start=False,future_grant=False)
with(H/'qualification.json').open('x')as output:json.dump(record,output,indent=2);output.write('\n')
print(json.dumps(dict(passed=True,CPU_integration_complete=True,actual_wait_exit_code=75,
    actual_build=False,GPU_used=False,current_R893_qualified=False,future_grant=False)))
