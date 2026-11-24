# SPDX-License-Identifier: MIT
"""Wire strict1+18 Mini retirement into the unstarted SSM build kit, CPU-only."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R,E = H.parents[2],H.parent
OLD = E/'r892-ssm-weight-stream-build-kit'
LABEL = 'lie-ssm-weight-stream-build-20261108-r894'
OLD_LABEL = 'lie-ssm-weight-stream-build-20261108-r892'
MINI = R/'evidence/halo-q2-mini-nothink-mtp-20261108-r893'
read = lambda p:json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def functions(source):
    return {n.name:ast.dump(n)for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}


def main():
    assert not (H/'preparation.json').exists()
    qualified=read(OLD/'qualification.json')
    assert qualified['passed'] and qualified['scope_frozen'] is False and qualified['automatic_build_start'] is False
    for name,pin in qualified['source_sha256'].items():assert sha(OLD/name)==pin,name
    same=['build-controller.py','build-case.py','build-review.py','owned-build-helpers.py',
          'launch-build.py','drive-build.py','collect-build.py','external-build-check.py',
          'safe-extraction.py','test-build-method.py','artifact.py','test-artifact.py','predecessor.py']
    for name in same:
        old=(OLD/name).read_text();new=old.replace(OLD_LABEL,LABEL)
        assert functions(old)==functions(new),name
        (H/name).write_text(new)
    (H/'helper-preservation.json').write_bytes((OLD/'helper-preservation.json').read_bytes())
    reader=R/'tools/qualification/mini_continuation_retirement.py'
    policy=R/'tools/qualification/mini_executor_outcomes.py'
    (H/'mini-predecessor.py').write_bytes(reader.read_bytes())
    (H/'mini_executor_outcomes.py').write_bytes(policy.read_bytes())
    assert sha(MINI/'window-plan.json')=='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
    freezer=(OLD/'freeze-build.py').read_text().replace('halo-q2-mini-nothink-mtp-20261108-r891',MINI.name)
    freezer=freezer.replace("read = lambda p: json.loads(p.read_bytes())", "read = lambda p: json.loads(p.read_bytes())\nsys.path.insert(0,str(H))")
    freezer=freezer.replace("    assert prior['previous_registry_event'] == canonical['registry_tail']\n    assert artifact['label'] == 'lie-q8-weight-hint-normal-build-20261108-r886'\n    assert artifact['boot_id'] == prior['boot_id']", "    validate_ancestor_chain(prior,canonical,artifact)")
    function='''def validate_ancestor_chain(prior,canonical,artifact):
    assert prior['original_canonical_predecessor_event']==canonical['registry_tail']
    assert prior['previous_registry_event']==prior['first_failed_window_binding']['registry_tail']
    assert prior['original_operational_passed'] is True
    assert prior['first_failed_window_binding']['original_operational_passed'] is False
    combined=prior['combined_original_Mini']
    assert combined['unique_original_tasks']==19 and combined['first_completed']==1 and combined['continuation_completed']==18
    assert combined['process_scopes']==2 and combined['single_continuous_19_task_run'] is False
    assert combined['original_first_operational_review_passed'] is False
    assert combined['continuation_operational_review_passed'] is True
    assert combined['all_original_operational_reviews_passed'] is False and combined['quality_promoted'] is False
    assert combined['native_first_timeout_preserved'] is True and combined['first_task_retried'] is False
    assert artifact['label']=='lie-q8-weight-hint-normal-build-20261108-r886'
    assert artifact['boot_id']==prior['boot_id']==canonical['boot_id']


'''
    freezer=freezer.replace('def main():',function+'def main():',1)
    needle="raw=Path(p['registry_path']).read_bytes()"
    inserted="""first=PRIOR['first_failed_window_binding']
first_base=Path(first['remote_root'])
for name,pin in [('strong-closure.json',first['strong_sha256']),('release.json',first['release_sha256']),('external-check.json',first['external_sha256'])]:
 assert sha_file(first_base/name)==pin,name
assert json.loads((first_base/'strong-closure.json').read_bytes())['passed']is False
assert json.loads((first_base/'release.json').read_bytes())['passed']is False
absent(first['supervisor_pid'],first['supervisor_start_ticks'])
for row in first['owned_identities']:
 absent(row['pid'],row['start_ticks'])
 assert not group_members(row['process_group']),'Original first-task owned group remains live'
"""
    assert freezer.count(needle)==1
    freezer=freezer.replace(needle,inserted+needle)
    freezer=freezer.replace("    p.pop('test_fixture_only_not_admission')", "    p['predecessor']['combined_original_Mini']=prior['combined_original_Mini']\n    p['predecessor']['first_failed_window_binding']=prior['first_failed_window_binding']\n    p.pop('test_fixture_only_not_admission')")
    freezer=freezer.replace("'artifact.py', 'preparation.json',", "'artifact.py', 'mini_executor_outcomes.py', 'preparation.json',")
    freezer=freezer.replace('AND requested Mini retirement.', 'AND requested Mini1+18 retirement in two process scopes, preserving the first native timeout and failed R891 review.')
    (H/'freeze-build.py').write_text(freezer)
    bound=load('normal_Q8_build_artifact',H/'artifact.py').bind_collected(E/'r886-q8-weight-hint-normal-build-retry')
    (H/'normal-build-binding.json').write_text(json.dumps(bound,indent=2)+'\n')
    p=copy.deepcopy(read(OLD/'validation-fixture.json'))
    p.update(label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        authorization='CPU-only kit refresh for strict R8911+R89318 original Mini retirement. No stage/build until actual complete collection, original failed first review retained, R888 canonical ancestor and fresh live gates verified. No automatic admission or future grant.')
    keeper=load('SSM_weight_keeper',H/'build-controller.py')
    for name in keeper.STAGED:
        path=R/p['local_inputs'][name] if name.startswith('workspace')else H/name
        p['local_inputs'][name]=str(path.relative_to(R))
        p['staged_sha256'][name]=sha(path);p['staged_sizes'][name]=path.stat().st_size
    p['runner_source_sha256']=sha(H/'build-controller.py')
    keeper.validate(p)
    (H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
    record=dict(passed=True,scope_frozen=False,admitted=False,target_access=False,
        actual_build=False,GPU_used=False,automatic_build_start=False,future_grant=False,
        old_qualification_sha256=sha(OLD/'qualification.json'),unchanged_lifecycle_function_ASTs=True,
        exact_lifecycle_helpers=18,source_capsule_duplicated=False,
        original_first_failed_review_preserved=True,full_requested_Mini_qualified=False,
        normal_build_hashes_reverified=read(OLD/'preparation.json')['normal_build_hashes_reverified'],
        installed_system_SDK_pins=len(p['installed_files']),
        current_benchmark_must_retire_before_fresh_freeze=MINI.name,
        requested_Mini_plan_sha256=sha(MINI/'window-plan.json'),
        shared_reader_sha256=sha(reader),shared_policy_sha256=sha(policy),
        source_sha256={n:sha(H/n)for n in same+['prepare.py','mini-predecessor.py','mini_executor_outcomes.py',
            'freeze-build.py','validation-fixture.json','normal-build-binding.json','helper-preservation.json']})
    (H/'preparation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(passed=True,unchanged_lifecycle_functions=True,shared_reader_wired=True,
        normal_build_hashes_reverified=record['normal_build_hashes_reverified'],scope_frozen=False,target_access=False,GPU_used=False)))


if __name__=='__main__':main()
