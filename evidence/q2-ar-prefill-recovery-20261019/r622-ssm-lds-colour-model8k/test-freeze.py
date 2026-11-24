# SPDX-License-Identifier: MIT
"""CPU checks of fresh-state refusal, using the actual prepared scope."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent


def main():
    assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    spec = importlib.util.spec_from_file_location('reuse4_freezer', H / 'freeze-plan.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan = module.local_ready()
    prior = dict(label=plan['predecessor_pending'])
    verified = dict(strong_sha256='1' * 64, release_sha256='2' * 64)
    live = dict(boot_id=plan['boot_id'], registry_sha256='3' * 64,
        tail=dict(boot_id=plan['boot_id'], event='window_release', label=prior['label'],
            strong_closure_sha256=verified['strong_sha256'], receipt_sha256=verified['release_sha256'],
            receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + prior['label'] + '/release.json',
            future_grant=False),
        strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'], kfd=[],
        model_stat=plan['model_assets']['qwen']['stat'],
        memory_available_kib=plan['min_memory_available_kib'], disk_free_bytes=plan['min_disk_free_bytes'],
        CPU_mC=[100000])
    live.update(profiler_sha256=plan['profiler_sha256'],installed_files={x['path']:x['sha256']for x in plan['installed_files']},storage=plan['expected_source_storage'])
    module.accept_live(plan, prior, verified, live)
    rejected = []
    defects = [('boot_id', 'changed'), ('kfd', ['123']), ('strong_sha256', '0' * 64),
        ('release_sha256', '0' * 64), ('model_stat', {}), ('CPU_mC', []), ('CPU_mC', [100001]),
        ('memory_available_kib', plan['min_memory_available_kib'] - 1),
        ('disk_free_bytes', plan['min_disk_free_bytes'] - 1),
        ('tail.boot_id', 'changed'), ('tail.event', 'window_admit'), ('tail.label', 'different'),
        ('tail.strong_closure_sha256', '0' * 64), ('tail.receipt_sha256', '0' * 64),
        ('tail.receipt', '/unrelated/release.json'), ('tail.future_grant', True), ('profiler_sha256','0'*64), ('installed_files',{}), ('storage',{})]
    for field, value in defects:
        wrong = copy.deepcopy(live)
        target, key = (wrong['tail'], field.split('.')[1]) if field.startswith('tail.') else (wrong, field)
        target[key] = value
        try:
            module.accept_live(plan, prior, verified, wrong)
        except AssertionError:
            rejected.append(field)
        else:
            raise AssertionError('Accepted wrong fresh state: ' + field)
    for name,source in [('old-run',(H/'external-check.py').read_text().replace(plan['label'],'obsolete-run')),('wrong-registry',(H/'external-check.py').read_text().replace(plan['registry_path'],'/unrelated/registry.jsonl'))]:
        try:module.validate_external_binding(source,plan)
        except AssertionError:rejected.append('external-binding '+name)
        else:raise AssertionError('Accepted wrong external checker '+name)
    # The actual closed predecessor failed review; only its exact, separately
    # qualified saved-data recovery makes this numerical candidate eligible.
    from unittest.mock import patch
    actual_read=module.read
    module.closed_predecessor(plan)
    recovery_path=module.P/'cpu-review-recovery/CPU-recovery-result.json'
    frozen=actual_read(recovery_path)
    for field,value in [('passed',False),('GPU_used',True),('frozen_review_preserved',False),
            ('frozen_artifacts_unchanged',False),('numerical_oracles_unchanged',False),
            ('artifact_hashes_reverified_after_replay',False),('frozen_review_exit_code',0),
            ('artifact_hashes_verified',{}),('source_sha256',{}),('frozen_failure_reproduced',{})]:
        changed=copy.deepcopy(frozen);changed[field]=value
        def wrong_read(path):return changed if Path(path)==recovery_path else actual_read(path)
        with patch.object(module,'read',side_effect=wrong_read):
            try:module.closed_predecessor(plan)
            except AssertionError:rejected.append('recovery '+field)
            else:raise AssertionError('Accepted invalid saved-data recovery '+field)
    assert not (H / 'window-plan.json').exists()
    result = dict(passed=True, GPU_used=False, SSH_used=False, admission=False,
        local_method_sources_verified=True, simulated_live_data=True,
        invalid_fresh_states_rejected=rejected,
        source_sha256={name: hashlib.sha256((H / name).read_bytes()).hexdigest()
                       for name in ('freeze-plan.py', 'test-freeze.py')})
    with (H / 'freeze-checks.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True, invalid_fresh_states=len(rejected), GPU_used=False, SSH_used=False)))


if __name__ == '__main__':
    main()
