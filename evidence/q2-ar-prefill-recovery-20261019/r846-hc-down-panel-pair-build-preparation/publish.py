# SPDX-License-Identifier: MIT
"""Publish CPU build/audit preparation without claiming a target compilation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
D = ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
sys.path.insert(0,str(ROOT/'tools/qualification'))
from amdgpu_function_isa import count_function, kernel_descriptor


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (H/'preparation.json').exists(), 'No implicit publication overwrite'
    audit = read(H/'audit-final/result.json')
    contracts = read(H/'build-contracts.json')
    package = read(H/'package-verification.json')
    assert audit['passed'] and audit['negative_control_count'] == 55
    assert contracts['passed'] and contracts['negative_control_count'] == 99
    assert package['passed'] and not package['remote_contact']
    for name in ['audit-final-thermal','build-contracts-thermal','package-thermal']:
        assert read(H/name/'result.json')['exit_code'] == 0
    assert read(H/'audit-attempt1-thermal/result.json')['exit_code'] == 1
    assert sha(H/'package/workspace.tar.gz') == package['archive_sha256']
    assert sha(H/'package/workspace-inputs.json') == package['manifest_sha256']
    for name, record in read(H/'package/workspace-inputs.json').items():
        path = H/'package/inputs'/name
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256']
        if name.startswith(('tools/','include/','src/','kernels/')) or name == 'LICENSE':
            assert sha(ROOT/name) == record['sha256'], name
    reference = (E/'r840-indexer-word-model-build/lie-indexer-word-model-build-20261107-r840/'
                 'workspace/build/images-captured/co11.hsaco')
    symbol = audit['actual_native_function']['symbol']
    raw = (H/'audit-final/reference-ISA.txt').read_text()
    assert sha(H/'audit-final/reference-ISA.txt') == audit['commands'][1]['stdout_sha256']
    assert count_function(reference,symbol,raw) == audit['actual_native_function']
    indices = []
    for line in raw.splitlines():
        if not re.search(r'//[ \t]*[0-9A-Fa-f]+:',line): continue
        operands = line.split('//',1)[0]
        indices.extend(map(int,re.findall(r'\bv([0-9]+)\b',operands)))
        indices.extend(int(v) for pair in re.findall(r'\bv\[([0-9]+):([0-9]+)\]',operands) for v in pair)
    assert max(indices)+1 == audit['actual_native_note_VGPR'] == 138
    descriptor = kernel_descriptor(reference,symbol)[1]
    field = struct.unpack_from('<I',descriptor,48)[0] & 63
    assert field == 30 and (field+1)*8 == audit['actual_native_descriptor_reserved_VGPR'] == 248
    native = dict(image_sha256=sha(reference), function_sha256=audit['actual_native_function']['code_sha256'],
                  metadata_VGPR_count=138, max_explicit_VGPR_index=137,
                  encoded_VGPR_field=field, descriptor_reserved_VGPR=248,
                  descriptor_hex=descriptor.hex(), physical_occupancy_measured=False,
                  descriptor_modified=False)
    (H/'native-descriptor-diagnosis.json').write_text(json.dumps(native,indent=2)+'\n')
    scope = E/'r843-indexer-word-model256k'
    plan = read(scope/'window-plan.json')
    for name, digest in plan['staged_sha256'].items():
        assert sha(ROOT/plan['local_inputs'][name]) == digest
    for name, digest in read(scope/'completion-checks.json')['source_sha256'].items():
        assert sha(scope/name) == digest
    status = sorted(scope.glob('status-*.json'))[-1]
    live = json.loads(read(status)['stdout'])
    assert live['keeper_live'] and not live['released']
    assert live['admission']['supervisor_pid'] == 724666
    now = datetime.now(timezone.utc)
    assert 0 <= (now-datetime.fromisoformat(live['at'])).total_seconds() < 600
    report = D/'HC-DOWN-PANEL-BUILD-PREPARATION-R846.md'
    record = dict(passed=True, CPU_only=True, status='STATIC_AUDIT_AND_BUILD_SOURCE_PREPARED',
        audit_negative_controls=55, build_contract_negative_controls=99,
        original_CPU_audit_failure_retained=True, native_descriptor_diagnosis=native,
        source_package=package, actual_HIP_compilation=False, actual_target_CTests_executed=False,
        GPU_used=False, numerical_GPU_qualified=False, performance_measured=False,
        normal_default_changed=False, future_grant=False,
        R843_frozen_stage_and_controller_unchanged=True,
        R843_observation=dict(path=str(status.relative_to(ROOT)),sha256=sha(status),at=live['at']),
        report_sha256=sha(report), source_sha256=sha(Path(__file__)))
    (H/'preparation.json').write_text(json.dumps(record,indent=2)+'\n')
    path = E/'CURRENT.json'
    current = read(path)
    old_sha = sha(path)
    preserve_keys = ['selected','selected_build','selected_normal_build','selected_artifacts',
        'latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope','latest_release',
        'latest_actual_release','latest_actual_model_result','latest_current_phase_attribution']
    preserved = {key:current.get(key) for key in preserve_keys}
    keys = ['latest_completed_block','latest_local_qualifier_preparation','current_work','next_action',
            'current_goal_turn_classification','updated_at','active_runtime','runtime','active_window',
            'active_gpu_window','latest_remote_window','latest_window']
    (H/'before-current-fields.json').write_text(json.dumps({key:current.get(key) for key in keys},indent=2)+'\n')
    pointer = dict(record=str((H/'preparation.json').relative_to(ROOT)),sha256=sha(H/'preparation.json'),
                   CPU_only=True, actual_HIP_compilation=False, normal_default_changed=False)
    current.update(latest_completed_block=pointer,latest_local_qualifier_preparation=pointer,
        current_work='R843 same admitted model ABBA still live;R846 actual-build/audit driver and552member source capsule CPU-verified',
        next_action='Finish and collect R843;then freeze fresh predecessor-bound masked HC build, six actual CTests and full native/candidate audit. No intervening GPU stage.',
        current_goal_turn_classification='progress: implemented actual-build/full-machine audit and verified55+99CPU refusals/source capsule',
        updated_at=now.isoformat())
    active = dict(current['active_gpu_window'])
    active.update(observed_at=live['at'],observation_sha256=sha(status),case_exits=live['case_exits'],KFD=live['KFD'])
    for key in ['active_runtime','runtime','active_window','active_gpu_window','latest_remote_window','latest_window']:
        current[key] = active
    assert preserved == {key:current.get(key) for key in preserve_keys}
    path.write_text(json.dumps(current,indent=2)+'\n')
    note = ('\n## R846 — exact HC machine audit and masked-build source ready\n\n'
        'Actual native complete3652B/598packet function verifies;metadata/explicit high-water138VGPR differs '
        'from descriptor-reserved248,with no occupancy claim. Original144-reservation CPUexpectation fails1 '
        'and is retained;corrected55audit negatives and99compile/CTest/replay contract negatives pass. '
        'One-HIP/17total-unit build driver,six declared target CTests and552member/801971Bsource capsule '
        'are prepared and fully hashed,not executed remotely. Native numerical/model defaults unchanged. '
        'R843 same keeper is live with both warmups/control-a/candidate-a exit0;no restart/new remote scope/future grant. '
        'Report:`docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PANEL-BUILD-PREPARATION-R846.md`.\n')
    for target in [ROOT/'docs/PROGRESS.md', D/'LATEST-EXPERIMENT-TESTS.md']:
        with target.open('a') as stream: stream.write(note)
    verification = dict(passed=True,CPU_only=True,GPU_started=False,
        preparation_sha256=sha(H/'preparation.json'),source_sha256=sha(Path(__file__)),
        previous_CURRENT_sha256=old_sha,updated_CURRENT_sha256=sha(path),
        selected_rates_release_and_R843_inputs_preserved=True,future_grant=False)
    (H/'publication-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification))


if __name__ == '__main__':
    main()
