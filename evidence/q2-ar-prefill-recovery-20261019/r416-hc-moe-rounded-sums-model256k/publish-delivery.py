# SPDX-License-Identifier: MIT
"""Record the full-model decision separately from the immutable measured result."""
import datetime
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def main():
    result_path = R / 'docs/development/validation/qwen-hc-moe-rounded-sums-model256k-2026-10-26.json'
    result, native = read(result_path), read(H / 'native-delivery-check.json')
    assert result['passed'] and result['exact_frozen_CPU_replay'] and result['external_passed']
    assert native['passed'] and native['native_HC_functions_and_metadata_exact']
    assert native['text_rodata_AMDGPU_metadata_exact'] and len(native['unchanged_native_HC_functions']) == 23
    assert native['model_result_sha256'] == sha(result_path)
    assert sha(R / native['restored_source']) == native['restored_source_sha256']
    assert read(H / 'native-delivery-thermal-final/result.json')['exit_code'] == 0
    for name, digest in result['published_sha256'].items():
        assert sha(R / name) == digest, name
    pp = result['summary']['full_curve_equal_token']['PP']
    assert pp['delta_percent'] < 0 and all(x < 0 for x in pp['paired_delta_percent'])
    summary = result['summary']
    directory = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    report = directory / 'HC-MOE-ROUNDED-SUMS-MODEL256K-DECISION.md'
    assert not report.exists()
    report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Retain selected native HC after R416

Keep `build/q2-indexer-carry-normal-r406` as the selected normal bench/server
reference. The private R415 fixed-width HC candidate is numerically qualified
on this comparison, but does not improve complete model prefill.

The unchanged PP2048/chunk2048/TG128 C1 AR corpus-walk comparison covers
all 128 depths through 256K. Full-curve PP changes 1377.529 to 1376.384
tok/s (-0.0831%), with paired changes -0.0754/-0.0908%. Twenty-four cells
are positive and 104 negative; both pairs favor the candidate in 13 cells
and the control in 58. The positive 256K endpoint (+0.1435%) has one of
two favorable pairs. Retain every sample and positive cell for investigation;
do not infer a favorable context cutoff from this dataset.

Ordinary AR uses unchanged dispatch. Its aggregate -0.0426% movement is a
guard and does not establish a changed decode-kernel effect. The separately
traced HC operator improves at all three depths, while the 256K whole trace
gets slower. All unrelated signed kernel/overlap/gap terms remain in the
measured report. No cause for those movements is asserted.

Restore only the shared HC include and entry to the exact selected source.
The selected R406 bench, server and capture binaries remain hash-identical.
All 23 native HC function bodies, `.text`, `.rodata` and AMDGPU metadata/ABI
match the selected object. The rebuilt object's generated HIP compile ID
and debug/link tables differ. The initial whole-ELF equality check failed
and is retained; the subsequent check independently verifies all functions,
constants, resources and exports, normalizing only the identified compile ID.
All 13 focused CPU/sanitizer/composition tests pass; local peak is 95.25 C.

The fixed-width source, qualified component, R415 binaries, all favorable
cells and the complete model result remain retained. This is a negative
model-delivery decision, with no minimum-gain veto or precision reduction.
Broader HC/indexer, task quality, serving/concurrency and 2300 PP / 37 AR
remain open. MTP stays paused. No deployment or future GPU grant follows.

[All model measurements and signed ledgers](HC-MOE-ROUNDED-SUMS-MODEL256K.md).
[Decision and restored-source receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-model256k-delivery-2026-10-26.json).
''')
    receipt_path = R / 'docs/development/validation/qwen-hc-moe-rounded-sums-model256k-delivery-2026-10-26.json'
    decision = dict(schema='synapse-lie.qwen-hc-rounded-model256k-delivery.v1', passed=True,
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        selected_reference='build/q2-indexer-carry-normal-r406', fixed_width_candidate_promoted=False,
        reason='Complete model PP is negative in both ABBA pairs; no reproducibly qualified context envelope.',
        minimum_gain_veto=False, all_positive_and_negative_samples_retained=True,
        PP=pp, cells=summary['cells'], positive_PP_cells=summary['PP_positive_cells'],
        negative_PP_cells=summary['PP_negative_cells'],
        numerical_model_parity_verified=True, task_quality_assessed=False,
        selected_source_restored=True, native_check=native,
        initial_ELF_identity_check_failure_retained=True,
        model_result_path=str(result_path.relative_to(R)), model_result_sha256=sha(result_path),
        native_check_sha256=sha(H / 'native-delivery-check.json'),
        report=str(report.relative_to(R)), report_sha256=sha(report),
        source_sha256={str(Path(__file__).relative_to(R)):sha(__file__),
            str((H/'verify-native-delivery.py').relative_to(R)):sha(H/'verify-native-delivery.py'),
            native['restored_source']:native['restored_source_sha256']},
        MTP_optimization_paused=True, goal_complete=False, future_grant=False)
    save(receipt_path, decision)
    keep_path = R / 'build/KEEP-CURRENT.json'
    keep = read(keep_path)
    keep['active_gpu_window'] = None
    keep['last_closed_gpu_window'] = dict(status='closed_verified_model_negative', label=result['label'],
        plan_sha256=result['plan_sha256'], strong_sha256=result['strong_sha256'],
        release_sha256=result['release_sha256'], release_at=result['release_at'],
        external_scans=2, artifact_hashes_verified=result['artifact_hashes_verified'],
        remaining_owned_work=False, result=str(result_path.relative_to(R)), result_sha256=sha(result_path),
        delivery_receipt=str(receipt_path.relative_to(R)), delivery_receipt_sha256=sha(receipt_path),
        leases=[], lease_policy='owner-waived-five-fds', future_grant=False)
    keep['hc_moe_rounded_sums_model_R415'].update(state='MODEL_NEGATIVE_RETAINED_PRIVATE',
        GPU_used=True, model_launch_verified=True, promoted=False, decision_receipt=str(receipt_path.relative_to(R)))
    keep['native_HC_source_restored_R416'] = dict(source=native['restored_source'],
        sha256=native['restored_source_sha256'], source_matches_selected_R406=True,
        device_functions_and_metadata_exact=True, receipt=str(receipt_path.relative_to(R)))
    keep['reason'] = 'Selected R406 shared normal build retained after negative R416 HC model comparison; preserve R415/private four-query qualification and prior qualified references.'
    save(keep_path, keep)
    current_path = H.parent / 'CURRENT.json'
    current = read(current_path)
    with (H / 'CURRENT-before-delivery.json').open('xb') as stream:
        stream.write(current_path.read_bytes())
    current.update(latest_completed_block='R416 full256K HC model comparison/replay/closure complete; negative in both PP pairs. Native source restored and13CPU/sanitizer checks pass. R418 four-query indexer prepared; R419 method draft passes61+16refusals, GPU pending.',
        selected='Shared normal R406 bench/server; accepted early IQ2/native-late policy and exact two-query F32 indexer carry at8K..256K. R415 fixed-width HC remains private after full-model PP -0.0831%; source entry restored to native.',
        selected_build='build/q2-indexer-carry-normal-r406',
        latest_release={key:result[key] for key in ('label','strong_sha256','release_sha256','external_passed')},
        owned_gpu_work_remaining=False,
        latest_remote_window=dict(result['admission'], label=result['label'],
            status='released_external_verified_exact_CPU_replay_complete', leases=[], future_grant=False,
            strong_sha256=result['strong_sha256'], release_sha256=result['release_sha256'], released_at=result['release_at']),
        next='Freeze R419 against verified R416 release after fresh registry/boot/KFD/model-stat/resource/thermal checks, then qualify native/two-query/four-query complete indexer at8K/32K/128K/256K. No model promotion before full numerical/timing evidence.',
        r416=dict(report=str(result_path.relative_to(R)), decision=str(receipt_path.relative_to(R)),
            PP_delta_percent=pp['delta_percent'], selected_reference_changed=False),
        r418=dict(report='docs/development/validation/qwen-indexer-query-reuse4-preparation-2026-10-26.json', GPU_numeric_and_timing_pending=True),
        r419=dict(method='evidence/q2-ar-prefill-recovery-20261019/r419-indexer-query-reuse4-component/method-draft.json',
            frozen=False, admitted=False, GPU_used=False), goal_achieved=False)
    current['priority_direction']['current_attribution'] = 'r417-selected-context-costs/analysis.json'
    current['priority_direction']['current_trace'] = 'Selected R406, three closed R407 traces; complete per-chunk/source attribution through256K. Physical bandwidth unmeasured.'
    save(current_path, current)
    print(json.dumps(dict(passed=True, candidate_promoted=False, selected_reference='R406',
        source_restored=True, receipt=str(receipt_path.relative_to(R)), full_curve_PP_delta=pp['delta_percent'])))


if __name__ == '__main__':
    main()
