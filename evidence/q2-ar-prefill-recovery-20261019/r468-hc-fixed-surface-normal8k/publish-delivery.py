# SPDX-License-Identifier: MIT
"""Record a bounded prefill-only delivery decision, preserving contrary data."""
import datetime
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
V = R / 'docs/development/validation'
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
load = lambda path: json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    result_path = V / 'qwen-hc-fixed-surface-normal8k-2026-10-27.json'
    prep_path = V / 'qwen-hc-fixed-surface-normal-build-2026-10-27.json'
    result, prep = load(result_path), load(prep_path)
    plan = load(H / 'window-plan.json')
    build_path = H.parent / 'r467-hc-fixed-surface-normal-delivery/build-receipt.json'
    build = load(build_path)
    assert result['passed'] and result['exact_saved_review_reproduced']
    assert result['verification']['external_passed'] and result['verification']['artifact_hashes_verified'] == 148
    assert result['actual_frontiers'] == 26 and result['full_unprofiled_output_vectors'] == 24
    assert result['actual_automatic_fixed_surface_launches_verified'] and result['unchanged_other_dispatch_geometry_verified']
    assert load(H / 'publication-thermal/result.json')['exit_code'] == 0
    assert load(H / 'replay-thermal/result.json')['exit_code'] == 0
    assert sha(build_path) == prep['build_receipt_sha256'] == plan['build_receipt_sha256']
    assert prep['passed'] and prep['ASan_UBSan_LSan_passed'] and prep['focused_CTest'] == 5
    assert prep['original_numerical_body_exact'] and prep['numerical_images_exact'] == 36
    assert build['actual_host_call_chain_verified'] and build['normal_fixed_entry_switch_absent']
    assert build['ordinary_C17_phase_shape_gate_unchanged'] and build['native_unsupported_phase_shape_target_fallback_preserved']
    assert result['candidate_binary_sha256'] == build['binaries']['captured']['sha256']
    for pins in [prep['source_sha256'], result['published_sha256']]:
        for name, digest in pins.items():
            assert sha(R / name) == digest, name
    for binary in list(build['binaries'].values()) + [build['model_archive'], build['C17_archive']]:
        assert sha(R / binary['path']) == binary['sha256'], binary['path']
    for binary in build['old_selected_binaries_unchanged'].values():
        assert sha(R / binary['path']) == binary['sha256'], binary['path']
    full = load(V / 'qwen-hc-fixed-surface-model256k-2026-10-27.json')
    sustained = load(V / 'qwen-sustained-ar-assessment-2026-10-27.json')
    assert full['passed'] and full['exact_frozen_replay']
    assert sustained['passed'] and sustained['HC_prefill_gain_retained']
    assert sustained['HC_prefill_only_normal_delivery_recommended']
    # Observations informing this decision, not a new minimum-percentage gate.
    short_pp = result['summary']['full_curve_equal_token']['PP']
    short_ar = result['summary']['full_curve_equal_token']['AR']
    assert result['summary']['PP_positive_cells'] == 4
    assert short_pp['delta_percent'] > 0 and full['summary']['full_curve_equal_token']['PP']['delta_percent'] > 0
    assert short_ar['paired_delta_percent'][0] > 0 > short_ar['paired_delta_percent'][1]
    report = D / 'HC-FIXED-SURFACE-NORMAL8K-R468-DECISION.md'
    assert not report.exists(), 'Preserve published decision'
    report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Normal HC prefill delivery decision — R468

Select `build/hc-fixed-surface-normal-r467` as the shared normal bench/server
build. Preserve R420 and R406 unchanged as previous qualified references.
The existing ordinary2048-row C17 gate, formats, unsupported/native fallback,
indexer policy and accepted early/native-late IQ2 policy remain unchanged.
No fixed-entry user switch, new GPU compile or service deployment follows.

This accepts the retained small prefill benefit: the earlier same-binary
R463 full256K comparison improves PP by0.071110%, with both aggregate pairs
positive. The fresh R420-versus-normal-R467 short delivery check improves
equal-token2K..8K PP by0.082802%; all four cell means are positive. Its pair
changes are-0.029889%/+0.195606%; no contrary sample is removed and no fitted
context boundary or minimum-gain veto is introduced.

The short AR guard changes-0.043061%, with opposing+0.099503%/-0.185165%
pairs. This is retained as an unresolved observed movement, not rounded to
zero or claimed as measured non-inferiority. R468 verifies unchanged decode
dispatch/counts/geometry and full outputs; R466 separately verified512
sustained steps with no changed route or repeated adverse profile signal.
Together these support the prefill-only integration decision, not an AR
speedup or a proven cause for either historical timing movement. No repeat
of the unchanged full256Kcurve is required merely to explain one old spike.

All8current cases,26frontiers/24full128-ID vectors,148artifact hashes,
exact saved-review replay and two external retirement scans pass. Shared
host links/36exact numerical images, five CTest/sanitizers and60compiled
selector cases are qualified by R467. Original-F32 fidelity and task quality
remain separate open gates; no additional quantization or activation narrowing
is introduced. MTP optimization stays paused;2300PP/37AR remain open.

Current measured normal-R4672K/4K/6K/8K cells are in the linked report.
Long-context rates remain the historical R420/R421 or private same-binary
R463 measurements, explicitly labelled; no fresh normal-R467256Kcurve is
claimed. Bench/server source and image composition are shared, but this
does not qualify new HTTP/concurrency behavior.

[All current samples and complete signed profile ledger](HC-FIXED-SURFACE-NORMAL8K-R468.md).
[Full256K HC evidence](HC-FIXED-SURFACE-MODEL256K-R463.md).
[Sustained AR assessment](SUSTAINED-AR-PROFILE-R466.md).
''')
    provenance_path = R / 'third_party/gufo/qwen-hc-down-fixed-surface.json'
    assert sha(provenance_path) == prep['provenance_sha256']
    prior_provenance = H / 'provenance-before-delivery.json'
    with prior_provenance.open('xb') as stream:
        stream.write(provenance_path.read_bytes())
    provenance = load(provenance_path)
    provenance.update(normal_delivery_qualification_pending=False, actual_normal_model_launch_verified=True,
        normal_delivery_qualification=str(result_path.relative_to(R)),
        normal_delivery_measured_through=8192,
        full_256K_HC_assessment='R463 exact numerical body; not a fresh normal R467256Kmeasurement')
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
    decision = dict(schema='synapse-lie.hc-fixed-surface-normal-delivery.v1', passed=True,
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), selected=True,
        selected_build='build/hc-fixed-surface-normal-r467', previous_reference_retained='build/q2-indexer-query-reuse4-model-r420',
        binaries=build['binaries'], hip_fatbin_sha256=build['hip_fatbin_sha256'],
        normal_selected_build_changed=True, numerical_source_changed=False, source_rebuild=False,
        new_GPU_work=False, automatic_shared_bench_server_entry=True,
        normal_delivery_measured_through=8192, full_256K_exact_numerical_HC_evidence='R463',
        fresh_normal_R467_256K_curve=False, no_minimum_gain_cutoff=True,
        short_result=short_pp, ordinary_AR_guard=short_ar,
        unprofiled_AR_noninferiority_proven=False, ordinary_AR_dispatch_changed=False,
        original_precision_gate_open=True, task_quality_assessed=False,
        MTP_optimization_paused=True, HTTP_qualification_new=False, broader_targets_open=True,
        additional_weight_quantization=False, additional_activation_narrowing=False,
        result_receipt=str(result_path.relative_to(R)), result_receipt_sha256=sha(result_path),
        prep_receipt=str(prep_path.relative_to(R)), prep_receipt_sha256=sha(prep_path),
        build_receipt_sha256=sha(build_path), source_sha256=prep['source_sha256'],
        provenance_before_sha256=sha(prior_provenance), provenance_after_sha256=sha(provenance_path),
        report=str(report.relative_to(R)), report_sha256=sha(report),
        strong_sha256=result['verification']['strong_sha256'], release_sha256=result['verification']['release_sha256'],
        leases=[], lease_policy='owner-waived-five-fds', future_grant=False,
        decision_source_sha256=sha(Path(__file__)))
    target = V / 'qwen-hc-fixed-surface-normal-delivery-2026-10-27.json'
    with target.open('x') as stream:
        stream.write(json.dumps(decision, indent=2) + '\n')
    print(json.dumps(dict(passed=True, selected=decision['selected_build'], PP=short_pp, AR_guard=short_ar)))


if __name__ == '__main__':
    main()
