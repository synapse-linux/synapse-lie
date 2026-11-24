# SPDX-License-Identifier: MIT
"""Record the explicit delivery decision without changing frozen run evidence."""
import datetime
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
V = R/'docs/development/validation'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    result_path = V/'qwen-indexer-query-reuse4-model256k-2026-10-26.json'
    prep_path = V/'qwen-indexer-query-reuse4-model-preparation-2026-10-26.json'
    result, prep = load(result_path), load(prep_path)
    assert result['passed'] and result['exact_frozen_CPU_replay']
    assert result['external_passed'] and result['external_scans'] == 2
    assert result['artifact_hashes_verified'] == 216
    assert result['actual_frontiers'] == 774 and result['unprofiled_full128_output_vectors'] == 768
    assert result['actual_four_query_launches_verified'] and result['unchanged_other_geometry_verified']
    assert result['qualified_IQ2_context_policy_preserved'] and result['unchanged_native_mark']
    assert not result['additional_weight_quantization'] and not result['additional_activation_narrowing']
    assert not result['future_grant'] and result['lease_policy'] == 'owner-waived-five-fds'
    assert prep['passed'] and prep['shared_bench_server_capture_image']
    assert prep['other_GPU_images_exact'] == 34 and prep['ASan_UBSan_LSan']
    assert prep['host_entry_relocation_chain']
    assert sha(H/'verification.json') == result['verification_sha256']
    assert sha(H/'independent-exact-CPU-replay.json') == result['replay_sha256']
    for name, want in result['published_sha256'].items():
        assert sha(R/name) == want, name
    for pins in [prep['source_sha256'], result['source_sha256'], result['scope_source_sha256']]:
        for name, want in pins.items():
            assert sha(R/name) == want, name
    for binary in prep['binaries'].values():
        assert sha(R/binary['path']) == binary['sha256'], binary['path']
    assert prep['binaries']['captured'] == result['binary']
    build = R/'build/q2-indexer-query-reuse4-model-r420'
    build_receipt = H.parent/'r420-indexer-query-reuse4-model-preparation/build-receipt.json'
    assert sha(build_receipt) == prep['build_receipt_sha256']
    protected_archives = {
        str((build/'libgufo_qwen38_flash_next.a').relative_to(R)): prep['changed_HIP_archive']['sha256'],
        str((build/'libgufo_core.a').relative_to(R)): prep['changed_C17_archive']['sha256']}
    for name, want in protected_archives.items():
        assert sha(R/name) == want, name
    plan = load(H/'window-plan.json')
    review = load(H/plan['label']/'independent-review.json')
    runs = [run for run in review['runs'] if run['performance_assessed']]
    assert len(runs) == 4 and [run['candidate'] for run in runs] == [False, True, True, False]
    envelopes = {}
    for label, begin, end in [('unchanged_2K_6K_guard', 0, 3), ('selected_8K_256K', 3, 128)]:
        durations = [sum(point['prefill_ns'] for point in run['points'][begin:end]) for run in runs]
        tokens = (end-begin)*2048
        envelopes[label] = dict(
            control_PP=2*tokens*1e9/(durations[0]+durations[3]),
            candidate_PP=2*tokens*1e9/(durations[1]+durations[2]),
            delta_percent=((durations[0]+durations[3])/(durations[1]+durations[2])-1)*100,
            paired_delta_percent=[(durations[a]/durations[b]-1)*100 for a,b in [(0,1),(3,2)]],
            cells=end-begin,
            positive_PP_cells=sum(point['PP_delta_percent'] > 0 for point in result['points'][begin:end]),
            both_pairs_positive=sum(point['PP_positive_pairs'] == 2 for point in result['points'][begin:end]))
    # Observed facts for this decision, not a new minimum-gain eligibility gate.
    assert envelopes['selected_8K_256K']['cells'] == 125
    selected = envelopes['selected_8K_256K']
    contrary = review['profile_ledgers'][-1]
    assert contrary['depth'] == 262144 and contrary['closure_residual_ns'] == 0
    target_delta = contrary['kernel_delta_ns']['Indexer complete score+mark']
    other_delta = contrary['interval_deltas_ns']['kernel_ns']-target_delta
    gap_delta = contrary['interval_deltas_ns']['gap_ns']
    span_delta = contrary['interval_deltas_ns']['span_ns']
    overlap_delta = contrary['interval_deltas_ns']['overlap_ns']
    assert target_delta+other_delta-overlap_delta+gap_delta == span_delta
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Four-query indexer delivery decision — R421', '',
        'Select `build/q2-indexer-query-reuse4-model-r420` as the normal shared',
        'bench/server reference. Keep R406 as the retained two-query reference.',
        'R420 already uses the shared automatic entry; this decision adds no',
        'numerical source change, rebuild, user switch, deployment or new GPU run.', '',
        'The existing ordinary gfx1151 indexer guard and 8K..256K envelope stay',
        'unchanged. Query reuse widens from two to four; F32 expressions, exactly',
        'widened F16 keys and native rank/mark/masks remain as qualified in R419.',
        'Native early/unsupported fallback, native HC, accepted early/native-late',
        'IQ2, decode and MTP routes are preserved. No additional quantization.', '',
        f"Selected-envelope equal-token PP: {selected['control_PP']:.3f} to {selected['candidate_PP']:.3f} ({selected['delta_percent']:+.4f}%).",
        f"Its paired gains are {selected['paired_delta_percent'][0]:+.4f}%/{selected['paired_delta_percent'][1]:+.4f}%.",
        f"All {selected['positive_PP_cells']} selected cells have positive mean PP; {selected['both_pairs_positive']} favor the candidate in both pairs.",
        'The remaining paired signs/spreads are retained, not dropped or fitted',
        'into a new context cutoff. The small positive gain is retained under',
        'the owner instruction; no minimum percentage is imposed.', '',
        '| Context | Control PP | Selected PP | PP delta | Selected AR |',
        '|---:|---:|---:|---:|---:|']
    depths = {2048,8192,16384,32768,65536,131072,262144}
    for point in result['points']:
        if point['context'] in depths:
            lines.append(f"| {point['context']} | {point['control']['PP']:.3f} | {point['candidate']['PP']:.3f} | {point['PP_delta_percent']:+.4f}% | {point['candidate']['AR']:.3f} |")
    lines.extend(['', 'PP2048/chunk2048/TG128, C1 AR/noMTP, physical corpus walk through 256K,',
        'capacity262273/YaRN2, RAM0/liveOFF/SSD0. Existing temporary capture/',
        'restore stays outside suffix PP/TG and remains in total/counters.',
        'The 2K..6K path is unchanged; its rate movement is a guard. Decode is',
        'also unchanged, so its positive movement is not an isolated decode gain.', '',
        'All 774 frontiers and 768 full unprofiled output vectors pass retained-route',
        'parity. All 216 artifact hashes, exact frozen CPU replay and two external',
        'scans pass. R420 separately proves the common C17 caller, same complete',
        'GPU image across bench/server/captured products, 10 focused CPU tests including sanitizers,',
        'and unchanged unrelated archives/device images. Server source/image',
        'composition is qualified; new HTTP/concurrency behavior is not tested.', '',
        '## Contrary diagnostic timing retained', '',
        'The complete score+mark operator improves in all three independent',
        f'profiles. At 256K its cumulative change is {target_delta/1e6:+.3f} ms; other named kernels',
        f'change {other_delta/1e6:+.3f} ms, gap {gap_delta/1e6:+.3f} ms, overlap {overlap_delta/1e6:+.3f} ms,',
        f'and the full span {span_delta/1e6:+.3f} ms. The signed ledger closes exactly. This contrary',
        'profile is retained, no cause is assigned and no time is subtracted',
        'from the unprofiled throughput observations. It is not cited as a',
        'whole-profile speedup.', '',
        '## Remaining scope', '',
        'Original-F32 fidelity and task quality remain separate open gates; this',
        'result establishes retained-route parity without further precision loss.',
        'The broader 2300 PP/37 AR targets and serving/concurrency remain open; MTP',
        'optimization stays paused. Next, qualify the prepared integer counters',
        'in a separately frozen window and measure actual attention-mask overlap',
        'before choosing a smaller query-group kernel. No future grant.', '',
        '[Full 128-cell result and all samples](INDEXER-QUERY-REUSE4-MODEL256K.md).',
        '[Delivery receipt](../../../../../development/validation/qwen-indexer-query-reuse4-delivery-2026-10-26.json).'])
    report = D/'INDEXER-QUERY-REUSE4-MODEL256K-DECISION.md'
    with report.open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    decision = dict(schema='synapse-lie.qwen-indexer-query-reuse4-delivery.v1', passed=True,
        at=datetime.datetime.now(datetime.timezone.utc).isoformat(), selected=True,
        selected_build=str(build.relative_to(R)), previous_reference_retained='build/q2-indexer-carry-normal-r406',
        binaries=prep['binaries'], hip_fatbin_sha256=prep['hip_fatbin_sha256'], protected_archives=protected_archives,
        normal_selected_build_changed=True, new_GPU_work=False, source_rebuild=False,
        automatic_shared_bench_server_entry=True, unchanged_selection_envelope=[8192,262144],
        source_commit=plan['source_commit'], source_sha256=prep['source_sha256'],
        result_receipt=str(result_path.relative_to(R)), result_receipt_sha256=sha(result_path),
        preparation_receipt=str(prep_path.relative_to(R)), preparation_receipt_sha256=sha(prep_path),
        publication_artifact_hashes_reverified=len(result['published_sha256']),
        immutable_original_report_preserved=True, envelopes=envelopes,
        full_curve_equal_token=result['summary']['full_curve_equal_token'],
        all_samples_and_contrary_profile_retained=True, no_minimum_gain_cutoff=True,
        contrary_256K_profile_span_delta_ns=span_delta, contrary_profile_cause_identified=False,
        additional_weight_quantization=False, additional_activation_narrowing=False,
        task_quality_assessed=False, original_precision_gate_open=True,
        MTP_optimization_paused=True, HTTP_qualification_new=False,
        broader_targets_open=True, target_PP=2300, target_ordinary_AR=37,
        leases=[], lease_policy='owner-waived-five-fds', future_grant=False,
        strong_sha256=result['strong_sha256'], release_sha256=result['release_sha256'],
        report=str(report.relative_to(R)), report_sha256=sha(report),
        decision_source_sha256=sha(Path(__file__)))
    target = V/'qwen-indexer-query-reuse4-delivery-2026-10-26.json'
    with target.open('x') as stream:
        stream.write(json.dumps(decision,indent=2)+'\n')
    print(json.dumps(dict(passed=True,selected_build=decision['selected_build'],
                         receipt=str(target.relative_to(R)),envelopes=envelopes)),flush=True)


if __name__ == '__main__':
    main()
