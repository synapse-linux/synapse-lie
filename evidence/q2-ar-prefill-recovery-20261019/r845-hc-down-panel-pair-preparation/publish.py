# SPDX-License-Identifier: MIT
"""Reconcile the actual CPU implementation milestone; never launch GPU work."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
E = ROOT/'evidence/q2-ar-prefill-recovery-20261019'
H = Path(__file__).resolve().parent
D = ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (H/'preparation.json').exists(), 'No implicit publication overwrite'
    host = H/'host-final'
    result = read(host/'result.json')
    thermal = read(H/'host-final-thermal/result.json')
    assert result['passed'] and result['commands'] == 19
    assert result['actual_host_binaries'] == 4 and result['C_standard'] == 17
    assert result['CXX_standard'] == 20 and not result['GPU_compiled']
    assert not result['GPU_used'] and not result['CMake_CTest_executed']
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    for name, digest in read(host/'inputs.json').items():
        assert sha(ROOT/name) == digest, name
    commands = read(host/'commands.json')
    assert len(commands) == 19 and all(row['actual_exit_code'] == 0 for row in commands)
    for row in commands:
        assert sha(host/(row['label']+'.log')) == row['log_sha256']
    graph = read(host/'graph-normal.log')
    entry = read(host/'entry-normal.log')
    assert graph == read(host/'graph-sanitized.log')
    assert entry == read(host/'entry-sanitized.log')
    assert graph['output_coordinates'] == 320*2048 and graph['native_tiles'] == 320
    assert graph['refusals'] == 59 and entry['pre_enqueue_refusals'] == 164
    composed = read(host/'composition.log')
    reader = read(host/'reader-controls.log')
    assert composed['negative_controls'] == 24
    assert reader['full_CPU_reader_array_pairs'] == 120
    assert reader['FP64_witnesses'] == 216 and reader['deliberate_array_faults'] == 36
    assert reader['invalid_graph_or_protocol_controls'] == 105
    assert composed['logical_requests']['saved'] == 83886080
    assert composed['barriers_per_CTA'] == dict(native=81, paired=161, last_single_panel=81)
    assert sha(host/'hc-down-panel-pair-body.inc') == composed['composition']['candidate_sha256']

    scope = E/'r843-indexer-word-model256k'
    plan = read(scope/'window-plan.json')
    for name, digest in plan['staged_sha256'].items():
        assert sha(ROOT/plan['local_inputs'][name]) == digest
    for name, digest in read(scope/'completion-checks.json')['source_sha256'].items():
        assert sha(scope/name) == digest
    snapshot = sorted(scope.glob('status-*.json'))[-1]
    observed = read(snapshot)
    live = json.loads(observed['stdout'])
    assert observed['actual_exit_code'] == 0 and live['keeper_live'] and not live['released']
    assert observed['plan_sha256'] == sha(scope/'window-plan.json')
    now = datetime.now(timezone.utc)
    assert 0 <= (now-datetime.fromisoformat(live['at'])).total_seconds() < 600
    assert live['admission']['supervisor_pid'] == 724666
    assert live['admission']['supervisor_start_ticks'] == 141546978

    report = D/'HC-DOWN-PANEL-PAIR-PREPARATION-R845.md'
    preparation = dict(
        schema='lie.hc-down-panel-pair-preparation.v1', passed=True,
        status='PRIVATE_IMPLEMENTATION_CPU_QUALIFIED_GPU_PENDING', CPU_only=True,
        source_inputs_sha256=read(host/'inputs.json'),
        source_composition=composed['composition'], logical_requests=composed['logical_requests'],
        source_barriers_per_CTA=composed['barriers_per_CTA'],
        final_actual_commands=19, actual_host_binaries=4,
        C17_graph_and_coverage=graph, CXX20_actual_entry_recorder=entry,
        CPU_array_reader=reader, source_negative_controls=24,
        thermal_result_sha256=sha(H/'host-final-thermal/result.json'),
        host_result_sha256=sha(host/'result.json'),
        sampled_peak_C=max(thermal['peak_c'].values()),
        GPU_compiled=False, GPU_launched=False, GPU_numeric_parity_qualified=False,
        compiled_resources_verified=False, model_selected=False,
        performance_measured=False, quality_assessed=False,
        native_model_source_changed=False, normal_default_changed=False,
        R843_frozen_inputs_and_controller_unchanged=True,
        R843_observation=dict(path=str(snapshot.relative_to(ROOT)), sha256=sha(snapshot),
                             at=live['at'], keeper_live=True, released=False),
        report_sha256=sha(report), future_grant=False)
    with (H/'preparation.json').open('x') as stream:
        json.dump(preparation, stream, indent=2)
        stream.write('\n')

    path = E/'CURRENT.json'
    current = read(path)
    previous_sha = sha(path)
    preserved_keys = ['selected','selected_build','selected_normal_build','selected_artifacts',
                      'latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope',
                      'latest_release','latest_actual_release','latest_actual_model_result',
                      'latest_current_phase_attribution']
    preserved = {key:current.get(key) for key in preserved_keys}
    fields = ['latest_completed_block','latest_local_qualifier_preparation','current_work',
              'next_action','updated_at','current_goal_turn_classification',
              'active_runtime','runtime','active_window','active_gpu_window',
              'latest_remote_window','latest_window']
    with (H/'before-current-fields.json').open('x') as stream:
        json.dump({key:current.get(key) for key in fields}, stream, indent=2)
        stream.write('\n')
    record = dict(record=str((H/'preparation.json').relative_to(ROOT)),
                  sha256=sha(H/'preparation.json'), status=preparation['status'], CPU_only=True,
                  GPU_compiled=False, performance_measured=False, normal_default_changed=False)
    current['latest_completed_block'] = record
    current['latest_local_qualifier_preparation'] = record
    current['current_work'] = 'R843 live canonical model ABBA; R845 paired-feature HC private implementation and CPU controls complete'
    current['next_action'] = ('Complete and collect the same R843. After its actual strong/release/external retirement, '
        'freeze a fresh masked HC panel build and full static/resource audit; no new GPU stage before then.')
    current['current_goal_turn_classification'] = 'progress: implemented private HC numerical/entry/graph/reader path and executed19CPU controls;R843 verified live'
    current['updated_at'] = now.isoformat()
    active = dict(current['active_gpu_window'])
    active.update(observed_at=live['at'], observation_sha256=sha(snapshot),
                  case_exits=live['case_exits'], KFD=live['KFD'])
    for key in ['active_runtime','runtime','active_window','active_gpu_window','latest_remote_window','latest_window']:
        current[key] = active
    assert preserved == {key:current.get(key) for key in preserved_keys}
    path.write_text(json.dumps(current, indent=2)+'\n')
    note = ('\n## R845 — private paired-panel HC source and actual CPU qualification\n\n'
        'Paired-feature HC-down now has a concrete native-body composition,real borrowed4pointer entry,C17span/grid '
        'owner and full original-array/graph/timing qualifier recipe. Final19actual CPUcommands/four C17-C++20 '
        'normal+ASan/UBSan/LSan binaries pass;all655360output coordinates,24source negatives,59graph+164entry '
        'refusals per mode,and the real reader120array pairs/216FP64/36array defects/105protocol controls verify. '
        'Peak91.625C<98C. HIP compilation/resources/GPUarrays/timing/model selection remain pending;normalR757 '
        'unchanged. R843 same keeper verified live with two warmups/control-a exit0;frozen inputs/controller unchanged. '
        'No new remote scope,default promotion or future grant. Report:`docs/benchmarks/models/qwen3.8-flash-next/'
        'strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PANEL-PAIR-PREPARATION-R845.md`.\n')
    for target in [ROOT/'docs/PROGRESS.md', D/'LATEST-EXPERIMENT-TESTS.md']:
        with target.open('a') as stream:
            stream.write(note)
    result = dict(passed=True, CPU_only=True, GPU_started=False,
        preparation_sha256=sha(H/'preparation.json'), source_sha256=sha(Path(__file__)),
        report_sha256=sha(report), previous_CURRENT_sha256=previous_sha,
        updated_CURRENT_sha256=sha(path), selected_rates_and_actual_release_preserved=True,
        R843_inputs_and_controller_unchanged=True, future_grant=False)
    with (H/'publication-verification.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
