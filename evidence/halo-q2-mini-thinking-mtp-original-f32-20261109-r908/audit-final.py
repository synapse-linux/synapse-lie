# SPDX-License-Identifier: MIT
"""Audit the closed original Mini without exporting private task payloads."""
import ast
import hashlib
import json
from pathlib import Path
import statistics

H = Path(__file__).resolve().parent
R = H.parents[1]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    plan = read(H / 'window-plan.json')
    root = H / plan['label']
    verified = read(H / 'collection-verification.json')
    summary = read(H / 'task-summary.json')
    comparison = read(H / 'original-F32-quality-comparison.json')
    controls = read(H / 'quality-report-controls.json')
    thermal = read(H / 'final-quality-comparison-thermal/result.json')
    strong = read(root / 'strong-closure.json')
    release = read(root / 'release.json')
    external = read(root / 'external-check.json')
    build = read(H / 'normal-build-binding.json')
    assert verified['passed'] and verified['inventory_verified'] and verified['external_passed']
    assert verified['artifact_hashes_verified'] == 795
    assert verified['original_operational_passed'] and verified['original_review_passed']
    assert not verified['original_all_tasks_passed'] and verified['original_reward_one'] == 18
    assert sha(H / 'window-plan.json') == sha(root / 'plan.json') == verified['plan_sha256']
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256'] == external['release_sha256']
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == plan['label']
    assert tail['receipt_sha256'] == verified['release_sha256']
    assert tail['strong_closure_sha256'] == verified['strong_sha256'] and not tail['future_grant']
    assert strong['passed'] and release['passed'] and external['passed']
    assert strong['independent_review_exit_code'] == 0
    assert read(root / 'external-check-exit.json')['actual_exit_code'] == 0
    for scans in (strong['scans'], external['scans']):
        assert len(scans) == 2
        for scan in scans:
            assert scan['kfd'] == [] and scan.get('owned_pids', []) == []
            assert scan['groups'] and not any(scan['groups'].values())
    assert strong['container_closure']['owned_containers_remaining'] == []
    assert strong['container_closure']['query_actual_exit_code'] == 0
    assert external['owned_containers_remaining'] == [] and external['container_query_exit'] == 0
    assert external['model_metadata_unchanged']
    assert plan['leases'] == plan['ports'] == [] and external['ports_free'] == {}
    assert strong['lease_policy'] == release['lease_policy'] == 'owner-waived-five-fds'
    assert not strong['future_grant'] and not release['future_grant']
    assert [row['actual_exit_code'] for row in strong['commands']] == [0]
    exits = {}
    for name in ('launch', 'collect', 'summary'):
        exits[name] = read(H / ('automatic-' + name + '-exit.json'))['actual_exit_code']
    assert list(exits.values()) == [0, 0, 0]
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert max(thermal['peak_c'].values()) < 98
    assert controls['passed'] and controls['actual_reference_tasks'] == 19
    reporter_sha = sha(H / 'compare-quality.py')
    assert reporter_sha == controls['source_sha256'] == comparison['reporter_source_sha256']
    for name, digest in comparison['method_source_sha256'].items():
        assert sha(R / 'tools/qualification' / name) == controls['method_source_sha256'][name] == digest
    current = comparison['source_receipts']['current']
    assert current['plan_sha256'] == verified['plan_sha256']
    assert current['strong_sha256'] == verified['strong_sha256']
    assert current['release_sha256'] == verified['release_sha256']
    assert current['server_sha256'] == plan['server_sha256'] == build['server_sha256']
    assert current['server_sha256'] == strong['artifact_hashes']['synapse-lie-server']
    assert build['original_F32_loader'] and build['existing_39_numerical_images_exact']
    assert not build['new_tiled_kernel_selected']
    assert summary['complete'] and summary['requested'] == summary['completed'] == 19
    assert summary['reward_one'] == 18 and summary['exceptions'] == 0
    assert not summary['all_tasks_passed'] and summary['missing_or_unfinished'] == []
    assert not summary['harness_changed'] and summary['thinking'] == 'on' and summary['MTP'] == 'embedded'
    tasks = []
    for job, item, replay in zip(plan['evaluation']['jobs'], summary['tasks'], comparison['current_tasks'], strict=True):
        assert job['task'] == item['task'] == replay['task']
        assert item['passed'] is replay['passed']
        assert item['original_receipt_sha256'] == replay['native_receipt_sha256']
        assert item['actual_runner_exit_code'] == 0 and item['exception'] is None
        for phase, key in (('prefill', 'PP_tps'), ('decode', 'TG_tps')):
            delta = item['phase_deltas'][phase]
            assert delta['tokens'] * 1e9 / delta['duration_ns'] == item[key] == replay[key]
        tasks.append(dict(task=item['task'], passed=item['passed'], rewards=item['rewards'],
            original_wall_seconds=item['task_wall_seconds'], actual_runner_exit_code=item['actual_runner_exit_code'],
            phase_rates=dict(prefill=item['PP_tps'], decode=item['TG_tps']),
            MTP={key: item['MTP'][key] for key in ('mtp_drafted_tokens', 'mtp_accepted_tokens')},
            reasoning_tokens=item['reasoning_tokens'], exception_type=None,
            native_receipt_sha256=item['original_receipt_sha256']))
    failed = [row for row in tasks if not row['passed']]
    assert len(failed) == 1 and failed[0]['task'] == 'mteb-retrieve'
    job = plan['evaluation']['jobs'][-1]
    folder = root / 'q2/benchmark/jobs' / job['job_name']
    files = list(folder.glob('*__*/verifier/ctrf.json'))
    assert len(files) == 1
    ctrf_path = files[0]
    ctrf = read(ctrf_path)['results']
    assert ctrf['summary']['tests'] == 2 and ctrf['summary']['passed'] == ctrf['summary']['failed'] == 1
    checks = {row['name']: row for row in ctrf['tests']}
    assert checks['test_outputs.py::test_result_exists']['status'] == 'passed'
    failure = checks['test_outputs.py::test_data_matches']
    assert failure['status'] == 'failed'
    lines = [line.strip().removeprefix('>').strip() for line in failure['trace'].splitlines()
             if line.lstrip().startswith('>') and 'assert ' in line]
    assert len(lines) == 1
    predicate = ast.parse(lines[0]).body[0].test
    assert isinstance(predicate, ast.Compare) and len(predicate.ops) == 1 and isinstance(predicate.ops[0], ast.Eq)
    assert isinstance(predicate.left, ast.Call) and isinstance(predicate.left.func, ast.Attribute)
    assert predicate.left.func.attr == 'strip'
    assert isinstance(predicate.comparators[0], ast.Name) and predicate.comparators[0].id == 'expected'
    assert sha(ctrf_path) == strong['artifact_hashes'][ctrf_path.relative_to(root).as_posix()]
    totals = comparison['totals']
    assert totals['reference']['completed'] == totals['original_F32']['completed'] == 19
    assert totals['reference']['reward_one'] == totals['original_F32']['reward_one'] == 18
    assert totals['original_F32']['counters']['scheduler']['failed'] == 0
    assert totals['original_F32']['counters']['scheduler']['output_validation_errors'] == 0
    shared = [row for row in comparison['tasks'] if row['reference_passed'] and row['original_F32_passed']]
    ratios = [row['original_F32_seconds'] / row['reference_seconds'] for row in shared]
    phase_totals = {}
    for phase in ('prefill', 'decode'):
        tokens = sum(row['phase_deltas'][phase]['tokens'] for row in summary['tasks'])
        duration = sum(row['phase_deltas'][phase]['duration_ns'] for row in summary['tasks'])
        phase_totals[phase] = dict(tokens=tokens, duration_ns=duration, weighted_tokens_per_second=tokens * 1e9 / duration)
    report = D / 'MINI-ORIGINAL-F32-R908.md'
    text = report.read_text()
    assert '19 tasks completed: 18 PASS, 1 FAIL, zero native exceptions' in text
    for row in tasks:
        result = 'PASS, reward1, no exception' if row['passed'] else 'FAIL, reward0, no exception'
        expected = f"| {row['task']} | {result} | {row['original_wall_seconds']:.6f} | {row['phase_rates']['prefill']:.6f} | {row['phase_rates']['decode']:.6f} |"
        assert expected in text, row['task']
    assert len([line for line in text.splitlines() if 'reward1, no exception |' in line or 'reward0, no exception |' in line]) == 19
    for digest in (verified['strong_sha256'], verified['release_sha256'], sha(root / 'external-check.json')):
        assert digest in text
    assert '19/19tasks completed,18PASS/1FAIL,zero native exceptions' in (R / 'README.md').read_text()
    documents = [R / 'README.md', R / 'docs/PROGRESS.md', report, D / 'ORIGINAL-F32-FINAL-R907.md']
    out = dict(schema='lie.original-mini-final-verification.v1', plan_sha256=verified['plan_sha256'],
        selected_server_sha256=current['server_sha256'], original_F32_loader=True, tiled_candidate_selected=False,
        requested=19, completed=19, native_task_coverage_complete=True, reward_one=18, native_failed_tasks=['mteb-retrieve'],
        exceptions=0, all_tasks_passed=False, result='completed-with-one-native-verifier-failure',
        original_harness_unchanged=True, task_retried=False, thinking='on', MTP='embedded', tasks=tasks,
        failed_native_check=dict(task='mteb-retrieve', passed_checks=1, failed_checks=1,
            name='test_outputs.py::test_data_matches', classification='trimmed-text-equality-mismatch',
            result_existence_check_passed=True, ctrf_sha256=sha(ctrf_path),
            assertion_trace_sha256=hashlib.sha256(failure['trace'].encode()).hexdigest(),
            assertion_message_sha256=hashlib.sha256(failure['message'].encode()).hexdigest(),
            numerical_or_MTP_cause_proven=False),
        comparison_totals=totals, native_verdict_changes=[row for row in comparison['tasks'] if row['reference_passed'] != row['original_F32_passed']],
        common_pass_wall_comparison=dict(tasks=len(shared), faster=sum(value < 1 for value in ratios), slower=sum(value > 1 for value in ratios), median_current_reference_ratio=statistics.median(ratios)),
        scored_task_phase_aggregates=phase_totals,
        MTP_totals={key: sum(row['MTP'][key] for row in tasks) for key in ('mtp_drafted_tokens', 'mtp_accepted_tokens')},
        collection_artifacts_verified=verified['artifact_hashes_verified'], strong_bound_artifacts=len(strong['artifact_hashes']),
        actual_exit_codes=dict(**exits, independent_review=strong['independent_review_exit_code'], final_comparison=thermal['child_exit_code'], external_check=0),
        scope_closed_and_externally_retired=True, strong_scans=2, external_scans=2, owned_containers_remaining=0,
        model_metadata_unchanged=True, registry_release_bound=True, lease_policy=strong['lease_policy'],
        locks_acquired_or_released=False, port_probes_claimed=False,
        source_receipts=dict(strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            external_sha256=sha(root / 'external-check.json'), summary_sha256=sha(H / 'task-summary.json'),
            collection_verification_sha256=sha(H / 'collection-verification.json'),
            comparison_sha256=sha(H / 'original-F32-quality-comparison.json'), comparison_reporter_sha256=reporter_sha,
            comparison_controls_sha256=sha(H / 'quality-report-controls.json'),
            comparison_thermal_sha256=sha(H / 'final-quality-comparison-thermal/result.json')),
        document_sha256={path.relative_to(R).as_posix(): sha(path) for path in documents},
        initial_auxiliary_metadata_reader_failure=dict(actual_exit_code=1, error_type='SyntaxError',
            retained_record_sha256=sha(H / 'final-analysis-first-reader-exit.json'), corrected_inspection_exit_code=0,
            qualified_comparison_reader_changed=False, Mini_or_model_rerun=False),
        private_payload_or_raw_token_or_job_IDs_exported=False,
        semantic_loops_excluded=False, statistical_or_causal_quality_gain_proven=False,
        fixed_PP2048_performance_comparison=False, new_GPU_work=False, future_grant=False)
    target = H / 'final-verification.json'
    if target.exists():
        assert read(target) == out
    else:
        with target.open('x') as stream:
            json.dump(out, stream, indent=2, allow_nan=False)
            stream.write('\n')
    print(json.dumps(dict(completed=out['completed'], reward_one=out['reward_one'], failed_tasks=out['native_failed_tasks'],
        exceptions=out['exceptions'], collection_hashes=out['collection_artifacts_verified'],
        externally_retired=out['scope_closed_and_externally_retired'], new_GPU_work=False, future_grant=False)))


if __name__ == '__main__':
    main()
