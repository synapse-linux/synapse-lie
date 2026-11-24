# SPDX-License-Identifier: MIT
"""Compare original OFF/ON Mini only after both actual collected campaigns."""
import argparse
import csv
import datetime
import io
import json
from pathlib import Path

import mini_combined_report as original
import mini_verifier_evidence as verifier

R = original.R
read, sha = original.read, original.sha
LABEL = 'halo-q2-mini-thinking-mtp-20261108-r895'


def same_scored_setup(off, on):
    assert on['label'] == LABEL and on['schema'] == 'synapse-lie.mini-thinking-mtp.v1'
    for key in ('server_sha256', 'server_build_proof_sha256', 'model_assets', 'boot_id',
                'benchmark_source', 'benchmark_source_manifest', 'harbor_original_sources',
                'harbor_executable_sha256'):
        assert off[key] == on[key], key
    args = list(on['server_arguments'])
    assert args.count('--thinking') == 1 and args[args.index('--thinking')+1] == 'on'
    args[args.index('--thinking')+1] = 'off'
    assert args == off['server_arguments']
    assert on['inference_profile'] == off['inference_profile'].replace('thinking-off', 'thinking-on')
    a, b = off['evaluation'], on['evaluation']
    assert b['selected_tasks'] == a['selected_tasks'] and len(b['jobs']) == 19
    assert [row['task'] for row in b['jobs']] == a['selected_tasks']
    for key in ('agent_timeout_seconds', 'attempts', 'concurrency', 'harness',
                'harness_history_policy_note', 'harness_interleaved_thinking',
                'max_output_tokens_server_cap', 'server_default_reasoning_budget',
                'stop_at_first_failure', 'whole_window_seconds'):
        assert a[key] == b[key], key
    assert on['lease_policy'] == 'owner-waived-five-fds' and on['leases'] == on['ports'] == []
    assert on['future_grant'] is False


def prepared_on(directory, reference):
    directory = Path(directory)
    root = directory / LABEL
    needed = ['window-plan.json', 'window-plan.sha256', 'collection-verification.json',
              'automatic-result.json', 'task-summary.json', 'host-controls.json']
    terminal = ['plan.json', 'admission.json', 'independent-review.json', 'strong-closure.json',
                'release.json', 'external-check.json', 'external-check-exit.json', 'external-check.stderr']
    if not all((directory/n).is_file() for n in needed) or not all((root/n).is_file() for n in terminal):
        raise original.retirement.NotReady('Thinking ON original Mini collection is not complete')
    digest = sha(directory/'window-plan.json')
    assert digest == (directory/'window-plan.sha256').read_text().strip() == sha(root/'plan.json')
    plan, verified, driver, summary, controls = [read(directory/n) for n in
        ('window-plan.json', 'collection-verification.json', 'automatic-result.json', 'task-summary.json', 'host-controls.json')]
    same_scored_setup(reference, plan)
    assert controls['passed'] is True and controls['GPU_used'] is False
    assert sha(directory/'host-controls.json') == plan['local_validation']['host-controls.json']
    assert sha(directory/'make-summary.py') == controls['source_sha256']['make-summary.py']
    assert sha(directory/'trial_result.py') == plan['staged_sha256']['trial_result.py']
    strong, release, admission, external, review = [read(root/n) for n in
        ('strong-closure.json', 'release.json', 'admission.json', 'external-check.json', 'independent-review.json')]
    assert all(row['plan_sha256'] == digest for row in (strong, release, admission, review, verified, driver, summary))
    assert strong['label'] == release['label'] == LABEL
    assert all(row['passed'] is True for row in (strong, release, external, review, verified))
    assert verified['inventory_verified'] is verified['external_passed'] is True
    assert verified['original_operational_passed'] is verified['original_review_passed'] is True
    assert verified['strong_sha256'] == sha(root/'strong-closure.json') == release['strong_closure_sha256']
    assert verified['release_sha256'] == sha(root/'release.json') == external['release_sha256']
    assert strong['future_grant'] is release['future_grant'] is driver['future_grant'] is False
    assert type(strong['independent_review_exit_code']) is int and strong['independent_review_exit_code'] == 0
    assert [r['name'] for r in strong['commands']] == ['original-mini-core19']
    assert type(strong['commands'][0]['actual_exit_code']) is int and strong['commands'][0]['actual_exit_code'] == 0
    assert type(driver['actual_exit_code']) is int and driver['actual_exit_code'] == 0
    assert driver['requested'] == driver['completed'] == 19
    assert review['complete'] is True and review['attempted'] == review['requested'] == 19
    assert type(read(root/'external-check-exit.json')['actual_exit_code']) is int
    assert read(root/'external-check-exit.json')['actual_exit_code'] == 0
    assert strong['container_closure']['owned_containers_remaining'] == []
    assert strong['container_closure']['query_actual_exit_code'] == external['container_query_exit'] == 0
    assert external['owned_containers_remaining'] == [] and external['ports_free'] == {}
    assert external['model_metadata_unchanged'] is True
    assert admission['lease_policy'] == release['lease_policy'] == plan['lease_policy']
    assert admission['masked_preflights_exit'] == [0, 0]
    assert all(type(value) is int for value in admission['masked_preflights_exit'])
    assert all(type(admission[k]) is int and admission[k] > 0 for k in ('supervisor_pid', 'supervisor_start_ticks'))
    assert strong['owned_identities']
    for identity in strong['owned_identities']:
        assert all(type(identity[k]) is int and identity[k] > 0 for k in ('pid', 'start_ticks', 'process_group'))
    groups = {str(r['process_group']) for r in strong['owned_identities']}
    for scans in (strong['scans'], external['scans']):
        assert len(scans) == 2
        for scan in scans:
            assert scan['kfd'] == scan.get('owned_pids', []) == []
            assert set(scan['groups']) == groups and all(v == [] for v in scan['groups'].values())
    tail = external['registry_tail']
    remote_root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
    assert tail['event'] == 'window_release' and tail['label'] == LABEL and tail['future_grant'] is False
    assert tail['receipt_sha256'] == verified['release_sha256']
    assert tail['strong_closure_sha256'] == verified['strong_sha256']
    assert tail['boot_id'] == plan['boot_id'] and tail['owner'] == 'synapse-lie-root'
    assert tail['receipt'] == str(remote_root/'release.json')
    expected = (set(strong['artifact_hashes'])-{'synapse-lie-server'}) | {
        'strong-closure.json', 'release.json', 'external-check.json', 'external-check-exit.json', 'external-check.stderr'}
    assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == expected
    assert verified['artifact_hashes_verified'] == len(strong['artifact_hashes']) > 0
    for name, pin in strong['artifact_hashes'].items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts and path.suffix not in ('.gguf', '.safetensors')
        file = R/plan['local_inputs'][name] if name == 'synapse-lie-server' else root/path
        assert file.is_file() and not file.is_symlink() and file.stat().st_size <= plan['collection_limits']['per_file_bytes']
        if name != 'synapse-lie-server':
            assert file.resolve().is_relative_to(root.resolve())
        assert sha(file) == pin, name
    assert plan['staged_sha256']['synapse-lie-server'] == plan['server_sha256']
    for name, pin in plan['staged_sha256'].items():
        assert strong['artifact_hashes'][name] == pin, name
    for name, pin in plan['benchmark_source_manifest']['files'].items():
        path = Path(name)
        assert not path.is_absolute() and '..' not in path.parts
        assert sha(root/'q2/benchmark'/path) == pin, name
    proof = read(root/'q2/admission-proof.json')
    assert proof['passed'] is proof['actual_MTP_drafts'] is proof['thinking_enabled'] is proof['actual_reasoning_tokens'] is True
    before_probe, after_probe, reuse_probe = [read(root/'q2'/name) for name in
        ('admission-before.json', 'admission-after.json', 'prefix-probe-3-after.json')]
    assert after_probe['scheduler']['reasoning_tokens'] > before_probe['scheduler']['reasoning_tokens']
    assert after_probe['scheduler']['executor']['mtp_drafted_tokens'] > before_probe['scheduler']['executor']['mtp_drafted_tokens']
    assert reuse_probe['throughput']['cached_tokens'] > after_probe['throughput']['cached_tokens']
    assert summary['requested'] == summary['completed'] == len(summary['tasks']) == 19
    assert summary['complete'] is summary['original_operational_passed'] is True
    assert summary['thinking'] == 'on' and summary['MTP'] == 'embedded'
    native_reader = original.load('thinking_original_native_reader', directory/'trial_result.py')
    phase_reader = original.load('thinking_original_phase_reader', directory/'make-summary.py')
    session = read(root/'q2/session.json')
    assert session['actual_exit_code'] == 0 and len(session['task_results']) == 19
    assert session['server_argv'] == [str(remote_root/'synapse-lie-server'), *plan['server_arguments']]
    rows = []
    for index, (entry, job) in enumerate(zip(summary['tasks'], plan['evaluation']['jobs'])):
        assert entry['task'] == job['task']
        native = native_reader.result(root/'q2/benchmark/jobs'/job['job_name'], job['task'])
        assert entry['original_receipt_sha256'] == native['result_sha256']
        assert entry['passed'] is native['passed'] and entry['rewards'] == native['rewards'] and entry['exception'] == native['exception_info']
        start, end = map(datetime.datetime.fromisoformat, (native['started_at'], native['finished_at']))
        assert entry['task_wall_seconds'] == (end-start).total_seconds()
        command = next(c for c in session['commands'] if c['name'] == 'runner-'+str(index+1).zfill(2))
        assert entry['actual_runner_exit_code'] == command['actual_exit_code']
        assert entry['command_wall_seconds'] == command['wall_seconds']
        before, after = [read(root/'q2'/(job['task']+'-'+suffix+'.json')) for suffix in ('before', 'after')]
        assert entry['phase_deltas'] == phase_reader.phase_deltas(before, after)
        assert session['task_results'][index]['executor_outcome'] == original.retirement.classify(before, after, native)
        reason = after['scheduler']['reasoning_tokens']-before['scheduler']['reasoning_tokens']
        assert type(reason) is int and reason >= 0 and reason == entry['reasoning_tokens']
        assert entry['MTP'] == {key:after['scheduler']['executor'][key]-before['scheduler']['executor'][key]
                               for key in ('mtp_drafted_tokens','mtp_accepted_tokens')}
        if after['scheduler']['generated_tokens'] > before['scheduler']['generated_tokens']:
            assert reason > 0
        row = original.task_row(entry, LABEL)
        row['reasoning_tokens'] = reason
        rows.append(row)
    assert sum(r['passed'] for r in rows) == summary['reward_one'] == review['reward_one']
    assert sum(r['exception_type'] is not None for r in rows) == summary['exceptions'] == review['exceptions']
    return rows, dict(plan_sha256=digest, strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
                      summary_sha256=sha(directory/'task-summary.json'))


def assemble(off, on):
    assert off['complete_original_task_coverage'] is True and off['process_scopes'] == 2
    assert off['single_continuous_19_task_run'] is False and off['first_task_retried'] is False
    assert off['original_first_operational_review_passed'] is False
    assert len(off['tasks']) == len(on) == len({r['task'] for r in on}) == 19
    assert [r['task'] for r in off['tasks']] == [r['task'] for r in on]
    rows = []
    for a, b in zip(off['tasks'], on):
        for value in (a, b):
            assert type(value['passed']) is bool
            kind = value['exception_type']
            assert kind is None or (type(kind) is str and len(kind) <= 128 and all(c.isalnum() or c in '._' for c in kind))
            assert value['passed'] is (value['reward'] == 1 and kind is None)
            original.seconds(value['task_wall_seconds'])
            original.seconds(value['command_wall_seconds'])
        assert type(b['reasoning_tokens']) is int and b['reasoning_tokens'] >= 0
        row = dict(task=a['task'], off_passed=a['passed'], on_passed=b['passed'],
            outcome='FAIL_TO_PASS' if not a['passed'] and b['passed'] else 'PASS_TO_FAIL' if a['passed'] and not b['passed'] else 'UNCHANGED',
            off_exception_type=a['exception_type'], on_exception_type=b['exception_type'],
            off_task_seconds=a['task_wall_seconds'], on_task_seconds=b['task_wall_seconds'],
            on_minus_off_task_seconds=b['task_wall_seconds']-a['task_wall_seconds'],
            off_command_seconds=a['command_wall_seconds'], on_command_seconds=b['command_wall_seconds'],
            off_reasoning_tokens=a['reasoning_tokens'], on_reasoning_tokens=b['reasoning_tokens'],
            off_MTP_drafted_tokens=a['MTP_drafted_tokens'], on_MTP_drafted_tokens=b['MTP_drafted_tokens'],
            off_MTP_accepted_tokens=a['MTP_accepted_tokens'], on_MTP_accepted_tokens=b['MTP_accepted_tokens'],
            off_receipt_sha256=a['native_receipt_sha256'],
            on_receipt_sha256=b['native_receipt_sha256'])
        for phase in ('PP', 'TG'):
            for key, value in (('off', a), ('on', b)):
                row[key+'_'+phase+'_observed_core_tps'] = value[phase+'_observed_core_tps']
                row[key+'_'+phase+'_failed_calls'] = value[phase+'_failed_calls']
        eligible = []
        infrastructure = False
        for prefix, value in (('off', a), ('on', b)):
            state = value.get('verifier_evidence', 'VERIFIER_DETAILS_UNAVAILABLE')
            valid = value.get('verifier_comparison_eligible')
            failed = value.get('verifier_infrastructure_failure_observed')
            proof = value.get('verifier_evidence_sha256')
            assert valid is None or type(valid) is bool
            assert failed is None or type(failed) is bool
            assert state in {'NATIVE_PASS','NATIVE_AGENT_OR_SERVICE_EXCEPTION','VERIFIER_BOOTSTRAP_HTTP_503',
                             'NATIVE_VERIFIER_REPORT','VERIFIER_DETAILS_UNAVAILABLE'}
            assert proof is None or (type(proof) is str and len(proof)==64 and all(c in '0123456789abcdef' for c in proof))
            if state == 'VERIFIER_DETAILS_UNAVAILABLE':
                assert valid is None and failed is None
            else:
                assert proof is not None
                if state == 'VERIFIER_BOOTSTRAP_HTTP_503':
                    assert valid is False and failed is True and not value['passed'] and value['exception_type'] is None
                elif state == 'NATIVE_AGENT_OR_SERVICE_EXCEPTION':
                    assert valid is True and type(failed) is bool and value['exception_type'] is not None
                else:
                    assert valid is True and failed is False and value['exception_type'] is None
                    assert value['passed'] is (state == 'NATIVE_PASS')
            row[prefix+'_verifier_evidence'] = state
            row[prefix+'_verifier_infrastructure_failure_observed'] = failed
            row[prefix+'_verifier_evidence_sha256'] = proof
            eligible.append(valid)
            infrastructure |= state == 'VERIFIER_BOOTSTRAP_HTTP_503'
        row['comparison_eligible_for_mode_attribution'] = all(v is True for v in eligible)
        row['comparison_qualification'] = ('VERIFIER_BOOTSTRAP_FAILURE' if infrastructure else
            'NATIVE_TASK_OUTCOMES_COMPARABLE' if row['comparison_eligible_for_mode_attribution'] else
            'VERIFIER_DETAILS_UNAVAILABLE')
        rows.append(row)
    return dict(schema='lie.original-mini-thinking-comparison.v1', original_tasks=19,
        off_process_scopes=2, on_process_scopes=1, original_first_timeout_preserved=True,
        off_reward_one=sum(r['off_passed'] for r in rows), on_reward_one=sum(r['on_passed'] for r in rows),
        fail_to_pass=sum(r['outcome']=='FAIL_TO_PASS' for r in rows), pass_to_fail=sum(r['outcome']=='PASS_TO_FAIL' for r in rows),
        mode_attribution_eligible_pairs=sum(r['comparison_eligible_for_mode_attribution'] for r in rows),
        infrastructure_confounded_pairs=sum(r['comparison_qualification']=='VERIFIER_BOOTSTRAP_FAILURE' for r in rows),
        unclassified_verifier_pairs=sum(r['comparison_qualification']=='VERIFIER_DETAILS_UNAVAILABLE' for r in rows),
        comparable_fail_to_pass=sum(r['outcome']=='FAIL_TO_PASS' and r['comparison_eligible_for_mode_attribution'] for r in rows),
        comparable_pass_to_fail=sum(r['outcome']=='PASS_TO_FAIL' and r['comparison_eligible_for_mode_attribution'] for r in rows),
        raw_verdict_changes_are_mode_quality_gains=False,
        tasks=rows, raw_text_exported=False, raw_token_ID_values_exported=False,
        paired_repetitions_or_statistical_quality_gain=False, fixed_PP2048_benchmark=False,
        quality_promoted=False, new_GPU_work=False, future_grant=False)


def publish(off_directory, on_directory):
    off_directory, on_directory = Path(off_directory), Path(on_directory)
    off = original.prepare(off_directory)
    reference = read(off_directory.parent/original.retirement.FIRST_LABEL/'window-plan.json')
    on, binding = prepared_on(on_directory, reference)
    off_plan = read(off_directory/'window-plan.json')
    assert sha(off_directory/'window-plan.json') == off['source_receipts']['continuation_plan_sha256']
    off_evidence = verifier.annotate(off_directory, off['tasks'], {
        original.retirement.FIRST_LABEL: off_plan['previous_strong_sha256'],
        original.retirement.LABEL: off['source_receipts']['final_strong_sha256']})
    on_evidence = verifier.annotate(on_directory, on, {LABEL: binding['strong_sha256']})
    report = assemble(off, on)
    report['verifier_evidence'] = dict(off=off_evidence, on=on_evidence,
        classifier_source_sha256=sha(Path(verifier.__file__)))
    report['off_source_receipts'] = off['source_receipts']
    report['on_source_receipts'] = binding
    report['reporter_source_sha256'] = sha(Path(__file__))
    outputs = [on_directory/'thinking-off-vs-on.json', on_directory/'thinking-off-vs-on.csv']
    assert not any(p.exists() for p in outputs), 'Never overwrite a completed comparison'
    data = (json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    csvfile = io.StringIO()
    writer = csv.DictWriter(csvfile,fieldnames=list(report['tasks'][0]),lineterminator='\n')
    writer.writeheader();writer.writerows(report['tasks'])
    for path, raw in zip(outputs, (data, csvfile.getvalue().encode())):
        with path.open('xb') as stream:
            stream.write(raw)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('off_directory',type=Path);parser.add_argument('on_directory',type=Path)
    args = parser.parse_args()
    assert args.off_directory.resolve() == R/'evidence'/original.retirement.LABEL
    assert args.on_directory.resolve() == R/'evidence'/LABEL
    try:
        report = publish(args.off_directory, args.on_directory)
    except original.retirement.NotReady:
        print(json.dumps(dict(state='WAITING_FOR_BOTH_ACTUAL_ORIGINAL_MINI_COLLECTIONS',comparison_published=False,new_GPU_work=False)))
        return 75
    print(json.dumps({k:report[k] for k in ('original_tasks','off_reward_one','on_reward_one','fail_to_pass','pass_to_fail',
        'mode_attribution_eligible_pairs','infrastructure_confounded_pairs','comparable_fail_to_pass','comparable_pass_to_fail')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
