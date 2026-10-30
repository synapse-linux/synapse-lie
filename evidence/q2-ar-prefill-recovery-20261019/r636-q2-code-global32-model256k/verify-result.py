# SPDX-License-Identifier: MIT
"""Verify the final publication against streamed raw model events and receipts."""
import csv
import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def raw_events(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def check_raw_walk(events, case, depths, tokens, references, rows):
    """Keep one frontier in memory; compare exported durations and full IDs."""
    exported = {int(row['context']): row for row in rows if row['case'] == case}
    assert len(exported) == len(depths)
    inputs = jobs = points = 0
    pending_input = False
    pending_job = None
    for event in events:
        kind = event['event']
        if kind == 'input':
            assert not pending_input and pending_job is None and points < len(depths)
            context = depths[points]
            assert event['prompt_tokens'] == context
            assert event['physical_ids'] == tokens[:context]
            # core-bench hashes the int32 token buffer, not its JSON spelling.
            encoded = struct.pack(f'<{context}i', *event['physical_ids'])
            assert hashlib.sha256(encoded).hexdigest() == event['physical_ids_sha256']
            inputs += 1
            pending_input = True
        elif kind == 'job':
            assert pending_input and pending_job is None
            context = depths[points]
            assert event['prompt_tokens'] == context
            assert event['output_tokens'] == 128 and event['finish'] == 'length'
            assert event['output_ids'] == references[context]
            assert len(event['output_ids']) == 128
            assert event['prefill_tokens'] == 2048 and event['cached_tokens'] == context - 2048
            assert event['prefill_calls'] == 1 and event['decode_calls'] == 128
            assert not event['mtp_drafted_tokens'] and not event['mtp_accepted_tokens']
            pending_job = event
            jobs += 1
        elif kind == 'walk_point':
            assert pending_input and pending_job is not None
            context = depths[points]
            assert event['point'] == points and event['prompt_tokens'] == context
            assert event['prefill_tokens'] == 2048 and event['output_tokens'] == 128
            assert event['prefill_scope'] == 'core_sync_elapsed'
            row = exported[context]
            for field in ('prefill_ns', 'decode_ns'):
                assert type(event[field]) is int and event[field] > 0
                assert int(row[field]) == event[field]
                assert pending_job['checkpoint_' + field] == event[field]
            points += 1
            pending_input = False
            pending_job = None
    assert not pending_input and pending_job is None
    assert inputs == jobs == points == len(depths)
    return points


def main():
    plan = read(H / 'window-plan.json')
    result = read(H / 'result.json')
    root = H / plan['label']
    receipt_path = R / 'docs/development/validation/qwen-q2-code-global32-model256k-r636-2026-10-30.json'
    receipt = read(receipt_path)
    strong = read(root / 'strong-closure.json')
    release = read(root / 'release.json')
    replay = read(H / 'independent-exact-CPU-replay.json')
    verification = read(H / 'verification.json')
    external = read(H / 'external-check.json')
    driver = read(H / 'actual-window-driver-result.json')
    assert result['passed'] and verification['passed'] and strong['passed'] and release['passed']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    assert replay['passed'] and replay['saved_review_exactly_reproduced']
    assert replay['saved_artifact_hashes_reverified_after_replay']
    assert result['artifact_hashes_verified'] == replay['artifact_hashes_verified'] == len(strong['artifact_hashes'])
    assert result['plan_sha256'] == sha(H / 'window-plan.json')
    assert result['strong_sha256'] == verification['strong_sha256'] == sha(root / 'strong-closure.json')
    assert result['release_sha256'] == verification['release_sha256'] == external['release_sha256'] == sha(root / 'release.json')
    assert release['strong_closure_sha256'] == result['strong_sha256']
    assert strong['independent_review_exit_code'] == 0
    assert strong['commands'] == [dict(case=name, index=i, actual_exit_code=0)
                                  for i, name in enumerate(plan['cases'])]
    assert external['passed'] and len(external['scans']) == 2
    assert all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values())
               for x in external['scans'])
    for name, wanted in strong['artifact_hashes'].items():
        path = R / plan['local_inputs'][name] if name == 'qwen-bench' else root / name
        assert sha(path) == wanted, name
    for field in ('source_sha256', 'analysis_source_sha256'):
        for name, wanted in plan[field].items():
            assert sha(R / name) == wanted, name
    assert all(receipt[key] == value for key, value in result.items())
    assert receipt['raw_result_sha256'] == sha(H / 'result.json')
    assert receipt['publication_source_sha256'] == sha(H / 'publish-result.py')
    assert receipt['CPU_replay_sha256'] == sha(H / 'independent-exact-CPU-replay.json')
    assert receipt['verification_sha256'] == sha(H / 'verification.json')
    assert receipt['decision'] == read(H / 'decision.json')
    for name, wanted in receipt['performance_files_sha256'].items():
        assert sha(R / name) == wanted, name
    D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
    stem = 'Q2-CODE-GLOBAL32-MODEL256K-R636'
    sample_path = D / (stem + '-SAMPLES.csv')
    assert sha(sample_path) == sha(H / 'samples.csv')
    assert sample_path.read_bytes().count(b'\n') == 769
    with sample_path.open() as stream:
        rows = list(csv.DictReader(stream))
    spec = importlib.util.spec_from_file_location('r636_publication', H / 'publish-result.py')
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    publisher.check_metrics(result, rows)
    reference = read(H / 'reference-frontiers.json')
    assert reference['timings_reused'] is False
    assert [x['context'] for x in reference['points']] == plan['depths']
    references = {x['context']: x['native_output_ids'] for x in reference['points']}
    tokens = read(R / plan['local_inputs']['tokens.json'])
    total = 0
    for index, case in enumerate(plan['case_specs']):
        if not case['profiled']:
            path = root / (str(index) + '-' + case['name'] + '.jsonl')
            total += check_raw_walk(raw_events(path), case['name'], plan['depths'],
                                    tokens, references, rows)
    assert total == 768
    report = D / (stem + '.md')
    text = report.read_text()
    for point, order in zip(result['points'], result['context_orders']):
        ab, ba = order['PP_orders_delta_percent']
        expected = f"| {point['context']} | {point['control']['PP']:.6f} | {point['candidate']['PP']:.6f} | {point['PP_delta_percent']:+.6f}% | {ab:+.6f}% | {ba:+.6f}% | {point['control']['AR']:.6f} | {point['candidate']['AR']:.6f} | {point['AR_delta_percent']:+.6f}% |"
        assert text.splitlines().count(expected) == 1
    for target in re.findall(r'\]\(([^)]+)\)', text):
        if '://' not in target and not target.startswith('#'):
            assert (report.parent / target.split('#', 1)[0]).exists(), target
    early = read(H / 'profile-comparison-summary.json')
    for name, wanted in early['input_sha256'].items():
        assert strong['artifact_hashes'][name] == wanted, name
    current = read(H.parent / 'CURRENT.json')
    assert current['active_runtime'] is None and current['active_gpu_window'] is None
    assert not current['owned_gpu_work_remaining']
    assert current['latest_release']['release_sha256'] == result['release_sha256']
    assert current['selected_build'] == result['selected_build'] == 'build/q2-ssm-lds-layout-normal-r627'
    assert not result['normal_default_changed'] and result['MTP_paused']
    output = dict(passed=True, GPU_used=False, all768_raw_prefixes_outputs_and_times_verified=True,
                  all128_published_cells_and_order_deltas_verified=True,
                  artifact_hashes_reverified=len(strong['artifact_hashes']),
                  raw_output_tokens=total * 128, normal_default_changed=False,
                  verifier_source_sha256=sha(Path(__file__)),
                  receipt_sha256=sha(receipt_path), goal_complete=False)
    (H / 'publication-check.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
