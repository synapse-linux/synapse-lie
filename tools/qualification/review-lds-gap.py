# SPDX-License-Identifier: MIT
"""Full-output and counter persistence review; no inference throughput claim."""
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

H = Path(__file__).resolve().parent
reader_path = H / 'review-lds-resource.py'
if not reader_path.exists():
    reader_path = H / 'counter-reader.py'
spec = importlib.util.spec_from_file_location('lds_reader', reader_path)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
require = reader.require
CASES = ('pmc-contiguous', 'gap-contiguous', 'pmc-conflict', 'gap-conflict')


def persistence(profiles):
    """Keep collection success separate from counter and gap qualification."""
    require(set(profiles) == set(CASES), 'Incomplete persistence controls')
    results = {}
    for case, p in profiles.items():
        values = p['values']
        ratios = values['LDSBankConflict']
        require(all(len(values[k]) == 10 for k in
                    ('LDSBankConflict', 'SQ_WAVES_sum', 'SQC_LDS_IDX_ACTIVE',
                     'SQC_LDS_BANK_CONFLICT')) and
                len(p['active_nonzero_instances']) == 10 and
                len(p['single_identical_slot']) == 10, 'Incomplete repetitions')
        arithmetic = all(a > 0 and math.isclose(r, 100*c/a, abs_tol=1e-6, rel_tol=1e-6)
                         for a, c, r in zip(values['SQC_LDS_IDX_ACTIVE'],
                                            values['SQC_LDS_BANK_CONFLICT'], ratios))
        waves = all(x == 512 for x in values['SQ_WAVES_sum'])
        distributed = all(x == 20 for x in p['active_nonzero_instances'])
        gap_ms = p['between_rep4_and_rep5_ms']
        wanted_gap = math.isfinite(gap_ms) and (gap_ms >= 200 if case.startswith('gap-')
                                               else 0 <= gap_ms < 100)
        results[case] = {'expected_wave_count': waves, 'raw_derived_agreement': arithmetic,
                        'all_20_active_instances': distributed,
                        'host_gap_contrast_valid': wanted_gap,
                        'first5_median_ratio': statistics.median(ratios[:5]),
                        'last5_median_ratio': statistics.median(ratios[5:]),
                        'single_identical_slot_count': sum(p['single_identical_slot'])}
    baseline_separates = (results['pmc-conflict']['first5_median_ratio'] >=
                          results['pmc-contiguous']['first5_median_ratio'] + 10)
    for case, result in results.items():
        reference = results['pmc-' + case.split('-', 1)[1]]['first5_median_ratio']
        result['ratio_stable_within_1pp'] = all(
            math.isfinite(r) and abs(r - reference) <= 1
            for r in profiles[case]['values']['LDSBankConflict'])
    valid = baseline_separates and all(
        all(r[k] for k in ('expected_wave_count', 'raw_derived_agreement',
                           'all_20_active_instances', 'host_gap_contrast_valid',
                           'ratio_stable_within_1pp')) for r in results.values())
    return {'cases': results, 'baseline_patterns_separate': baseline_separates,
            'counter_persistence_qualified': valid,
            'model_bottleneck_identified': False}


def check(root, plan_sha):
    require(hashlib.sha256((root/'plan.json').read_bytes()).hexdigest() == plan_sha, 'Plan differs')
    plan = json.loads((root/'plan.json').read_text())
    require(plan['schema'] == 'synapse-lie.lds-gap-calibration.v1', 'Wrong schema')
    require(plan['cases'] == list(CASES), 'Scope differs')
    require(hashlib.sha256((root/'fixture').read_bytes()).hexdigest() == plan['fixture_binary_sha256'],
            'Binary differs')
    profiles, arrays, cache = {}, {}, {}
    for case in CASES:
        require(json.loads((root/(case+'-exit.json')).read_text())['actual_exit_code'] == 0,
                'Profiler/probe failed')
        mode = case.split('-', 1)[1]
        logs = [json.loads(x) for x in (root/(case+'.jsonl')).read_text().splitlines()
                if x.startswith('{"event":')]
        require(len(logs) == 11 and logs[0]['event'] == 'geometry', 'Incomplete probe log')
        geo = logs[0]
        expected = {'mode': mode, 'stride': reader.MODES[mode], 'threads': 16384,
                    'block_threads': 256, 'wave_size': 32, 'expected_waves': 512,
                    'repetitions': 10, 'iterations': 256, 'shared_bytes': 32768,
                    'host_gap_ms': 200 if case.startswith('gap-') else 0, 'host_gap_before_rep': 5}
        require(all(geo[k] == v for k, v in expected.items()), 'Probe geometry or gap differs')
        require([x['rep'] for x in logs[1:]] == list(range(10)) and
                all(x['event'] == 'check' and x['exact'] is True and x['mode'] == mode
                    and x['output_words'] == 16384 and x['guard_words'] == 64 for x in logs[1:]),
                'Incomplete output protocol')
        arrays[case] = reader.arrays(root/(case+'.bin'), mode, cache)
        runtime = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/fixture'
        p = reader.counter_data(root/case, root/'fixture', runtime)
        raw = json.loads(next((root/case).glob('*_results.json')).read_text())['rocprofiler-sdk-tool'][0]
        names = {x['id']['handle']: x['name'] for x in raw['counters']}
        rows = sorted(raw['callback_records']['counter_collection'],
                      key=lambda x: x['dispatch_data']['dispatch_info']['dispatch_id'])
        require([x['dispatch_data']['dispatch_info']['dispatch_id'] for x in rows] ==
                [x['dispatch_id'] for x in p['dispatches']], 'Dispatch order differs')
        active_instances, single_slots = [], []
        for row in rows:
            values = collections.defaultdict(list)
            for item in row['records']:
                values[names[item['counter_id']['handle']]].append(item['value'])
            a, c = values['SQC_LDS_IDX_ACTIVE'], values['SQC_LDS_BANK_CONFLICT']
            active_instances.append(sum(x > 0 for x in a))
            single_slots.append(active_instances[-1] == 1 and a == c)
        p['active_nonzero_instances'] = active_instances
        p['single_identical_slot'] = single_slots
        p['between_rep4_and_rep5_ms'] = (rows[5]['dispatch_data']['start_timestamp'] -
                                         rows[4]['dispatch_data']['end_timestamp']) / 1e6
        profiles[case] = p
    return {'schema': 'synapse-lie.lds-gap-review.v1', 'passed': True,
            'collection_and_full_outputs_passed': True, 'plan_sha256': plan_sha,
            'full_output_checks': arrays, 'profiles': profiles,
            'persistence_verdict': persistence(profiles), 'throughput_claim': False,
            'model_bottleneck_identified': False, 'system_settings_changed': False}


if __name__ == '__main__':
    try:
        result = check(Path(sys.argv[1]), sys.argv[2])
    except Exception as exc:
        result = {'passed': False, 'plan_sha256': sys.argv[2], 'error': repr(exc)}
    with (Path(sys.argv[1])/'independent-review.json').open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('profiles','full_output_checks')}))
    raise SystemExit(0 if result['passed'] else 1)
