# SPDX-License-Identifier: MIT
"""Independent full integer-output and CSV/JSON counter calibration review."""
import array
import collections
import csv
import decimal
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import urllib.parse

THREADS, GUARD, REPS, SENTINEL = 16384, 32, 10, 0xfedcba98
MODES = {'waves': 99, 'contiguous': 1, 'conflict': 32, 'broadcast': 0}
COUNTERS = ('SQ_WAVES_sum', 'LDSBankConflict', 'SQC_LDS_IDX_ACTIVE', 'SQC_LDS_BANK_CONFLICT')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)


def expected(mode, rep):
    salt = 0x1f2e3d4c + rep
    stride = MODES[mode]
    if mode == 'waves':
        return [mix(i ^ salt) for i in range(THREADS)]
    out = []
    for block in range(64):
        seed = salt ^ ((block * 0x9e3779b9) & 0xffffffff)
        words = [mix(i ^ seed) for i in range(8192)]
        for tid in range(256):
            base = (tid // 32) * 1024 + (tid % 32) * stride
            # Independent summation over the actual address schedule.
            total = sum(words[base + ((i + salt) % 32)] for i in range(256))
            out.append(total & 0xffffffff)
    return out


def check_array(words, want):
    require(len(words) == THREADS + 2 * GUARD, 'Incomplete full output')
    require(list(words[:GUARD]) == [SENTINEL] * GUARD and
            list(words[-GUARD:]) == [SENTINEL] * GUARD, 'Guard changed')
    require(list(words[GUARD:-GUARD]) == want, 'Complete integer output differs')


def arrays(path, mode, cache):
    raw = path.read_bytes()
    require(len(raw) == REPS * (THREADS + 2 * GUARD) * 4, 'Archive length differs')
    words = array.array('I', raw)
    if sys.byteorder != 'little':
        words.byteswap()
    for rep in range(REPS):
        key = mode, rep
        if key not in cache:
            cache[key] = expected(*key)
        start = rep * (THREADS + 2 * GUARD)
        check_array(words[start:start + THREADS + 2 * GUARD], cache[key])
    return {'full_arrays': REPS, 'output_words_per_array': THREADS,
            'guard_words_per_array': 2 * GUARD,
            'sha256': hashlib.sha256(raw).hexdigest()}


def scalar(value):
    value = float(value)
    require(math.isfinite(value) and value >= 0, 'Invalid counter value')
    return value


def counter_data(directory, fixture=None, runtime_path=None, shapes=None):
    csv_paths = list(directory.rglob('*_counter_collection.csv'))
    json_paths = list(directory.rglob('*_results.json'))
    require(len(csv_paths) == len(json_paths) == 1, 'Missing/ambiguous counter exports')
    c_values = collections.defaultdict(list)
    csv_text = {}
    csv_geometry = collections.defaultdict(set)
    allowed_kernels = {x['kernel'] for x in shapes} if shapes is not None else {'lie_resource_lds_probe'}
    for row in csv.DictReader(csv_paths[0].open()):
        require(row['Kernel_Name'] in allowed_kernels, 'Wrong profiled kernel')
        if shapes is None:
            require(int(row['Grid_Size']) == THREADS and int(row['Workgroup_Size']) == 256,
                    'Profile geometry differs')
        require(row['Counter_Name'] in COUNTERS, 'Unexpected counter')
        c_values[int(row['Dispatch_Id']), row['Counter_Name']].append(scalar(row['Counter_Value']))
        csv_text[int(row['Dispatch_Id']), row['Counter_Name']] = row['Counter_Value']
        csv_geometry[int(row['Dispatch_Id'])].add((row['Kernel_Name'], int(row['Grid_Size']), int(row['Workgroup_Size'])))
    exported = json.loads(json_paths[0].read_text())['rocprofiler-sdk-tool']
    require(len(exported) == 1, 'Expected one profiler process')
    data = exported[0]
    agents = [x for x in data['agents'] if x['name'] == 'gfx1151']
    require(len(agents) == 1 and agents[0]['wave_front_size'] == 32,
            'Profiler target differs')
    counters = {x['id']['handle']: x['name'] for x in data['counters']}
    counter_info = {x['name']: x for x in data['counters']}
    instance_counts = {}
    for name in COUNTERS:
        dims = counter_info[name]['dimensions']
        count = math.prod(x['instance_size'] for x in dims)
        require(count == (1 if name in ('SQ_WAVES_sum', 'LDSBankConflict') else 20),
                'Unexpected gfx1151 metric dimensions')
        require(len(counter_info[name]['instances']) == count, 'Missing counter instance descriptors')
        instance_counts[name] = count
    kernels = {x['kernel_id']: x for x in data['kernel_symbols']}
    j_values = collections.defaultdict(list)
    dispatch_rows = []
    for record in data['callback_records']['counter_collection']:
        info = record['dispatch_data']['dispatch_info']
        name = kernels[info['kernel_id']]['formatted_kernel_name']
        require(name in allowed_kernels, 'JSON kernel differs')
        if shapes is None:
            require(info['grid_size'] == {'x': THREADS, 'y': 1, 'z': 1} and
                    info['workgroup_size'] == {'x': 256, 'y': 1, 'z': 1}, 'JSON geometry differs')
        dispatch_rows.append({'dispatch_id': info['dispatch_id'], 'kernel': name,
                              'grid': [info['grid_size'][k] for k in ('x', 'y', 'z')],
                              'workgroup': [info['workgroup_size'][k] for k in ('x', 'y', 'z')]})
        for counter in record['records']:
            j_values[info['dispatch_id'], counters[counter['counter_id']['handle']]].append(scalar(counter['value']))
    c_values = {k: sorted(v) for k, v in c_values.items()}
    j_values = {k: sorted(v) for k, v in j_values.items()}
    require(set(c_values) == set(j_values), 'CSV/JSON counter keys disagree')
    for key, values in c_values.items():
        require(len(values) == 1 and len(j_values[key]) == instance_counts[key[1]],
                'Missing/duplicate scalar or hardware instance')
        # The installed exporter sums hardware instances into one CSV cell.
        # Respect only the precision actually serialized by that cell; retain
        # JSON instance cardinality and values instead of silently dropping them.
        printed = decimal.Decimal(csv_text[key])
        half_unit = decimal.Decimal(1).scaleb(printed.as_tuple().exponent) / 2
        require(abs(decimal.Decimal(str(sum(j_values[key]))) - printed) <= half_unit,
                'CSV/JSON aggregate counters disagree')
    dispatches = sorted({k[0] for k in c_values})
    expected_count = sum(x['count'] for x in shapes) if shapes is not None else REPS
    require(len(dispatches) == expected_count and set(c_values) ==
            {(i, c) for i in dispatches for c in COUNTERS}, 'Missing/extra dispatch/counter')
    if shapes is not None:
        wanted = collections.Counter({(x['kernel'], tuple(x['grid']), tuple(x['workgroup'])): x['count'] for x in shapes})
        actual = collections.Counter((x['kernel'], tuple(x['grid']), tuple(x['workgroup'])) for x in dispatch_rows)
        require(actual == wanted, 'Frozen selected model launch geometry/counts differ')
    for row in dispatch_rows:
        require(csv_geometry[row['dispatch_id']] == {
            (row['kernel'], math.prod(row['grid']), math.prod(row['workgroup']))},
            'CSV/JSON geometry disagrees')
    require(all(len(c_values[i, c]) == 1 for i in dispatches
                for c in ('SQ_WAVES_sum', 'LDSBankConflict')), 'Derived metric is not scalar')
    bindings = []
    if fixture is not None:
        objects = {x['code_object_id']: x for x in data['code_objects']}
        blob = fixture.read_bytes()
        for symbol in kernels.values():
            if symbol['formatted_kernel_name'] not in allowed_kernels:
                continue
            obj = objects[symbol['code_object_id']]
            uri = urllib.parse.urlparse(obj['uri'])
            parts = urllib.parse.parse_qs(uri.fragment)
            require(uri.scheme == 'file' and urllib.parse.unquote(uri.path) == runtime_path,
                    'Loaded probe module path differs')
            offset, size = int(parts['offset'][0], 0), int(parts['size'][0], 0)
            require(0 <= offset < len(blob) and 0 < size <= len(blob) - offset and
                    blob[offset:offset+4] == b'\x7fELF', 'Invalid loaded code-object span')
            if shapes is None:
                require(symbol['group_segment_size'] == 32768 and symbol['private_segment_size'] == 0,
                        'Loaded probe resources differ')
            bindings.append({'symbol': symbol['formatted_kernel_name'], 'file_offset': offset,
                             'bytes': size, 'sha256': hashlib.sha256(blob[offset:offset+size]).hexdigest(),
                             'code_object_id': symbol['code_object_id']})
        require(len(bindings) == len(allowed_kernels) and
                {x['symbol'] for x in bindings} == allowed_kernels, 'Missing/ambiguous loaded kernel binding')
    return {'values': {c: [sum(j_values[i, c]) for i in dispatches] for c in COUNTERS},
            'instance_counts': {c: [len(j_values[i, c]) for i in dispatches] for c in COUNTERS},
            'loaded_probe_bindings': bindings,
            'dispatches': sorted(dispatch_rows, key=lambda x: x['dispatch_id']),
            'csv_json_match': True, 'profiler_agent_cu_count': agents[0]['cu_count'],
            'hashes': {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in (csv_paths[0], json_paths[0])}}


def verdict(profiles):
    waves = all(v == 512 for p in profiles.values() for v in p['values']['SQ_WAVES_sum'])
    active = all(v > 0 for p in profiles.values() for v in p['values']['SQC_LDS_IDX_ACTIVE'])
    ratios = True
    for p in profiles.values():
        v = p['values']
        ratios &= all(a > 0 and math.isclose(r, 100 * c / a, rel_tol=1e-6, abs_tol=1e-6)
                      for r, c, a in zip(v['LDSBankConflict'], v['SQC_LDS_BANK_CONFLICT'], v['SQC_LDS_IDX_ACTIVE']))
    med = {name: statistics.median(p['values']['LDSBankConflict']) for name, p in profiles.items()}
    low = max(med['contiguous'], med['broadcast'])
    separates = med['conflict'] >= low + 10 and med['conflict'] >= 5 * max(low, 0.01)
    return {'wave_count_valid': waves, 'active_nonzero': active,
            'derived_raw_ratio_agrees': ratios, 'address_patterns_separated': separates,
            'median_LDSBankConflict': med,
            'LDS_counter_control_qualified': bool(waves and active and ratios and separates)}


def check(root, plan_sha):
    require(hashlib.sha256((root / 'plan.json').read_bytes()).hexdigest() == plan_sha, 'Plan SHA differs')
    plan = json.loads((root / 'plan.json').read_text())
    require(plan['schema'] == 'synapse-lie.lds-resource-calibration.v1', 'Wrong plan schema')
    cache, checks, profiles = {}, {}, {}
    fixture = root / 'fixture'
    require(hashlib.sha256(fixture.read_bytes()).hexdigest() == plan['fixture_binary_sha256'],
            'Fixture binary SHA differs')
    for case in plan['cases']:
        mode = case.split('-', 1)[1]
        receipt = json.loads((root / (case + '-exit.json')).read_text())
        require(receipt['actual_exit_code'] == 0, 'Probe/profiler exited nonzero')
        logs = [json.loads(x) for x in (root / (case + '.jsonl')).read_text().splitlines() if x.startswith('{"event":')]
        require(len(logs) == REPS + 1 and logs[0]['event'] == 'geometry', 'Incomplete log protocol')
        geo = logs[0]
        require(geo['mode'] == mode and geo['stride'] == MODES[mode] and geo['threads'] == THREADS and
                geo['block_threads'] == 256 and geo['wave_size'] == 32 and geo['expected_waves'] == 512 and
                geo['repetitions'] == REPS and geo['iterations'] == 256 and
                geo['shared_bytes'] == (0 if mode == 'waves' else 32768), 'Probe geometry differs')
        require([x['rep'] for x in logs[1:]] == list(range(REPS)) and
                all(x['event'] == 'check' and x['exact'] is True and x['mode'] == mode and
                    x['output_words'] == THREADS and x['guard_words'] == 2 * GUARD for x in logs[1:]),
                'Output check protocol differs')
        checks[case] = arrays(root / (case + '.bin'), mode, cache)
        if case.startswith('pmc-'):
            runtime = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/fixture'
            profiles[mode] = counter_data(root / case, fixture, runtime)
    require(set(profiles) == {'contiguous', 'conflict', 'broadcast'}, 'Incomplete counter controls')
    return {'schema': 'synapse-lie.lds-resource-review.v1', 'passed': True, 'plan_sha256': plan_sha,
            'full_output_checks': checks, 'profiles': profiles, 'counter_verdict': verdict(profiles),
            'timing_performance_claim': False, 'model_bottleneck_identified': False,
            'scope': 'Collection/oracle validity is separate from per-counter calibration. No model inference.'}


if __name__ == '__main__':
    root = Path(sys.argv[1])
    try:
        result = check(root, sys.argv[2])
    except Exception as exc:
        result = {'passed': False, 'plan_sha256': sys.argv[2], 'error': repr(exc)}
    with (root / 'independent-review.json').open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True); out.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('profiles', 'full_output_checks')}))
    raise SystemExit(0 if result['passed'] else 1)
