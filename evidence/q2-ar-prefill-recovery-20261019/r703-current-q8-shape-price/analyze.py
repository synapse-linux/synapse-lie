# SPDX-License-Identifier: MIT
"""Price reached Q8 shapes from a closed trace and its existing C17 catalog."""
import collections
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
Q = E / 'r701-ssm-group8-model8k'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert read(Q / 'verification.json')['passed']
assert read(Q / 'verification.json')['external_passed']
assert read(Q / 'publication-verification.json')['passed']
assert read(Q / 'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
plan = read(Q / 'window-plan.json')
root = Q / plan['label']
strong = read(root / 'strong-closure.json')
assert sha(root / 'independent-review.json') == strong['artifact_hashes']['independent-review.json']
review = read(root / 'independent-review.json')
assert review['passed'] and review['excluded_samples'] == 0
intake = read(Q / 'intake.json')
assert intake['passed'] and intake['unclassified_ns'] == 0
prior = read(E / 'r666-current-q8-decode-intake/intake.json')
assert all(sha(R / path) == digest for path, digest in prior['source_sha256'].items())
assert read(Q / 'build-receipt.json')['all38_GPU_images_and_same_fatbin_exact']

shapes = []
geometries = []
groups = []
sources = {}
generic_name = next(x['name'] for x in intake['kernels'] if
    x['arm'] == 'OFF' and x['phase'] == 'decode' and
    x['short_name'] == 'mul_mat_vec_q8' and '<1, false,' in x['name'])
for profile in review['profiles']:
    arm = 'ON' if profile['candidate'] else 'OFF'
    stem = '1-profile-candidate-8192' if profile['candidate'] else '0-profile-control-8192'
    raw_path = root / (stem + '.jsonl')
    assert sha(raw_path) == strong['artifact_hashes'][raw_path.name]
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    assert raw[-1] == dict(event='complete', exit_code=0)
    assert sum(x.get('event') == 'kernel_dispatch' for x in raw) == 1
    catalog = next(x['kernel_plan'] for x in raw if x['event'] == 'kernel_dispatch')
    assert catalog['supported'] and catalog['host_dispatch_observed']
    assert not catalog['launch_verified'], 'Host catalog alone is not a GPU trace'
    entries = [x for x in catalog['entries'] if x['phase'] == 'decode' and
               x['storage_type'] == 8 and x['dispatch_count']]
    routes = {4: 'generic', 256: 'planar-vocabulary', 1024: 'K2560-cooperative'}
    for entry in entries:
        route = routes[int(entry['observed_route_mask'], 16)]
        m, k, count = entry['m'], entry['k'], entry['dispatch_count']
        assert m > 0 and k > 0 and k % 32 == 0 and entry['experts'] == 1
        blocks = k // 32
        shapes.append(dict(arm=arm, role=entry['name'], route=route,
            M=m, K=k, calls=count, original_Q8_0_weight_bytes_per_call=m*blocks*34,
            original_Q8_0_weight_bytes_all_calls=m*blocks*34*count,
            input_used_Q8_1_bytes_per_call=blocks*36,
            input_allocation_Q8_1_bytes_per_call=((k+511)//512)*16*36,
            output_F32_bytes_per_call=m*4))
    trace = root / profile['path']
    assert sha(trace) == profile['sha256'] == strong['artifact_hashes'][profile['path']]
    rows = sorted(csv.DictReader(trace.open()), key=lambda x: int(x['Start_Timestamp']))
    decoded = []
    chunks = steps = 0
    for row in rows:
        if '::EmbedKernel(' in row['Kernel_Name']:
            n = int(row['Grid_Size_X']) // 256
            assert int(row['Grid_Size_X']) % 256 == 0 and n in (1, 2048)
            if n == 2048:
                assert not steps
                chunks += 1
            else:
                steps += 1
        if steps:
            decoded.append(row)
    assert chunks == 4 and steps == 1
    selected = [x for x in intake['kernels'] if x['arm'] == arm and x['phase'] == 'decode']
    for route, short in [('generic', 'mul_mat_vec_q8'),
                         ('K2560-cooperative', 'mul_mat_vec_q8_k_cooperative'),
                         ('planar-vocabulary', 'Q8PlanarVocabularyKernel')]:
        kernel = next(x for x in selected if x['short_name'] == short and
                      (route != 'generic' or x['name'] == generic_name))
        events = [x for x in decoded if x['Kernel_Name'] == kernel['name']]
        elapsed_ns = sum(int(x['End_Timestamp'])-int(x['Start_Timestamp']) for x in events)
        assert len(events) == kernel['calls']
        assert abs(elapsed_ns/1e6 - kernel['ms_per_unit']) < 1e-10
        catalog_rows = [x for x in shapes if x['arm'] == arm and x['route'] == route]
        expected = collections.Counter()
        for x in catalog_rows:
            expected[x['M']] += x['calls']
        actual = collections.Counter()
        durations = collections.Counter()
        threads = 64 if route == 'K2560-cooperative' else 32
        for row in events:
            assert (int(row['Workgroup_Size_X']), int(row['Workgroup_Size_Y']),
                    int(row['Workgroup_Size_Z'])) == (threads, 1, 1)
            assert int(row['Grid_Size_X']) % threads == 0
            assert int(row['Grid_Size_Y']) == int(row['Grid_Size_Z']) == 1
            m = int(row['Grid_Size_X']) // threads
            actual[m] += 1
            durations[m] += int(row['End_Timestamp'])-int(row['Start_Timestamp'])
        assert actual == expected
        logical = sum(x['original_Q8_0_weight_bytes_all_calls'] for x in catalog_rows)
        groups.append(dict(arm=arm, route=route, calls=len(events), elapsed_ns=elapsed_ns,
            source_logical_weight_bytes=logical,
            source_weight_bytes_per_kernel_interval_GB_s=logical/elapsed_ns,
            physical_DRAM_counter=False, hardware_ceiling_measured=False))
        for m, count in sorted(actual.items()):
            ks = sorted({x['K'] for x in catalog_rows if x['M'] == m})
            geometries.append(dict(arm=arm, route=route, M=m, calls=count,
                K_values=ks, elapsed_ns=durations[m], per_K_time_resolved=len(ks) == 1))
    sources[str(raw_path.relative_to(R))] = sha(raw_path)
    sources[str(trace.relative_to(R))] = sha(trace)

comparable = lambda arm: [{k:v for k,v in x.items() if k != 'arm'} for x in shapes if x['arm'] == arm]
assert comparable('OFF') == comparable('ON')
generic = [x for x in shapes if x['arm'] == 'OFF' and x['route'] == 'generic']
assert sum(x['calls'] for x in generic) == 122
assert sum(x['calls'] for x in generic if x['K'] == 6144) == 48
weight_bytes = sum(x['original_Q8_0_weight_bytes_all_calls'] for x in generic)
assert weight_bytes == 941424640
focus_bytes = sum(x['original_Q8_0_weight_bytes_all_calls'] for x in generic if x['K'] == 6144)
assert focus_bytes == 802160640
source_paths = ['kernels/hip/qwen_flash/vector.hip',
    'kernels/hip/qwen_flash/q8_k_cooperative_body.inc',
    'kernels/hip/qwen_flash/q8_planar.hip', 'kernels/hip/qwen_flash/q8_native_math.hpp',
    'kernels/hip/quantized_formats.hpp', 'src/models/qwen_vector.c',
    'src/models/qwen_kernel_plan.c', 'src/models/qwen_q8_planar.c',
    'include/lie/qwen_matrix.h', 'adapters/gufo_matrix_observer.hpp',
    'adapters/gufo-state/matrix-plan-edits.json']
sources.update({p:sha(R/p) for p in source_paths})
out = dict(passed=True, CPU_only=True, GPU_used=False, new_model_requests=0,
    source_run=plan['label'], source_plan_sha256=sha(Q/'window-plan.json'),
    source_review_sha256=sha(root/'independent-review.json'),
    original_R701_review_replay_retirement_verified=True, sources_sha256=sources,
    diagnostic_decode_steps=1, static_catalog_not_mistaken_for_GPU_launch=True,
    shapes=shapes, groups=groups, trace_geometry_groups=geometries,
    generic_K6144_weight_share_percent=focus_bytes/weight_bytes*100,
    generic_K6144_fused_with_other_K_in_M2560_timing=True,
    physical_bandwidth_bound_verdict='UNVERIFIED',
    paired_gate_and_small_non_Q8_family_time_not_priced=True,
    next_hypothesis='Preserve the original Q8 dot/scale/F32 update and butterfly; evaluate a separate fixed K6144 ordinary-AR specialization rather than repeating the K2560 transport axis',
    candidate_implemented=False, performance_assessed=False,
    normal_R654_unchanged=True, MTP_paused=True, R702_not_restarted=True,
    future_grant=False)
H.mkdir(parents=True, exist_ok=True)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
with (H/'shapes.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(shapes[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(shapes)
print(json.dumps(dict(passed=True, CPU_only=True, actual_shape_rows=len(shapes),
    generic_calls=122, generic_weight_bytes=weight_bytes,
    generic_K6144_weight_share_percent=focus_bytes/weight_bytes*100,
    per_K_latency_not_proven=True, new_GPU_work=False)))
