# SPDX-License-Identifier: MIT
"""Reprice closed R842 AR8K kernels from retained original tensor descriptors.

Logical weight bytes are not DRAM transactions or a performance ceiling. No
model, hardware process, remote access, source mutation or kernel is launched.
"""
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
EXPECTED = {
    'ssm-input-stack': (16384, 36, 72),
    'attention-input-stack': (13312, 12, 36),
    'output-shared-down-ple-value': (2560, 97, 97),
    'shared-gate-up-pair': (640, 48, 96),
    'ple-key': (10240, 1, 1),
    'indexer-q': (512, 12, 12),
    'indexer-k': (128, 12, 12),
    'vocabulary': (248320, 1, 1)}
CU = 'lie::qwen_hip::vector::mul_mat_vec_q8_k_cu_mode('
GENERIC = 'void lie::qwen_hip::vector::mul_mat_vec_q8<1, false, 1, false, false, true, 1, false>('
GATED = GENERIC.replace('<1, false,', '<1, true,')
HEAD = 'lie::qwen_hip::planar::Q8PlanarVocabularyKernel('
DOWN = 'lie::qwen_hip::small::(anonymous namespace)::HcDownF16VecKernel('
UP = 'void gufo::models::qwen38_flash_next::rocm::HcScalarUpMixKernel<false>('
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())


def require(value, message):
    if not value: raise ValueError(message)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def price(tensors, grouping, decode, oracle):
    names = {t['name']: t for t in tensors}
    require(len(names) == len(tensors), 'Duplicate tensor identity')
    q8 = {n: t for n, t in names.items() if t['format'] == 'Q8_0'}
    require(len(q8) == 327 and set(grouping) == set(EXPECTED), 'Incomplete Q8 grouping')
    weights = {}; consumed = set(); matrix_names = {}
    for role, (features, calls, number) in EXPECTED.items():
        record = grouping[role]; selected = record['names']
        require(len(selected) == len(set(selected)) == number, 'Wrong tensor multiplicity')
        require(not consumed.intersection(selected), 'A tensor is priced twice')
        consumed.update(selected); total = 0
        for name in selected:
            require(name in q8, 'Missing original Q8 tensor')
            t = q8[name]; k, m = t['shape']
            require(type(k) is int and type(m) is int and k > 0 and m > 0 and k % 32 == 0,
                    'Invalid Q8 matrix dimensions')
            expected = k * m // 32 * 34
            require(all(type(t[k]) is int for k in ('type_code', 'logical_weight_bytes_per_matrix',
                        'span_bytes_including_padding')) and
                    t['type_code'] == 8 and t['logical_weight_bytes_per_matrix'] ==
                    t['span_bytes_including_padding'] == expected and
                    t['span_bpw_including_padding'] == 8.5, 'Q8 storage price disagreement')
            total += expected
        require(record['weights_bytes_per_step'] == total, 'Old grouping price disagrees')
        weights[role] = total; matrix_names[role] = selected
    require(consumed == set(q8), 'Unpriced original Q8 tensor')
    require(sum(weights.values()) == 3822796800, 'Original Q8 byte total changed')
    for role, shape in [('HC-down-weight-only', [10240, 320]),
                        ('HC-up-weight-only', [320, 10240])]:
        selected = [t for t in tensors if t['format'] == 'F16' and t['shape'] == shape]
        require(len(selected) == 97, 'Wrong original HC multiplicity')
        for t in selected:
            require(all(type(t[k]) is int for k in ('type_code', 'logical_weight_bytes_per_matrix',
                        'span_bytes_including_padding')) and
                    t['type_code'] == 1 and t['logical_weight_bytes_per_matrix'] ==
                    t['span_bytes_including_padding'] == shape[0] * shape[1] * 2 and
                    t['span_bpw_including_padding'] == 16.0, 'HC storage price disagreement')
        weights[role] = sum(t['logical_weight_bytes_per_matrix'] for t in selected)
        matrix_names[role] = [t['name'] for t in selected]
    require(decode and all(0 <= a < b for a, b, _ in decode), 'Invalid decode interval')
    count = Counter(row['Kernel_Name'] for _, _, row in decode)
    router = sum(n for name, n in count.items() if '::RouterTopKKernel<512u>' in name)
    gdn = sum(n for name, n in count.items() if '::GdnKernel<false>' in name)
    require(router % 48 == gdn % 36 == 0 and router // 48 == gdn // 36 > 0,
            'Independent per-forward divisors disagree')
    forwards = router // 48
    require(forwards == 4, 'This retained diagnostic has four actual forwards')
    durations = Counter(); calls = Counter(); unpriced = Counter(); unpriced_calls = Counter()
    for a, b, row in decode:
        name = row['Kernel_Name']; geometry = oracle.geometry(row); role = None
        if name.startswith(CU):
            require(geometry[:3] == (64, 1, 1) and geometry[4:] == (1, 1), 'Wrong CU geometry')
            role = {16384 * 64: 'ssm-input-stack', 13312 * 64: 'attention-input-stack'}.get(geometry[3])
            require(role is not None, 'Unknown CU matrix extent')
        elif name.startswith(GENERIC):
            require(geometry[:3] == (32, 1, 1) and geometry[4:] == (1, 1), 'Wrong Q8 geometry')
            role = {2560 * 32: 'output-shared-down-ple-value', 10240 * 32: 'ple-key',
                    512 * 32: 'indexer-q', 128 * 32: 'indexer-k'}.get(geometry[3])
            require(role is not None, 'Unknown generic Q8 extent')
        elif name.startswith(GATED):
            require(geometry == (32, 1, 1, 640 * 32, 1, 1), 'Wrong gated Q8 extent')
            role = 'shared-gate-up-pair'
        elif name.startswith(HEAD):
            require(geometry == (32, 1, 1, 248320 * 32, 1, 1), 'Wrong planar head extent')
            role = 'vocabulary'
        elif name.startswith(DOWN):
            require(geometry == (512, 1, 1, 320 * 512, 1, 1), 'Wrong HC-down extent')
            role = 'HC-down-weight-only'
        elif name.startswith(UP):
            require(geometry == (256, 1, 1, 320 * 256, 1, 1), 'Wrong HC-up extent')
            role = 'HC-up-weight-only'
        else:
            require(not any(s in name for s in ('::vector::mul_mat_vec_q8',
                'Q8PlanarVocabularyKernel', 'HcDownF16VecKernel', 'HcScalarUpMixKernel')),
                'Unknown fixed-weight kernel must not silently disappear')
        if role is None:
            unpriced[name] += b-a; unpriced_calls[name] += 1
        else:
            durations[role] += b-a; calls[role] += 1
    require(set(durations) == set(weights), 'Missing reached priced role')
    records = []
    for role, ns in durations.items():
        expected_calls = EXPECTED[role][1] if role in EXPECTED else 97
        require(calls[role] == expected_calls * forwards, 'Observed role call multiplicity changed')
        records.append(dict(role=role, original_matrices=len(matrix_names[role]),
            original_tensor_names=matrix_names[role], logical_weight_bytes_per_forward=weights[role],
            actual_dispatches=calls[role], actual_forwards=forwards, total_kernel_ns=ns,
            kernel_ms_per_forward=ns / forwards / 1e6,
            logical_weight_GB_s=weights[role] * forwards / ns,
            all_operator_bytes_priced=False, DRAM_transactions_measured=False))
    total = sum(b-a for a, b, _ in decode); priced = sum(durations.values())
    require(priced + sum(unpriced.values()) == total, 'Cost ledger does not close')
    require(sum(calls.values()) + sum(unpriced_calls.values()) == len(decode), 'Dispatch ledger does not close')
    return dict(actual_forwards=forwards, divisor_router_calls=router, divisor_GDN_calls=gdn,
        roles=sorted(records, key=lambda x: -x['total_kernel_ns']), all_Q8_bytes_per_forward=sum(
            weights[k] for k in EXPECTED), HC_up_down_weight_bytes_per_forward=sum(
            weights[k] for k in weights if k.startswith('HC-')),
        priced_kernel_ns=priced, unpriced_kernel_ns=sum(unpriced.values()), total_kernel_ns=total,
        priced_kernel_time_percent=100 * priced / total, duration_closure_residual_ns=0,
        unpriced=[dict(kernel=n, total_ns=ns, calls=unpriced_calls[n])
            for n, ns in sorted(unpriced.items(), key=lambda x: -x[1])])


def main():
    require(all(os.environ.get(k) == '-1' for k in
                ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')),
            'Devices must remain masked')
    require(not (H / 'analysis.json').exists(), 'No implicit overwrite')
    closed = E / 'r842-indexer-word-model-route'; p = read(closed / 'window-plan.json')
    root = closed / p['label']; verified = read(closed / 'verification.json')
    strong = read(root / 'strong-closure.json'); release = read(root / 'release.json')
    require(verified['passed'] and verified['external_passed'] and strong['passed'] and release['passed'],
            'Source profile is not strongly retired')
    require(sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256'] and
            sha(root / 'release.json') == verified['release_sha256'], 'Receipt identity mismatch')
    kernel, = (root / '0-profile-control-8192-profile').rglob('*_kernel_trace.csv')
    review = root / 'independent-review.json'
    for path in (kernel, review):
        require(sha(path) == strong['artifact_hashes'][str(path.relative_to(root))], 'Unverified retained profile')
    oracle = load('byte_price_qualified_model_trace', R / 'tools/qualification/indexer-word-model-trace.py')
    rows = oracle.load(kernel); proof = oracle.trace(kernel, 8192, 4, False)
    require(proof == read(review)['case_results'][0]['trace'], 'Saved phase review did not replay')
    boundary = min(int(row['Start_Timestamp']) for row in rows if
        row['Kernel_Name'].startswith(oracle.EMBED) and oracle.geometry(row) == (256, 1, 1, 256, 1, 1))
    decode = [(int(x['Start_Timestamp']), int(x['End_Timestamp']), x)
              for x in rows if int(x['Start_Timestamp']) >= boundary]
    require(oracle.census(decode) == {k: proof['decode'][k] for k in ('counts', 'durations_ns', 'geometry')} and
            oracle.intervals(decode) == {k: proof['decode'][k] for k in
                ('kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns')}, 'Decode partition differs')
    inventory_path = E / 'r1-current-profile/ar-weight-inventory.json'
    grouping_path = E / 'r1-current-profile/byte-ledger.json'
    original_plan_path = E / 'r1-current-profile/window-plan.json'
    original_model = read(original_plan_path)['model_assets']['qwen']
    profile_model = p['model_assets']['qwen']
    require(original_model['path'] == profile_model['path'] and all(
        original_model['stat'][k] == profile_model['stat'][k] for k in
        ('bytes', 'inode', 'mtime_ns', 'ctime_ns')), 'Retained model metadata differs')
    inventory = read(inventory_path); old = read(grouping_path)
    require(inventory['source_sha256'] == 'd536904a508ba32bab46c137e02e4e8312f50ccb1955150c91c3a8ebe76a0579' and
            old['passed'] is True, 'Original retained tensor-table identity changed')
    grouping = {x['role']: x for x in old['roles'] if x['context'] == 2048}
    result = price(inventory['tensors'], grouping, decode, oracle)
    negatives = []
    def refuse(name, call):
        try: call()
        except (AssertionError, ValueError, KeyError, TypeError): negatives.append(name)
        else: raise AssertionError('Accepted wrong byte evidence: ' + name)
    def tensor_change(name, edit):
        changed = copy.deepcopy(inventory['tensors']); edit(changed)
        refuse(name, lambda: price(changed, grouping, decode, oracle))
    q8_index = next(i for i, x in enumerate(inventory['tensors']) if x['format'] == 'Q8_0')
    tensor_change('wrong-Q8-type-code', lambda t: t[q8_index].update(type_code=1))
    tensor_change('wrong-Q8-block-price', lambda t: t[q8_index].update(logical_weight_bytes_per_matrix=1))
    tensor_change('wrong-Q8-span', lambda t: t[q8_index].update(span_bytes_including_padding=1))
    tensor_change('wrong-Q8-bpw', lambda t: t[q8_index].update(span_bpw_including_padding=8))
    tensor_change('duplicate-tensor', lambda t: t.append(copy.deepcopy(t[0])))
    hc_index = next(i for i, x in enumerate(inventory['tensors']) if x['format'] == 'F16' and x['shape'] == [10240, 320])
    tensor_change('wrong-HC-byte-price', lambda t: t[hc_index].update(logical_weight_bytes_per_matrix=1))
    bad = copy.deepcopy(grouping); bad['vocabulary']['weights_bytes_per_step'] += 1
    refuse('wrong-old-group-byte-price', lambda: price(inventory['tensors'], bad, decode, oracle))
    bad = copy.deepcopy(grouping); bad['indexer-q']['names'][0] = bad['indexer-k']['names'][0]
    refuse('overlapping-original-tensor-groups', lambda: price(inventory['tensors'], bad, decode, oracle))
    for label, needle in [('router-forward-count', '::RouterTopKKernel<512u>'),
                           ('GDN-forward-count', '::GdnKernel<false>'),
                           ('vocabulary-call-count', HEAD), ('CU-call-count', CU)]:
        changed = list(decode); changed.pop(next(i for i, x in enumerate(changed) if needle in x[2]['Kernel_Name']))
        refuse(label, lambda d=changed: price(inventory['tensors'], grouping, d, oracle))
    changed = copy.deepcopy(decode); i = next(i for i, x in enumerate(changed) if x[2]['Kernel_Name'].startswith(CU))
    changed[i][2]['Workgroup_Size_X'] = '32'
    refuse('wrong-CU-workgroup', lambda: price(inventory['tensors'], grouping, changed, oracle))
    refuse('empty-decode', lambda: price(inventory['tensors'], grouping, [], oracle))
    wrong_intervals = list(decode); a, _, row = wrong_intervals[0]; wrong_intervals[0] = (a, a, row)
    refuse('nonpositive-interval', lambda: price(inventory['tensors'], grouping, wrong_intervals, oracle))
    legacy_path = E / 'r823-selected-prefill-context-costs/analyze.py'
    legacy = load('legacy_TG1_only_partition', legacy_path)
    refuse('TG1-only-partitioner-cannot-price-TG4', lambda: legacy.partition(rows, 4))
    inputs = [kernel, review, closed / 'verification.json', closed / 'window-plan.json',
              root / 'strong-closure.json', root / 'release.json', inventory_path, grouping_path,
              original_plan_path,
              R / 'tools/qualification/indexer-word-model-trace.py', legacy_path,
              E / 'r844-current-stage-and-HC-reuse-audit/analysis.json',
              R / 'kernels/hip/qwen_flash/q8_planar.hip']
    result.update(schema='lie.retained-R842-fixed-weight-pricing.v1', passed=True, CPU_only=True,
        source_profile='Closed R842 native control, AR8K/TG4; not R871 MTP or an R874 normal profile',
        source_sha256=sha(Path(__file__)), input_sha256={str(x.relative_to(R)): sha(x) for x in inputs},
        rejected_controls=negatives, original_tensor_table_sha256=inventory['source_sha256'],
        retained_model_metadata=dict(original=original_model, profile=profile_model,
            path_bytes_inode_mtime_ctime_match=True,
            device_numbers_differ=original_model['stat']['device'] != profile_model['stat']['device'],
            original_tensor_table_payload_rehashed_now=False, full_model_payload_hashed=False),
        new_tensor_payload_read=False, new_GPU_work=False, new_model_request=False,
        DRAM_traffic_measured=False, independent_hardware_ceiling_measured=False,
        saturation_established=False, performance_limit_allowed=False,
        candidate_exclusion_allowed=False, current_normal_delivery_measured=False,
        MTP_or_prefill_pricing_qualified=False, new_throughput_gain=False, future_grant=False)
    with (H / 'analysis.json').open('x') as f: json.dump(result, f, indent=2); f.write('\n')
    compact = [{k: x[k] for k in ('role', 'original_matrices', 'logical_weight_bytes_per_forward',
        'actual_dispatches', 'actual_forwards', 'kernel_ms_per_forward', 'logical_weight_GB_s')}
        for x in result['roles']]
    with (H / 'priced-fixed-roles.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(compact[0])); writer.writeheader(); writer.writerows(compact)
    print(json.dumps(dict(passed=True, actual_forwards=result['actual_forwards'],
        all_Q8_bytes_per_forward=result['all_Q8_bytes_per_forward'],
        HC_weight_bytes=result['HC_up_down_weight_bytes_per_forward'],
        priced_kernel_time_percent=result['priced_kernel_time_percent'],
        rejected_controls=len(negatives), new_GPU_work=False)))
    print(json.dumps(compact))


if __name__ == '__main__': main()
