# SPDX-License-Identifier: MIT
"""Re-attribute one authenticated saved AR trace; never run inference."""
import collections
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
BASE = ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r887-q8-normal-delivery-model-gates/lie-q8-normal-delivery-model-gates-20261108-r887'
TOOL = Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')


def sha(path):
    assert path.stat().st_size < 128 * 1024**2
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    result = dict(passed=False, source_sha256=sha(Path(__file__)),
                  saved_profile_only=True, new_GPU_run=False,
                  new_model_payload_read=False, new_compilation=False,
                  live_suite_changed=False, future_grant=False)
    try:
        assert sha(TOOL) == 'ebd5d9961ac9170a7c76fa11ecf4bea105b7116b9e8e3c108ad64ca0b8a9c92d'
        strong = BASE / 'strong-closure.json'
        assert sha(strong) == 'e8b18703f7b65fc8fdd3e7ff93b1856f2b8cdcd9e64918d9b44870d22561af55'
        closure = json.loads(strong.read_bytes())
        assert closure['passed'] is True
        review = BASE / '0-profile-normal-ar-8192-case-review.json'
        reader = BASE / 'indexer-word-model-trace.py'
        trace = BASE / '0-profile-normal-ar-8192-profile/cachyos-x8664/1703791_kernel_trace.csv'
        pins = {str(p.relative_to(BASE)): sha(p) for p in (review, reader, trace)}
        assert all(closure['artifact_hashes'][name] == pin for name, pin in pins.items())
        assert sha(trace) == '73192921e8db4dc90c9c67e8abf5c900aa650ffae2e3038dd7beeef5a9665cf5'
        case = json.loads(review.read_bytes())
        assert case['passed'] and case['byte_custody']['passed']
        assert case['mtp'] is False
        assert case['byte_custody']['complete_embedded_images'] == 39
        assert sha(BASE / 'fixture-model') == case['byte_custody']['binary_sha256']
        assert case['byte_custody']['binary_sha256'] == 'bf61df0713739f29fde8b1fcae040ff50d69755370bd7153d1ea7021a5e547a6'
        with trace.open() as stream:
            rows = list(csv.DictReader(stream))
        profile = module('retained_actual_phase_proof', reader).check(rows, 8192, 4, False)
        assert profile == case['GPU_trace']['shared_phase_proof']
        assert profile['actual_prefill_chunks'] == profile['actual_decode_forwards'] == 4
        taxonomy = module('retained_family_taxonomy', TOOL)
        ledger = []
        summaries = {}
        for phase in ('prefill', 'decode'):
            part = profile[phase]
            assert set(part['counts']) == set(part['durations_ns'])
            totals, calls = collections.Counter(), collections.Counter()
            for name, ns in part['durations_ns'].items():
                family = taxonomy.base_family(name)
                assert family and type(ns) is int and ns > 0
                totals[family] += ns
                calls[family] += part['counts'][name]
            assert sum(totals.values()) == part['kernel_ns']
            assert part['union_ns'] + part['gap_ns'] == part['span_ns']
            assert part['overlap_ns'] == 0
            for family, ns in totals.most_common():
                ledger.append(dict(phase=phase, family=family, calls=calls[family],
                                   kernel_ns=ns, share_of_phase_kernel_pct=100 * ns / part['kernel_ns']))
            summaries[phase] = dict(kernel_ns=part['kernel_ns'], union_ns=part['union_ns'],
                                    span_ns=part['span_ns'], gap_ns=part['gap_ns'],
                                    families=len(totals), all_families_accounted=True)
        targets = {}
        for phase in ('prefill', 'decode'):
            part = profile[phase]
            names = [name for name in part['counts'] if
                     ('DenseF16GEMMKernel<64, 64, 2, 2, 4, 1,' in name if phase == 'prefill' else
                      'SmallGemmKernel<' in name and 'WeightType)1' in name)]
            assert len(names) == 1
            name = names[0]
            actual = {tuple(row[1:7]): row[7] for row in part['geometry'] if row[0] == name}
            expected = ({(256, 1, 1, 8192, 2, 1): 144, (256, 1, 1, 8192, 9, 1): 192}
                        if phase == 'prefill' else
                        {(128, 1, 1, 3072, 1, 1): 144, (128, 1, 1, 16512, 1, 1): 192})
            assert actual == expected and part['counts'][name] == 336
            ns = part['durations_ns'][name]
            targets[phase] = dict(calls=336, kernel_ns=ns,
                share_of_phase_kernel_pct=100 * ns / part['kernel_ns'],
                source_stack_counts_and_launch_buckets_consistent=True,
                operands_K_or_unique_role_proven_by_grid_alone=False)
        startup = profile['startup']
        names = [name for name in startup['counts'] if 'NarrowKernel<__half>' in name]
        assert len(names) == 1 and startup['counts'][names[0]] == 84
        startup_narrow = dict(calls=84, kernel_ns=startup['durations_ns'][names[0]],
                              once_per_process=True, part_of_prefill_or_decode=False)
        selected_groups = {
            'prefill_routed_projection_families': ('prefill', {'RoutedQ2HalfStorageKernel', 'RoutedIq2FeatureWideKernel', 'RoutedIq2FixedBoundsKernel'}),
            'decode_Q8_and_HC_up_down_families': ('decode', {'mul_mat_vec_q8_k_weight_hint', 'mul_mat_vec_q8', 'Q8PlanarVocabularyKernel', 'HcScalarUpMixKernel', 'HcDownF16VecKernel'})}
        groups = {}
        for label, (phase, names) in selected_groups.items():
            selected = [row for row in ledger if row['phase'] == phase and row['family'] in names]
            assert {row['family'] for row in selected} == names
            ns = sum(row['kernel_ns'] for row in selected)
            groups[label] = dict(families=sorted(names), kernel_ns=ns,
                                share_of_phase_kernel_pct=100 * ns / profile[phase]['kernel_ns'])
        assert sum(sum(profile[p]['counts'].values()) for p in ('startup', 'prefill', 'decode')) == len(rows)
        result.update(passed=True, input_sha256=pins, strong_sha256=sha(strong),
                      family_taxonomy_source_sha256=sha(TOOL),
                      actual_saved_binary_sha256=case['byte_custody']['binary_sha256'],
                      physical_prefix_tokens=8192, chunk_tokens=2048,
                      AR_decode_forwards=4, MTP=False, trace_rows=len(rows),
                      exact_recorded_phase_proof_replayed=True, phase_summaries=summaries,
                      family_ledger=ledger, current_F16_family_proxies=targets,
                      startup_weight_narrowing=startup_narrow, explicit_family_groups=groups,
                      remaining_prefill_families_include_routed_preparation_and_epilogues=True,
                      original_F32_counterfactual_cost_measured=False,
                      unprofiled_throughput_or_speedup_claimed=False,
                      Mini_or_long_context_attribution_claimed=False,
                      DRAM_bandwidth_or_occupancy_measured=False,
                      original_F32_GPU_numerics_or_quality_qualified=False)
    except BaseException as error:
        result['error'] = repr(error)
    with (HOME / 'retained-parent-costs.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    if result['passed']:
        with (HOME / 'retained-parent-costs.csv').open('x', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=('phase', 'family', 'calls', 'kernel_ns', 'share_of_phase_kernel_pct'))
            writer.writeheader()
            writer.writerows(result['family_ledger'])
    print(json.dumps({k: result[k] for k in ('passed', 'error', 'trace_rows', 'current_F16_family_proxies', 'explicit_family_groups') if k in result}))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
