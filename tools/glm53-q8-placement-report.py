#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate and summarize the original-weight Q8 placement component log."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


SHAPES = {
    'kda_output': (8192, 4096, (0, 1, 2, 4)),
    'kda_v': (4096, 8192, (0, 1, 2, 4)),
    'attn_output': (16384, 4096, (3, 7, 11, 15)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--binary', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite placement evidence')
    raw = args.input.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    by_event = {}
    for row in rows:
        by_event.setdefault(row.get('event'), []).append(row)
    require(set(by_event) == {'q8_placement_registration', 'q8_placement_setup',
                            'q8_placement_exact', 'q8_placement_timing',
                            'q8_placement_complete'}, 'Incomplete placement event set')
    require([len(by_event[k]) for k in ('q8_placement_registration',
        'q8_placement_setup', 'q8_placement_exact', 'q8_placement_timing',
        'q8_placement_complete')] == [1, 3, 12, 54, 1],
        'Incomplete placement event counts')
    registration = by_event['q8_placement_registration'][0]
    require(registration['mapping_bytes'] > 90_000_000_000 and
            math.isfinite(registration['registration_ms']) and
            registration['registration_ms'] >= 0,
            'Invalid original GGUF registration record')
    complete = by_event['q8_placement_complete'][0]
    require(complete == {'event': 'q8_placement_complete',
                        'original_weights': True, 'tensor_count': 12,
                        'exact_output_pairs': 12, 'timing_samples': 54},
            'Invalid placement completion record')
    setups = {r['role']: r for r in by_event['q8_placement_setup']}
    require(set(setups) == set(SHAPES), 'Missing or repeated placement setup')
    exact = {r['tensor']: r for r in by_event['q8_placement_exact']}
    require(len(exact) == 12, 'Missing or repeated exact output comparison')
    summaries = {}
    for role, (k, m, layers) in SHAPES.items():
        expected = m * (k // 32) * 34
        setup = setups[role]
        require(setup['tensors'] == 4 and
                setup['bytes_per_tensor'] == expected and
                setup['copied_bytes'] == 4 * expected and
                math.isfinite(setup['allocation_and_copy_ms']) and
                setup['allocation_and_copy_ms'] >= 0,
                'Invalid original Q8 setup: ' + role)
        for layer in layers:
            name = f'blk.{layer}.{role}.weight'
            require(name in exact and exact[name]['output_values'] == m and
                    exact[name]['changed_values'] == 0,
                    'Nonidentical or absent Q8 output: ' + name)
        samples = [r for r in by_event['q8_placement_timing']
                   if r['role'] == role]
        require(len(samples) == 18, 'Missing placement samples: ' + role)
        pairs = {(r['round'], r['order']): r for r in samples}
        require(len(pairs) == 18, 'Repeated placement sample: ' + role)
        kept = {'mapped': [], 'copied': []}
        for round_ in range(9):
            for order in range(2):
                row = pairs[(round_, order)]
                arm = 'copied' if (round_ + order) & 1 else 'mapped'
                elapsed = row['elapsed_ms']
                require(row['arm'] == arm and row['warmup'] == (round_ < 2)
                        and row['kernels'] == 4 and
                        row['weight_bytes'] == 4 * expected and
                        isinstance(elapsed, (float, int)) and
                        math.isfinite(elapsed) and elapsed > 0,
                        'Invalid paired placement timing: ' + role)
                if round_ >= 2:
                    kept[arm].append(elapsed)
        mapped = statistics.median(kept['mapped'])
        copied = statistics.median(kept['copied'])
        summaries[role] = {
            'mapped_ms': kept['mapped'], 'copied_ms': kept['copied'],
            'mapped_median_ms': mapped, 'copied_median_ms': copied,
            'copied_over_mapped_ratio': copied / mapped,
            'allocation_and_copy_ms': setup['allocation_and_copy_ms'],
            'weight_bytes_per_arm': 4 * expected,
        }
    binary_hash = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    report = {
        'schema': 'synapse-lie.glm53-q8-placement-component.v1',
        'scope': 'Original-weight Q8 vector component only; no full-model PP/TG or memory-fit claim',
        'raw_log_sha256': hashlib.sha256(raw).hexdigest(),
        'binary_sha256': binary_hash,
        'registration': registration,
        'exact_output_pairs': len(exact),
        'raw_timing_samples': 54,
        'warmup_samples': 12,
        'kept_samples': 42,
        'summaries': summaries,
        'limitations': [
            'HIP event time excludes activation packing, registration, allocation and weight copy.',
            'Mapped and copied tensor pages may have different residency and cache behavior.',
            'A component ratio cannot replace canonical model PP/TG or establish 1M memory fit.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'exact_output_pairs': len(exact),
                      'kept_samples': 42, 'summaries': summaries}))


if __name__ == '__main__':
    main()
