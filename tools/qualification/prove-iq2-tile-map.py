#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only bijection for both reached IQ2 tile maps, including ragged buckets."""
import argparse
import collections
import json
from pathlib import Path


def check_width(width):
    patterns = [[0, 1], [15, 16, 17], [31, 32, 33], [63, 64, 65],
                [127, 128, 129], [1, 129, 3, 64, 0], [40] * 512,
                [[0, 1, 15, 17, 33, 49, 97][i % 7] for i in range(512)],
                [1, 17, 49], [47, 49], [15, 31]]
    cases = []
    wrong_unit_cases = []
    for pattern, counts in enumerate(patterns):
        bounds = [0]
        inputs, outputs = [], []
        cursor = 0
        total = sum(counts)
        tiles = []
        for expert, count in enumerate(counts):
            padded = count if pattern >= 8 else (count + 15) // 16 * 16
            for first in range(0, padded, width):
                tiles.append((expert, first // width))
            bounds.append(bounds[-1] + padded)
            for local in range(padded):
                live = local < count
                slot = total - 1 - cursor if live else -1
                cursor += live
                outputs.append(slot)
                inputs.append((slot * 37 + pattern * 17) % 2048 if live else -1)
        assert cursor == total and tiles

        def gather(multiplier):
            seen = collections.Counter()
            for expert, tile in tiles:
                first = tile * multiplier
                end = bounds[expert + 1] - bounds[expert]
                for local in range(first, min(first + width, end)):
                    absolute = bounds[expert] + local
                    if outputs[absolute] >= 0:
                        seen[outputs[absolute]] += 1
            return seen

        expected = collections.Counter(range(total))
        seen = gather(width)
        assert seen == expected and all(x == 1 for x in seen.values())
        assert sum(x >= 0 for x in inputs) == total
        wrong = gather(128 if width == 64 else 64)
        if wrong != expected:
            wrong_unit_cases.append(pattern)
        cases.append(dict(pattern=pattern, slots=total, tiles=len(tiles),
                          live_outputs_once=len(seen), physical_map_rows=len(outputs),
                          nonpadded=pattern >= 8))
    # 65/129 and skewed97 rows distinguish request width from encoded tile units.
    assert ({3, 4, 5, 7} if width == 64 else {4, 5}).issubset(wrong_unit_cases)
    return dict(tile_rows=width, cases=cases,
                wrong_tile_unit_negative_cases=wrong_unit_cases,
                complete_map_bijections=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = dict(passed=True, CPU_fixture_only=True, GPU_used=False,
                  widths=[check_width(64), check_width(128)],
                  GPU_numerical_race_and_performance_not_proven=True)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=True, widths=2, full_map_cases=22,
                         wrong_tile_units_rejected=True, GPU_used=False)))
