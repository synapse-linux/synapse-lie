#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review original-model GLM index candidate counts by prompt depth.

These synchronized diagnostic records never qualify PP/TG throughput.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


SCHEMA = "synapse-lie.glm53-index-candidates.v2"
LAYERS = tuple(range(3, 44, 4))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def empty_group():
    return {"records": 0, "live_rows": 0, "passing_rows": 0,
            "rank512_floor": 0, "neg_inf_cut_queries": 0,
            "all_passing_queries": 0}


def add(group, row):
    group["records"] += 1
    group["live_rows"] += row["live_rows"]
    group["passing_rows"] += row["passing_rows"]
    group["rank512_floor"] += 512 * row["tokens"]
    group["neg_inf_cut_queries"] += row["neg_inf_cut_queries"]
    group["all_passing_queries"] += row["all_passing_queries"]


def finish(group):
    if group["records"]:
        group["passing_percent_of_live"] = round(
            100 * group["passing_rows"] / group["live_rows"], 6)
        group["excess_over_rank512_floor"] = (
            group["passing_rows"] - group["rank512_floor"])
        group["excess_percent_of_passing"] = round(
            100 * group["excess_over_rank512_floor"] / group["passing_rows"], 6)
    return group


def review(path, prompt_tokens=131072, chunk=2048):
    if prompt_tokens < 4096 or prompt_tokens % chunk or chunk != 2048:
        raise ValueError("Expected complete 2K-chunk sparse prompt")
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid diagnostic line {line_number}") from exc
        if row.get("schema") != SCHEMA:
            raise ValueError(f"Unexpected diagnostic schema at line {line_number}")
        records.append(row)

    expected = {(position, layer) for position in range(chunk, prompt_tokens, chunk)
                for layer in LAYERS}
    seen = set()
    all_rows = empty_group()
    by_window = defaultdict(empty_group)
    by_layer = defaultdict(empty_group)
    for row in records:
        fields = ("position", "tokens", "layer", "passing_rows", "live_rows",
                  "min_per_query", "max_per_query", "neg_inf_cut_queries",
                  "all_passing_queries")
        if any(type(row.get(name)) is not int or row[name] < 0 for name in fields):
            raise ValueError("Invalid candidate-count field")
        position, layer = row["position"], row["layer"]
        key = position, layer
        if key not in expected or key in seen or row["tokens"] != chunk:
            raise ValueError(f"Unexpected or duplicate index record: {key}")
        seen.add(key)
        expected_live = sum((position + t + 1) // 4 for t in range(chunk))
        floor = 512 * chunk
        if (row["live_rows"] != expected_live or
                not floor <= row["passing_rows"] <= expected_live or
                not 512 <= row["min_per_query"] <= row["max_per_query"] <=
                    (position + chunk) // 4 or
                row["passing_rows"] < chunk * row["min_per_query"] or
                row["passing_rows"] > chunk * row["max_per_query"] or
                row["neg_inf_cut_queries"] > row["all_passing_queries"] or
                row["all_passing_queries"] > chunk):
            raise ValueError(f"Inconsistent index counts at {key}")
        add(all_rows, row)
        # Window ends at 16K, 32K, ..., 128K physical prompt tokens.
        end = ((position + chunk - 1) // 16384 + 1) * 16384
        add(by_window[end], row)
        add(by_layer[layer], row)
    if seen != expected:
        raise ValueError(f"Incomplete index records: {len(seen)}/{len(expected)}")
    return {
        "schema": "synapse-lie.glm53-candidate-depth-review.v1",
        "SPDX-License-Identifier": "MIT",
        "scope": "One original-model diagnostic; synchronized candidate counts, no PP/TG claim",
        "stderr_sha256": digest(path),
        "prompt_tokens": prompt_tokens,
        "chunk_tokens": chunk,
        "dsa_layers": list(LAYERS),
        "expected_records": len(expected),
        "totals": finish(all_rows),
        "by_16k_window": {str(key): finish(value)
                          for key, value in sorted(by_window.items())},
        "by_layer": {str(key): finish(value) for key, value in sorted(by_layer.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=131072)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.stderr, args.prompt_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
