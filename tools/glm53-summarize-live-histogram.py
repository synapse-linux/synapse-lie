#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize opt-in original-IQ2 live-tile diagnostics from raw stderr."""

import argparse
import hashlib
import json
from pathlib import Path


def summarize(raw):
    aggregate = [0] * 9
    calls = 0
    for number, line in enumerate(raw.splitlines(), 1):
        if b'"event":"glm53_iq2_live_histogram"' not in line:
            continue
        row = json.loads(line)
        hist = row.get("live_tiles")
        if (row.get("event") != "glm53_iq2_live_histogram" or
                type(hist) is not list or len(hist) != 9 or
                any(type(value) is not int or value < 0 for value in hist) or
                row.get("pair_tile") != 128 or
                type(row.get("experts")) is not int or
                not 1 <= row["experts"] <= 288 or
                type(row.get("tasks")) is not int or
                row["tasks"] != sum(hist[1:]) or
                hist[0] > row["experts"] or
                type(row.get("tokens")) is not int or row["tokens"] < 1024):
            raise ValueError(f"Invalid live-tile event at line {number}")
        calls += 1
        aggregate = [a + b for a, b in zip(aggregate, hist)]
    if not calls:
        raise ValueError("No original-IQ2 live-tile events found")
    tasks = sum(aggregate[1:])
    optimized = sum(aggregate[6:9])
    return {"SPDX-License-Identifier": "MIT",
            "schema": "synapse-lie.glm53-iq2-live-histogram.v1",
            "source_stderr_sha256": hashlib.sha256(raw).hexdigest(),
            "calls": calls, "tasks": tasks, "empty_expert_buckets": aggregate[0],
            "live_tiles": aggregate, "kyojin_6_7_8_tasks": optimized,
            "kyojin_6_7_8_task_fraction": optimized / tasks if tasks else 0.0,
            "scope": "Observed routed task geometry only; no inference speed or quality claim"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    result = summarize(args.stderr.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
