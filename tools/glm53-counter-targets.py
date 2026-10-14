#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind reached GLM counter targets to the saved 467.560-PP kernel trace."""

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "config/glm53-composed-profile16k-157-20261013-r1-results.json"
OUTPUT = ROOT / "config/glm53-counter-targets-20261013-r1.json"
SELECTORS = {
    "iq2_pair_prefill": r"RoutedF16GEMMKernel<\(glm53_qwen_routed::WeightType\)16, 128, 128, 2, true, false",
    "q2_down_prefill": r"RoutedF16GEMMKernel<\(glm53_qwen_routed::WeightType\)10, 128, 64, 2, false, false",
    "q8_dense_bk4_prefill": r"W8A8BlockedWmmaGEMMKernel<128, 128, 4, 4, 2, false, false>",
    "sparse_pv_prefill": r"glm53_qwen_latent::latent_pv\(",
    "q8_k4096_decode": r"glm53_qwen::q8_decode_pipeline<4096u>",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    profile = json.loads(PROFILE.read_text())
    assert profile["schema"] == "synapse-lie.glm53-composed-profile16k-results.v1"
    assert profile["selected_binary_sha256"] == (
        "e49f49611b90f7b2e8226ec7c601faf5e071a9bab7717071213ca7bf58d59ea8")
    archive = ROOT / profile["archive"]["path"]
    assert digest(archive) == profile["archive"]["sha256"]
    per_trace = {}
    for trace in ("a", "b"):
        member = f"evidence/trace-{trace}/trace_kernel_stats.csv"
        result = subprocess.run(["tar", "--zstd", "-xOf", str(archive), member],
                                check=True, capture_output=True)
        rows = list(csv.DictReader(io.StringIO(result.stdout.decode())))
        assert rows and len({row["Name"] for row in rows}) == len(rows)
        selected = {}
        for label, selector in SELECTORS.items():
            matches = [row for row in rows if re.search(selector, row["Name"])]
            assert len(matches) == 1, (trace, label, len(matches))
            row = matches[0]
            selected[label] = {"kernel": row["Name"], "calls": int(row["Calls"]),
                               "total_ns": int(row["TotalDurationNs"])}
            assert selected[label]["calls"] > 0 and selected[label]["total_ns"] > 0
        per_trace[trace] = selected
    targets = {}
    for label, selector in SELECTORS.items():
        a, b = per_trace["a"][label], per_trace["b"][label]
        assert a["kernel"] == b["kernel"] and a["calls"] == b["calls"]
        targets[label] = {"kernel": a["kernel"], "profiler_regex": ".*" + selector + ".*",
                          "calls_per_trace": a["calls"],
                          "kernel_seconds_per_trace": [a["total_ns"] / 1e9,
                                                       b["total_ns"] / 1e9],
                          "mean_kernel_seconds": (a["total_ns"] + b["total_ns"]) / 2e9}
    report = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-counter-targets.v1",
              "source_profile": str(PROFILE.relative_to(ROOT)),
              "source_profile_sha256": digest(PROFILE),
              "source_archive_sha256": digest(archive),
              "selected_binary_sha256": profile["selected_binary_sha256"],
              "synthetic_or_counter_measurement": False,
              "interpretation": "Exact reached kernel names in two saved instrumented traces; durations rank targets but are not a new canonical PP/TG rate.",
              "targets": targets}
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--check"]:
        assert OUTPUT.read_text() == rendered
    elif not sys.argv[1:]:
        with OUTPUT.open("x") as stream:
            stream.write(rendered)
    else:
        raise SystemExit("usage: glm53-counter-targets.py [--check]")
    print(json.dumps({label: round(spec["mean_kernel_seconds"], 3)
                      for label, spec in targets.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
