#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the diagnostic from a sealed, released Halo confidence window."""

import argparse
from collections import Counter
import json
from pathlib import Path
import runpy

from analyze import CUTOFF, analyze, check, filtered_layout


HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[2] / "kernels/hip/qwen_flash/mtp_confidence"
verification = runpy.run_path(str(HERE.parent / "report-g01-c8-inputs.py"))
read, sha = verification["read"], verification["sha"]


def frozen_layout(lines, counts):
    """Count widths at fixed arrivals. This does not predict later calls."""
    baseline, filtered = Counter(), Counter()
    dropped = crosses = wide = full_rows = full_drops = 0
    for line in lines:
        if line.startswith("G01_CONFIDENCE "):
            dropped += int(line.split()[-1]) < CUTOFF
        if not line.startswith("G01_DRAFT "):
            continue
        row = list(map(int, line.split()[1:]))
        if row[2] + 1 != row[1]:
            continue
        width = row[3] + row[6]
        kept = width - dropped
        check(row[1] <= kept <= width <= row[1] * 2, "invalid target layout")
        crosses += int(kept <= 8 < width)
        wide += int(width > 8)
        if row[1] == 8:
            baseline[str(width)] += 1
            filtered[str(kept)] += 1
            full_rows += width
            full_drops += dropped
        dropped = 0
    check(sum(baseline.values()) == counts["full_groups"], "full cohort count")
    return dict(full_groups=counts["full_groups"], full_rows=full_rows, full_drops=full_drops,
                full_widths=baseline, full_widths_after_cut=filtered,
                all_groups_over_eight=wide, all_groups_moved_to_eight_or_fewer=crosses)


def report(scope, digest, filtered=False):
    root = scope / "remote"
    plan, post, seal = verification["verified_release"](scope, digest, 0)
    check(sha(scope / "plan.json") == digest and sha(scope / "review.py") == plan["review_sha256"],
          "wrong local scope")
    proof = plan["build_proof"]
    exe = plan["assets"]["candidate"]
    build = exe["identity"]["build_id"]
    check(proof["cohort_sha256"] == exe["sha256"] == sha(scope / "synapse-lie-bench") and
          proof["fixture_sha256"] == plan["assets"]["fixture"]["sha256"] == sha(scope / "fixture"),
          "wrong diagnostic")
    if filtered:
        tree = HERE.parents[2]
        check(build == "77b40bd854b4d06f537202d7c15c8c7d3b6f5641" and
              proof["filter_recipe"] == sha(tree / "adapters/gufo-state/qwen-mtp-vector-filter-edits.json")
              and proof["hip_fatbin_sha256"] == proof["parent_image"], "wrong filter build")
        files = [HERE / "fixture.cpp", KERNEL / "confidence.h", KERNEL / "confidence.hip"]
        check({str(f.relative_to(tree)): sha(f) for f in files} == proof["confidence_sources"],
              "filter input changed")
    else:
        check(build == "25eb42d456ea6aa12d52d6057011d003ac527682"
              and proof["hip_fatbin_sha256"] != proof["parent_image"], "wrong score build")
        for filename, h in proof["confidence_sources"].items():
            base = KERNEL if filename in ("confidence.hip", "confidence.h") else HERE
            check(Path(filename).name == filename and sha(base / filename) == h, "probe input changed")
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate", "confidence-fixture", "q4-mtp-a", "q2-mtp-a"], "test order")
    results = read(root / "matched-comparison.json")
    check(results["plan_sha256"] == digest, "review digest")
    fixture = read(root / "confidence-fixture.stdout")
    check(fixture == results["results"]["confidence-fixture"] and fixture["fixed_logits"] == 18
          and fixture["refused"] == 3 and 0 <= fixture["max_abs_error"] <= 2e-6,
          "fixed-logit comparison")
    trials = {}
    for phase in plan["work"]:
        name = phase["name"]
        status = read(root / (name+"-exit.json"))
        command = read(root / (name+"-command.json"))
        check(status["actual_exit_code"] == 0 and status["error"] is None and
              phase["argv"] == command["argv"] and
              all(command["env"].get(k) == v for k, v in phase["env"].items()), "phase mismatch")
        if not name.endswith("-mtp-a"):
            continue
        model = name.split("-")[0]
        check(all(command["env"]["LIE_DIAG_QWEN_BATCH_"+s] == "0"
                  for s in ("COST_AWARE", "KV_ONLY", "TWO_DRAFTS")), "wrong vector policy")
        ref = plan["references"][model]
        tokens = root / ref["file"]
        check(sha(tokens) == ref["sha256"] == plan["tokens_sha256"], "wrong token stream")
        physical = read(tokens)
        prompts = [physical[i:i+8192] for i in range(0, 65536, 8192)]
        stats = verification["sample"](root / (name+".jsonl"), prompts, ref["output"], build, "mtp")
        raw = (root / (name+".stderr")).read_text()
        lines = raw.splitlines()
        seeds = [int(x.split("=")[-1]) for x in lines
                 if x.startswith("LIE_DIAG_QWEN_BATCH_RUNTIME_SEED users=")]
        observed = results["results"][name]
        check(seeds == observed["seed_sizes"] and all(2 <= n <= 8 for n in seeds), "seed sizes")
        traced = dict(stats, calls=stats["calls"] + sum(seeds) - len(seeds),
                      single_calls=stats["single_calls"] + sum(seeds))
        trace = verification["draft_events"](lines, ref["output"], traced, status)
        check(observed["timing_invalid"] and traced["target_positions"] == 1024 + traced["rejected"]
              and traced["advances"] + stats["accepted"] == 1024, "inconsistent rows")
        if filtered:
            check(command["env"].get("LIE_DIAG_QWEN_BATCH_FILTER") == "1", "filter disabled")
            counts = filtered_layout(lines, trace, ref["output"])
            check(counts["counts"] == observed["filter"] and
                  counts["mixed_groups"] == observed["mixed_filter_groups"] > 0 and
                  counts["full_widths"] == observed["full_groups_by_positions"] and
                  counts["counts"]["kept"] + counts["unscored_offers"] == stats["offered"],
                  "inconsistent filter evidence")
            layout = {}
        else:
            counts = analyze(raw)
            check(counts == observed["confidence"] and
                  counts["offered"] + counts["unscored"] == stats["offered"] and
                  counts["accepted"] + counts["unscored_accepted"] == stats["accepted"],
                  "inconsistent scores")
            layout = dict(frozen_layout=frozen_layout(lines, traced))
        temperatures = [status["peak_cpu_mc"], *(p["cpu_mc"] for p in status["hwmon"])]
        check(all(0 < t <= 100000 for t in temperatures), "invalid CPU temperature")
        trials[model] = dict(vector=counts, seed_sizes=seeds, calls=stats["calls"],
                             **layout,
                             peak_cpu_mc=max(temperatures),
                             **{k: traced[k] for k in ("offered", "accepted", "trace_sha256",
                                "replayed_corrections", "target_positions", "advances", "exact_output_ids")})
    return dict(scope=scope.name, plan_sha256=digest, strong_sha256=post["strong_sha256"],
                release_sha256=post["release_sha256"], verified_files=len(seal["artifact_hashes"]),
                build_id=build, bench_sha256=exe["sha256"], fixture_sha256=proof["fixture_sha256"],
                diagnostic_only=True, filtering=filtered, fixture=fixture, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filtered", action="store_true", help="Replay actual pre-target decisions")
    parser.add_argument("scope", type=Path)
    parser.add_argument("plan_sha256")
    args = parser.parse_args()
    print(json.dumps(report(args.scope, args.plan_sha256, args.filtered), sort_keys=True, indent=2))
