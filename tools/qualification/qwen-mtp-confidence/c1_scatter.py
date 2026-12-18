#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay F32 score reduction qualification, keeping each model and mode separate."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import CANDIDATE, CONTROL, release, screen
from c1_integrated import ARMS, DENSE, PLAN as PREVIOUS, compare
from report import check, read, sha

SOURCE = "0ac672d25d82ca184fc9a888640342de28dcf028"
PLAN = "fe48396a7b0f2a026f0cdf7e2511e1e1bc0ba241feef0ce4eb9a7480fa51bb1c"
FIXTURES = {
    "mtp": "03d6cd88f6b3b2ec49c3ece65f5aecfaf3bb6d79ab3c74502c788d60c90c42a6",
    "ar": "dd9374881b83a9b1a78e7514ce985efd6a40408af319e49bedebabf20acce385",
}
SWITCH = "LIE_DIAG_F32_SCORE_SCATTER"
ORDERS = {"q2-ar": "ABBABAAB", "q2-mtp": "ABBABAAB", "q4-ar": "BAABABBA", "q4-mtp": "BAABABBA"}
LEAVES = {"ar": (DENSE, "AttentionScalarHeadQuadScatterAr"),
          "mtp": (CONTROL, "AttentionScalarHeadQuadScatter")}
SYMBOLS = {CANDIDATE, *LEAVES["ar"], *LEAVES["mtp"]}


def selection(label, arm):
    check(label in ORDERS and arm in ARMS, "unknown score route")
    kernels = LEAVES[label.split("-")[1]]
    return (kernels[1], {}) if arm == "default" else (kernels[0], {SWITCH: "0"})


def verify_images(previous, current, fixtures):
    old, new = previous["functions_sha256"], current["functions_sha256"]
    check(current["reference_attention_image"] == previous["shared_attention_image"]
          and len(old) == current["matched_attention_functions"] == 30
          and len(new) == 32 and old.items() <= new.items(), "changed control image")
    for mode, names in LEAVES.items():
        for arm, name in zip(("control", "candidate"), names, strict=True):
            info = current["symbol_evidence"][mode + "-" + arm]
            symbol = info["symbol"]
            check(name+"EPKf" in symbol and (symbol in old) == (arm == "control")
                  and symbol == fixtures[mode]["isa"][arm]["symbol"]
                  and info["code_sha256"] == new[symbol] == fixtures[mode]["isa"][arm]["text_sha256"],
                  "fixture and integrated code differ")


def portable_build(build, fixtures):
    """Keep the masked reconstruction distinct from the original GPU run."""
    root = build / "portable"
    proof = read(root / "verified.json")
    check(proof["gpu_execution"] is False
          and proof["source_sha256"] == sha(Path(__file__).with_name("c1_scores.hip")),
          "unidentified fixture source")
    for mode in LEAVES:
        arm = proof["modes"][mode]
        check(arm["identity"] == dict(engine="gfx1151-hip", mode=mode, synthetic=True)
              and arm["program_sha256"] == sha(root / mode / "c1_scores")
              and arm["code_sha256"] == {k: v["text_sha256"] for k, v in fixtures[mode]["isa"].items()},
              "rebuilt fixture mismatch")
    return proof


def synthetic(scope, mode, predecessor):
    plan, review, record = release(scope, FIXTURES[mode], predecessor)
    result = screen(scope, plan, review)
    check(result["passed"], "fixture gate")
    build = scope.with_name(scope.name.replace("-20261212-", "-build-20261212-"))
    codes = read(build / "code.json")
    for arm, row in read(build / "selected-isa.json")["arms"].items():
        meta = row["metadata"]
        check(meta["wavefront_size"] == 32 and meta["group_segment_fixed_size"] == 12544
              and meta["private_segment_fixed_size"] == meta["vgpr_spill_count"]
              == meta["sgpr_spill_count"] == 0, "unexpected resources")
        result["isa"][arm].update(symbol=row["symbol"], text_sha256=codes[arm],
                                  sgprs=meta["sgpr_count"], dpp=row["instruction_counts"]["v_add_f32_dpp"])
    return dict(**result, window=record)


def report(root):
    build = root.with_name("g01-unified-c1-scatter-native-build-20261212-r1")
    baseline = root.with_name("g01-unified-c1-q2-dpp-model2k-20261212-r1")
    previous, _, predecessor = release(baseline, PREVIOUS)
    fixtures = {}
    for mode, suffix in (("mtp", ""), ("ar", "-ar")):
        scope = root.with_name(f"g01-unified-c1-scatter{suffix}-20261212-r1")
        fixtures[mode] = synthetic(scope, mode, predecessor)
        predecessor = fixtures[mode]["window"]
    plan, review, record = release(root, PLAN, predecessor)
    check(plan["reference_plan_sha256"] == PREVIOUS and plan["fixture_plans"] == FIXTURES
          and all(plan[k] == previous[k] for k in ("archived_outputs", "expected_counts", "model_assets",
                                                    "tokens_sha256", "qualification")), "comparison drift")
    proof = read(build / "integrated-isa.json")
    old = baseline.with_name("g01-unified-c1-q2-dpp-build-20261212-r1") / "integrated-isa.json"
    binary = plan["assets"]["bench"]
    image = proof["programs"]["synapse-lie-bench"]
    check(sha(old) == previous["isa_receipt_sha256"]
          and sha(build / "integrated-isa.json") == plan["isa_receipt_sha256"]
          and proof["commit"] == binary["identity"]["build_id"] == SOURCE
          and proof["source_diff_sha256"] == sha(build / "changes.diff") == plan["kernel_diff_sha256"]
          and proof["plan_source_sha256"] == plan["build_source_manifest_sha256"]
          and all(image[k] == binary[k] for k in ("identity", "bytes", "sha256")), "wrong binary")
    verify_images(read(old), proof, fixtures)
    check(len(plan["work"]) == 41 and plan["work"][0]["name"] == "preflight-bench", "scope")
    tokens = read(root / "remote/tokens.json")
    cells = {}
    for key in ORDERS:
        costs = {}
        cell = compare(root, key, tokens, plan, review["workloads"][key],
                       orders=ORDERS, select=selection, source=SOURCE, symbols=SYMBOLS, costs=costs)
        check(sum(stage["calls"] for stage in costs.values()) == cell["prefill_dispatches"]
              and costs[cell["launches"]["default"]]["ns"] == cell["attention_ns"]["default"],
              "incomplete device attribution")
        largest = sorted(costs, key=lambda k: costs[k]["ns"], reverse=True)[:5]
        grid = {k: v for k, v in costs.items() if k.startswith("DenseF16SsmGrid4")}
        check(sum(stage["calls"] for stage in grid.values()) == 36, "incomplete SSM attribution")
        cells[key] = dict(**cell, default_top_five={k: costs[k] for k in largest}, default_ssm_grid=grid)
    passed = all(cell["passed"] for cell in cells.values())
    check(passed == review["qualified"], "joint decision")
    states = [read(root / "remote" / (step["name"] + "-exit.json")) for step in plan["work"]]
    return dict(source=SOURCE, binary=binary["sha256"], window=record, gate=plan["qualification"],
                peak_cpu_mc=max(row["peak_cpu_mc"] for row in states),
                lowest_available_bytes=min(row["lowest_available_memory_bytes"] for row in states),
                matched_attention_functions=proof["matched_attention_functions"],
                shared_attention_image=proof["shared_attention_image"], tokens_sha256=plan["tokens_sha256"],
                results=cells, fixtures=fixtures, masked_rebuild=portable_build(build, fixtures),
                passed=passed)


def rows(data):
    for name in ORDERS:
        cell = data["results"][name]
        def rates(phase):
            r = cell[phase]
            return f'{median(r["control"]):.2f} → {median(r["default"]):.2f} | {r["median_pct"]:+.3f}%'
        wins = sum(d > 0 for d in cell["pp"]["paired_pct"])
        yield (f'| {name.upper()} | {cell["device_gain_pct"]:+.2f}% | {rates("pp")} | {wins}/4 | '
               f'{rates("tg")} | {min(cell["tg"]["paired_pct"]):+.3f}% | '
               f'{"Pass" if cell["passed"] else "Fail"} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
