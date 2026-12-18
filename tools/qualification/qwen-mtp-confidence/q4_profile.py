# SPDX-License-Identifier: MIT
"""Replay the Q4 full-width HIP dispatches. Durations are diagnostic."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean
import argparse
import csv
import json
import re
import runpy

from plain_q4 import TIME_PLAN, SOURCE, IMAGE
from report import check, read, sha, verification

PLAN = "f5408df5e6e6945a0d6bc9ac8d2ab6430b46f6440453171e1030d415006a5a33"
submissions = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  "report-g01-c8-rollback.py"))["submissions"]


def distribution(values):
    center = median(values)
    return dict(mean_ns=mean(values), median_ns=center, min_ns=min(values), max_ns=max(values),
                mad_ns=median(abs(x-center) for x in values))


def profile_scope(scope):
    plan, post, seal = verification["verified_release"](scope, PLAN, 0)
    root = scope / "remote"
    matched, raw = (read(root / name) for name in ("matched-comparison.json", "profile-attribution.json"))
    check(sha(scope/"plan.json") == raw["plan_sha256"] == matched["plan_sha256"] == PLAN
          and raw["diagnostic"] and not raw["throughput_valid"], "wrong study")
    check(sha(scope/"review.py") == plan["review_sha256"] and plan["exact_profiled_cohorts"] == 16,
          "review mismatch")
    proof = plan["build_proof"]
    exe = plan["assets"]["candidate"]
    check(proof["identity"] == exe["identity"] and proof["identity"]["build_id"] == SOURCE
          and proof["hip_fatbin_sha256"] == IMAGE
          and sha(root/"synapse-lie-bench") == exe["sha256"] == proof["binary_sha256"],
          "wrong device bundle")
    previous = scope.with_name("g01-unified-q4-plain-cost-20261212-r1")
    baseline, last, _ = verification["verified_release"](previous, TIME_PLAN, 0)
    check(plan["predecessor_release_sha256"] == last["release_sha256"]
          and proof["baseline_sha256"] == baseline["assets"]["candidate"]["sha256"]
          and plan["model_assets"] == baseline["model_assets"]
          and plan["references"]["q4"] == baseline["references"]["q4"]
          and sha(root/"tokens.json") == plan["tokens_sha256"] == baseline["tokens_sha256"],
          "front end, references or input changed")
    ids = read(root/"tokens.json")
    prompts = [ids[i:i+8192] for i in range(0, 65536, 8192)]
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate", "q4-ar-a", "q4-mtp-a"], "unexpected work")
    trials = {}
    for w in plan["work"][1:]:
        name = w["name"]
        mode = name.split("-")[1]
        width = 8 if mode == "ar" else 16
        status = read(root/(name+"-exit.json"))
        cmd = read(root/(name+"-command.json"))
        check(status["actual_exit_code"] == 0 and not status["error"] and cmd["argv"] == w["argv"]
              and all(cmd["env"].get(k) == v for k, v in w["env"].items()), "command drift")
        stats = verification["sample"](root/(name+".jsonl"), prompts, plan["references"]["q4"]["output"],
                                       SOURCE, mode)
        check(all(stats[k] == matched["results"][name][k] for k in ("offered","accepted","calls")),
              "counter drift")
        lines = (root/(name+".stderr")).read_text()
        rows = re.findall(r'LIE_C8_PLAN users=(\d+) included=(\d+) width=(\d+)', lines)
        check(rows == [("8", "8", str(width))]*16, "target position count")
        cycles = raw["profile"][name]["cycles"]

        def trace(kind):
            with (root/(name+"_"+kind+"_trace.csv")).open(newline="") as stream:
                yield from csv.DictReader(stream)
        issued = list(submissions(trace, cycles))
        trials[mode] = summarize(issued, cycles, width)
        trials[mode].update(calls=stats["calls"], offered=stats["offered"], accepted=stats["accepted"],
                            exact_ids=stats["exact_output_ids"], peak_cpu_mc=verification["cpu_peak"](status))
    return dict(plan_sha256=PLAN, source=SOURCE, hip_image_sha256=IMAGE, bench_sha256=exe["sha256"],
                strong_sha256=post["strong_sha256"], release_sha256=post["release_sha256"],
                verified_files=len(seal["artifact_hashes"]), trials=trials, diagnostic_only=True,
                promoted=False, exact_ids=sum(r["exact_ids"] for r in trials.values()))


def moe_family(width, name, grid, block):
    """Match the reached launch geometry including both Q4_K gate kernels."""
    check(width in (8, 16), "unknown target width")
    wide = width == 16
    if "::group_moe_" in name:
        symbol = "group_moe_batch(" if wide else "group_moe_slots("
        expected = ((256 if wide else 128, 1, 1), (128, 1, 1))
        family = "group"
    elif "::mul_mat_vec_q_moe<" in name:
        symbol = ")39, 4, false>" if wide else ")39, 2, false>"
        expected = ((20480, 8, 20) if wide else (40960, 8, 10), (32, 8, 1))
        family = "down"
    else:
        if wide:
            # Older split-dispatch traces predate the optional all_groups
            # parameter. A true second argument must never count as a split.
            for value in ("true", "false"):
                name = name.replace(f"::mul_mat_vec_moe_batch<{value}, false>",
                                    f"::mul_mat_vec_moe_batch<{value}>")
        singleton = ("_batch<true>" if wide else "8, true, true>") in name
        flag = "true" if singleton else "false"
        symbol = (f"::mul_mat_vec_moe_batch<{flag}>" if wide else
                  f"::mul_mat_vec_moe_grouped<(lie::qwen_hip::moe_vector::QuantType)12, 8, {flag}, true>")
        expected = ((20480, 32 if wide else 80, 1), (64, 1, 1))
        family = "gate_single" if singleton else "gate_shared"
    check(symbol in name and (grid, block) == expected, "unexpected expert dispatch")
    return family


def summarize(issued, cycles, width):
    records = []
    for group, cycle in zip(issued, cycles, strict=True):
        counts, cost = Counter(), Counter()
        for _, start, end, name, grid, block in group:
            check(end >= start, "invalid duration")
            if "::moe_vector::" in name:
                key = moe_family(width, name, grid, block)
                counts[key] += 1
            elif "SmallGemmKernel" in name and grid[0] == 327680:
                key = "small_gemm_327680"
            elif "GdnKernel<" in name:
                key = "gdn"
            else:
                key = "other"
            cost[key] += end - start
        check(counts == dict(group=48, down=48, gate_single=48, gate_shared=48),
              "incomplete expert cohort")
        cost["gate_total"] = cost["gate_single"] + cost["gate_shared"]
        for stage in ("decode", "proposals", "target", "complete"):
            cost[stage + "_wall"] = cycle["lie.c8." + stage]["wall_ns"]
        # A predictor call may occur outside the proposal and target ranges.
        outer = cycle["lie.c8.decode"]["submitted_kernels"]
        cost_groups = sum(v["calls"] for k, v in outer.items() if "::group_moe_" in k)
        check(cost_groups >= counts["group"], "group accounting")
        records.append(dict(ns=dict(cost), non_target_groups=cost_groups - counts["group"]))
    check(len(records) == 16 and all(r["ns"].keys() == records[0]["ns"].keys() for r in records),
          "profile coverage")
    return dict(width=width, cohorts=records, costs={
        key: distribution([row["ns"][key] for row in records]) for key in records[0]["ns"]})


ROUTE_PLAN = "c00362ca5a1aac5fe9348bfe5052ffc9b2ca45441548dbf3024ed668bdd14c79"


def descriptor(line):
    fields = line.split()
    width, count = map(int, fields[1:3])
    check(9 <= width <= 16 and 0 < count <= width * 10
          and len(fields) == 3 + width * 10 + count, "descriptor length")
    ids = list(map(int, fields[3:-count]))
    groups = [tuple(map(int, item.split(":"))) for item in fields[-count:]]
    # Equal expert IDs within a row share a mask. A ninth distinct row
    # starts a new descriptor. Atomic append order has no semantic meaning.
    rows = defaultdict(dict)
    expected = []
    for i, expert in enumerate(ids):
        check(-1 <= expert < 512, "expert ID")
        if expert == -1:
            expected.append((i, 0))
        else:
            rows[expert].setdefault(i // 10, i)
    for indices in rows.values():
        anchors = list(indices.values())
        expected.extend((anchors[i], min(8, len(anchors) - i)) for i in range(0, len(anchors), 8))
    check(sorted(groups) == sorted(expected), "group coverage or occupancy")
    return width, Counter(n for _, n in groups)


def partition(pending, width):
    """Only a contiguous suffix of 48 same-width layers can be the target."""
    size = 48 if width > 8 else 0
    check(len(pending) in (size, size + 1), "layer count")
    extra = len(pending) - size
    if extra:
        check(width != 9 and pending[0][0] == 9, "ambiguous extra descriptor")
    check(all(w == width for w, _ in pending[extra:]), "target layer width")
    return pending[:extra], pending[extra:]


def routes(log):
    pending, extras, widths, full = [], [], Counter(), Counter()
    for line in log.splitlines():
        if line.startswith("G01_Q4_GROUPS "):
            pending.append(descriptor(line))
        elif line.startswith("LIE_QWEN_MTP_BATCH_WITNESS "):
            groups = re.fullmatch(r"LIE_QWEN_MTP_BATCH_WITNESS sessions=(\d+) target_rows=(\d+)", line)
            check(groups is not None, "malformed target witness")
            users, width = map(int, groups.groups())
            check(2 <= users <= 8 and users <= width <= 2 * users, "batch width")
            widths[width] += 1
            prefix, target = partition(pending, width)
            for w, hist in prefix:
                extras.append(dict(witness=widths.total(), width=w, occupancy=dict(hist)))
            if width == 16:
                for _, hist in target:
                    full.update(hist)
            pending = []
    check(not pending and widths == {16: 68, 15: 1, 14: 7, 13: 1, 12: 2, 10: 1, 7: 1, 6: 4, 4: 1},
          "unexpected witness inventory")
    check([x["witness"] for x in extras] == [12, 78], "frozen negative control")
    check(sum(n * count for n, count in full.items()) == 68 * 48 * 160, "full target coverage")
    return dict(extra_calls=extras, target_widths=dict(widths), groups_per_occupancy_16=dict(full),
                full_layers=68 * 48, wide_layers=sum(n for w, n in widths.items() if w > 8) * 48)


def route_scope(scope, profile):
    """Preserve the review failure and independently audit its sealed inputs."""
    plan, post, seal = verification["verified_release"](scope, ROUTE_PLAN, 1)
    root = scope / "remote"
    base = read(scope.with_name("g01-unified-q4-wide-profile-20261212-r1") / "remote/plan.json")
    proof = plan["build_proof"]
    check(sha(scope / "plan.json") == ROUTE_PLAN and sha(root / "review.py") == plan["review_sha256"]
          and "assert len(pending)==48" in (root / "review.stderr").read_text()
          and plan["predecessor_release_sha256"] == profile["release_sha256"]
          and sha(root / "tokens.json") == plan["tokens_sha256"] == base["tokens_sha256"]
          and plan["model_assets"] == base["model_assets"]
          and plan["references"]["q4"] == base["references"]["q4"], "route controls")
    check(proof["identity"] == plan["assets"]["candidate"]["identity"]
          and proof["identity"]["build_id"] == SOURCE and proof["hip_fatbin_sha256"] == IMAGE
          and proof["baseline_sha256"] == base["build_proof"]["baseline_sha256"]
          and sha(root / "synapse-lie-bench") == plan["assets"]["candidate"]["sha256"]
          == proof["binary_sha256"], "route executable")
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", "q4-mtp-a"], "route work")
    for work in plan["work"]:
        name = work["name"]
        cmd, status = (read(root / f"{name}-{suffix}.json") for suffix in ("command", "exit"))
        check(cmd["argv"] == work["argv"] and all(cmd["env"].get(k) == v for k, v in work["env"].items())
              and status["actual_exit_code"] == 0 and not status["error"], "route execution")
    ids = read(root / "tokens.json")
    stats = verification["sample"](root / "q4-mtp-a.jsonl",
                                   [ids[i:i+8192] for i in range(0, 65536, 8192)],
                                   plan["references"]["q4"]["output"], SOURCE, "mtp")
    check(all(stats[k] == profile["trials"]["mtp"][k] for k in ("offered", "accepted", "calls")),
          "route counters")
    log = (root / "q4-mtp-a.stderr").read_text()
    check("G01_INVALID" not in log, "observer error")
    return dict(plan_sha256=ROUTE_PLAN, bench_sha256=proof["binary_sha256"],
                strong_sha256=post["strong_sha256"], release_sha256=post["release_sha256"],
                verified_files=len(seal["artifact_hashes"]), exact_ids=stats["exact_output_ids"],
                frozen_review_exit=1, workload_exit=0, peak_cpu_mc=verification["cpu_peak"](status),
                timing_invalid=True, **routes(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    scope = parser.parse_args().scope
    result = profile_scope(scope)
    result["route_audit"] = route_scope(scope.with_name("g01-unified-q4-routes-20261212-r1"), result)
    print(json.dumps(result, indent=2, sort_keys=True))
