#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay gfx1151 synthetic Q2 down or IQ2 gate comparisons without a GPU."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(scope, failed=False):
    root = scope / "remote"
    post = read(scope / "post-release.json")
    strong = read(root / "strong-closure.json")
    release = read(root / "release.json")
    plan = read(root / "plan.json")
    require(post["passed"] and post["scans"] == [{"owned": [], "kfd": []}] * 2
            and post["release_sha256"] == sha(root / "release.json")
            and post["strong_sha256"] == release["strong_closure_sha256"] == sha(root / "strong-closure.json")
            and not release["future_grant"], "release")
    require(strong["retirement_passed"] and strong["model_metadata_unchanged"]
            and strong["registry_owned"] and plan["label"] == scope.name == release["label"]
            and strong["plan_sha256"] == release["plan_sha256"] == sha(root / "plan.json")
            and strong["failure"] == ("Phase failed: numeric" if failed else None), "closure")
    for name, digest in strong["artifact_hashes"].items():
        require(Path(name).name == name and sha(root / name) == digest, name)
    if not failed:
        require(read(root / "review-exit.json")["actual_exit_code"] == 0
                and read(root / "matched-comparison.json")["plan_sha256"] == release["plan_sha256"]
                and sha(root / "matched-comparison.json") == sha(scope / "offline-matched-comparison.json"),
                "review")
    return dict(scope=scope.name, plan_sha256=release["plan_sha256"],
                strong_sha256=post["strong_sha256"], release_sha256=post["release_sha256"],
                verified_files=len(strong["artifact_hashes"]))


def selected_routes(scope):
    log = scope / "remote/mtp-auto.stderr"
    routes = [[int(x) for x in line.split()[2:]] for line in log.read_text().splitlines()
              if line.startswith("LIE_Q2_COHORT_ROUTES 16 ")]
    require(len(routes) == 76 * 48, "full target batches")
    indices = [(layer * 75 // 47) * 48 + layer for layer in range(48)]
    samples = [routes[i] for i in indices]
    groups = Counter()
    for slots in routes:
        require(len(slots) == 160 and min(slots) >= 0 and max(slots) < 512, "route shape")
        require(all(len(set(slots[i:i+10])) == 10 for i in range(0, 160, 10)), "duplicate expert")
        # group_moe_batch splits each expert at eight distinct token positions.
        for count in Counter(slots).values():
            full, tail = divmod(count, 8)
            groups[8] += full
            if tail:
                groups[tail] += 1
    summary = read(scope / "remote/matched-comparison.json")["wide_layer_counts"]["16"]
    require(sum(groups.values()) == summary["gate_groups"]
            and sum(n*k for n, k in groups.items()) == summary["active"], "IQ2 group conservation")
    matches = []
    for slots in samples:
        by_token = [set(slots[i:i+10]) for i in range(0, 160, 10)]
        matches.append(sum(len(a & b) for a, b in zip(by_token[::2], by_token[1::2])))
    return sha(log), indices, samples, matches, groups


def replay(lines, arms, matches, timed, gate=False):
    """Validate order, complete numeric coverage, then reconstruct all per-layer medians."""
    rows = iter(lines)
    results = {}
    widths = range(9, 25) if gate else (1, 8, 9, 12, 16, 24)
    packed_per_row = 80 * 36 if gate else 10 * 32 * 36
    output_width = 640 if gate else 2560
    for number, name in enumerate(arms, 2):
        require(next(rows) == f"variant {number}", name)
        layers = []
        orders = [[], []]
        for width in widths:
            for pattern in range(51 if width == 16 else 3):
                if "paired" in name:
                    key, w, p, count = next(rows).split()
                    require((key, int(w), int(p)) == ("pairs", width, pattern)
                            and 0 <= int(count) <= 10 * (width // 2), "pair count")
                    if pattern >= 3:
                        require(int(count) == matches[pattern - 3], "observed pairs")
                    elif pattern == 0:
                        require(int(count) == 0, "unique routes")
                require(next(rows) == f"packing {width} {pattern} {width*packed_per_row}", "Q8_1 bytes")
                require(next(rows) == f"exact {width} {pattern} {width*10*output_width}", "result words")
                if not timed:
                    continue
                trials = []
                for i in range(6):
                    label, w, p, trial, a, b = next(rows).split()
                    require((label, int(w), int(p), int(trial)) == ("timing", width, pattern, i), "trial")
                    pair = float(a), float(b)
                    require(all(math.isfinite(us) and us > 0 for us in pair), "timing")
                    trials.append(pair)
                if pattern >= 3:
                    layers.append(list(map(median, zip(*trials))))
                    for j in (0, 1):
                        orders[j].append(list(map(median, zip(*trials[j::2]))))
        if timed:
            require(len(layers) == 48, "sample count")
            a, b = map(sum, zip(*layers))
            splits = [list(map(sum, zip(*order))) for order in orders]
            results[str(number)] = dict(cases=len(widths)*3+48, observed_layer_samples=48, per_layer=layers,
                improved=sum(y < x for x, y in layers), base_sum_us=a, test_sum_us=b,
                change_pct=100*(b/a-1), order_pct=[100*(y/x-1) for x, y in splits])
    return rows, results


def target_coverage(evidence):
    """Count only reached target windows. Single-session executions have no such marker."""
    scope = evidence / "g01-unified-halo-c8-mtp-witness-20261212-r1"
    result = verify(scope)
    root = scope / "remote"
    plan = read(root / "plan.json")
    reference = evidence / "g01-unified-c8-mtp-corpora-20261212-r2"
    verify(reference)
    ref = read(reference / "remote/plan.json")["references"]["dec11"]
    tokens = read(reference / "remote" / ref["file"])
    require(len(tokens) == 65536 and tokens == read(root / "tokens.json")[:65536]
            and plan["reference_ids"] == ref["output"], "cohort identity")
    result["input_sha256"] = ref["sha256"]
    result["shared"] = {}
    for mode in ("ar", "mtp"):
        label = mode + "-auto"
        counters = read(root / "matched-comparison.json")["results"][label]
        lines = (root / f"{label}.stderr").read_text().splitlines()
        marker = f"LIE_QWEN_{mode.upper()}_BATCH_WITNESS "
        windows = Counter()
        for line in lines:
            if line.startswith(marker):
                match = re.fullmatch(marker + r"sessions=(\d+) target_rows=(\d+)", line)
                require(match, "window fields")
                windows[tuple(map(int, match.groups()))] += 1
        require([dict(users=n, rows=m, count=k) for (n, m), k in sorted(windows.items())]
                == counters["target_windows"], "target histogram")
        rows = sum(m*k for (n, m), k in windows.items())
        users = sum(n*k for (n, m), k in windows.items())
        full = sum((m//8)*k for (n, m), k in windows.items())
        log = [json.loads(line) for line in (root / f"{label}.jsonl").read_text().splitlines()]
        ids = sorted((r for r in log if r["event"] == "input"), key=lambda r: r["user"])
        jobs = sorted((r for r in log if r["event"] == "job"), key=lambda r: r["user"])
        sample, = [r for r in log if r["event"] == "sample"]
        offered = sum(job["mtp_drafted_tokens"] for job in jobs)
        accepted = sum(job["mtp_accepted_tokens"] for job in jobs)
        singles = sample["decode_single_calls"]
        require([i for r in ids for i in r["physical_ids"]] == tokens
                and [job["output_ids"] for job in jobs] == ref["output"]
                and sum(windows.values()) == sample["decode_batches"]
                and users + singles + accepted == 1024
                and 0 <= rows-users <= offered and 0 <= accepted <= offered,
                "position accounting")
        result["shared"][mode] = dict(calls=sum(windows.values()), users_advanced=users,
            target_positions=rows, extra_positions=rows-users, singleton_calls=singles,
            all_drafts=offered, all_accepted=accepted, all_rejected=offered-accepted,
            full_eight_position_slices=full)
    return result


def dot_counts(scope, failed):
    """Check that the qualification object actually contains the intended variants."""
    manifest = {Path(path).name: digest for digest, path in
                (line.split(maxsplit=1) for line in (scope / "build.sha256").read_text().splitlines())}
    for name in ("probe.hip", "probe.hpp", "probe.o", "probe.s", "fixture.hip", "fixture"):
        require(manifest[name] == sha(scope / name), "dot build input " + name)
    stats = read(scope / "counts.json")
    result = {}
    arms = ["fixed", "packed", "factored", "both"] if failed else ["fixed", "packed"]
    require(len(stats) == len(arms) + 1, "unexpected kernels")
    for index, name in enumerate(["generic", *arms], -1):
        prefix = "L16Q2DownRowsKernel" if index == -1 else f"L9Q2DownDotILj{index}E"
        row, = [v for k, v in stats.items() if k.startswith(prefix)]
        loads = row["loads"]
        packed = name in ("packed", "both")
        require(row["scratch"] == 0 and row["fma"] == 32 and row["dot"] == (20 if index >= 2 else 32)
                and loads.get("global_load_b64", 0) == (4 if packed else 0)
                and loads.get("global_load_u8", 0) == (0 if packed else 16), "dot instruction mix")
        result[name] = row
    return result


def dot_gate(arms):
    """Compare order-specific changes using each arm's own generic reference."""
    packed, fixed = arms["packed"], arms["fixed"]
    return (packed["improved"] > 24 and
            all(delta < min(0, ref) for delta, ref in
                zip(packed["order_pct"], fixed["order_pct"], strict=True)))


def report(evidence, gate=False, dot=False):
    require(not (gate and dot), "choose one operator")
    source = evidence / "g01-unified-halo-c8-mtp-routes-20261212-r1"
    capture = verify(source)
    log_sha, indices, samples, matches, groups = selected_routes(source)
    report = dict(synthetic=True, capture=capture, target_witness=target_coverage(evidence),
                  route_sha256=log_sha, pairs=sum(matches), gate_groups_by_size=groups,
                  sample_slots=48*160, timing="Sum of 48 layer medians in us, six alternating pairs",
                  trials={})
    pairs = ["generic_to_fixed", "fixed_to_paired", "generic_to_paired"]
    layouts = [f"generic_to_fixed_{w}_waves_per_slot" for w in (1, 2, 4, 8)]
    comparisons = [("pairs-20261212-r1", pairs, True), ("pairs-20261212-r2", pairs, False),
                   ("layout-20261212-r1", layouts, False)]
    prefix = "g01-unified-q2-down-"
    previous = None
    if gate:
        prefix = "g01-unified-iq2-gate-"
        comparisons = [("short-20261212-r1", ["single", "single_and_double"], False)]
        previous = sha(evidence / "g01-unified-q2-down-fixed-c8-20261212-r1/remote/release.json")
    if dot:
        comparisons = [(f"dot-20261212-r{i}", ["fixed", "packed"], i == 1) for i in (1, 2)]
        previous = sha(evidence / "g01-unified-q4-seed-peers-c8-20261212-r1/remote/release.json")
    for label, arms, failed in comparisons:
        scope = evidence / (prefix + label)
        root = scope / "remote"
        record = verify(scope, failed)
        plan = read(root / "plan.json")
        if previous:
            require(plan["predecessor_release_sha256"] == previous, "predecessor")
        previous = record["release_sha256"]
        require(plan["derived_from_routes"] == log_sha and plan["token_count"] == 0
                and read(root / "tokens.json") == [], "synthetic input")
        for file, digest in plan["inputs"].items():
            require(Path(file).name == file and sha(scope / file) == digest, file)
        header = (scope / "observed.hpp").read_text().splitlines()
        observed = [list(map(int, row[1:-2].split(","))) for row in header if row.startswith("{")]
        require(indices == read(scope / "sample-indices.json") and samples == observed, "route selection")
        identity = read(root / "preflight-candidate.stdout")
        require(identity == plan["assets"]["candidate"]["identity"] and identity["synthetic"]
                and identity["arch"] == "gfx1151" and read(root / "preflight-candidate-exit.json")["actual_exit_code"] == 0,
                "preflight")
        require(read(root / "numeric-exit.json")["actual_exit_code"] == int(failed), "numeric exit")
        record.update(probe_sha256=plan["inputs"]["probe.hip"], fixture_sha256=sha(root / "fixture"))
        require(record["fixture_sha256"] == plan["assets"]["candidate"]["sha256"], "fixture")
        if dot:
            require(identity["suite"] == "g01-q2-down-dot", "dot identity")
            record["isa"] = dot_counts(scope, failed)
            require(record["plan_sha256"] == (
                "fbe984642d054c1ea9ed934b176fc17f9c42ff72344bb943133b843197cf16be" if failed else
                "d4532d5f5241446d88f3109bc8ea51e32ced0be55d79afacccf10585cda6e9b9"), "dot plan")
        if gate:
            require(identity["suite"] == "g01-iq2-cross-slice-short", "IQ2 identity")
            record["probe_object"] = sha(scope / "probe.o")
            require(any(line.split()[0] == record["probe_object"] and Path(line.split()[-1]).name == "probe.o"
                        for line in (scope / "build.sha256").read_text().splitlines()), "probe object")
            counts = read(scope / "counts.json")
            for key, prefix_name in (("original", "L17Iq2CrossSliceGateILb1"),
                                     ("single", "L18Iq2CrossSliceShortILi1"),
                                     ("single_and_double", "L18Iq2CrossSliceShortILi2")):
                entry, = [v for k, v in counts.items() if k.startswith(prefix_name)]
                record.setdefault("static_isa", {})[key] = {k: entry[k] for k in ("vgpr", "scratch", "dot")}
        report["trials"][label] = record
        rest, _ = replay((root / "numeric.stdout").read_text().splitlines(), arms, matches, False, gate)
        if dot and failed:
            mismatch = (root / "numeric.stderr").read_text().strip()
            require(list(rest) == ["variant 4", "packing 1 0 11520"]
                    and mismatch == "mismatch width=1 pattern=0 index=4947 control=412035c4 candidate=412035c6"
                    and not any(root.glob("timed*")), "rejected factored correction")
            record.update(failure=mismatch, timed=False, completed=arms, untested=["both"])
            continue
        if failed:
            mismatch = (root / "numeric.stderr").read_text().strip()
            require(list(rest) == ["variant 5", "packing 1 0 11520"]
                    and mismatch == "mismatch width=1 pattern=0 index=2877 control=c02d8b64 candidate=c02d8b66"
                    and not any(root.glob("timed*")), "rejected two-row control")
            record.update(failure=mismatch, timed=False)
            continue
        require(not list(rest) and read(root / "timed-exit.json")["actual_exit_code"] == 0, "timed exit")
        rest, results = replay((root / "timed.stdout").read_text().splitlines(), arms, matches, True, gate)
        require(not list(rest) and results == read(root / "matched-comparison.json")["results"], "medians")
        record["timed"] = True
        record["arms"] = {}
        for index, name in enumerate(arms, 2):
            stats = results[str(index)]
            del stats["per_layer"]
            record["arms"][name] = stats
        if dot:
            record["packed_follow_up"] = dot_gate(record["arms"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short-iq2", action="store_true", help="Replay the IQ2 gate/up group-size screen")
    group.add_argument("--q2-dot", action="store_true", help="Replay the Q2_K scale and correction probes")
    args = parser.parse_args()
    print(json.dumps(report(args.evidence, args.short_iq2, args.q2_dot), sort_keys=True, indent=2))
