#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 completion, recurrent state and projection work against the original Halo Q2 phase traces."""
import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

RELEASE = "b6f12948c45b04a34634260d9a0455290d0fc39f5a05cc43955ebe454f2157b0"
RESTORE = "::RestoreGdnStateKernel("
COPY = "__amd_rocclr_copyBuffer"
STATE_FLOATS = 48 * 128 * 128  # v_heads * head_dim squared


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, digest):
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, path.name)
    return path


def summarize(trace, cycles, width):
    check(len(cycles) == 16, "expected 16 full cohorts")
    raw_calls = raw_ns = 0
    with trace.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if RESTORE in row["Kernel_Name"]:
                grid = tuple(int(row["Grid_Size_" + axis]) for axis in "XYZ")
                check(grid == (STATE_FLOATS, 1, 1), "unexpected restore geometry")
                raw_calls += 1
                raw_ns += int(row["End_Timestamp"]) - int(row["Start_Timestamp"])

    calls = elapsed_ns = 0
    groups = defaultdict(list)
    for cycle in cycles:
        target = cycle["lie.c8.target"]["submitted_kernels"]
        layers = sum(v["calls"] for k, v in target.items() if "::GdnKernel<" in k)
        check(layers == 36, "expected 36 recurrent layers")
        phase = cycle["lie.c8.complete"]
        launches = phase["submitted_kernels"]
        check(all(RESTORE in k or k == COPY for k in launches), "unclassified completion work")
        restores = [v for k, v in launches.items() if RESTORE in k]
        count = sum(v["calls"] for v in restores)
        sessions, remainder = divmod(count, layers)
        check(not remainder and 0 <= sessions <= 8, "incomplete GDN restore")
        # Each rejected sequence restores convolution history per layer and PLE once.
        check(launches.get(COPY, {}).get("calls", 0) == sessions * (layers + 1), "history copies")
        check(phase["hip_sync_calls"] == 8 + sessions, "unexpected synchronization count")
        down = sum(v["calls"] for k, v in target.items() if "::Q2DownRowsKernel<" in k)
        check(down == 48 * (width // 8), "unexpected number of target slices")
        times = tuple(cycle["lie.c8." + name]["wall_ns"] for name in ("target", "complete", "decode"))
        check(min(times) > 0 and times[0] + times[1] <= times[2], "inconsistent phase ranges")
        groups[sessions].append(times)
        calls += count
        elapsed_ns += sum(v["sum_ns"] for v in restores)

    check((calls, elapsed_ns) == (raw_calls, raw_ns), "raw dispatch and phase totals differ")
    return dict(restore_launches=calls, mean_restore_sum_ms=elapsed_ns / len(cycles) / 1e6,
                mean_logical_state_bytes_each_way=calls * STATE_FLOATS * 4 // len(cycles),
                by_restored_sessions={n: dict(cycles=len(times), sync_calls=8+n,
                                              mean_target_ms=mean(t[0] for t in times) / 1e6,
                                              mean_completion_ms=mean(t[1] for t in times) / 1e6,
                                              mean_decode_ms=mean(t[2] for t in times) / 1e6)
                                      for n, times in sorted(groups.items())})


def submissions(read_trace, cycles):
    """Match kernels to their host target range, even if they execute later."""
    def span(row):
        return int(row["Start_Timestamp"]), int(row["End_Timestamp"])

    markers = sorted((r for r in read_trace("marker_api") if r["Function"] == "lie.c8.target"),
                     key=span)
    check(len(markers) == len(cycles) == 16, "target sample size")
    starts = [span(r)[0] for r in markers]
    owners = {}
    for api in read_trace("hip_api"):
        begin, end = span(api)
        i = bisect_right(starts, begin) - 1
        if i >= 0 and end <= span(markers[i])[1] and api["Thread_Id"] == markers[i]["Thread_Id"]:
            owners[api["Correlation_Id"]] = i, begin
    totals = [defaultdict(Counter) for _ in markers]
    order = [[] for _ in markers]
    for kernel in read_trace("kernel"):
        owner = owners.get(kernel["Correlation_Id"])
        if owner is None:
            continue
        i, submit = owner
        start, end = span(kernel)
        name = kernel["Kernel_Name"]
        totals[i][name].update(calls=1, sum_ns=end-start)
        grid = tuple(int(kernel["Grid_Size_" + axis]) for axis in "XYZ")
        group = tuple(int(kernel["Workgroup_Size_" + axis]) for axis in "XYZ")
        order[i].append((submit, start, end, name, grid, group))

    for launches, observed, cycle in zip(order, totals, cycles, strict=True):
        check(observed == cycle["lie.c8.target"]["submitted_kernels"], "target attribution")
        yield sorted(launches)


def iq2_gate(read_trace, cycles, width):
    """Map successive grouping and gate submissions to the 48 target layers."""
    symbols = ("::group_moe_slots(", "::mul_mat_vec_moe_grouped<") if width == 8 else (
        "::group_moe_batch(", "::Iq2CrossSliceGate<true>")
    costs = {"group": [], "gate_up": []}
    for launches in submissions(read_trace, cycles):
        rows = [(name, end-start) for _, start, end, name, _, _ in launches
                if "::moe_vector::" in name and any(term in name for term in symbols)]
        check(len(rows) == 96 and all(symbols[i % 2] in name and cost > 0
                                      for i, (name, cost) in enumerate(rows)), "IQ2 layer order")
        for i, key in enumerate(costs):
            costs[key].append([ns for _, ns in rows[i::2]])
    return {key: dict(cohorts=len(samples), calls_per_cohort=48,
                      mean_sum_ms=mean(map(sum, samples))/1e6,
                      layer_mean_ns=list(map(mean, zip(*samples, strict=True))))
            for key, samples in costs.items()}


def gdn_target(read_trace, cycles, width):
    """Separate the target recurrence from restore kernels during completion."""
    tokens = width // 8
    # rocprofv3 reports the grid in work-items. The main kernel loops over
    # positions inside each user's block, keeping state rows in registers.
    shapes = {"GdnPrepKernel": ((512*tokens, 1, 8), (256, 1, 1)),
              "GdnKernel": ((6144, 4, 8), (128, 1, 1)),
              "GdnEpilogueKernel": ((1536*tokens, 1, 8), (256, 1, 1))}
    costs = {key: [] for key in shapes}
    for launches in submissions(read_trace, cycles):
        rows = [(name, end-start, grid, group) for _, start, end, name, grid, group in launches
                if "::recurrent::Gdn" in name]
        check(len(rows) == 36*len(shapes), "GDN count")
        for i, key in enumerate(shapes):
            layer = rows[i::len(shapes)]
            check(all(f"::{key}<true>(" in n and (g, b) == shapes[key] and ns > 0
                      for n, ns, g, b in layer), "GDN order or shape")
            costs[key].append(sum(ns for _, ns, _, _ in layer))
    return {key: dict(calls_per_cohort=36, grid_items=shapes[key][0], workgroup=shapes[key][1],
                      cohort_sum_ns=values, mean_sum_ms=mean(values)/1e6)
            for key, values in costs.items()}


def q8_projection(read_trace, cycles, width):
    """Separate two identical output grids via the preceding activation quantizer."""
    sums = {6144: [], 640: []}
    for launches in submissions(read_trace, cycles):
        pending, dims = [], []
        elapsed = Counter()
        for _, start, end, name, grid, group in launches:
            if "quantize_q8_1<false>" in name and grid in ((6144, width, 1), (1024, 8, 1)):
                check(not pending, "unconsumed activation rows")
                # The shared-down K640 input is padded to 1024 columns.
                pending = [6144] * (width // 8) if grid[0] == 6144 else [640]
            if "mul_mat_vec_q8<8, false" in name and grid[0] == 81920:
                check(pending and group == (32, 1, 1), "unclassified vector launch")
                k = pending.pop()
                dims.append(k)
                elapsed[k] += end - start
        pattern = [6144, 640] if width == 8 else [6144, 6144, 640, 640]
        check(not pending and dims == pattern * 48, "unexpected layer sequence")
        for k in sums:
            sums[k].append(elapsed[k])
    return {k: dict(calls_per_cohort=48 * (width // 8), cohort_sum_ns=values,
                    mean_sum_ms=mean(values) / 1e6,
                    logical_weight_bytes_per_call=2560 * (k // 32) * 34)
            for k, values in sums.items()}


def q8_staging(read_trace, cycles, width):
    """Track activation packing separately from projections on this Q2 capture."""
    split = width // 8
    expected = Counter({
        (2560, width // 8, 1): 200,
        (2560, 1, width): 48,
        (6144, width, 1): 48,
        (1024, 1, 80): 48 * split,
        (1024, 8, 1): 48 * split,
    })
    # At width eight both grids coincide. Neither grid proves equal inputs.
    expected[2560, 8, 1] += 48 * split
    expected[2560, width, 1] += 49
    pack, projections = [], []
    for launches in submissions(read_trace, cycles):
        grids = Counter()
        pack_ns = projection_ns = 0
        for _, start, end, name, grid, group in launches:
            if "quantize_q8" in name:
                check("quantize_q8_1<false>" in name and group == (256, 1, 1), "unexpected Q8 staging")
                grids[grid] += 1
                pack_ns += end - start
            elif "mul_mat_q8" in name or "mul_mat_vec_q8" in name:
                projection_ns += end - start
        check(grids == expected and min(pack_ns, projection_ns) > 0, "Q8 staging grid or time")
        pack.append(pack_ns)
        projections.append(projection_ns)
    return dict(quantizer_calls_per_target=sum(expected.values()),
                quantizer_grids={"x".join(map(str, g)): n for g, n in sorted(expected.items())},
                quantizer_ns=pack, projection_ns=projections,
                mean_quantizer_ms=mean(pack)/1e6, mean_projection_ms=mean(projections)/1e6)


def report(scope, q8_output=False, iq2=False, gdn=False, staging=False):
    root = scope / "remote"
    post = json.loads((scope / "post-release.json").read_bytes())
    check(post["passed"] and post["scans"] == [dict(owned=[], kfd=[])] * 2
          and post["release_sha256"] == RELEASE, "external release check")
    release = json.loads(verified(root / "release.json", RELEASE).read_bytes())
    closure = json.loads(verified(root / "strong-closure.json",
                                 release["strong_closure_sha256"]).read_bytes())
    check(closure["retirement_passed"] and closure["failure"] is None, "closure")
    hashes = closure["artifact_hashes"]
    name = "profile-attribution.json"
    data = json.loads(verified(root / name, hashes[name]).read_bytes())
    check(data["diagnostic"] and not data["throughput_valid"]
          and data["plan_sha256"] == release["plan_sha256"], "phase attribution")
    def trace(mode, kind):
        name = f"{mode}_{kind}_trace.csv"
        with verified(root / name, hashes[name]).open(newline="") as stream:
            yield from csv.DictReader(stream)

    arms = {}
    for mode, width in (("ar-auto", 8), ("mtp-auto", 16)):
        cycles = data["profile"][mode]["cycles"]
        if staging:
            arms[mode] = q8_staging(lambda kind: trace(mode, kind), cycles, width)
        elif gdn:
            arms[mode] = gdn_target(lambda kind: trace(mode, kind), cycles, width)
        elif iq2:
            arms[mode] = iq2_gate(lambda kind: trace(mode, kind), cycles, width)
        elif q8_output:
            arms[mode] = q8_projection(lambda kind: trace(mode, kind), cycles, width)
        else:
            name = mode + "_kernel_trace.csv"
            arms[mode] = summarize(verified(root / name, hashes[name]), cycles, width)
    return dict(release_sha256=RELEASE, diagnostic=True, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gdn", action="store_true", help="split GDN target recurrence from prep and epilogue")
    mode.add_argument("--iq2", action="store_true", help="split IQ2 grouping and gate/up by layer")
    mode.add_argument("--q8-output", action="store_true", help="split the K6144 and K640 grids")
    mode.add_argument("--q8-staging", action="store_true", help="separate activation quantizers and Q8 projections")
    args = parser.parse_args()
    print(json.dumps(report(args.scope, args.q8_output, args.iq2, args.gdn, args.q8_staging),
                     indent=2, sort_keys=True))
