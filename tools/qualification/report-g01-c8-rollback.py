#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 completion work against the original Halo Q2 phase traces."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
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


def summarize(trace, cycles):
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
        groups[sessions].append(phase["wall_ns"])
        calls += count
        elapsed_ns += sum(v["sum_ns"] for v in restores)

    check((calls, elapsed_ns) == (raw_calls, raw_ns), "raw dispatch and phase totals differ")
    return dict(restore_launches=calls, mean_restore_sum_ms=elapsed_ns / len(cycles) / 1e6,
                mean_logical_state_bytes_each_way=calls * STATE_FLOATS * 4 // len(cycles),
                by_restored_sessions={n: dict(cycles=len(times), sync_calls=8+n,
                                              mean_completion_ms=mean(times) / 1e6)
                                      for n, times in sorted(groups.items())})


def report(scope):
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
    arms = {}
    for mode in ("ar-auto", "mtp-auto"):
        name = mode + "_kernel_trace.csv"
        arms[mode] = summarize(verified(root / name, hashes[name]), data["profile"][mode]["cycles"])
    return dict(release_sha256=RELEASE, diagnostic=True, arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(report(parser.parse_args().scope), indent=2, sort_keys=True))
