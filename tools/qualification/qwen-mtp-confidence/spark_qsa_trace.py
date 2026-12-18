#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline review of a paired Spark Q2 CUPTI capture. Never report profile rates."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from spark_qsa_walk import verify_build, walk
from spark_release import digest, release, require

TARGETS = (65536, 131072, 133120, 133121)
LEAVES = ("score_query_fullwarp", "small_register_emit64", "compact_candidates",
          "rescore_candidates", "refine_select_fast", "refine_select_fallback")


def inspect_trace(text, guarded):
    """Check selected phase on every bind and device activity on four windows."""
    binds = defaultdict(list)
    kernels = defaultdict(Counter)
    activity = {}
    seen = set()
    for line in text.splitlines():
        if not line.startswith("QSA_"):
            continue
        tag, *parts = line.split()
        require(tag in ("QSA_KERNEL", "QSA_DONE", "QSA_BIND"), "unexpected activity or CUPTI error")
        pos = int(parts[0])
        require(pos in TARGETS or (tag == "QSA_BIND" and pos == 0), "unbounded capture")
        if tag == "QSA_BIND":
            _, phase, *cols = parts
            rows, layers, flags, scores, workspace = map(int, cols)
            require(phase in ("pp", "tg") and layers == 12 and scores > 0 and workspace > 0,
                    "invalid descriptor dimensions")
            if phase == "tg":
                require(rows == 1 and not flags, "decode inherited prefill flags")
            else:
                require(rows == 2048 and flags == (7 if guarded else 0), "prefill policy changed")
            binds[pos].append(dict(phase=phase, flags=flags, rows=rows,
                                   score_span_bytes=scores, planned_workspace_bytes=workspace))
        elif tag == "QSA_DONE":
            _, retired, slots, active, count, errors, workspace, ple, free, total = map(int, parts)
            require(pos not in activity and retired == pos and slots == 8 and active == errors == 0
                    and count > 0 and workspace > 0 and total > free > 0, "capture or retirement")
            activity[pos] = dict(kernel_count=count, reserved_workspace_bytes=workspace,
                                 ple_scratch_bytes=ple, free_bytes=free, total_bytes=total)
        else:
            _, device, x, y, block, start, end = map(int, parts[:7])
            name = parts[7]
            require(device == 0 and min(x, y, block, start) > 0 and end > start
                    and pos not in activity and len(binds[pos]) == 1, "bad kernel interval")
            key = pos, start, end, name, x, y, block
            require(key not in seen, "duplicate kernel activity")
            seen.add(key)
            for leaf in LEAVES:
                if leaf in name:
                    kernels[pos][leaf] += 1
                    if leaf == "score_query_fullwarp":
                        require(x == (16 if pos == 65536 else 8) and block == 128, "fullwarp shape")
                    break
            else:
                # CUPTI's broad "small" filter also captures the routed IQ2 leaf.
                # Preserve it as a control, distinct from QSA small selections.
                matches = [key for marker, key in (
                    ("qsa_score_cu_", "scores"), ("5smallI", "small"),
                    ("5tiledI", "tiled"), ("iq2_small_k32_scale_cache_cu_", "iq2_small")
                ) if marker in name]
                require(len(matches) == 1, "unexpected filtered activity")
                kernels[pos][matches[0]] += 1
    require(tuple(activity) == TARGETS, "missing or reordered capture")
    for pos, entry in activity.items():
        require(len(binds[pos]) == 1, "missing phase witness")
        binding = binds[pos][0]
        require(binding["phase"] == ("tg" if pos == 133121 else "pp")
                and binding["planned_workspace_bytes"] <= entry["reserved_workspace_bytes"],
                "workspace not covered")
        expected = Counter()
        if pos != 133121:
            expected["iq2_small"] = 96
        if pos == 65536 or (not guarded and pos == 131072):
            expected["small"] = 96
        if pos == 133121 or (not guarded and pos == 133120):
            expected["tiled"] = 12 if pos == 133121 else 96
        if guarded and pos in (65536, 131072):
            expected["score_query_fullwarp"] = 96
            if pos == 131072:
                expected["small_register_emit64"] = 96
        elif guarded and pos == 133120:
            expected.update({k: 96 for k in LEAVES[2:]})
        else:
            expected["scores"] = 12 if pos == 133121 else 96
        require(kernels[pos] == expected and sum(expected.values()) <= entry["kernel_count"],
                f"unexpected device dispatch at {pos}: {kernels[pos]}")
        entry.update(**binding, kernels=dict(kernels[pos]))
    phases = Counter(row["phase"] for group in binds.values() for row in group)
    require(phases["tg"] == 256 and phases["pp"] in (65, 66), "unexpected number of binds")
    return dict(boundaries=activity, binds=dict(phases))


def compare(plan, files):
    require(plan["cases"] == [["generic", "OFF"], ["guarded", "ON"]] and plan["reserve_gib"] == 6
            and digest(files["corpus.txt"].encode()) == plan["corpus_sha256"], "plan mismatch")
    verify_build(plan, files)
    arms = {}
    for name, mode in plan["cases"]:
        arm, _ = walk(plan, files, name, mode, (2048, 133120))
        arm["restore"], = arm["restore"]
        arm.update(inspect_trace(files[name+".stderr"], mode == "ON"))
        require(arm["binds"]["pp"] == 65 + (arm["restore"] == "replay"), "missing prefill descriptor")
        arms[name] = arm
    first, second = arms.values()
    require(first["witness"] == second["witness"], "changed physical IDs or logits")
    for pos in TARGETS:
        left, right = (arm["boundaries"][pos] for arm in (first, second))
        if pos != 133120:
            require(left["planned_workspace_bytes"] == right["planned_workspace_bytes"],
                    "unexpected change in per-phase workspace")
        if pos == 133121:
            require(left["kernels"] == right["kernels"], "different decode selection")
    require(first["policy"] == second["policy"] and first["restore"] == second["restore"]
            and first["binds"] == second["binds"], "policy or restoration changed")
    result = json.loads(files["review.json"])
    require(result["matched_protocol"] and result["exact"] == [True, True] and result["diagnostic"],
            "in-window review failed")
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    args = parser.parse_args()
    plan, files, info = release(args.scope)
    binaries = info["binaries_sha256"]
    require(info["exit"] == 0 and set(binaries) == {"slots-OFF", "slots-ON"}
            and len(set(binaries.values())) == 2, "exit or binary identity")
    arms = compare(plan, files)
    common = {key: arms["generic"][key] for key in ("witness", "restore", "binds", "policy")}
    for arm in arms.values():
        for key in common:
            del arm[key]
    info.update(**common, arms=arms, corpus_sha256=plan["corpus_sha256"],
                reserve_gib=plan["reserve_gib"], active_requests=1, state_slots=8,
                model="Antirez Qwen3.8 Flash Next Q2", mode="AR", context=262144,
                chunk=2048, output=128, measurement_contract="corpus-walk-v2",
                scope_limit="CUPTI diagnostic only. Both refinement leaves launch. "
                            "Activity does not identify which candidate rows need fallback. "
                            "No C8 rate, task quality or throughput comparison.")
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
