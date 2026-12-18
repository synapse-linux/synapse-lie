#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 sparse C8 AR screen, separating timing from prompt-state probes."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import release
import c8_integrated_result as history
from c8_pairs import COUNTS
from c8_serial_compare import trial, typed_sections
from c8_serial_result import rows
from c8_serial_decode_result import LIMITS
from report import check, read, sha

PLAN = "3a318c095f515deacab255f1b3780516eff0c6d010a071a83a6b0deb19c843ed"
RUN = "g01-q2-c8-prompt-20261218-r1"
REVERSE_PLAN = "6149caab258c7467319d60d2c86db1ce5c8ae38dffd4931f29bee6b5897caa95"
REVERSE_RUN = "g01-q2-c8-reverse-20261218-r1"
BUILD = "82d3ee526266494c74acda3b0e181844616d4980"
FLAG = "LIE_DIAG_QWEN_C8_F32_SPARSE"
ARMS = ("ar", "arsparse", "arsparse", "ar")
REVERSE = tuple(ARMS[i] for i in (1, 0, 3, 2))


def validate_marks(lines, enabled):
    """Match successful host calls to each chunk, including zero on the dense one."""
    counts, pending = [], 0
    for line in lines:
        if line.startswith("G01_ATTN "):
            check(line == "G01_ATTN head_triple_bitmap_dpp 3 1", "unexpected specialization")
            pending += 1
        elif line.startswith("G01_CHUNK "):
            check(int(line.split()[1]) == 2048*(1+len(counts)%4), "chunk order")
            counts.append(pending)
            pending = 0
    check(not pending and counts == ([0] + [12 if enabled else 0]*3)*8, "wrong call placement")
    return sum(counts)


def rates(samples, field, order=ARMS, *, arms=ARMS):
    check(len(arms) == 4 and arms == arms[::-1] and arms[0] != arms[1], "expected ABBA")
    reverse = tuple(arms[i] for i in (1, 0, 3, 2))
    check(order in (arms, reverse, arms+reverse)
          and tuple(s["arm"] for s in samples) == order, "unexpected comparison order")
    times = [s["ns"][field] for s in samples]
    check(min(times) > 0, "nonpositive time")
    values = [COUNTS[field]*1e9/t for t in times]
    # Each adjacent pair contains one control and one candidate.
    ia, ib = ([i for i, label in enumerate(order) if label == arm] for arm in arms[:2])
    control, candidate = (median(values[i] for i in group) for group in (ia, ib))
    old_ns, new_ns = (sum(times[i] for i in group) for group in (ia, ib))
    pooled_delta = 100*(old_ns/new_ns-1)
    metric = {arms: "abba", reverse: "baab", arms+reverse: "abba_baab"}[order]
    return dict({metric: values}, control=control, candidate=candidate,
                pooled_pct=pooled_delta, loss_limit_pct=LIMITS.get(field),
                loss=pooled_delta < -LIMITS[field] if field in LIMITS else None,
                delta_pct=100*(candidate/control-1), paired_pct=[
                    100*(values[j]/values[i]-1) for i, j in zip(ia, ib, strict=True)],
                saved_seconds=(old_ns-new_ns)/(len(ia)*1e9))


def report(evidence):
    root, prior = evidence/RUN, evidence/history.RUN
    source, remote = prior/"remote", root/"remote"
    base = read(source/"plan.json")
    plan, review, record = release(root, PLAN)
    check(sha(source/"plan.json") == history.PLAN == plan["reference_plan_sha256"]
          and plan["source"] == BUILD and not plan["rehearsal"], "wrong comparison")
    for field in ("tokens_sha256", "expected", "model_assets", "storage", "boot_id"):
        check(base[field] == plan[field], "changed "+field)
    check(all(review[k] for k in ("same_state", "exact", "dispatch")), "failed independent gate")
    check(len(plan["work"]) == 8 and all(a["identity"]["build_id"] == BUILD for a in plan["assets"].values()),
          "wrong build or scope")
    for index, step in enumerate(plan["work"][2:]):
        original = base["work"][2 if index < 2 else 6]
        arm = (ARMS[:2]+ARMS)[index]
        name = f"q2-{arm}-0-probe" if index < 2 else f"q2-{arm}-{index-1}-bench"
        env = dict(original["env"])
        check(FLAG not in env, "unexpected baseline override")
        if arm == "arsparse":
            env[FLAG] = "1"
        argv = [arg.replace(history.RUN, RUN).replace(original["name"], name) for arg in original["argv"]]
        check(step == dict(original, argv=argv, env=env, name=name), "different workload")
    reference = rows(source, "q2-ar-1-bench")
    state, marks = {}, {}
    for arm in ARMS[:2]:
        lines = (remote/f"q2-{arm}-0-probe.stderr").read_text().splitlines()
        marks[arm] = validate_marks(lines, arm == "arsparse")
        state[arm] = typed_sections(lines, 128)
    check(state["ar"] == state["arsparse"], "changed typed state")
    samples = [trial(remote, reference, review["trials"][step["name"]],
                     review["probes"][arm]) for arm, step in zip(ARMS, plan["work"][4:], strict=True)]
    return dict(window=record, build=BUILD, tokens_sha256=plan["tokens_sha256"], host_marks=marks,
                case="Q2 AR C8, 8192 each, PP2048, TG128, 16K capacity, cold-exclusive, cache off",
                schedule=list(ARMS), selector=FLAG, times_ns=[s["ns"] for s in samples],
                exact_streams=sum(t["exact_rows"] for t in review["trials"].values()),
                equal_sections=sum(map(len, state["ar"])), equal_logits=review["same_state"],
                rates={field: rates(samples, field) for field in COUNTS},
                peak_cpu_mc=max(s["peak_cpu_mc"] for s in samples))


def both(evidence):
    result = report(evidence)
    base = evidence/RUN/"remote"
    remote = evidence/REVERSE_RUN/"remote"
    plan, review, record = release(remote.parent, REVERSE_PLAN, result["window"])
    original = read(base/"plan.json")
    check(plan["source_plan"] == PLAN and plan["source"] == BUILD and not plan["rehearsal"]
          and review["exact"] and len(review["trials"]) == 4, "reverse run mismatch")
    for field in ("tokens_sha256", "expected", "model_assets", "storage", "boot_id"):
        check(original[field] == plan[field], "different "+field)
    selected = [original["work"][i] for i in (0, 5, 4, 7, 6)]
    for item in selected:
        item["argv"] = [arg.replace(RUN, REVERSE_RUN) for arg in item["argv"]]
    check(plan["work"] == selected and sha(remote/"bench") == sha(base/"bench"),
          "unexpected new timing condition")
    probes = read(base/"review.stdout")["probes"]
    reference = rows(base, "q2-ar-1-bench")
    samples = [trial(remote, reference, review["trials"][step["name"]], probes[arm])
               for arm, step in zip(REVERSE, selected[1:], strict=True)]
    first = [dict(arm=arm, ns=times) for arm, times in zip(ARMS, result["times_ns"], strict=True)]
    result["reverse"] = dict(window=record, schedule=list(REVERSE), times_ns=[s["ns"] for s in samples],
                             exact_streams=sum(t["exact_rows"] for t in review["trials"].values()),
                             rates={field: rates(samples, field, REVERSE) for field in COUNTS},
                             peak_cpu_mc=max(s["peak_cpu_mc"] for s in samples))
    result["both"] = {field: rates(first+samples, field, ARMS+REVERSE) for field in COUNTS}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--both", action="store_true", help="include the second, BAAB run")
    args = parser.parse_args()
    print(json.dumps((both if args.both else report)(args.evidence), indent=2, sort_keys=True))
