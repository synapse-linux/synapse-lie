#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the released Q2 HTTP handoff without running the saved server or reviewer."""
import argparse
import json
from pathlib import Path

from gdn_handoff import handoff, physical_outputs
from q4_serving import inventory, tokens
from report import check, read, sha
from seed_peers.serving import review

PLAN = "86e041f0fd4af46cc9099a5bf2999b1ef768edb80a50617d311ff686745aee3a"
PHASES = ["reentry-q2-" + suffix for suffix in ("ar", "mtp", "pair")]


def first_tail(events, lines):
    """Verify all seven flushes occur before the first narrower decode returns."""
    i = max(i for i, e in enumerate(events) if e["kind"] == "decode_end" and len(e["rows"]) == 8)
    wide, retired, begin, end = events[i:i+4]
    check([retired["kind"], begin["kind"], end["kind"]] == ["retired", "decode_begin", "decode_end"]
          and retired["status"] == 0, "missing retirement at C8 exit")
    remaining = {row[0] for row in wide["rows"]} - {retired["rows"][0][0]}
    check(len(remaining) == 7 and remaining == {row[0] for row in begin["rows"]},
          "unexpected survivor set")
    records = [s.split() for s in lines if s.startswith("G01_GDN ")]
    kept = {r[4] for r in records if r[3] == "finish" and r[7] == "2"
            and events[i-1]["ns"] <= int(r[2]) <= wide["ns"]}
    flushed = [r[4] for r in records if r[3] == "flush" and begin["ns"] <= int(r[2]) <= end["ns"]]
    check(len(kept) == 8 and len(flushed) == len(set(flushed)) == 7
          and set(flushed) < kept, "first narrower batch lacks seven distinct pending banks")
    return dict(last_wide_end=wide["serial"], retirement=retired["serial"],
                narrower_begin=begin["serial"], narrower_end=end["serial"], applied=len(flushed))


def report(scope):
    check(__debug__, "Trace assertions must be enabled")
    root = scope / "remote"
    result = inventory(scope, PLAN, PHASES)
    check(result["review_exit"] == 0 and result["failure"] is None, "serving review failed")
    original = read(root / "serving-review.json")
    check(original["plan_sha256"] == PLAN and set(original["phases"]) == set(PHASES),
          "unexpected serving comparison")
    plan = read(root / "plan.json")
    phases = {}
    for name, run in zip(PHASES, plan["work"][1:], strict=True):
        trial = read(root / (name + ".result.json"))
        trace = root / (name + ".trace.jsonl")
        log = root / (name + ".server.log")
        enabled = name.endswith("-pair")
        check(run["env"]["LIE_DIAG_QWEN_GDN_PAIR"] == str(int(enabled)), "pair selector")
        row = review(root, name)
        check(row.pop("splits") == [], "unexpected Q4 split")
        events = [json.loads(s) for s in trace.read_text().splitlines()[:-1]]
        lines = log.read_text().splitlines()
        row["handoff"] = handoff(events, lines, enabled)
        replies = [trial["single_before"], *trial["cancelled"]["completed"],
                   *trial["busy"]["completed"], trial["single_after"]]
        row["physical"] = physical_outputs(root / (name + "-witness"), replies)
        check(tokens(root, name, trial) == row["physical"]["digest"], "ID accounting")
        check(row == original["phases"][name], "frozen review differs")
        if enabled:
            row["first_tail"] = first_tail(events, lines)
        row.update(peak_cpu_mc=read(root / (name + "-exit.json"))["peak_cpu_mc"],
                   trace_sha256=sha(trace), log_sha256=sha(log))
        phases[name] = row
    check(len({row["physical"]["digest"] for row in phases.values()}) == 1, "AR/MTP ID mismatch")
    result.update(phases=phases, build=plan["assets"]["trace"]["identity"]["build_id"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.scope), sort_keys=True, indent=2))
