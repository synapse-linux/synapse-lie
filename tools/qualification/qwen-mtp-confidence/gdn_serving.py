#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the released Q2 HTTP handoff without running the saved server or reviewer."""
import argparse
import json
from pathlib import Path

from gdn_cache import cache_review
from gdn_handoff import handoff, physical_outputs
from gdn_mixed import mixed_review
from q4_serving import inventory, released_assets, tokens
from report import check, read, sha
from seed_peers.serving import review

PLAN = "86e041f0fd4af46cc9099a5bf2999b1ef768edb80a50617d311ff686745aee3a"
PHASES = ["reentry-q2-" + suffix for suffix in ("ar", "mtp", "pair")]
MIXED_PLAN = "d295d9a39e347f840f1b04957cdba0e794a3f888556fc61eefad6c2ca6ae5b74"
MIXED_PHASES = ["mixed-q2-" + suffix for suffix in ("ar", "mtp", "pair")]
CACHE_PLAN = "fcd0cf14554e88aec185df03f9e1e89a79a9ece9ea37122f41baab2df5997ffa"
CACHE_PHASES = ["cold-q2-ar", "cold-q2-mtp", "cache-q2-mtp", "cache-q2-pair"]
SSD_CONTROL = "15a5391cea62866f59a156c8ba850de4547aa6f93de3005a3571a9294d090faf"
SSD_PLAN = "54700b0ba85a5aa3ef2c3154a6c8d425ab68cebd261346d3a6cfb1d7e3e9d84d"
SSD_FINISH = "ab230609289cba50e6f7cc29574ce8954913bfccf429a95ccca537ee8b910364"
SSD_PHASES = ["cold-q2-ar", "cold-q2-mtp", "ssd-q2-mtp", "ssd-q2-pair"]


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


def in_flight(events, victim):
    """Require one cancelled row and seven published survivors on the same dispatch."""
    i, = [i for i, e in enumerate(events) if e["kind"] == "retired" and e["status"] == 4]
    check(i >= 2, "missing cancelled dispatch")
    begin, end, stop = events[i-2:i+1]
    job = stop["rows"][0][0]
    check(begin["kind"] == "decode_begin" and end["kind"] == "decode_end"
          and begin["ns"] < victim["sent_ns"] <= victim["closed_ns"] < end["ns"]
          and [r[0] for r in begin["rows"]] == [r[0] for r in end["rows"]]
          and len(end["rows"]) == 8 and job in {r[0] for r in end["rows"]},
          "socket close outside C8 dispatch")
    for row in end["rows"]:
        check(row[2:] == [0, 4] if row[0] == job else row[2] > 0 and row[3] == 0,
              "cancelled dispatch outcomes")
    return dict(begin=begin["serial"], end=end["serial"], cancelled_job=job)


def mixed_report(scope):
    check(__debug__, "Trace assertions must be enabled")
    root = scope / "remote"
    result = inventory(scope, MIXED_PLAN, MIXED_PHASES)
    check(result["review_exit"] == 0 and result["failure"] is None, "serving review failed")
    plan = read(root / "plan.json")
    original = read(root / "serving-review.json")
    check(original["plan_sha256"] == MIXED_PLAN and set(original["phases"]) == set(MIXED_PHASES),
          "unexpected mixed comparison")
    phases = {}
    for name in MIXED_PHASES:
        row = mixed_review(root, name)
        check(row == original["phases"][name], "mixed serving replay differs")
        trial = read(root / (name + ".result.json"))
        row["overlap"] = in_flight([json.loads(s) for s in (root / (name + ".trace.jsonl"))
                                    .read_text().splitlines()[:-1]], trial["victim"])
        check(all(r["usage"]["completion_tokens"] == 96 for r in trial["mixed"] + trial["survivors"])
              and trial["single_before"]["usage"]["completion_tokens"] == 24
              and row["physical"]["ids"] == 1488, "mixed request lengths")
        status = read(root / (name + "-exit.json"))
        row.update(peak_cpu_mc=status["peak_cpu_mc"], trace_sha256=sha(root / (name + ".trace.jsonl")),
                   log_sha256=sha(root / (name + ".server.log")))
        phases[name] = row
    check(len({row["physical"]["digest"] for row in phases.values()}) == 1, "AR/MTP ID mismatch")
    check(len({row["text_sha256"] for row in phases.values()}) == 1, "AR/MTP stream mismatch")
    result.update(phases=phases, build=plan["assets"]["trace"]["identity"]["build_id"])
    return result


def cold_controls(scope, retry, plan):
    """Keep both successful cold runs and the SSD startup failure in the chain."""
    root = scope / "remote"
    first, closure, post = released_assets(scope, SSD_CONTROL, SSD_PHASES)
    check(plan["predecessor_release_sha256"] == post["release_sha256"]
          and plan["predecessor_strong_sha256"] == post["strong_sha256"]
          and plan["model_assets"] == first["model_assets"]
          and plan["assets"]["trace"]["sha256"] == first["assets"]["trace"]["sha256"],
          "SSD predecessor or server changed")
    check((root / "driver.py").read_bytes().replace(b"eventually(readiness, 100,",
          b"eventually(readiness, 480,") == (retry / "driver.py").read_bytes(),
          "client drift beyond the startup deadline")
    check(closure["failure"] == "Phase failed: ssd-q2-mtp"
          and set(closure["phases"]) == {"preflight-trace", *SSD_PHASES[:3]}
          and "RuntimeError: Original-weights server not ready" in (root / "ssd-q2-mtp.stderr").read_text()
          and read(root / "ssd-q2-mtp.server-exit.json") == {"returncode": -9}
          and not (root / "ssd-q2-mtp.result.json").exists(), "unexpected failure scope")
    for w in first["work"][:-1]:
        cmd = read(root / (w["name"] + "-command.json"))
        status = read(root / (w["name"] + "-exit.json"))
        check(cmd["argv"] == w["argv"] and all(cmd["env"].get(k) == v for k, v in w["env"].items())
              and status["peak_cpu_mc"] <= first["cpu_limit_mc"] and not status["error"]
              and status["actual_exit_code"] == int(w["name"] == "ssd-q2-mtp"), "control drift")
    return dict(plan_sha256=SSD_CONTROL, strong_sha256=post["strong_sha256"],
                release_sha256=post["release_sha256"], failure=closure["failure"],
                files=len(closure["artifact_hashes"]))


def finish_writes(trace, positions, total):
    """Reconcile the initial eight writes separately from follow-up saves."""
    jobs = [e["rows"][0][0] for e in trace if e.get("kind") == "admitted"]
    check(len(jobs) == 16 and len(set(jobs)) == 16 and len(positions) == 8,
          "terminal cohort admission count")
    saved = {job: [] for job in jobs}
    for event in trace:
        if event.get("kind") == "capture_end":
            (job, position, _, _), = event["rows"]
            saved[job].append(position)
    check(total == sum(map(len, saved.values())) == 24, "terminal SSD write count")
    for i, position in enumerate(positions):
        check(saved[jobs[i]] == [position] and saved[jobs[8+i]] == [position+27, position+43],
              "unexpected SSD prompt or output write")


def cache_report(scope, *, control=None, finish=False):
    check(__debug__, "Trace assertions must be enabled")
    diagnostic = control is not None
    check(not (diagnostic and finish), "choose one SSD protocol")
    disk = diagnostic or finish
    root = scope / "remote"
    digest, names = (SSD_PLAN, SSD_PHASES) if disk else (CACHE_PLAN, CACHE_PHASES)
    if finish:
        digest = SSD_FINISH
    reviewed = names[2:] if diagnostic else names
    result = inventory(scope, digest, reviewed)
    plan = read(root / "plan.json")
    if diagnostic:
        result["control"] = cold_controls(control, root, plan)
        err = (root / "review.stderr").read_text()
        check(result["review_exit"] == 1 and result["failure"] == "Independent review failed"
              and 'assert previous and len(previous["rows"]) == 8' in err
              and err.rstrip().endswith("AssertionError") and not (root / "serving-review.json").exists(),
              "unknown SSD review outcome")
        result["all_eight_deferred_exports"] = False
    else:
        check(result["review_exit"] == 0 and result["failure"] is None, "cache review failed")
        original = read(root / "serving-review.json")
        check(original["plan_sha256"] == digest and set(original["phases"]) == set(reviewed),
              "unexpected cache comparison")
    phases = {}
    for name in names:
        run = root if name in reviewed else control / "remote"
        row = cache_review(run, name, diagnose_ssd=diagnostic and name in reviewed, finish_cohort=finish)
        if not diagnostic:
            check(row == original["phases"][name], "cache replay differs")
        trial = read(run / (name + ".result.json"))
        warm = name.startswith(("cache-", "ssd-"))
        if disk and warm:
            check(read(root / (name + ".ssd-retired.json")) == {"removed": True},
                  "temporary SSD directory retirement missing")
            row["ssd"] = {tag: trial[tag]["ssd"] for tag in ("middle", "final")}
        if finish:
            frontiers = [47 + r["usage"]["completion_tokens"] for r in trial["generated"]]
            check(frontiers == [96, 93, 89, 85, 81, 77, 73, 69] and row["physical"]["ids"] == 415
                  and row["reused"] == (frontiers if warm else [0]*8), "terminal frontier mismatch")
            if warm:
                trace = (run / (name + ".trace.jsonl")).read_text().splitlines()
                finish_writes([json.loads(line) for line in trace], frontiers, row["ssd"]["final"]["writes"])
        else:
            check(all(r["usage"]["prompt_tokens"] == 47 for r in trial["generated"])
                  and all(r["usage"]["prompt_tokens"] == 170 for r in trial["resumed"]),
                  "unexpected generated or resumed prompt length")
            check(sorted(row["reused"]) == ([96] + [97]*7 if warm else [0]*8),
                  "unexpected generated frontiers")
        executor = trial["final"]["executor"]
        row["drafted"] = executor["mtp_drafted_tokens"]
        row["accepted"] = executor["mtp_accepted_tokens"]
        if finish:
            check(row["drafted"] == row["accepted"] and
                  (row["drafted"] == 0 if name.endswith("-ar") else row["drafted"] > 0),
                  "terminal MTP acceptance")
        else:
            expected = 0 if name.endswith("-ar") else 435 if name == "ssd-q2-pair" else 438
            check(row["drafted"] == row["accepted"] == expected,
                  "unexpected repetitive MTP acceptance")
        row["computed_suffix_tokens"] = sum(r["timings"]["prefill_tokens"] for r in trial["resumed"])
        check(row["computed_suffix_tokens"] + sum(row["reused"]) == (879 if finish else 8*170),
              "resumed token accounting")
        status = read(run / (name + "-exit.json"))
        row.update(peak_cpu_mc=status["peak_cpu_mc"], trace_sha256=sha(run / (name + ".trace.jsonl")),
                   log_sha256=sha(run / (name + ".server.log")))
        phases[name] = row
    if finish:
        pair = phases["ssd-q2-pair"]["handoff"]
        check(pair["pending_at_last_observation"] == 0 and pair["flushes"] == 8
              and not pair["narrower_flushes"], "terminal SSD export coverage")
        result["all_eight_deferred_exports"] = True
    if diagnostic:
        pair = phases["ssd-q2-pair"]
        check(pair["producing_widths"] == [8, 8, 7, 6, 5, 4, 3, 2]
              and pair["deferred_exports"] == 2 and pair["handoff"]["narrower_flushes"] == {"7": 7}
              and pair["handoff"]["pending_at_last_observation"] == 0,
              "SSD export coverage changed")
    for field in ("physical", "text_sha256"):
        check(all(r[field] == phases[names[0]][field] for r in phases.values()),
              "cache and cold output mismatch")
    result.update(phases=phases, build=plan["assets"]["trace"]["identity"]["build_id"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mixed", action="store_true")
    group.add_argument("--cache", action="store_true")
    group.add_argument("--ssd", type=Path, metavar="COLD_CONTROL")
    group.add_argument("--ssd-finish", action="store_true")
    args = parser.parse_args()
    if args.cache or args.ssd or args.ssd_finish:
        result = cache_report(args.scope, control=args.ssd, finish=args.ssd_finish)
    else:
        result = (mixed_report if args.mixed else report)(args.scope)
    print(json.dumps(result, sort_keys=True, indent=2))
