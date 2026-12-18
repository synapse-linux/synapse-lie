#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired Halo Q2 C1 timing at 14K–32K with an unchanged 2K–12K control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_routes32 as routes
from c8_retained import id_hash
from report import check, read, sha

PLAN = "8d4663e9dbdb5f521daeca378beb088a8b3b145025ad6fa600eb8d187eaad001"
RUN = "g01-q2-32k-time-20261218-r1"
ORDER = ("control", "extended", "extended", "control", "extended", "control", "control", "extended")
PHASES = {"pp": ("prefill_ns", 2048), "tg": ("decode_ns", 128)}
SPLIT = 6


def rates(samples, phase, lo, hi):
    """Equal work divided by elapsed time, excluding the capture/restore clocks."""
    key, n = PHASES[phase]
    elapsed = [sum(walk[key][lo:hi]) for walk in samples]
    return [n * (hi-lo) * 1e9 / ns for ns in elapsed]


def compare(samples, order):
    """Apply the registered gates once to pooled late times. Never vote by depth."""
    arms = {"auto": "control", "both": "extended"}
    check(tuple(order) == ORDER == tuple(arms[k] for k in boundary.CONTROL[1:-1]), "pair order")
    size = len(routes.DEPTHS)
    check(len(samples) == len(ORDER) and all(
        len(walk[key]) == size and all(type(ns) is int and ns > 0 for ns in walk[key])
        for walk in samples for key, _ in PHASES.values()), "invalid walk clock")
    out = {}
    for phase in PHASES:
        baseline = boundary.compare(rates(samples, phase, 0, SPLIT), phase)
        stats = boundary.compare(rates(samples, phase, SPLIT, size), phase)
        for key, name in arms.items():
            stats[name] = stats.pop(key)
        stats["early_delta_pct"] = baseline["median_delta_pct"]
        if phase == "pp":
            stats["passed"] &= stats["median_delta_pct"] > abs(stats["early_delta_pct"])
        out[phase] = stats
    return out


def check_arm(step, cmd, arm, asset, model, observed):
    """Compare every argument and switch with the corresponding instrumented arm."""
    argv, ref = step["argv"], observed["argv"]
    env = step["env"]
    check(arm in set(ORDER) and observed["name"].endswith("-"+arm)
          and cmd["argv"] == argv and argv[0] == asset["path"] and argv[4] == model
          and "--mtp" in argv and env == observed["env"]
          and cmd["env"] == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                                 **env), "wrong model, preflight or environment")
    for option in ("HC", "PANEL"):
        check(env["G01_TRIAL32_"+option] == str(int(arm == "extended")), "wrong MTP arm")
    expected = list(ref)
    expected[0] = asset["path"]
    root = Path(asset["path"]).parent
    expected[ref.index("--tokens-file")+1] = str(root/"tokens.json")
    expected[ref.index("--output")+1] = str(root/(step["name"]+".jsonl"))
    check(argv == expected, "different benchmark options")


def report(evidence):
    scope = evidence / RUN
    remote = scope / "remote"
    probe = routes.report(evidence)
    original = read(evidence/routes.RUN/"plan.json")
    plan, review, record = release(scope, PLAN, probe["window"])
    asset = plan["assets"]["bench"]
    proof = read(scope/"bench-compact.json")
    hip = sha256(device_payload(remote/"bench", proof)).hexdigest()
    qual = plan["qualification"]
    check(plan["source_plan"] == plan["route_plan"] == routes.PLAN and probe["verified"]
          and plan["source"] == probe["source"] == asset["identity"]["build_id"]
          and proof["sha256"] == asset["sha256"] != qual["probe"] == probe["binary"]
          and probe["hip_sha256"] == hip == qual["hip_sha256"]
          and qual["host_sha256"] == probe["executor_trial"]
          and sha(scope/"bench-compact.json") == plan["isa_receipt_sha256"],
          "timing binary and route witness do not match")
    for filename, pin in qual["source_sha256"].items():
        check(sha(scope/filename) == pin, "build input changed")
    tokens = read(remote/"tokens.json")
    check(probe["inputs"] == id_hash(tokens), "wrong physical IDs")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan, frontiers=routes.DEPTHS)
    trials = review["trials"]
    names = [f"bench-{i:02}-{arm}" for i, arm in enumerate(ORDER, 1)]
    check(plan["orders"] == [" ".join(ORDER)] and set(trials) == set(names)
          and [step["name"] for step in plan["work"]] == ["preflight-bench", *names], "missing walk")
    samples = []
    for step, arm in zip(plan["work"][1:], ORDER, strict=True):
        name = step["name"]
        cmd = read(remote/(name+"-command.json"))
        check_arm(step, cmd, arm, asset, plan["model_assets"]["qwen_q2"]["path"],
                  original["work"][1+routes.ORDER.index(arm)])
        path = remote/(name+".jsonl")
        _, matches = boundary.walk(path, "mtp", tokens, history["mtp"], trials[name],
                                   revision=plan["source"], frontiers=routes.DEPTHS)
        points = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["event"] == "walk_point"]
        clocks = {key: [p[key] for p in points] for key, _ in PHASES.values()}
        cost = boundary.resources(remote, name, frontiers=routes.DEPTHS)
        # Keep each timing, including slow ones. Pre-token polls only bound possible confounders.
        intervals = cost.pop("io_by_increment")
        cost["pre_token_median_hz"] = [median(r["pre_token_freq_hz"]) if r["pre_token_freq_hz"] else None
                                       for r in intervals]
        for field in ("pre_token_read_floor", "turn_read_ceiling"):
            cost[field] = [r[field] for r in intervals]
        samples.append(dict(name=name, **clocks, resources=cost,
                            mismatched_ids=[n for n, pair in zip(routes.DEPTHS, matches, strict=True) if not pair[0]],
                            mismatched_counts=[n for n, pair in zip(routes.DEPTHS, matches, strict=True) if not pair[1]]))
    stats = compare(samples, ORDER)
    checks = dict(pp=stats["pp"]["passed"], tg=stats["tg"]["passed"],
                  ids=not any(s["mismatched_ids"] for s in samples),
                  counts=not any(s["mismatched_counts"] for s in samples))
    return dict(schema=plan["schema"], source=probe["source"], binary=asset["sha256"], hip_sha256=hip,
                route_plan=routes.PLAN, window=record, inputs=probe["inputs"], order=ORDER, samples=samples,
                stats=stats, checks=checks, passed=all(checks.values()))


def table(data):
    rows = ["| End depth | Control PP | Extended PP | Change | Control TG | Extended TG | Change |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    spans = [(f"{n:,}", i, i+1) for i, n in enumerate(routes.DEPTHS)]
    spans.extend([("2K–12K", 0, SPLIT), ("14K–32K", SPLIT, len(routes.DEPTHS))])
    for label, lo, hi in spans:
        line = f"| {label} |"
        for phase, places in (("pp", 2), ("tg", 3)):
            values = rates(data["samples"], phase, lo, hi)
            a, b = [median(v for v, role in zip(values, ORDER, strict=True) if role == arm)
                    for arm in ("control", "extended")]
            line += f" {a:.{places}f} | {b:.{places}f} | {100*(b/a-1):+.3f}% |"
        rows.append(line)
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    result = report(args.evidence)
    print(table(result) if args.table else json.dumps(result, sort_keys=True, indent=2))
