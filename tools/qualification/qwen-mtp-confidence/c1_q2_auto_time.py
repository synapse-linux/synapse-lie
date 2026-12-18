#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile automatic Q2 prompt timings with the same build's state and the original walk."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import correlation, median

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_boundary_default as selection
from c8_retained import id_hash
import halo_release_audit as audit
from report import check, read, sha

PLAN = "660d6bb0d246228eb1bde023fa0ef30803a59ec22cd32414f9c2a31446d7bcef"
RUN = "g01-q2-boundary-auto-time-20261218-r1"
# The previous timed experiment used unset controls and explicit opt-ins.
# In this build the control must disable both paths and the trial sets neither.
ROLES = {"auto": "control", "both": "default", "ar": "ar"}
ORDER = tuple(ROLES[k] for k in boundary.CONTROL)


def score(samples, order):
    """Reuse the original pair order and thresholds. Keep the two stages independent."""
    check(tuple(order) == ORDER, "wrong timing order")
    rows = boundary.paired_timings(samples)
    for row in rows:
        for phase in ("pp", "tg"):
            metric = row[phase]
            for key in ("auto", "both"):
                metric[ROLES[key]] = metric.pop(key)
    return rows, {key: all(t[key]["passed"] for t in rows[-2:]) for key in ("pp", "tg")}


def historical_bands(rows):
    """Split the earlier 256K walk at the last two probed frontiers and longer depths."""
    check([r["frontier"] for r in rows] == list(range(2048, 262145, 2048)), "incomplete history")
    result = []
    for start, end in ((4, 6), (6, 16), (16, 32), (32, 64), (64, 128)):
        band = rows[start:end]
        clocks = {k: audit.elapsed(band, k, "pp") for k in ("published", "retained", "unified")}
        result.append(dict(first=band[0]["frontier"], last=band[-1]["frontier"], increments=len(band),
                           slower=sum(r["unified"]["pp"] < r["published"]["pp"] for r in band),
                           seconds=clocks, unified_minus_published=clocks["unified"] - clocks["published"],
                           unified_minus_retained=clocks["unified"] - clocks["retained"]))
    return result


def historical_report(evidence):
    name = "unified-walk256k-2026-12-12"
    path = audit.VALIDATION / ("g01-halo-" + name + ".json")
    check(sha(path) == audit.PINS[name], "different long walk")
    proof = read(path)
    audit.walk(proof, evidence)
    return dict(sha256=audit.PINS[name], builds=proof["builds"], uncertainty=proof["uncertainty"],
                q2_mtp_pp=historical_bands(proof["cases"]["q2-mtp"]["rows"]))


def frequency_summary(samples, costs):
    """Descriptive only. Compare like depths, without filtering or rescaling the rates."""
    result = []
    for i, depth in enumerate(boundary.FRONTIERS):
        turns = [r["io_by_increment"][i] for r in costs.values()]
        check(len(turns) == len(samples) == len(ORDER), "missing sampled turn")
        freq = [median(t["pre_token_freq_hz"]) if t["pre_token_freq_hz"] else None for t in turns]
        values = [s[i]["pp"] for s in samples]
        x, y = freq[1:-1], values[1:-1]
        # Only the first four increments share the same selection in both MTP arms.
        common = depth <= 8192 and None not in x and len(set(x)) > 1 and len(set(y)) > 1
        result.append(dict(frontier=depth, median_hz=freq,
                           mtp_pp_r=correlation(x, y) if common else None))
    return result


def report(evidence):
    scope = evidence / RUN
    remote = scope / "remote"
    probe = selection.report(evidence)
    plan, review, record = release(scope, PLAN, probe["window"])
    asset = plan["assets"]["bench"]
    proof = read(scope/"bench-compact.json")
    hip = sha256(device_payload(remote/"bench", proof)).hexdigest()
    check(plan["state_plan"] == plan["source_plan"] == selection.PLAN and probe["verified"]
          and plan["source"] == probe["source"] == asset["identity"]["build_id"]
          and proof["sha256"] == asset["sha256"] != probe["binary"] and hip == probe["hip_sha256"]
          and sha(scope/"bench-compact.json") == plan["isa_receipt_sha256"],
          "timed build does not match the probe")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "build input changed")
    tokens = read(remote/"tokens.json")
    check(probe["inputs"] == id_hash(tokens), "different physical prompt")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan)
    trials = review["trials"]
    names = [f"bench-{i:02}-{arm}" for i, arm in enumerate(ORDER, 1)]
    check(plan["orders"] == [" ".join(ORDER)] and set(trials) == set(names)
          and [step["name"] for step in plan["work"]] == ["preflight-bench", *names], "missing walk")
    samples, costs, parity = [], {}, {}
    for step, arm in zip(plan["work"][1:], ORDER, strict=True):
        name, argv = step["name"], step["argv"]
        env = read(remote/(name+"-command.json"))["env"]
        check(argv[0] == asset["path"] and argv[4] == plan["model_assets"]["qwen_q2"]["path"]
              and ("--mtp" in argv) == (arm != "ar")
              and env == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                              **step["env"]), "changed executable, mode, model or environment")
        selection.switches(env, arm)
        mode = "ar" if arm == "ar" else "mtp"
        clocks, parity[name] = boundary.walk(remote/(name+".jsonl"), mode, tokens, history[mode],
                                              trials[name], revision=plan["source"])
        costs[name] = boundary.resources(remote, name)
        samples.append(clocks)
    timings, checks = score(samples, ORDER)
    checks.update(ids=all(ok[0] for group in parity.values() for ok in group),
                  counts=all(ok[1] for group in parity.values() for ok in group))
    return dict(schema=plan["schema"], source=plan["source"], window=record, inputs=probe["inputs"],
                state_plan=selection.PLAN, order=ORDER, binary=asset["sha256"], hip_sha256=hip,
                historical=historical_report(evidence), clocks=frequency_summary(samples, costs),
                timings=timings, resources=costs, matches=parity, checks=checks, passed=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    print(boundary.table(data, ("control", "default")) if args.table else json.dumps(data, sort_keys=True, indent=2))
