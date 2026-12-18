#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cold Q2 release-allocation HC, with the next restored block held as a control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_boundary_default as selection
import c1_q2_routes32 as routes
import c1_q2_timing32 as timing
from c8_retained import id_hash
from report import check, read, sha

PLAN = "d4f00fa7ae145fc45166c5fb3a95f3200f7216e6dc716670747cebcc80f62f6e"
RUN = "g01-q2-first-release-20261218-r1"
DEPTHS = (2048, 4096)
PROBES = ("ar", "control", "first")
ORDER = tuple({"auto": "control", "both": "first", "ar": "ar"}[k] for k in boundary.CONTROL)
FLAG = "G01_TRIAL_FIRST_HC"


def score(samples):
    rows = boundary.paired_timings(samples, frontiers=DEPTHS)
    for row in rows:
        for phase in ("pp", "tg"):
            metric = row[phase]
            metric["control"] = metric.pop("auto")
            metric["first"] = metric.pop("both")
    cold, restored = rows
    pp = cold["pp"]
    # Restored PP is a noise control. It cannot establish a second speedup.
    del restored["pp"]["passed"]
    pp["passed"] &= pp["median_delta_pct"] > abs(restored["pp"]["median_delta_pct"])
    return rows, dict(pp=pp["passed"], tg=all(row["tg"]["passed"] for row in rows))


def states(probes, prior):
    check(set(probes) == set(PROBES), "missing first-block probe")
    ar, control, candidate = [probes[k] for k in PROBES]
    for probe in probes.values():
        check(len(probe["calls"]) == len(probe["state"]) == 2, "wrong boundary count")
    paired, plain = [36, 0, 46, 46], [36, 46, 0, 0]
    checks = dict(through_4k=ar["calls"] == prior["ar"]["calls"][:2]
                  and control["calls"] == prior["control"]["calls"][:2],
                  routes=ar["calls"] == candidate["calls"] == [paired, paired]
                  and control["calls"] == [plain, paired],
                  logits=True, mtp_state=True)
    for a, b, c in zip(ar["state"], control["state"], candidate["state"], strict=True):
        check(a["sections"] == 128 and b["sections"] == c["sections"] == 135, "section count")
        checks["logits"] &= a["logits"] == b["logits"] == c["logits"]
        checks["mtp_state"] &= b["state_sha256"] == c["state_sha256"]
    return checks


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    last = timing.report(evidence)
    probe = routes.report(evidence)
    plan, review, record = release(scope, PLAN, last["window"])
    check(last["checks"]["ids"] and last["checks"]["counts"] and probe["verified"]
          and plan["source_plan"] == plan["timed_plan"] == timing.PLAN
          and plan["route_plan"] == routes.PLAN and plan["source"] == probe["source"]
          and plan["orders"] == [" ".join(ORDER), " ".join(PROBES)], "predecessor drift")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "private source changed")
    old, rebuilt, src, obj, trial = (scope/"host.log").read_text().split()
    check(old == rebuilt == probe["executor_control"] and src == probe["original_source_sha256"]
          and obj == sha(scope/"executor.cpp.o") != old and trial == sha(scope/"executor.cpp") != src,
          "unexpected host relink")
    binaries = {}
    for kind in ("bench", "probe"):
        path = scope/(kind+"-compact.json")
        image = read(path)
        binaries[kind] = image["sha256"]
        check(sha(path) == plan["isa_receipt_sha256"][kind]
              and plan["assets"][kind]["identity"]["build_id"] == plan["source"]
              and plan["assets"][kind]["sha256"] == binaries[kind]
              and sha256(device_payload(remote/kind, image)).hexdigest() == probe["hip_sha256"],
              "device or binary identity changed")
    check(binaries["bench"] != binaries["probe"], "instrumented timing")
    tokens = read(remote/"tokens.json")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan, frontiers=DEPTHS)
    names = [f"{kind}-{i:02}-{arm}" for kind, arms in (("bench", ORDER), ("probe", PROBES))
             for i, arm in enumerate(arms, 1)]
    trials = review["trials"]
    check([k["name"] for k in plan["work"]] == ["preflight-bench", "preflight-probe", *names]
          and set(names) == set(trials), "wrong walks")
    probes, parity, costs, samples = {}, {}, {}, []
    for step in plan["work"][2:]:
        name, argv = step["name"], step["argv"]
        kind, _, arm = name.split("-")
        env = read(remote/(name+"-command.json"))["env"]
        check(argv[0] == plan["assets"][kind]["path"] and argv[4] == plan["model_assets"]["qwen_q2"]["path"]
              and ("--mtp" in argv) == (arm != "ar")
              and env == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                              **step["env"]) and env.pop(FLAG) == str(int(arm == "first")), "changed arm")
        mode = "ar" if arm == "ar" else "mtp"
        selection.switches(env, "ar" if arm == "ar" else "default")
        t = trials[name]
        clocks, parity[name] = boundary.walk(remote/(name+".jsonl"), mode, tokens, history[mode], t,
                                              revision=plan["source"], frontiers=DEPTHS)
        lines = (remote/(name+".stderr")).read_text().splitlines()
        if kind == "bench":
            check(not any(l.startswith("G01_") for l in lines), "audit in timed walk")
            samples.append(clocks)
            costs[name] = boundary.resources(remote, name, frontiers=DEPTHS)
        else:
            observed = boundary.submissions(lines, "ar" if mode == "ar" else "both",
                                             frontiers=DEPTHS, capture_from=2048)
            probes[arm] = observed
            check(t["chunks"] == [[n, 0, *c] for n, c in zip(DEPTHS, observed["calls"], strict=True)]
                  and t["logits"] == [r["logits"] for r in observed["state"]]
                  and t["parts"] == sum(r["sections"] for r in observed["state"]), "independent review")
    rows, checks = score(samples)
    checks.update(states(probes, probe["probes"]))
    checks.update(ids=all(ok[0] for group in parity.values() for ok in group),
                  counts=all(ok[1] for group in parity.values() for ok in group))
    return dict(schema=plan["schema"], source=probe["source"], binaries=binaries, hip_sha256=probe["hip_sha256"],
                window=record, parent=timing.PLAN, order=ORDER, inputs=id_hash(tokens),
                trial_source_sha256=trial, trial_object=obj, probes=probes, resources=costs,
                timings=rows, matches=parity, checks=checks, passed=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    print(boundary.table(data, ("control", "first")) if args.table else json.dumps(data, sort_keys=True, indent=2))
