#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the integrated C1 prompt path without counting instrumented timings."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_boundary_http as http
import c1_q2_integrated as bench
from report import check, read, sha

PLAN = "ba29d677947027a32a400d978f52184acba8fc2c8d5900f9831a68005d3201bf"
RUN = "g01-q2-boundary-state-20261218-r1"


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    prior = http.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    check(plan["bench_plan"] == bench.PLAN and plan["source_plan"] == boundary.PLAN
          and plan["http_plan"] == http.PLAN and plan["source"] == bench.BASE
          and plan["orders"] == [" ".join(boundary.PROBES)] and len(plan["work"]) == 6
          and plan["work"][0]["name"] == "preflight-probe", "probe provenance or order")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "changed relink input")
    proof = read(scope/"probe-compact.json")
    original = read(evidence/bench.RUN/"bench-compact.json")
    check(proof["objects"] == original["objects"] and proof["original"] == original["original"] and
          sha256(device_payload(remote/"probe", proof)).hexdigest() == bench.HIP and
          sha(remote/"probe") == proof["sha256"], "different benchmark or device objects")
    return inspect_walks(evidence, remote, plan, review, record, proof, bench.HIP,
                         boundary.PROBES, bench.switches)


def inspect_walks(evidence, remote, plan, review, record, proof, hip, names, verify_switches):
    """Use the same factorial roles before and after the default change."""
    tokens = read(remote/"tokens.json")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan)
    probes, parity = {}, {}
    trials = review["trials"]
    check(len(trials) == 5, "incomplete probe review")
    for index, (step, arm) in enumerate(zip(plan["work"][1:], boundary.PROBES, strict=True), 1):
        name = f"probe-{index:02d}-{names[index-1]}"
        check(step["name"] == name and step["argv"][0] == plan["assets"]["probe"]["path"]
              and step["argv"][4] == plan["model_assets"]["qwen_q2"]["path"], "unexpected probe")
        env = read(remote/(name+"-command.json"))["env"]
        check(env == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                          **step["env"]), "changed probe environment")
        verify_switches(env, names[index-1])
        mode = "ar" if arm == "ar" else "mtp"
        trial = trials[name]
        _, parity[arm] = boundary.walk(remote/(name+".jsonl"), mode, tokens, history[mode],
                                       trial, revision=plan["source"])
        probe = probes[arm] = boundary.submissions((remote/(name+".stderr")).read_text().splitlines(), arm)
        check(trial["chunks"] == [[n, 0, *c] for n, c in zip(boundary.FRONTIERS, probe["calls"], strict=True)]
              and trial["logits"] == [r["logits"] for r in probe["state"]]
              and trial["parts"] == sum(r["sections"] for r in probe["state"]), "probe review mismatch")
    witnesses = boundary.compare_probes(probes)
    checks = dict(ids=all(pair[0] for rows in parity.values() for pair in rows),
                  counts=all(pair[1] for rows in parity.values() for pair in rows),
                  routes=all(all(w["expected_calls"].values()) for w in witnesses),
                  mtp_state=all(all(w["same_mtp_state"].values()) for w in witnesses),
                  logits=all(all(w["same_logits"].values()) for w in witnesses))
    return dict(schema=plan["schema"], source=plan["source"], window=record, inputs=boundary.id_hash(tokens),
                binary=proof["sha256"], bench_plan=bench.PLAN, http_plan=http.PLAN, hip_sha256=hip,
                probes=probes, witnesses=witnesses, checks=checks, matches=parity, verified=all(checks.values()))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, indent=2))
