#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare model-local Q2 prefill defaults with the prior opt-in GPU witnesses."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_attention import release
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_boundary_state as state
import c1_q2_integrated as bench
from report import check, read, sha

PLAN = "8bf323893e5691fdb81308c3dbef975bcc25d5a38db6e7569c40d255dec56434"
RUN = "g01-q2-boundary-default-20261218-r1"
BUILD = "1a271e3396000b42a94f7e5f9fa0f45125a6b31b"
ORDER = ("ar", "control", "panel", "hc", "default")


def switches(env, arm):
    expected = {bench.FLAGS + k: "0" for k, variant in (("HC", "hc"), ("PANEL16", "panel"))
                if arm not in ("ar", "default", variant)}
    actual = {k: v for k, v in env.items() if k.startswith((bench.FLAGS, "G01_"))}
    check(arm in ORDER and expected == actual, "default replay must use opt-outs only")


def check_controls(current, previous):
    """Compare every submission and state against the same prior route."""
    check(set(current) == set(previous) == set(boundary.PROBES), "incomplete comparison")
    return {new: current[old] == previous[old] for old, new in zip(boundary.PROBES, ORDER, strict=True)}


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    prior = state.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    check(prior["verified"] and plan["source_plan"] == plan["state_plan"] == state.PLAN
          and plan["bench_plan"] == prior["bench_plan"] and plan["http_plan"] == prior["http_plan"]
          and plan["source"] == plan["assets"]["probe"]["identity"]["build_id"] == BUILD
          and plan["orders"] == [" ".join(ORDER)] and len(plan["work"]) == 6
          and plan["work"][0]["name"] == "preflight-probe", "default probe provenance")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "changed build input")
    proof = read(scope/"probe-compact.json")
    hip = sha256(device_payload(remote/"probe", proof)).hexdigest()
    check(len(proof["objects"]) == 47 and sha(remote/"probe") == proof["sha256"]
          and proof["sha256"] != prior["binary"], "expected a new probe")
    data = state.inspect_walks(evidence, remote, plan, review, record, proof, hip, ORDER, switches)
    check(data["inputs"] == prior["inputs"], "changed corpus")
    same = check_controls(data["probes"], prior["probes"])
    data["checks"]["prior_routes_and_state"] = all(same.values())
    data.update(verified=all(data["checks"].values()), state_plan=state.PLAN,
                same_device_images=hip == prior["hip_sha256"], same_controls=same,
                roles=dict(zip(ORDER, boundary.PROBES, strict=True)))
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, indent=2))
