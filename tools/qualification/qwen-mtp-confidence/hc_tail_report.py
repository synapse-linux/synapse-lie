#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the closed Halo HC numerical check. No device or model required."""
import argparse
import json
from pathlib import Path

from c1_attention import release
from c8_hc_gdn import RUN as PREVIOUS, PLAN as CONTROL
from halo_storage import budget, inventory
from hc_tail_gate import review
from report import check, read, sha

RUN = "g01-q2-hc-tail-numeric-20261217-r1"
PLAN = "eaf6ac74dddcfc2ede15b94d84997d8c9fdb5e51da46b463503caa822081a7ac"


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    previous = evidence/PREVIOUS
    prior = read(previous/"post-release.json")
    check(sha(previous/"plan.json") == CONTROL and prior == read(scope/"predecessor.log")
          and prior["release_sha256"] == sha(previous/"remote/release.json")
          and prior["strong_sha256"] == sha(previous/"remote/strong-closure.json"),
          "missing C8 predecessor")
    plan, saved, record = release(scope, PLAN, prior)
    check(read(scope/"submit.exit") == read(scope/"collect.exit") == read(scope/"post-release.exit") == 0,
          "failed transport")
    direct = review(remote, PLAN)
    check(json.loads(json.dumps(direct)) == saved == read(scope/"offline-review.json"),
          "independent numerical review drift")
    rows = (remote/"compare-fixture.stdout").read_bytes().splitlines()[:-1]
    compared = sum(c["rows"]*c["m"] for c in map(json.loads, rows))
    policy = plan["retention"]
    before = read(remote/"storage.json")["before_bytes"]
    after = read(scope/"inventory-final.log")
    phase = read(remote/"compare-fixture-exit.json")
    scratch = policy["profiler_scratch_bytes"]
    used = inventory(remote)
    budget(policy, before-scratch)
    check(after["logical_bytes"] == used and after["profiler_bytes"] == 0
          and after["profiler_limit_bytes"] == scratch and 0 <= phase["max_sampled_scratch"] <= scratch
          and after["min_free_bytes"] == policy["min_free_bytes"]
          and after["remaining_bytes"] == budget(policy, after["available_bytes"]-scratch, used),
          "space accounting mismatch")
    settled = int((scope/"space-settled.log").read_text().splitlines()[-1].split()[-3])
    check(settled >= policy["min_free_bytes"], "reserve lost")
    return dict(scope=RUN, source=plan["source"], fixture_sha256=plan["assets"]["fixture"]["sha256"],
                inputs=plan["inputs"], profiler_sha256=plan["profiler_sha256"], **record,
                gate=direct["gate"], trace_sha256=direct["trace_sha256"], output_floats_compared=compared,
                peak_cpu_mc=phase["peak_cpu_mc"], retention=dict(**after, before_bytes=before,
                settled_bytes=settled, volume_delta_bytes=settled-before,
                scratch_sample_max=phase["max_sampled_scratch"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2))
