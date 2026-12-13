#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the isolated pair-state experiment. No inference or device access."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess

import c8_positions
from c1_attention import release
from gdn_pair.compose import compose
from report import check, read, sha

PLAN = "eba6b55cd71bb429793a927db2fc15914b2d5dc17a098686ebdf4b0e4fc2d7fd"
PREVIOUS = dict(release_sha256="2d6e46061c5c52967195002a7ecebc9b3d90b7f3448d49e954101552ab2d0214",
                strong_sha256="d5e4706d60cffc91fc6d1ca86a66c1c5e4e9de204c76ea69350fee12e71ac4f9")
GATE = dict(blocks=6, both_orders=True, maximum_paired_median_pct=-1, paired_minimum_wins=10, warmups=4)
FIXTURE_REV = "d98062ae6ca81dddbcb3d94a532e1d908cc3b055"
RECURRENCE = "kernels/hip/qwen_flash/recurrent.hpp"


def summarize(rows):
    check(len(rows) == 30 and rows[0] == dict(trials=4, steps=16, raw=6291456, state=402653184,
                                               flush=25165824, guard=128, bit_fault=True)
          and rows[0]["bit_fault"] is True and rows[-1] == dict(final_state=226492416), "state coverage")
    for i, row in enumerate(rows[1:-1]):
        t = row["ms"]
        check(type(t) in (float, int) and isfinite(t) and t > 0 and
              row == dict(index=i, pending=int(i % 4 in (1, 2)), layers=36, ms=t), "invalid timing arm")
    samples = [row["ms"] for row in rows[5:-1]]
    pairs = [(samples[i], samples[i ^ 1]) for i in range(len(samples)) if i % 4 in (0, 3)]
    delta = [100 * (y/x-1) for x, y in pairs]
    ab, ba = median(delta[::2]), median(delta[1::2])
    wins = sum(d < 0 for d in delta)
    passed = (wins >= GATE["paired_minimum_wins"] and median(delta) <= GATE["maximum_paired_median_pct"]
              and max(ab, ba) < 0)
    return dict(plan_sha256=PLAN, exact=rows[0], final=rows[-1], gate=dict(GATE, passed=passed),
                chain=dict(control_ms=median(x for x, _ in pairs), candidate_ms=median(y for _, y in pairs),
                           paired_latency_pct=delta, median_pct=median(delta), ab_pct=ab, ba_pct=ba, wins=wins))


def control_symbols(isa):
    control, profile, fixture = (isa[k] for k in ("control", "profile", "fixture"))
    extra = set(fixture) - set(control)
    check(len(control) == 2 and control.keys() == profile.keys() and len(extra) == 1
          and "DeferredPairKernel" in next(iter(extra))
          and all(sum(k in name for name in control) == 1 for k in ("9GdnKernelILb1", "RestoreGdnStateKernel"))
          and all(profile[k]["code"] == v["code"] == fixture[k]["code"] for k, v in control.items()),
          "control device code mismatch")


def report(base):
    build = base / "g01-unified-gdn-pair-build-20261213-r1"
    scope = base / "g01-unified-gdn-pair-20261213-r1"
    plan, review, record = release(scope, PLAN, PREVIOUS)
    # The runner protects model file metadata even for fixtures. Check what actually ran.
    path = plan["assets"]["fixture"]["path"]
    check(plan["qualification"] == GATE and [x["argv"] for x in plan["work"]]
          == [[path, "--build-info"], [path]], "incorrect scope")
    for key, name in (("source_hashes", "fixture-hashes.json"), ("selected_isa", "selected-isa.json"),
                      ("compile_device", "pair.argv.json"), ("compile_argv", "fixture-build.argv.json"),
                      ("attribution", "attribution.json"), ("instrumented_body", "paired.inc")):
        check(sha(build/name) == plan[key+"_sha256"], name)
    # This sealed numerical screen predates the provider integration. Its
    # source is the original recurrence, even when the candidate changes it.
    recurrence = subprocess.check_output(["git", "show", f"{FIXTURE_REV}:{RECURRENCE}"],
                                         cwd=base.parent)
    hashes = read(build/"fixture-hashes.json")
    check(sha256(recurrence).hexdigest() == hashes.pop(RECURRENCE), "changed reference recurrence")
    for name, digest in hashes.items():
        check(sha(base.parent/name) == digest, "changed input " + name)
    fixture = Path(__file__).parent/"gdn_pair/fixture.cpp"
    check(sha(fixture) == plan["fixture_source_sha256"]
          and compose(recurrence) == (build/"paired.inc").read_text(), "source drift")
    attribution = c8_positions.report(base)
    check(read(build/"attribution.json") == json.loads(json.dumps(attribution)), "profile drift")
    counts, = re.findall(r"rejected\[steps\]=\{([0-9,]+)\}", fixture.read_text())
    check(list(map(int, counts.split(","))) == attribution["device_sample"]["mtp"]["rejected"],
          "wrong rejection schedule")
    isa = read(build/"selected-isa.json")
    control = base/"g01-unified-ssm-q2-native-20261213-r2"
    profile = base/"g01-unified-halo-c8-mtp-phase-20261212-r1"
    check(isa["bench_sha256"] == read(control/"plan.json")["assets"]["bench"]["sha256"]
          and isa["profile_sha256"] == read(profile/"plan.json")["assets"]["candidate"]["sha256"]
          and isa["fixture_sha256"] == plan["assets"]["fixture"]["sha256"] == sha(build/"gdn-fixture"),
          "unexpected binary")
    control_symbols(isa)
    rows = (scope/"remote/compare-fixture.stdout").read_text().splitlines()
    result = summarize([json.loads(s) for s in rows])
    check(result == review, "independent review mismatch")
    return dict(synthetic=True, model_throughput_valid=False, promoted=False, release=record, result=result,
                control_sha256=isa["bench_sha256"], binary_sha256=isa["fixture_sha256"],
                attribution_sha256=plan["attribution_sha256"], isa_sha256=plan["selected_isa_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(json.dumps(report(cli.parse_args().base), indent=2, sort_keys=True, allow_nan=False))
