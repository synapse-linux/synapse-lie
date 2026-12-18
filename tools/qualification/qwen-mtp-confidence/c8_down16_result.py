#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 verifier comparison without inferring timings from probes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from c1_attention import release
from c1_hc_quality import device_payload
from c8_down16 import entry_points, check_launches
from c8_host_calls import host_calls
from c8_integrated_images import images, compare_sections
import c8_target_shapes as previous
from report import check, read, sha

PLAN = "b90f25f2cbd2fa132cd157a2fcb0d93c4f30e895df92a8b2bc402adf6c6adc3f"
RUN = "g01-q2-c8-wide-down-20261218-r1"
SWITCH = "LIE_DIAG_QWEN_Q2_VERIFY_DOWN16"


def report(evidence):
    root, prior = (evidence/name for name in (RUN, previous.RUN))
    source, control, predecessor = release(prior, previous.PLAN)
    plan, review, record = release(root, PLAN, predecessor)
    remote = root/"remote"
    replay = subprocess.check_output([sys.executable, "-B", remote/"review.py", remote, PLAN])
    check(replay == (remote/"review.stdout").read_bytes() and review["diagnostic_only"],
          "review mismatch")
    check(all(plan[k] == source[k] for k in ("tokens_sha256", "expected", "model_assets")),
          "workload mismatch")
    for d, p in ((root, plan), (prior, source)):
        check(sha(d/"probe-compact.json") == p["qualification"]["probe_receipt"],
              "changed probe inventory")
    proof = read(root/"probe-compact.json")
    payload = device_payload(remote/"probe", proof)
    old = read(prior/"probe-compact.json")
    before = device_payload(prior/"remote/probe", old)
    check(len(proof["objects"]) == 47, "unexpected HIP inventory")
    for (a, left), (b, right) in zip(images(before, old), images(payload, proof), strict=True):
        check(a == b, "different device object")
        compare_sections(left, right)
    names = entry_points(remote/"probe", previous.name)
    reference = source["work"][1]
    result = []
    for arm, (step, receipt) in enumerate(zip(plan["work"][1:], review["controls"], strict=True)):
        key = f"q2-mtpnarrow-{arm}-probe"
        expected = json.loads(json.dumps(reference).replace(previous.RUN, RUN).replace(previous.PROBE, key))
        expected["env"][SWITCH] = str(arm)
        check(step == expected, "different command or options")
        check(receipt["outputs"] == control["trial"]["outputs"]
              and receipt["frontiers"] == control["frontiers"], "different outputs or state")
        lines = (remote/(key+".stderr")).read_text().splitlines()
        audit = previous.prompt_audit(lines, receipt["grants"], control["trial"]["counts"])
        launches = host_calls(lines)
        resolved = previous.resolve(remote/"probe", launches)
        labels = {i: previous.name({"Kernel_Name": symbol}) for i, symbol in resolved.items()}
        check(all(names.get(i) == label for i, label in labels.items() if label in names.values()),
              "changed HIP entry point")
        for rows, width in zip(launches.values(), [16]*76+[15], strict=True):
            check_launches(rows, labels, width, bool(arm))
        downs = 3744 if arm else 7392
        check(receipt["counts"] == dict(quantize_q8_1=3696+downs, Q2DownRowsKernel=downs,
                                       Iq2CrossSliceGate=3696, MoeEpilogueKernel=7392),
              "unexpected totals")
        result.append(dict(joined=bool(arm), calls=len(launches), launches=receipt["counts"],
                           next_decode_widths=[g["width"] for g in receipt["grants"]], **audit))
    check(len(result) == 2, "missing arm")
    return dict(scope=RUN, build=plan["qualification"]["source"], release=record,
                matching_loadable_sections_in_images=47, identical_bundles=before == payload, diagnostic_only=True, identical_frontiers=True,
                reference_plan=previous.PLAN, arms=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), sort_keys=True, indent=2))
