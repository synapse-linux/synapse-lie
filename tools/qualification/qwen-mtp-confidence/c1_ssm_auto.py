#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Qualify the default Q2 provider against the previous unchanged release recipe."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

import c1_ssm_walk as walk
from c1_attention import release
from report import check, read, sha

PLAN = "a4396d8bf9afeb85683c0d2603d3404bdaf9fdc75af49be785e13acace3daa8c"
SOURCE = "4df7fe6a30a93f442ecd055590c0d6da41b7db60"
SCOPE = "g01-unified-ssm-auto-walk8k-20261216-r1"
BUILD = "g01-unified-ssm-auto-build-20261216-r4"
RELEASE = (Path(__file__).resolve().parents[3] / "docs/benchmarks/models/"
           "qwen3.8-flash-next/strix-halo/release-2026-12-05/corpus-walk-256k.csv")
RELEASE_SHA = "e300e991359460e21610f2a7e1f4e3e8d23450fceb2faaefb12746a0e522f9b0"


def verify_work(plan, prior):
    """Both executables must receive exactly the same environment, with no long overrides."""
    work = plan["work"]
    check(len(work) == len(prior["work"]) + 1 and set(plan["assets"]) == set(walk.ARMS),
          "changed auto scope")
    env = prior["work"][1]["env"]
    check(not {walk.panel.SWITCH, walk.timing.attention.SWITCH}.intersection(env), "forced default")
    for step, arm in zip(work[:2], walk.ARMS, strict=True):
        base = prior["work"][0]
        path = str(Path(base["argv"][0]).parent.with_name(plan["label"])/arm)
        check(plan["assets"][arm]["path"] == path and
              step == dict(base, name="preflight-"+arm, argv=[path, "--build-info"]),
              "masked build check")
    for item, step in zip(work[2:], prior["work"][1:], strict=True):
        arm = step["name"].split("-")[3]
        path = plan["assets"][arm]["path"]
        binary = prior["assets"]["bench"]["path"]
        argv = [path if a == binary else a.replace(prior["label"], plan["label"]) for a in step["argv"]]
        check(argv.count(path) == 1 and item == dict(step, env=env, argv=argv),
              "unexpected command or environment "+step["name"])


def verify_launches(before, after):
    matched = 0
    for mode in walk.ORDERS:
        for arm in walk.ARMS:
            expected = before["results"][mode]["traces"][arm]
            actual = after["results"][mode]["traces"][arm]
            check(len(actual) == len(expected) == 4 and
                  [p["signature"] for p in actual] == [p["signature"] for p in expected],
                  "unmatched launch sequence "+mode+" "+arm)
            matched += len(actual)
    return matched


def verify_images(proof):
    """Keep the original GPU instructions and constants fixed across host dispatch changes."""
    audit = proof["audit"]
    check(audit["images"] == 47 and
          all(audit["identical_allocated"][section] == audit["images"]
              for section in (".text", ".rodata")) and
          proof["hip"] == proof["binaries"]["server"]["hip"] == proof["binaries"]["bench"]["hip"],
          "device code, constants or client images changed")


def report(evidence):
    control = evidence/"g01-unified-ssm-walk8k-20261213-r1"
    before = walk.report(evidence)
    prior = read(control/"plan.json")
    root = evidence/SCOPE
    remote = root/"remote"
    plan, sealed, window = release(root, PLAN, before["window"])
    check(plan["label"] == SCOPE and not plan["rehearsal"] and before["passed"] and sealed["exact"] and
          plan["parent_plan"] == plan["source_plan"] == walk.PLAN, "wrong comparison")
    for k in ("model_assets", "tokens_sha256", "qualification", "expected_counts", "archived_outputs",
              "page_probes", "probe_sha256", "orders", "cpu_limit_mc", "time_limit_s"):
        check(plan[k] == prior[k], "different "+k)
    verify_work(plan, prior)
    check(sha(root/"offline-review.json") == sha(remote/"review.stdout")
          and sha(root/"window.py") == plan["runner_sha256"], "review or runner changed")
    path = evidence/BUILD/"proof.json"
    proof = read(path)
    assets = plan["assets"]
    check(sha(path) == plan["isa_receipt_sha256"] and proof["build"] == SOURCE
          and proof["prior"] == before["binary"] == assets["base"]["sha256"],
          "wrong build receipt")
    verify_images(proof)
    for arm, source in (("base", prior["assets"]["bench"]), ("joint", proof["binaries"]["bench"])):
        check(all(assets[arm][k] == source[k] for k in ("sha256", "bytes", "identity")) and
              read(remote/f"preflight-{arm}.stdout") == source["identity"], "different build "+arm)
    check(assets["joint"]["identity"] == dict(assets["base"]["identity"], build_id=SOURCE),
          "build protocol changed")
    result = walk.evaluate(evidence, remote, plan, read(remote/"tokens.json"), sealed, automatic=True)
    return dict(**result, window=window, previous=before["window"], builds=proof,
                matched_launch_sequences=verify_launches(before, result))


def table(data):
    yield from walk.table(data, "Default")
    # These are historical single samples. Only the two contemporaneous
    # arms in walk.table above contribute to paired gains and acceptance.
    check(sha(RELEASE) == RELEASE_SHA, "published walk changed")
    with RELEASE.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["model"] == "q2" and r["prompt_tokens"] == "2048"]
    for mode in ("ar", "mtp"):
        row, = (r for r in rows if r["mode"] == mode)
        first = data["results"]["q2-"+mode]["frontiers"][0]
        check(first["frontier"] == 2048, "wrong historical comparison depth")
        for phase, column in (("pp", "prefill_tps"), ("tg", "decode_tps")):
            values = first[phase]["joint"]
            yield (f"| Q2 2K {mode.upper()} {phase.upper()} | "
                   f"{float(row['historical_'+column]):.2f} | {float(row[column]):.2f} | "
                   f"{median(first[phase]['base']):.2f} | {median(values):.2f} | "
                   f"{min(values):.2f}–{max(values):.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--stages", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    if args.stages:
        with args.stages.open("x", newline="") as stream:
            walk.trace.write_stages(data, stream)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
