#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 initial mapping comparison from sealed C1 captures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import context_owner as base
import lifecycle
import segments
from c1_attention import release
from report import check, read, sha

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "context/horizon"
RUN = "g01-q4-context-lifecycle-20261217-r1"
PLAN = "005812d4dbf0e081a3b28b2a841d020ce888a8039f082000d2efa3f615eca5d8"
FLAG = "LIE_DIAG_Q4_INITIAL_HINT"
ORDER = ("fixed-a", "sized-a", "sized-b", "fixed-b")
INTERVALS = (("2K", 0, 1), ("4–10K", 1, 5), ("12K", 5, 6), ("14K", 6, 7),
             ("16–20K", 7, 10))


def provenance(root, plan, prior):
    parent = root.with_name(segments.RUN)
    before = read(parent/"plan.json")
    proof = read(root/"proof.json")
    check(plan["label"] == RUN and plan["schema"] == "synapse-lie.q4-context-lifecycle.v1"
          and plan["historical_plan_sha256"] == sha(parent/"plan.json") == segments.PLAN
          and not plan["rehearsal"], "wrong experiment")
    for field in ("archived_outputs", "expected_counts", "storage", "model_assets",
                  "tokens_sha256", "reference_plan_sha256", "cpu_limit_mc", "time_limit_s"):
        check(plan[field] == before[field], "changed control "+field)
    check(plan["build_receipt_sha256"] == sha(root/"proof.json")
          and proof["binary_sha256"] == sha(root/"bench") == plan["assets"]["bench"]["sha256"]
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and proof["hip"] == prior["image"] and proof["base"] == prior["build"]
          and plan["runner_sha256"] == sha(root/"window.py")
          and plan["submit_sha256"] == sha(root/"submit.py"), "build mismatch")
    # The clone stops at the last complete page. Include the tail when
    # independently checking the identity of the complete device image.
    offset = plan["retention"]["stage_offset"]
    length = proof["bytes"]
    check(offset == proof["stage_offset"] and length == 0x26bb700
          and length > plan["retention"]["shared_bytes"], "invalid image range")
    with (root/"bench").open("rb") as binary:
        binary.seek(offset)
        digest = hashlib.sha256()
        for start in range(0, length, 1 << 20):
            part = binary.read(min(1 << 20, length-start))
            check(len(part) == min(1 << 20, length-start), "short device image")
            digest.update(part)
    check(digest.hexdigest() == proof["hip"], "device image changed")
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, "-B", str(SOURCES/"generate.py"), folder], check=True)
        for group, directory in (("generated", Path(folder)), ("horizon", SOURCES),
                                 ("objects", root), ("retained", parent)):
            for name, digest in proof[group].items():
                check(sha(directory/name) == digest, f"{group} mismatch {name}")
    ref = json.loads(json.dumps(before["work"]).replace(segments.RUN, RUN)
                     .replace("-eager-", "-fixed-").replace("-pages-", "-sized-"))
    for step in ref[1:]:
        step["env"][base.SWITCH] = "1"
        if "-sized-" in step["name"]:
            step["env"][FLAG] = "1"
    check(ref == plan["work"] and [s["name"] for s in ref[1:]] ==
          [f"timing-q4-{mode}-{arm}" for mode in ("ar", "mtp") for arm in ORDER],
          "unexpected ABBA or selector drift")
    return proof


def phases(run, sample):
    rows = []
    for point, owner, timing in zip(run["points"], run["owner"], sample["samples"], strict=True):
        acquire, close = owner["acquire_ns"], owner["close_ns"]
        check(point["depth"] == owner["depth"] and acquire > 0 and close > 0
              and acquire + close <= timing["outside"] + timing["queue"], "lifetime clocks")
        rows.append(dict(depth=point["depth"], acquire=acquire, close=close, restore=point["restore"],
                         combined=acquire+point["restore"]+close, request=point["request"],
                         pp=point["pp"], tg=point["tg"], growth=timing.get("growth", 0)))
    check([r["depth"] for r in rows] == list(range(2048, 20481, 2048)), "missing frontier")
    return rows


def compare(left, right):
    delta = {key:sum(y[key]-x[key] for x, y in zip(left, right, strict=True))
             for key in left[0] if key != "depth"}
    return delta


def paired(a, b):
    check([(r["depth"], r["mapped"]) for r in a["owner"]] ==
          [(r["depth"], r["mapped"]) for r in b["owner"]], "different final mapping")
    check([(r["depth"], r["payload"]) for r in a["points"]] ==
          [(r["depth"], r["payload"]) for r in b["points"]], "different checkpoints")
    fixed, sized = a["durations"], b["durations"]
    check([r["depth"] for r in fixed if r["growth"]] == [12288, 14336, 16384, 18432, 20480]
          and not any(r["growth"] for r in sized), "growth mismatch")
    intervals = {label:compare(fixed[i:j], sized[i:j]) for label, i, j in INTERVALS}
    last = intervals["16–20K"]
    full = compare(fixed, sized)
    check(all(sum(group[k] for group in intervals.values()) == value for k, value in full.items()),
          "overlap or omission across intervals")
    full["load"] = b["ns"]["load"] - a["ns"]["load"]
    full["load_and_jobs"] = full["load"] + full["request"]
    return dict(intervals=intervals, full=full, passed=last["restore"] < 0 and
                last["combined"] <= 0 and last["request"] <= 0)


def report(evidence, validation):
    prior = segments.report(evidence, validation)
    root = evidence / RUN
    remote = root / "remote"
    plan, review, record = release(root, PLAN, prior["window"])
    proof = provenance(root, plan, prior)
    check(subprocess.check_output([sys.executable, "-B", str(SOURCES/"review.py")])
          == (remote/"review.py").read_bytes() and plan["review_sha256"] == sha(remote/"review.py"),
          "reviewer mismatch")
    replay = subprocess.check_output([sys.executable, "-I", "-B", str(remote/"review.py"),
                                      str(remote), PLAN])
    check(replay == (remote/"review.stdout").read_bytes() and review["exact"], "review mismatch")
    storage = base.mtp_waits.retained(root, evidence/base.CONTROL/"remote", plan)
    modes = {}
    for mode in ("ar", "mtp"):
        runs, clocks, comparisons = {}, {}, {}
        for arm in ORDER:
            key = f"timing-q4-{mode}-{arm}"
            run, clocks[arm] = segments.measure(remote, key, plan, review["runs"][key])
            sample = lifecycle.arm(remote/key, run)
            run.update(durations=phases(run, sample), start_residency=sample["start_residency"],
                       ready_io_bounds=sample["ready_io_bounds"])
            runs[arm] = run
        for tag in "ab":
            a, b = "fixed-"+tag, "sized-"+tag
            details = paired(runs[a], runs[b])
            changes = []
            for x, y in zip(clocks[a], clocks[b], strict=True):
                reads, credits = base.mtp_waits.differences(x, y)
                changes.append(dict(read_offsets=reads, credits=credits))
            comparisons[tag] = dict(details, changes=changes)
        modes[mode] = dict(runs=runs, pairs=comparisons,
                           passed=all(p["passed"] for p in comparisons.values()))
    return dict(schema="g01.q4.context-horizon.v1", promoted=False, build=proof["base"],
                binary=proof["binary_sha256"], image=proof["hip"], window=record, storage=storage,
                criterion=plan["qualification"]["criterion"], modes=modes)


def table(data):
    yield "| Mode | Pair | Acquire | Restore | Close | Combined | Requests | PP 2–20K | TG 2–20K | Requests 2–20K | Load + jobs 2–20K | Gate |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    for mode, value in data["modes"].items():
        for tag, pair in value["pairs"].items():
            cols = [mode.upper(), tag]
            for group, keys in ((pair["intervals"]["16–20K"], ("acquire", "restore", "close", "combined", "request")),
                                (pair["full"], ("pp", "tg", "request", "load_and_jobs"))):
                cols.extend(f"{group[k]/1e6:+.2f}" for k in keys)
            cols.append("pass" if pair["passed"] else "fail")
            yield "| "+" | ".join(cols)+" |"
    yield ""
    yield "Per-pair client deltas in ms, summed within each interval. Both arms use the same stride through 10K."
    yield ""
    yield "| Mode | Pair | 2K | 4–10K | 12K | 14K | 16–20K |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for mode, value in data["modes"].items():
        for tag, pair in value["pairs"].items():
            deltas = [pair["intervals"][label]["request"] for label, _, _ in INTERVALS]
            yield "| "+mode.upper()+" | "+tag+" | "+" | ".join(f"{n/1e6:+.2f}" for n in deltas)+" |"
    yield ""
    yield "First 2K increment in execution order. PP and TG use tokens/s. Load covers the process up to core readiness."
    yield ""
    yield "| Mode | Arm | Load s | Resident model GiB at launch | Missing PLE pages | PP | TG | PP ms | Exposed read wait ms | PP minus wait ms |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for mode, value in data["modes"].items():
        for arm in ORDER:
            run = value["runs"][arm]
            first = run["points"][0]
            pp, tg, wait = first["pp"], first["tg"], first["wait"]
            check(0 <= wait <= pp and first["depth"] == 2048, "invalid reader interval")
            yield (f'| {mode.upper()} | {arm} | {run["ns"]["load"]/1e9:.2f} | '
                   f'{run["start_residency"]["model"]/(1<<30):.2f} | {first["missing"]} | '
                   f'{2048e9/pp:.2f} | {128e9/tg:.2f} | {pp/1e6:.2f} | '
                   f'{wait/1e6:.2f} | {(pp-wait)/1e6:.2f} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence, args.validation)
    if args.check_table:
        check(args.check_table.read_text().count("\n".join(table(data))) == 1, "table mismatch")
    print(json.dumps(data, indent=2))
