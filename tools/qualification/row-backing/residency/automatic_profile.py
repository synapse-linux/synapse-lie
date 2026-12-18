#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the two matched Q4 automatic profile experiments on the original weights."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import late_gates as late
from late.profile import instrument, review
from report import check, read, sha

RUN = "g01-q4-profile-routing-20261217-r1"
PLAN = "87b5a7587be435d2c4c8fb1eff2a8ac92efa102beb4cb7823afbf12fd71986a7"
FLAGS = ("Q4_DEFER_RESIDUAL", "Q4_MXFP4_WIDE_DOWN", "Q4_WIDE_MIXED_TILES",
         "Q4_WIDE_PAIR", "GDN_PREFILL_FUSED")
ORDER = ("ar-base-a", "ar-trial-a", "mtp-trial-a", "mtp-base-a",
         "mtp-base-b", "mtp-trial-b", "ar-trial-b", "ar-base-b")


def commands(parent):
    work = [parent[0]]
    for name in ORDER:
        mode, variant, _ = name.split("-")
        base = parent[1 if mode == "ar" else 5]
        old = "timing-q4-" + mode + "-fixed-a"
        check(base["name"] == old, "wrong historical comparison")
        step = json.loads(json.dumps(base).replace(old, "timing-q4-"+name))
        for flag in FLAGS:
            check(step["env"].pop("LIE_QWEN_"+flag) == "1", "missing parent override")
        step["env"][instrument.SWITCH] = str(int(variant == "trial"))
        work.append(step)
    return work


def dispatch(samples):
    check(len(samples) == 10, "missing profile frontier")
    for row in samples:
        check(len(row) == 9 and all(type(v) is int for v in row), "bad selector sample")
    return samples


def observations(name, selected, runs, jobs, mode_counts, output_ids):
    """Check independent raw and review observations before acting on timings."""
    mode, variant, _ = name.split("-")
    verified = []
    for i, (row, sample, job, expected, target) in enumerate(
            zip(dispatch(selected), runs, jobs, mode_counts, output_ids, strict=True)):
        start, mtp, shared, automatic, mask, panel, hc, down, last = row
        active = int(i < 4 or variant == "trial")
        check(start == i*2048 and mtp == shared == int(mode == "mtp")
              and automatic == active and mask == 31*active and down+last == 48*active,
              "profile drift "+name)
        fused = i < 4 or (active and not mtp)
        check((panel, hc) == ((36, 47) if fused else (0, 0)), "GDN or HC changed "+name)
        ids = job["output_ids"]
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        changed = [j for j, (a, b) in enumerate(zip(ids, target, strict=True)) if a != b]
        counts = [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
        check(len(ids) == 128 and digest == sample["output_sha256"]
              and sample["first_difference"] == next(iter(changed), None)
              and sample["differences"] == len(changed)
              and sample["counts"] == counts and sample["counts_equal"] == (counts == expected),
              "review/output disagreement")
        verified.append(dict(output_sha256=digest, counts=counts, changed=len(changed),
                             first=sample["first_difference"], counts_equal=counts == expected))
    return verified


def exact(rows):
    return all(r["changed"] == 0 and r["counts_equal"] for r in rows)


def paired(a, b, total_pages):
    """Apply the predeclared timing, quality and comparability tests independently."""
    for r in (a, b):
        check(len(r["outputs"]) == 10 and exact(r["outputs"][:4]), "early drift")
        check([p["depth"] for p in r["points"]] == list(range(2048, 20481, 2048))
              and [p["depth"] for p in r["points"] if p["growth_ns"]] ==
              [12288, 14336, 16384, 18432, 20480], "unexpected mapping growth")
    check(a["dispatch"][:4] == b["dispatch"][:4] and
          [(p["mapped"], p["payload"]) for p in a["points"]] ==
          [(p["mapped"], p["payload"]) for p in b["points"]], "control mismatch")
    ids = all(x["output_sha256"] == y["output_sha256"]
              for x, y in zip(a["outputs"], b["outputs"], strict=True))
    counts = all(x["counts"] == y["counts"] for x, y in zip(a["outputs"], b["outputs"], strict=True))
    control, trial = a["late"], b["late"]
    timing = late.compare(control, trial)
    missing = abs(trial["missing"] - control["missing"])
    resident = abs(b["resident_before"] - a["resident_before"])
    check(0 <= missing <= total_pages and total_pages > 0, "invalid page count")
    matched = resident <= 4 << 30 and 10*missing <= total_pages
    eligible = matched and ids and counts
    archive = exact(b["outputs"])
    return dict(delta=timing["delta"], timing_pass=timing["passed"],
                archive_pass=archive, same_ids=ids, same_counts=counts,
                resident_difference=resident, missing_difference=missing, same_residency_band=matched,
                comparable=eligible, passed=eligible and archive and timing["passed"])


def report(evidence, validation):
    prior = late.horizon.report(evidence, validation)
    check(prior == read(validation/"g01-halo-q4-context-horizon-2026-12-17.json"), "parent mismatch")
    predecessor = read(validation/"g01-halo-q4-late-prefill-2026-12-17.json")
    check(predecessor["window"]["plan_sha256"] == late.PLAN, "wrong release")
    root = evidence/RUN
    remote = root/"remote"
    plan, receipt, record = late.release(root, PLAN, predecessor["window"])
    proof, inherited = late.host_overlay(
        root, plan, prior, label=RUN, schema="synapse-lie.q4-automatic-profile.v1",
        header="chunk.h", generator=instrument)
    check(commands(inherited) == plan["work"], "wrong command, order or override")
    check(review.compose((evidence/late.horizon.RUN/"review.py").read_bytes()).encode()
          == (remote/"review.py").read_bytes() and plan["review_sha256"] == sha(remote/"review.py"),
          "unexpected reviewer")
    replay = subprocess.check_output([sys.executable, "-I", "-B", str(remote/"review.py"),
                                      str(remote), PLAN])
    check(replay == (remote/"review.stdout").read_bytes(), "review drift")
    storage = late.horizon.base.mtp_waits.retained(root, evidence/late.horizon.base.CONTROL/"remote", plan)
    layouts, targets = late.geometry.geometry(read(remote/"tokens.json"),
                                             evidence/"g01-unified-ple-hold-20261216-r1/rows.json")
    surveyed = sum(row["pages"] for row in layouts[4:])
    runs = {}
    for name in ORDER:
        key = "timing-q4-" + name
        checked = receipt["runs"][key]
        summary, _ = late.measure_step(remote, key, plan, checked, layouts, targets, dispatch)
        jobs = [r for r in map(json.loads, (remote/(key+".jsonl")).read_bytes().splitlines())
                if r["event"] == "job"]
        mode = name.split("-")[0]
        summary["outputs"] = observations(name, summary["dispatch"], checked, jobs,
                                          plan["expected_counts"]["q4-"+mode], plan["archived_outputs"])
        summary["early"] = late.times(summary["points"][:4])
        summary["late"] = late.times(summary["points"][4:])
        runs[name] = summary
    check(receipt["exact"] == all(exact(r["outputs"]) for r in runs.values()), "exactness drift")
    pairs = {}
    for mode in ("ar", "mtp"):
        for tag in "ab":
            a, b = [runs[f"{mode}-{kind}-{tag}"] for kind in ("base", "trial")]
            pairs[mode+"-"+tag] = paired(a, b, surveyed)
    return dict(schema="g01.q4.automatic-profile.v1", promoted=False, build=proof["base"],
                binary=proof["binary_sha256"], image=proof["hip"], window=record, storage=storage,
                criterion=plan["qualification"]["criterion"], surveyed=surveyed, runs=runs, pairs=pairs)


def table(data):
    yield "| Walk | Load s | GDN / HC / wide down | PP tok/s | TG tok/s | PP wait ms | Remaining PP median ms | Exact ID sets / counts |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for name in ORDER:
        run = data["runs"][name]
        s = run["late"]
        late_calls = sorted({(x[5], x[6], x[7]+x[8]) for x in run["dispatch"][4:]})
        calls = ", ".join(" / ".join(map(str, r)) for r in late_calls)
        identical = sum(not r["changed"] for r in run["outputs"][4:])
        counts = sum(r["counts_equal"] for r in run["outputs"][4:])
        yield (f'| {name} | {run["load_ns"]/1e9:.2f} | {calls} | {6*2048e9/s["pp_ns"]:.2f} | '
               f'{6*128e9/s["tg_ns"]:.3f} | {s["pp_wait_ns"]/1e6:.2f} | '
               f'{s["median_other_ns"]/1e6:.2f} | {identical}/6 · {counts}/6 |')
    yield ""
    yield "Trial minus base in ms. The two residency differences are absolute values."
    yield ""
    yield "| Pair | PP | Remaining PP median | TG | Client | Start GiB | Missing pages / surveyed | Timing | Comparable |"
    yield "|---|---:|---:|---:|---:|---:|---:|---|---|"
    for key, row in data["pairs"].items():
        fields = ("pp_ns", "median_other_ns", "tg_ns", "request_ns")
        ms = " | ".join(f"{row['delta'][k]/1e6:+.2f}" for k in fields)
        timing = "pass" if row["timing_pass"] else "fail"
        comparable = "yes" if row["comparable"] else "no"
        yield (f'| {key} | {ms} | {row["resident_difference"]/2**30:.2f} | '
               f'{row["missing_difference"]/data["surveyed"]:.2%} | {timing} | {comparable} |')
    yield ""
    yield "Median full-timer PP rate over two orders at each frontier, and first differing base token indices (zero-based). A dash indicates complete agreement with the archive."
    yield ""
    yield "| Depth | AR base | AR trial | MTP base | MTP trial | AR first a / b | MTP first a / b |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for i in range(10):
        speeds, drift = [], []
        for mode in ("ar", "mtp"):
            for kind in ("base", "trial"):
                arms = [data["runs"][f"{mode}-{kind}-{tag}"] for tag in "ab"]
                speeds.append(median(2048e9/r["points"][i]["pp_ns"] for r in arms))
                if kind == "base":
                    first = [r["outputs"][i]["first"] for r in arms]
                    drift.append(" / ".join(str(x) if x is not None else "–" for x in first))
        yield (f"| {2*(i+1)}K | " + " | ".join(f"{v:.2f}" for v in speeds)
               + " | " + " | ".join(drift) + " |")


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
