#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pooled C8 comparisons with a separate acceptance decision per phase."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import c8_q4_prompt as original
import c8_q4_repeat as repeat
from c8_q4_prompt import digest, read, require

PLAN = "54bd8c9615cbcef49eed10646133ac50026a6834738fd836067c8cfd23d6cb71"
REPEAT = "3370f826f2d0aeb3d511dfd690d55eebf517215a07efd44dd334a92ff927377d"


def phase(off, on, tokens):
    require(len(off) == len(on) == 2 and all(type(t) is int and t > 0 for t in off+on), "two pairs")
    def percent(a, b):
        return 100 * (a-b)/b
    return dict(control=2e9*tokens/sum(off), candidate=2e9*tokens/sum(on),
                change=percent(sum(off), sum(on)), spread=percent(max(off), min(off)),
                pairs=[percent(a, b) for a, b in zip(off, on)],
                passed=all(a > b for a, b in zip(off, on)) and
                sum(off)*min(off) > sum(on)*max(off))


def summary(rows, mode):
    def pair(flag):
        return [rows[f"{mode}-{flag}-{i}"] for i in ("a", "b")]
    off, on = pair("off"), pair("on")
    baseline = rows["ar-off-a"]["outputs"]
    out = {}
    for key, n in (("pp", 16384), ("tg", 1024), ("wall", 1024)):
        out[key] = phase([x[key+"_ns"] for x in off], [x[key+"_ns"] for x in on], n)
    out["within_mode_matches"] = sum(x == y for a, b in zip(off, on)
                                     for x, y in zip(a["outputs"], b["outputs"], strict=True))
    out["ar_control_matches"] = sum(x == y for a in off+on
                                    for x, y in zip(a["outputs"], baseline, strict=True))
    out["stable_counts"] = all(a["counts"] == off[0]["counts"] for a in off+on)
    out["executor_calls"] = [a["batches"]+a["singles"] for a in off+on]
    return out


def job_times(groups, mode, flag):
    """Describe job variation. Only sample phase clocks enter the frozen decision."""
    jobs = [row["job_prefill_ns"] for window in groups
            for name, row in window["runs"].items() if name.startswith(f"{mode}-{flag}-")]
    require(len(jobs) == 4 and all(len(times) == 8 for times in jobs), "job count")
    values = [t for cohort in jobs for t in cohort]
    return dict(count=len(values), min_ns=min(values), median_ns=median(values),
                max_ns=max(values), per_user_median_ns=list(map(median, zip(*jobs, strict=True))))


def window(evidence, c, pin, previous_label, reviewer, *, phase_scores=True):
    from compare_frontiers import check_receipts
    from cut_report import image, verified_storage
    from frontiers import SOURCE
    from halo_storage import G01_RECEIPTS, G01_LEDGER_BYTES, G01_SEALED_BYTES
    import screen
    stage = evidence/c.LABEL
    root = stage/"remote"
    plan = read(stage/"plan.json")
    receipt = check_receipts(stage, pin, c.ORDER, bind_details=screen.bind_details)
    receipt["details"] = digest(root/"closure-details.json")
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage/(action+".exit")).read_text().strip() == "0", action)
    for name, result in read(root/"closure-details.json")["phases"].items():
        require(result.items() <= read(root/(name+"-exit.json")).items(), name+" recorded phase")
    limits = plan["retention"]
    before = limits["reconciled_bytes"]
    ceiling = G01_SEALED_BYTES + G01_LEDGER_BYTES
    previous = evidence/previous_label
    require(digest(previous/"remote/release.json") == plan["predecessor_release_sha256"] and
            digest(previous/"remote/strong-closure.json") == plan["predecessor_strong_sha256"] and
            read(previous/"settled.log")["registry"] == plan["registry_sha256"] and
            read(previous/"settled.log")["bytes_used"] == before and
            limits["campaign_limit_bytes"] == read(root/"admission.json")["storage"]["campaign_limit_bytes"]
            == ceiling and list(G01_RECEIPTS) == limits["keep"], "previous inventory")
    for label, files in limits["archived_receipts"].items():
        require(set(files) == set(G01_RECEIPTS) and
                all(digest(evidence/label/"remote"/k) == h for k, h in files.items()), "prior receipts")
    def sizes(entries):
        used, kept = sum(entries.values()), sum(entries[k] for k in G01_RECEIPTS)
        require(used <= limits["max_run_bytes"] and kept <= limits["retained_bytes"]
                and before+kept <= ceiling, "retention cap")
        return used, kept
    policy = SimpleNamespace(ACTIVE=limits["max_run_bytes"], RETAINED=limits["retained_bytes"],
                             export_sizes=sizes, G01_LIMIT_BYTES=ceiling, INVENTORY=before)
    storage = verified_storage(stage, policy, {p.name for p in root.iterdir()}-set(G01_RECEIPTS))
    proof = read(stage/"proof.json")
    require(digest(stage/"proof.json") == plan["build_receipt_sha256"] and
            digest(evidence/c.PARENT/"remote/plan.json") == SOURCE == plan["reference_plan_sha256"] and
            proof["source"] == c.BUILD and proof["hip"] == list(image(root/"bench")) and
            proof["sha256"]["bench"] == digest(root/"bench") and
            sha256(reviewer).hexdigest() == plan["review_sha256"], "build or review identity")
    rows = c.review(root, pin)
    require(rows == read(root/"review.stdout"), "review replay")
    for name in c.ORDER:
        jobs = (json.loads(line) for line in (root/(name+".jsonl")).read_bytes().splitlines())
        times = [job["prefill_ns"] for job in jobs if job["event"] == "job"]
        require(len(times) == 8 and all(type(t) is int and t > 0 for t in times), "job clocks")
        # Preserve these clocks to expose order drift. They include job overhead.
        rows[name]["job_prefill_ns"] = times
    result = dict(label=c.LABEL, source=c.BUILD, receipt=receipt, storage=storage, inputs=c.INPUT,
                  hip=proof["hip"], binaries=proof["sha256"], runs=rows)
    if phase_scores:
        result["modes"] = {mode: summary(rows, mode) for mode in ("ar", "mtp")}
    return result


def compare(first, second):
    for field in ("source", "binaries", "hip", "inputs"):
        require(first[field] == second[field], "identity mismatch in " + field)
    for a, b in zip(first["receipt"]["order"], second["receipt"]["order"], strict=True):
        mode_a, arm_a = a.split("-", 1)
        mode_b, arm_b = b.split("-", 1)
        require({mode_a, mode_b} == {"ar", "mtp"} and arm_a == arm_b,
                "expected counterbalanced mode order")
    groups = [first, second]
    reference = first["runs"]["ar-off-a"]["outputs"]
    matches = sum(x == y for data in groups for run in data["runs"].values()
                  for x, y in zip(reference, run["outputs"], strict=True))
    stable = {mode: all(row["counts"] == first["runs"][mode+"-off-a"]["counts"]
                        for data in groups for name, row in data["runs"].items()
                        if name.startswith(mode+"-")) for mode in ("ar", "mtp")}
    diagnostics = {mode: {arm: job_times(groups, mode, arm) for arm in ("off", "on")}
                   for mode in ("ar", "mtp")}
    return dict(schema="g01.q4.c8.prompt.v1", promoted=False, windows=groups,
                job_prefill=diagnostics,
                ar_control_stream_matches=matches, stable_counts=stable)


def report(evidence):
    first = window(evidence, original, PLAN, "g01-q4-components-14k-20261217-r2",
                   Path(original.__file__).read_bytes())
    second = window(evidence, repeat.reviewer(), REPEAT, original.LABEL, repeat.source().encode())
    return compare(first, second)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
