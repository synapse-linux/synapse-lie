#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Relate first changes in AR decisions to the isolated prefill blocks."""
import json
import math
from pathlib import Path
import sys

from choice_review import (BUILD, COLUMNS, GEN, ORDER, PARENT, PREFIX,
                           digest, id_hash, read, require, review)
import choice_stage
from compare_frontiers import audit_receipts
from cut_report import image, verified_storage
from frontiers import SOURCE
import screen

PLAN = "2254ca22460f97768aff3bffaae75d8a9cbd1ef37ef451bc16b275227ba86b49"
FACTORIAL = ("base-a", "fifth", "sixth", "trial-a")


def outputs(root, name):
    return [r["output_ids"] for r in map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())
            if r["event"] == "job"]


def decision(score):
    return dict(token=score[2], runner_up=score[4], margin=score[5]-score[6],
                logit_11_minus_1789=score[8]-score[9], logits_sha256=score[14])


def compare(a, b, x, y):
    """Only compare choice odds at the last shared input."""
    require(a["tokens"] == b["tokens"] and len(x) == len(y) == GEN and
            id_hash(x) == a["output"] and id_hash(y) == b["output"], "paired histories")
    changed = [i for i in range(GEN) if x[i] != y[i]]
    row = dict(frontier=a["tokens"], changed=len(changed), first_index=None, first_ids=None,
               same_initial_logits=a["scores"][0][14] == b["scores"][0][14])
    if changed:
        j = changed[0]
        require(j < PREFIX and x[:j] == y[:j] and x[j] in COLUMNS and y[j] in COLUMNS,
                "divergence outside the frozen observer")
        pair = [s["scores"][j] for s in (a, b)]
        require([v[2] for v in pair] == [x[j], y[j]], "wrong decision")
        diff = [s[8+COLUMNS.index(x[j])] - s[8+COLUMNS.index(y[j])] for s in pair]
        row.update(first_index=j, first_ids=[x[j], y[j]], choices=[decision(t) for t in pair],
                   log_odds_first_over_second=diff)
    first, other = a["scores"][0], b["scores"][0]
    require(first[12] == other[12], "held-out ID mismatch")
    if first[12]:
        nll = [s[7]-s[13] for s in (first, other)]
        row.update(held_out=first[12], nll=nll, probability=[math.exp(-z) for z in nll],
                   nll_change=nll[1]-nll[0])
    return row


def isolate(rows):
    for left, right in (("base-a", "sixth"), ("fifth", "trial-a")):
        require(all(a["output"] == b["output"] and a["scores"] == b["scores"]
                    for a, b in zip(rows[left][:5], rows[right][:5])), "fifth block control")
    samples = [rows[name][5]["scores"][0] for name in FACTORIAL]
    require(all(v[12] == 11 for v in samples), "12K held-out ID")
    values = {k: dict(decision(t), nll=t[7]-t[13], probability=math.exp(t[13]-t[7]),
                      output_sha256=rows[k][5]["output"]) for k, t in zip(FACTORIAL, samples)}
    base, fifth, sixth, both = [values[k]["logit_11_minus_1789"] for k in FACTORIAL]
    return dict(arms=values, fifth_effect=[fifth-base, both-sixth], sixth_effect=[sixth-base, both-fifth],
                interaction=both-sixth-fifth+base)


def audit(stage):
    root = stage/"remote"
    info, failure, submit, exits = audit_receipts(stage, PLAN, ORDER, bind_details=screen.bind_details)
    expected = dict.fromkeys(("preflight-bench", *ORDER), 0)
    expected["review"] = 1
    require(failure == "Independent review failed" and submit == "1" and exits == expected and
            info["strong"] == "5b0f259dd9d9dd3fbda5819033419c3c6b039733e89e11518db6bfdfcbbb6ce7" and
            info["release"] == "5d14c3d27a6bb4036435d8e8f3c12f3d45a5fc864a2dce4490b31e52cf2eb6d7" and
            not (root/"review.stdout").read_bytes() and
            (root/"review.stderr").read_text().endswith("ValueError: invalid logits\n"), "original failure")
    info.update(failure=failure, submit_exit=int(submit), exits=exits,
                original_review=digest(root/"review.py"), original_error=digest(root/"review.stderr"))
    return info


def corrected_review(stage):
    """Replay all phases, preserving both the failed receipt and the exact rows it rejected."""
    root = stage/"remote"
    info = audit(stage)
    rows = review(root, PLAN)
    rejected = []
    for arm in ORDER:
        for line in (root/(arm+".stderr")).read_text().splitlines():
            if line.startswith("G01_SCORE "):
                raw = json.loads(line.split(" ", 1)[1])
                if raw[7] < raw[5]:
                    i, j = raw[:2]
                    restored = rows[arm][i]["scores"][j][5]
                    require(raw[7] >= restored and float(format(restored, ".9g")) == raw[5],
                            "normalizer below original maximum")
                    rejected.append([arm, i, j, raw[5], restored, raw[7]])
    require(len(rejected) == 7, "unexpected failed rows")
    info.update(rejected=rejected, offline_review=digest(Path(__file__).with_name("choice_review.py")))
    return info, rows


def report(evidence, validation):
    ws = screen.load(choice_stage.stage)
    stage, previous = evidence/ws.LABEL, evidence/screen.LABEL
    root, parent = stage/"remote", evidence/PARENT/"remote"
    plan = read(stage/"plan.json")
    receipt, rows = corrected_review(stage)
    receipt["details"] = digest(root/"closure-details.json")
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage/(action+".exit")).read_text().strip() == "0", action)
    for name, result in read(root/"closure-details.json")["phases"].items():
        require(result.items() <= read(root/(name+"-exit.json")).items(), "phase record "+name)
    require(ws.policy() == plan["retention"] and digest(parent/"plan.json") == SOURCE and
            digest(previous/"remote/release.json") == plan["predecessor_release_sha256"] and
            digest(previous/"remote/strong-closure.json") == plan["predecessor_strong_sha256"],
            "predecessor or protocol")
    storage = verified_storage(stage, ws, {p.name for p in root.iterdir()}-set(ws.KEEP))
    proof = read(stage/"proof.json")
    here = Path(__file__).resolve().parent
    require(digest(stage/"proof.json") == plan["build_receipt_sha256"] and
            proof["source"] == plan["qualification"]["source"] == BUILD and
            digest(previous/"proof.json") == proof["parent"] and
            list(image(root/"bench")) == proof["hip"] == list(image(previous/"bench")), "build identity")
    for name, expected in proof["sha256"].items():
        directory = here if name == "choices.c" else here.parent if name == "route.c" else stage
        require(digest(directory/name) == expected, name)
    for arm, points in rows.items():
        for point in points:
            row = point["dispatch"]
            require(row[7:] == ([36, 47, 96, 0, 0, 0] if row[6] else [0]*6),
                    f"{arm} unexpected host calls at {point['tokens']}")
    original = read(validation/"g01-halo-q4-profile-join-2026-12-17.json")["frontiers"]
    fresh = read(validation/"g01-halo-q4-10k-scores-2026-12-17.json")["runs"]
    for entry in plan["immutable"]:
        require(digest(parent/Path(entry["path"]).name) == entry["sha256"], "parent input")
    prior = read(parent/"strong-closure.json")["artifact_hashes"]
    out = {k: outputs(root, k) for k in ORDER}
    fresh_match = {}
    for key in ("base", "trial"):
        a, b = key+"-a", key+"-b"
        require(rows[a] == rows[b], key+" repeated scores, selection or output changed")
        for arm in (a, b):
            old = "timing-q4-ar-"+arm
            require(digest(parent/(old+".jsonl")) == prior[old+".jsonl"] and
                    out[arm] == outputs(parent, old), arm+" archived IDs")
            fresh_match[arm] = [s[14] for s in rows[arm][4]["scores"][:3]] == fresh[arm]["logits_sha256"]
    contrasts = [compare(*v) for v in zip(rows["base-a"], rows["trial-a"], out["base-a"], out["trial-a"])]
    require(len(contrasts) == len(original) == 10 and all(
        all(c[k] == old[k] for k in ("changed", "frontier", "first_ids", "first_index"))
        for c, old in zip(contrasts, original)), "historical divergence")
    changes = [r["nll_change"] for r in contrasts if "nll_change" in r]
    require(len(changes) == 5, "held-out probes")
    return dict(schema="g01.q4.incremental.choices.v1", promoted=False, label=ws.LABEL, receipt=receipt,
                storage=storage, provider=BUILD, proof_sha256=plan["build_receipt_sha256"],
                hip=proof["hip"], token_file=plan["tokens_sha256"], protocol=SOURCE,
                sampled_decisions=sum(map(len, rows.values()))*GEN, captured=sum(map(len, rows.values()))*PREFIX,
                identical_repeats=True, archived_ids_match=True, fresh_10k_logits_match=fresh_match,
                first_changes=contrasts, mean_five_nll_change=sum(changes)/len(changes),
                crossed_12k=isolate(rows), dispatch={k: [r["dispatch"] for r in v] for k, v in rows.items()})


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
