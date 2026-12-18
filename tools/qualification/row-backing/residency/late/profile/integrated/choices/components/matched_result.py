#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay Q4 prefill ablations with two fixed continuations. No timing data."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import choice_stage
from choice_result import corrected_review
from compare_frontiers import check_receipts
from cut_report import image, verified_storage
from frontiers import SOURCE
import ledger
import matched_review as m
from matched_ids import streams
from matched_review import digest, read, require
import screen

PLAN = "79133f6f441ee473fd6f9e0e1a8b23e2565630bdde00fc4d427240d0ac2908aa"
ABORTED = "6e6b64e12f3c97a36de69678e455c5e97a5303e6acec2def2e7f9de080a95030"
HERE = Path(__file__).resolve().parent
LIMITS = SimpleNamespace(ACTIVE=ledger.ACTIVE, RETAINED=ledger.RETAINED,
                         export_sizes=ledger.export_sizes, G01_LIMIT_BYTES=ledger.CEILING)


def settlement(stage, receipt, limits, before):
    root = stage/"remote"
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage/(action+".exit")).read_text().strip() == "0", action)
    require(read(root/"admission.json")["storage"]["campaign_limit_bytes"] == ledger.CEILING,
            "receipt ceiling")
    receipt["details"] = digest(root/"closure-details.json")
    details = screen.bind_details(read(root/"strong-closure.json"), (root/"closure-details.json").read_bytes())
    for name, result in details["phases"].items():
        require(result.items() <= read(root/(name+"-exit.json")).items(), "phase record "+name)
    policy = SimpleNamespace(**vars(limits), INVENTORY=before)
    return verified_storage(stage, policy, {p.name for p in root.iterdir()}-set(ledger.KEEP))


def interrupted(evidence, old):
    label, = ledger.PREVIOUS
    stage = evidence/label
    root = stage/"remote"
    for name, expected in ledger.PREVIOUS[label].items():
        require(digest(root/name) == expected, "previous receipt "+name)
    strong = read(root/"strong-closure.json")
    data = screen.bind_details(strong, (root/"closure-details.json").read_bytes())
    post = read(stage/"post-release.log")
    require(strong["failure"] == "Phase failed: base-a" and strong["plan_sha256"] ==
            digest(root/"plan.json") == ABORTED and strong["registry_owned"] and
            strong["retirement_passed"] and strong["model_metadata_unchanged"] and
            post["scans"] == [dict(owned=[], kfd=[])]*2 and post["passed"] and
            digest(root/"release.json") == post["release_sha256"] and
            digest(root/"strong-closure.json") == read(root/"release.json")["strong_closure_sha256"] and
            (stage/"submit.exit").read_text().strip() == "1" and
            {k: v["actual_exit_code"] for k, v in data["phases"].items()} ==
            {"preflight-bench": 0, "base-a": 1}, "original early exit")
    require(all(digest(root/n) == h for n, h in data["artifact_hashes"].items()), "original artifacts")
    scores = [json.loads(v.split(" ", 1)[1]) for v in (root/"base-a.stderr").read_text().splitlines()
              if v.startswith("G01_MATCH ")]
    failure = json.loads((root/"base-a.jsonl").read_text().splitlines()[-1])
    require(len(scores) == 33 and scores[-1][:4] == [10240, 4, 248046, 248046] and
            all(x[10] == old["base-a"][j//7]["scores"][j%7][14] for j, x in enumerate(scores)) and
            failure == dict(event="failed", exit_code=1, error="core job failed: forced token frontier unavailable"),
            "early exit evidence")
    info = dict(plan=ABORTED, release=post["release_sha256"], strong=post["strong_sha256"],
                last=scores[-1][:4], scores=len(scores), error=failure)
    info["storage"] = settlement(stage, info, LIMITS, ledger.G01_SEALED_BYTES)
    return info


def verify_calls(name, rows):
    """These are host calls by the prompt path, never GPU completion counts."""
    arm, mode = m.variant(name)
    for i, row in enumerate(rows["dispatch"]):
        early = i < 4
        panel = early or arm in ("full", "panel")
        hc = early or arm in ("full", "hc")
        wide = early or arm != "base"
        require(row[7:] == [36*panel, 47*hc, 96*wide, 0, 0, 0],
                f"{name} unexpected host calls at {row[0]}")


def loss(s):
    # log(sum(exp(logits - max))) + max - target
    return math.log(s[6]) + (s[5] - s[4])


def paired(x, y):
    require(len(x) == len(y) and len(x) and all(a[:3] == b[:3] for a, b in zip(x, y)),
            "unpaired teacher forcing")
    def summary(scores):
        return dict(nll=math.fsum(map(loss, scores))/len(scores),
                    correct=sum(a[2] == a[3] for a in scores))
    a, b = summary(x), summary(y)
    return dict(count=len(x), base=a, full=b, delta=b["nll"]-a["nll"],
                different_best=sum(l[3] != r[3] for l, r in zip(x, y)),
                identical_vectors=sum(l[10] == r[10] for l, r in zip(x, y)),
                lower_loss=sum(loss(r) < loss(l) for l, r in zip(x, y)),
                higher_loss=sum(loss(r) > loss(l) for l, r in zip(x, y)))


def compare_free(fixed, free):
    """Include the decision at the last shared prefix. Stop at the first different ID."""
    n = 0
    for new, old in zip(fixed, free, strict=True):
        require(new[:2] == [(old[0]+1)*m.STRIDE, old[1]] and new[10] == old[14] and new[3] == old[3],
                "different free history or raw target")
        n += 1
        if new[2] != old[2]:
            break
    return n

def compare(rows, old, historical):
    for name in m.ORDER:
        verify_calls(name, rows[name])
    for key in ("base", "full"):
        require(rows[key+"-a"] == rows[key+"-b"], key+" repeat")
    scores = {name: v["scores"] for name, v in rows.items()}
    for name, sequence in scores.items():
        anchor, steps = ("base-corpus", 128) if name.endswith("-corpus") else ("base-a", 7)
        require(sequence[:4*steps] == scores[anchor][:4*steps], "early controls")
    changes = []
    corpus = []
    for i, original in enumerate(historical["first_changes"][:m.POINTS]):
        fixed = {name: values[i*7:i*7+7] for name, values in scores.items() if not name.endswith("-corpus")}
        held = {k: scores[k+"-corpus"][i*128:i*128+128] for k in ("base", "wide", "full")}
        length = (i+1)*m.STRIDE
        require(original["frontier"] == length and
                all(held[k][0][10] == fixed[k if k == "wide" else k+"-a"][0][10]
                    for k in held), "fixed streams start separately")
        matches = {k: compare_free(fixed[k+"-a"], old[origin+"-a"][i]["scores"])
                   for k, origin in (("base", "base"), ("full", "trial"))}
        entry = paired(held["base"], held["full"])
        entry.update(frontier=length, same_wide=sum(x == y for x, y in zip(held["wide"], held["full"])))
        corpus.append(entry)
        if i < 4:
            continue
        slot = original["first_index"]
        require(slot < min(matches.values()) and original["first_ids"] ==
                [fixed[k][slot][3] for k in ("base-a", "full-a")], "first choice")
        for arm, expected in zip(("base", "full"), original["nll"]):
            require(abs(loss(held[arm][0])-expected) < 1e-10, "held-out score mismatch")
        decisions = {k: dict(top=v[slot][3], vector=v[slot][10],
                             versus_1789=v[slot][7]-v[slot][8], versus_248068=v[slot][7]-v[slot][9],
                             same_full=sum(x == y for x, y in zip(v, fixed["full-a"])))
                     for k, v in fixed.items() if not k.endswith("-b")}
        changes.append(dict(frontier=length, offset=slot, common_free=matches, arms=decisions))
    return dict(decisions=changes, corpus=corpus,
                late=paired(scores["base-corpus"][512:], scores["full-corpus"][512:]),
                same_repeats=True,
                raw_rows=sum(len(v) for v in scores.values()),
                dispatch={name: v["dispatch"][-1][7:] for name, v in rows.items()})


def report(evidence, validation):
    stage, previous = evidence/ledger.LABEL, evidence/choice_stage.LABEL
    root = stage/"remote"
    old_receipt, old = corrected_review(previous)
    history = read(validation/"g01-halo-q4-choices-2026-12-17.json")
    require(history["receipt"]["release"] == old_receipt["release"], "free AR receipt")
    first = interrupted(evidence, old)
    info = check_receipts(stage, PLAN, m.ORDER, bind_details=screen.bind_details)
    inventory = settlement(stage, info, LIMITS, ledger.INVENTORY)
    plan = read(stage/"plan.json")
    require(ledger.policy() == plan["retention"] and digest(evidence/m.PARENT/"remote/plan.json") ==
            SOURCE == plan["reference_plan_sha256"] and first["release"] == plan["predecessor_release_sha256"]
            and first["strong"] == plan["predecessor_strong_sha256"] and
            first["storage"]["registry"] == plan["registry_sha256"], "predecessor or protocol")
    proof = read(stage/"proof.json")
    require(digest(stage/"proof.json") == plan["build_receipt_sha256"] and proof["source"] ==
            plan["qualification"]["source"] == m.BUILD and digest(previous/"proof.json") == proof["parent"]
            and list(image(root/"bench")) == proof["hip"] == list(image(previous/"bench")), "build")
    for name, expected in proof["sha256"].items():
        directory = HERE if name == "matched.c" else HERE.parent.parent if name == "route.c" else stage
        require(digest(directory/name) == expected, name)
    rows = m.review(root, PLAN)
    require(rows == read(root/"review.stdout"), "review replay")
    sources = streams(evidence)
    for name in m.ORDER:
        targets = [t for block in sources[m.variant(name)[1]] for t in block]
        require([v[2] for v in rows[name]["scores"]] == targets, "source IDs")
    return dict(schema="g01.q4.prefill.components.v1", promoted=False, label=ledger.LABEL,
                receipt=info, interrupted=first, storage=inventory, provider=m.BUILD,
                proof_sha256=plan["build_receipt_sha256"], hip=proof["hip"],
                token_file=m.INPUT, targets=m.HASHES, protocol=SOURCE,
                **compare(rows, old, history))


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
