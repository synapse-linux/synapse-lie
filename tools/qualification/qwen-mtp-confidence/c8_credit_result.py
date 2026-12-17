#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the frozen fixed-depth credit review and evaluate the separate speed criteria."""
import argparse
import json
from pathlib import Path

import c8_credit_review as gate
import c8_fixed_2k as fixed
from c1_attention import release
from report import check, read, sha

PLAN = "a4b80ae2c84e83fea24fc8d1dd4855502193e4e1053a1f57baa7a9fb509cb953"
RUN = "g01-q2-c8-narrow-2k-20261217-r2"


def screen(effects):
    gains = effects["decode"]["paired_pct"]
    return (len(gains) == 4 and all(rate > 0 for rate in gains)
            and effects["wall"]["pooled_pct"] > 0
            and abs(effects["prefill"]["pooled_pct"]) < 0.5)


def report(evidence):
    root, prior = evidence/RUN, evidence/fixed.RUN
    remote = root/"remote"
    plan, review, record = release(root, PLAN, read(prior/"post-release.json"))
    check(sha(prior/"plan.json") == plan["qualification"]["predecessor_plan"] == fixed.PLAN,
          "unexpected predecessor")
    old = read(prior/"plan.json")
    for key in ("work", "assets", "boot_id", "cpu_limit_mc", "expected", "model_assets",
                "tokens_sha256", "token_count", "build_receipt_sha256", "storage"):
        check(json.loads(json.dumps(old[key]).replace(fixed.RUN, RUN)) == plan[key], "changed "+key)
    storage = read(remote/"storage.json")
    check(storage["method"] == "FICLONE" and storage["changed_bytes"] == 0
          and all(Path(x["path"]).parent == Path(storage["source"]) for x in old["assets"].values()),
          "unverified binary reuse")
    check(sha(root/"tokens.json") == plan["tokens_sha256"] and plan["token_count"] == 16384,
          "changed prompt")
    control_path = evidence/fixed.integrated.RUN/"plan.json"
    check(sha(control_path) == plan["source_plan"] == fixed.integrated.PLAN, "unexpected control")
    script = gate.reviewer((prior/"review.py").read_text())
    check(script == (remote/"review.py").read_text() and sha(remote/"review.py") == plan["review_sha256"],
          "reviewer drift")
    namespace = {"__name__": "offline"}
    exec(compile(script, "review.py", "exec"), namespace)
    check(namespace["review_modes"](remote, PLAN) == review, "independent review did not reproduce")
    count = fixed.payloads(root, evidence/fixed.previous.RUN, plan)
    turns = fixed.audit_turns(remote, review["probes"])
    trials = fixed.ordinary_trials(remote, plan, review, read(control_path), RUN)
    stats = fixed.summary(trials)
    return dict(window=record, build=plan["qualification"]["source"], images=count,
                remote_review_exit=0, credit_differences=review["credit_differences"],
                tokens_sha256=plan["tokens_sha256"], turns=turns, paired_calls=review["pairs"],
                same_logits=review["same_logits"], same_mtp_state=review["same_mtp_state"],
                matching_rows=review["matched_ar_mtp_rows"], trials=trials, **stats,
                speed_screen=screen(stats["effects"]), promoted=False)


def table(data):
    return fixed.table(data).replace("Q2 C8, 2048 per user", "Q2 C8 rerun, 2048 per user")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "stale table")
    print(json.dumps(data, sort_keys=True, indent=2))
