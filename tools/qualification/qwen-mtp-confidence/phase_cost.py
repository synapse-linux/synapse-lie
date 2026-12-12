#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay host call boundaries in the four sealed mixed C8 diagnostics."""
import argparse
from collections import Counter
import json
from pathlib import Path

from q4_gate import INTEGRATED_SOURCE, sealed
from report import check, read, sha, verification

PLAN = "056b651ffaaa9465e468e74a021cdc48969f2460580cd47404f6eccd9826f3eb"
PREVIOUS = dict(
    release_sha256="44371a28c74399c8e98fa594779817f28da67244e2c2047d63cb264781a1b310",
    strong_sha256="d2c7feb390047cc1841ad948bc8631923b7274977069f144917b31e9cb781224")
PHASES = ("target", "catchup", "body")
FIELDS = ("ordinal users elapsed complete select restore keep rejected kept heads head_rows "
          "completed offered accepted replayed errors rounds unbound kv_only").split() + [
    f"{p}_{s}" for p in PHASES for s in ("calls", "rows", "ns", "wide", "width")]
PREFIX = "G01_PHASE "


def parse(lines):
    """Reject truncated, unbound, reordered and overlapping host measurements."""
    events = []
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        data = json.loads(line[len(PREFIX):])
        check(isinstance(data, list) and len(data) == len(FIELDS)
              and all(type(v) is int and v >= 0 for v in data), "invalid marker")
        x = dict(zip(FIELDS, data, strict=True))
        check(x["ordinal"] == len(events)+1 and 1 <= x["users"] <= 8
              and x["elapsed"] > 0 and not x["errors"] and not x["unbound"], "marker order or scope")
        for p in PHASES:
            n, rows, wall, wide, width = (x[f"{p}_{s}"] for s in ("calls", "rows", "ns", "wide", "width"))
            check(bool(n) == bool(rows) == bool(wall) and rows >= n, "missing phase")
            check(bool(wide) == bool(width) and (not wide or (n == 1 and 8 < width <= rows)),
                  "invalid wide dispatch")
        # Heads and optional extra bodies can be nested in draft rounds.
        # Logit selection and rollback can be nested in batch completion.
        # Neither inner timer may be added to its inclusive parent.
        check(x["select"]+x["restore"]+x["keep"] <= x["elapsed"]
              and x["heads"] + x["body_ns"] <= x["elapsed"]
              and x["catchup_ns"]+x["rounds"]+x["target_ns"]+x["complete"] <= x["elapsed"],
              "overlapping phase timers")
        check(x["accepted"] <= x["offered"] <= x["users"] and not x["replayed"], "greedy token ledger")
        events.append(x)
    check(events, "no markers")
    return events


def partition(events):
    totals = Counter()
    for x in events:
        totals.update(x)
    t = totals
    # Residual includes single-session work outside the batched executor.
    residual = t["elapsed"]-t["catchup_ns"]-t["rounds"]-t["target_ns"]-t["complete"]
    return dict(calls=len(events), user_steps=t["users"], elapsed_ns=t["elapsed"],
                emitted=t["users"]+t["accepted"],
                target_ns=t["target_ns"], target_calls=t["target_calls"], target_rows=t["target_rows"],
                catchup_ns=t["catchup_ns"], catchup_rows=t["catchup_rows"], rounds_ns=t["rounds"],
                complete_ns=t["complete"], residual_ns=residual, heads_ns=t["heads"],
                body_ns=t["body_ns"], select_ns=t["select"], restore_ns=t["restore"],
                keep_ns=t["keep"], rejected=t["rejected"], kept=t["kept"], replayed=t["replayed"],
                offered=t["offered"], accepted=t["accepted"], completed=t["completed"],
                target_widths=dict(sorted(Counter(x["target_rows"] for x in events if x["target_calls"]).items())))


def cohort_groups(events, serial_arrivals):
    """Split arrivals by ordinal, including the first group that reaches eight."""
    arrivals = events[1:8]
    check([x["users"] for x in arrivals] == list(range(2, 9)), "arrival pattern")
    for x in events:
        batched = x["users"] > 1 and not (serial_arrivals and 2 <= x["ordinal"] <= 8)
        check(x["completed"] == x["users"] and x["target_calls"] == int(batched)
              and x["target_rows"] == (x["users"] + x["offered"] if batched else 0),
              "batch path or position imbalance")
        check(x["kept"] == x["accepted"] and x["rejected"] == x["offered"]-x["accepted"],
              "rollback balance")
    return dict(first=partition(events[:1]), arrivals=partition(arrivals),
                later=partition(events[8:]),
                full_batched=partition([x for x in events if x["users"] == 8 and x["target_calls"]]))


def diagnostic(events, row, model):
    check(len(events) == row["calls"], "missing calls")
    total = partition(events)
    check(total["user_steps"]+row["accepted"] == 1024, "physical token balance")
    check(90*row["decode_ns"] <= 100*total["elapsed_ns"] <= 101*row["decode_ns"], "timer coverage")
    check(all(total[k] == row[k] for k in ("offered", "accepted")), "proposal mismatch")
    check(total["rejected"] == row["offered"]-row["accepted"], "missing rejection")
    wide = {p: [dict(call=x["ordinal"], width=x[p+"_width"], launches=x[p+"_wide"],
                     target_rows=x["target_rows"]) for x in events if x[p+"_wide"]]
            for p in PHASES}
    check(bool(wide["target"]) == (model == "q4" and bool(row["offered"])), "Q4 route")
    return dict(total=total, full=partition([x for x in events if x["users"] == 8]),
                partial=partition([x for x in events if x["users"] < 8]),
                wide_routes=wide, outer_ns=row["decode_ns"]-total["elapsed_ns"])


def compare(ar, mtp):
    """Counterfactual holds every other phase and the accepted stream fixed."""
    gap = mtp["decode_ns"]-ar["decode_ns"]
    restore = mtp["total"]["restore_ns"]
    return dict(mtp_minus_ar_ns=gap, gap_less_all_rejected_rollback_ns=gap-restore,
                rejected_rollback_ns=restore,
                deltas_ns={key: mtp["total"][key]-ar["total"][key] for key in
                           ("catchup_ns", "rounds_ns", "target_ns", "complete_ns", "residual_ns")},
                outer_delta_ns=mtp["outer_ns"]-ar["outer_ns"])


def by_width(events):
    """Keep scalar arrivals separate from target batches of the same scheduler width."""
    groups = {}
    for event in events:
        if event["target_calls"]:
            groups.setdefault(event["users"], []).append(event)
    return {str(width): partition(group) for width, group in sorted(groups.items())}


def per_token(ar, mtp):
    """Positive deltas cost more per emitted token. Nested intervals are explanatory."""
    def diff(key):
        return mtp[key]/mtp["emitted"] - ar[key]/ar["emitted"]

    phases = {key: diff(key) for key in
              ("catchup_ns", "rounds_ns", "target_ns", "complete_ns", "residual_ns")}
    gap = diff("elapsed_ns")
    check(abs(sum(phases.values()) - gap) < 1e-4, "overlapping host intervals")
    return dict(mtp_minus_ar_ns=gap, deltas_ns=phases,
                nested_deltas_ns={k: diff(k) for k in ("heads_ns", "restore_ns", "select_ns")},
                gap_without_predictor_ns=gap-phases["catchup_ns"]-phases["rounds_ns"],
                gap_without_predictor_and_restore_ns=gap-phases["catchup_ns"]-phases["rounds_ns"]
                -diff("restore_ns"))


def report(scope, *, widths=False):
    plan, receipt, matched = sealed(scope, PLAN, PREVIOUS)
    root = scope/"remote"
    proof = plan["build_proof"]
    check(proof["identity"]["build_id"] == INTEGRATED_SOURCE
          and proof["hip_fatbin_sha256"] == "6c998560b1d1caa4ac524e92a6e285a2819ed213ccc1086e9e81816a17051e0a"
          and proof["binary_sha256"] == receipt["binary_sha256"]
          and sha(root/"tokens.json") == plan["tokens_sha256"], "build or inputs")
    for filename in ("phase.cpp", "call.c", "link.py"):
        check(sha(Path(__file__).parent/"phase"/filename) == proof["inputs"][filename], "wrapper source drift")
    tokens = read(root/"tokens.json")
    prompts = [tokens[i:i+8192] for i in range(0, 65536, 8192)]
    trials = {}
    names = [f"{m}-{mode}-a" for m in ("q4", "q2") for mode in ("ar", "mtp")]
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", *names], "inventory")
    for w in plan["work"][1:]:
        name, args, env = w["name"], w["argv"], w["env"]
        model, mode, _ = name.split("-")
        check(("--mtp" in args) == (mode == "mtp")
              and args[args.index("--model")+1] == plan["model_assets"]["qwen_"+model]["path"]
              and env["LIE_DIAG_QWEN_BATCH_COST_AWARE"] == env["LIE_DIAG_QWEN_Q4_GATE_ONE"] == "0",
              "mode or model")
        row = verification["sample"](root/(name+".jsonl"), prompts, plan["references"][model]["output"],
                                     INTEGRATED_SOURCE, mode)
        row["peak_cpu_mc"] = verification["cpu_peak"](read(root/(name+"-exit.json")))
        source = root/(name+".stderr")
        events = parse(source.read_text().splitlines())
        groups = cohort_groups(events, name == "q4-mtp-a")
        independent = matched["results"][name]
        check(all(row[k] == independent[k] for k in ("calls", "accepted", "offered", "decode_ns", "prefill_ns"))
              and [sum(x[k] for x in events) for k in FIELDS] == independent["phase_totals"],
              "review mismatch")
        trials[name] = dict(diagnostic(events, row, model), groups=groups, stderr_sha256=sha(source),
                            **{k: row[k] for k in ("calls", "log_sha256", "decode_ns", "prefill_ns", "exact_output_ids", "peak_cpu_mc")})
        if widths:
            trials[name]["by_width"] = by_width(events)
    if widths:
        deltas = {}
        for model in ("q2", "q4"):
            ar, mtp = (trials[f"{model}-{mode}-a"]["by_width"] for mode in ("ar", "mtp"))
            deltas[model] = {n: per_token(ar[n], mtp[n]) for n in sorted(ar.keys() & mtp.keys())}
        return dict(**receipt, source=INTEGRATED_SOURCE, instrumented=True, promoted=False,
                    batches={name: row["by_width"] for name, row in trials.items()},
                    per_emitted_token=deltas)
    return dict(**receipt, source=INTEGRATED_SOURCE, hip_image_sha256=proof["hip_fatbin_sha256"],
                instrumented=True, promoted=False, trials=trials,
                gap={m: compare(trials[m+"-ar-a"], trials[m+"-mtp-a"]) for m in ("q4", "q2")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--by-width", action="store_true", help="compare only batched calls per emitted token")
    args = cli.parse_args()
    print(json.dumps(report(args.scope, widths=args.by_width), indent=2, sort_keys=True))
