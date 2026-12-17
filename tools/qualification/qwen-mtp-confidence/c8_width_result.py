#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 width probes against the released balanced comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from c1_attention import closed_inventory
import c1_corrected_result as previous
import c8_integrated_result as integrated
import c8_width_cost as accounting
import c8_width_probe as probe
from report import check, read, sha

PLAN = "472dff6d6dbff1bd0373bc583e6cab1266195e794113ca1fd352a549aa53dc0c"
RUN = "g01-q2-c8-width-cost-20261217-r1"
STAGES = ("start", "full", "tail")


def summarize(items):
    return dict(calls=len(items), tokens=sum(r[1] for r in items), ns=sum(r[2] for r in items))


def verify_transition(lines, narrow=False):
    """Bind the host regression fixture to calls 82–85 of both original MTP probes."""
    completed = []
    current = None
    for line in lines:
        if line.startswith("G01_HTTP trace "):
            _, kind, _, width, *fields = map(int, line.split()[2:])
            if kind == 3:
                check(current is None and 1 <= width <= 8 and len(fields) == 4 * width,
                      "overlapping or incomplete decode")
                current = dict(width=width, users=fields[::4], cursor=fields[1::4],
                               credit=fields[2::4], pair=False, target=None)
            elif kind == 4:
                check(current and width == current["width"] and len(fields) == 4 * width
                      and fields[::4] == current["users"], "unmatched return")
                if width > 1:
                    check(current["target"] == sum(min(c, 2) for c in current["credit"]),
                          "target rows disagree with user budgets")
                current["emitted"] = fields[2::4]
                completed.append(current)
                current = None
        elif line.startswith("LIE_QWEN_GDN_PAIR "):
            check(current and not current["pair"], "unmatched deferred pair")
            width = current["width"]
            check((width == 8 or narrow and 2 <= width < 8) and
                  line == f"LIE_QWEN_GDN_PAIR sessions={width} positions={2 * width}",
                  "wrong deferred shape")
            current["pair"] = True
        elif line.startswith("LIE_QWEN_MTP_BATCH_WITNESS "):
            match = re.fullmatch(r"LIE_QWEN_MTP_BATCH_WITNESS sessions=(\d+) target_rows=(\d+)", line)
            check(match and current and int(match[1]) == current["width"] and current["target"] is None,
                  "target witness")
            current["target"] = int(match[2])
    extra = [2, 3, 4, 5, 6, 7, 85, 86, 87, 89, 92]
    paired = sorted(list(range(8, 84)) + (extra if narrow else []))
    check(current is None and len(completed) == 99 and
          [i for i, t in enumerate(completed, 1) if t["pair"]] == paired,
          "changed paired interval")
    check([(t["width"], t["target"]) for t in completed[81:85]] ==
          [(8, 16), (8, 16), (8, 15), (7, 14)] and
          [t["emitted"] for t in completed[81:83]] ==
          [[1, 1, 2, 2, 2, 2, 2, 2], [1, 2, 1, 2, 1, 1, 2, 2]] and
          all(t["users"] == list(range(1, 9)) for t in completed[81:84]) and
          completed[84]["users"] == [1, 2, 3, 4, 5, 6, 8] and
          completed[83]["credit"][6] == completed[83]["emitted"][6] == 1 and
          [i for i, p in enumerate(completed[83]["cursor"], 1) if p == 8319] == [7],
          "changed mixed-position fixture")
    check([i for i, t in enumerate(completed, 1)
           if 2 <= t["width"] < 8 and t["target"] == 2 * t["width"]] ==
          extra, "changed narrower two-position calls")
    emitted = [dict(zip(t["users"], t["emitted"])) for t in completed[84:93]]
    check(["".join(str(row.get(i, "-")) for i in range(1, 9)) for row in emitted] ==
          ["222122-2", "12-122-2", "21-212-1", "11-211-1", "1--212-2",
           "2--111-2", "1---21-2", "----11-2", "----21--"], "changed retirement fixture")
    return paired


def verify_binary(origin, scope, plan, parent):
    old = read(origin/"probe-compact.json")
    new = read(scope/"probe-compact.json")
    check(sha(scope/"probe-compact.json") == plan["build_receipt_sha256"] and
          new.pop("sha256") == sha(scope/"remote/probe") == plan["assets"]["probe"]["sha256"] and
          old.pop("sha256") == parent["assets"]["probe"]["sha256"] and new == old and
          len(new["objects"]) == 47, "altered GPU objects")
    q = plan["qualification"]
    check(sha(origin/"observer.c") == q["probe_base"] and sha(scope/"observer.c") == q["observer"] and
          (scope/"observer.c").read_text() == probe.observer((origin/"observer.c").read_text()),
          "observer change outside the cost hook")


def measure(remote, base, trial, prior, name):
    mode = name.split("-")[1]
    path = remote/(name+".stderr")
    lines = path.read_text().splitlines()
    if mode == "mtp":
        verify_transition(lines)
    ref = (base/f"q2-{mode}-0-probe.stderr").read_text().splitlines()
    count = 128 if mode == "ar" else 135
    check(integrated.control.typed_sections(lines, count) == integrated.control.typed_sections(ref, count),
          "changed prompt state")
    trace = accounting.timeline(lines)
    check(trace == prior["arms"][mode]["probe"], "changed schedule")
    rows = integrated.first.rows(remote, name)
    jobs = [r for r in rows if r["event"] == "job"]
    sample, = [r for r in rows if r["event"] == "sample"]
    clocks = accounting.ledger(jobs, sample, trace)
    parts = probe.costs(lines, jobs, sample["decode_service"])
    check(parts == trial["costs"] and len(trial["widths"]) == sample["decode_service"]["calls"],
          "changed cost at replay")
    details = {}
    for key in STAGES:
        values = parts[key]
        summary = summarize(values)
        target = trace["stages"][key]
        check(all(summary[k] == target[k] for k in ("calls", "tokens")) and
              Counter(v[0] for v in values) == target["widths"], "changed width")
        details[key] = dict(**summary, by_width={
            n: summarize([v for v in values if v[0] == n]) for n in sorted(target["widths"])})
    return dict(name=name, arm=mode, **clocks, log_sha256=sha(path), stages=details)


def report(evidence):
    source = accounting.report(evidence)
    origin, scope = evidence/integrated.RUN, evidence/RUN
    remote = scope/"remote"
    base = read(origin/"plan.json")
    check(sha(evidence/previous.RUN/"plan.json") == previous.PLAN, "wrong predecessor")
    plan, failure, record = closed_inventory(scope, PLAN, read(evidence/previous.RUN/"post-release.json"))
    check(plan["source_plan"] == integrated.PLAN and plan["orders"] == ["ABBA"] and
          plan["work"] == probe.commands(base, plan["assets"]["probe"]["path"], RUN),
          "changed experiment")
    for field in ("model_assets", "tokens_sha256", "boot_id", "cpu_limit_mc", "expected", "storage"):
        check(plan[field] == base[field], "wrong "+field)
    verify_binary(origin, scope, plan, base)
    script = probe.reviewer((origin/"review.py").read_text())
    check(script == (remote/"review.py").read_text(), "changed review")
    status = read(remote/"review-exit.json")
    reason = "unexpected observer output"
    check(failure == "Independent review failed" and status["actual_exit_code"] == 1 and
          not status["error"] and (remote/"review.stderr").read_text().rstrip().endswith(
              "ValueError: "+reason), "unexpected remote failure")
    ns = {"__name__": "frozen_review"}
    exec(compile(script, "frozen-review.py", "exec"), ns)
    try:
        ns["review_modes"](remote, PLAN)
    except ValueError as exc:
        check(str(exc) == reason, "different local failure")
    else:
        raise ValueError("did not reproduce original rejection")
    fixed = probe.corrected_reviewer(script)
    ns = {"__name__": "local_replay"}
    exec(compile(fixed, "replay-review.py", "exec"), ns)
    review = ns["review_modes"](remote, PLAN)
    check(review["same_state"] and review["same_logits"] and review["plan_sha256"] == PLAN,
          "review mismatch")
    record.update(remote_review_exit=1, remote_error=reason, offline_review="passed")
    trials = [measure(remote, origin/"remote", review["probes"][s["name"]], source, s["name"])
              for s in plan["work"][1:]]
    return dict(window=record, probe=plan["assets"]["probe"]["sha256"], baseline=source, diagnostics=trials)


def table(data):
    lines = ["| Diagnostic Q2 C8 | Start ms | Full ms | Tail ms | Total ms | Full tokens/s | Tail tokens/s |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in data["diagnostics"]:
        parts = row["stages"]
        cells = [f'{parts[k]["ns"]/1e6:.2f}' for k in STAGES] + [f'{row["service_ns"]/1e6:.2f}']
        cells += [f'{parts[k]["tokens"]*1e9/parts[k]["ns"]:.2f}' for k in ("full", "tail")]
        lines.append("| " + " | ".join([row["name"], *cells]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    tables = [accounting.table(data["baseline"]), table(data)]
    if args.check_table:
        check(all(args.check_table.read_text().count(t) == 1 for t in tables), "width table drift")
    print("\n\n".join(tables) if args.table else json.dumps(data, sort_keys=True, indent=2))
