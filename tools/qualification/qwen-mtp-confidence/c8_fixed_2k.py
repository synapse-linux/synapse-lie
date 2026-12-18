#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed 2048-token Halo Q2 C8. Compare the same verifier with and without narrow pairs."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import closed_inventory
from c1_hc_quality import device_payload
from c8_integrated_images import images
import c8_integrated_result as integrated
import c8_narrow_result as previous
import c8_pairs
import c8_serial_compare as serial
from q2_resume_report import FIRST, WINDOW
from report import check, read, sha

PLAN = "31e57b8cfdfb79a6618e85f3d15dcff4cc603c6858ce8b61e25bdc34ffdd3abc"
RUN = "g01-q2-c8-narrow-2k-20261217-r1"
ARMS = ("ar", "mtp", "mtpnarrow")
ORDER = "RABBARBAABR"
LABELS = ("AR", "MTP", "MTP narrow")


def order():
    return [f"q2-{ARMS['RAB'.index(arm)]}-{ORDER[:i+1].count(arm)}-bench"
            for i, arm in enumerate(ORDER)]


def summary(trials, *, prompt_tokens=2048):
    """Match adjacent A/B, B/A, B/A and A/B, preserving both controls."""
    check([t["name"] for t in trials] == order(), "unbalanced cohort order")
    groups, costs = {}, {}
    for arm, n in zip(ARMS, (3, 4, 4), strict=True):
        group = [t for t in trials if t["name"].split("-")[1] == arm]
        groups[arm] = serial.clocks(group, n, prompt_tokens=prompt_tokens)
        costs[arm] = serial.service(arm, group)
    effects = serial.compare(groups["mtp"], groups["mtpnarrow"])
    for row in effects.values():
        values = row["paired_pct"]
        row.update(wins=sum(x > 0 for x in values), median_pct=median(values),
                   ab_pct=median([values[0], values[3]]), ba_pct=median(values[1:3]))
    return dict(phases=groups, service=costs, effects=effects)


def payloads(root, prior, plan):
    def load(folder, kind, expected):
        path = folder / (kind+"-compact.json")
        check(sha(path) == expected, "unverified binary receipt")
        receipt = read(path)
        binary = folder/"remote"/kind
        check(receipt["sha256"] == sha(binary), "changed compacted executable")
        return list(images(device_payload(binary, receipt), receipt))
    baseline = load(prior, "probe", read(prior/"plan.json")["build_receipt_sha256"])
    check(len(baseline) == 47 and baseline == load(root, "bench", plan["build_receipt_sha256"])
          == load(root, "probe", plan["qualification"]["probe_receipt"]), "changed GPU payload")
    return len(baseline)


def audit_turns(remote, probes, *, prompt_tokens=2048):
    result, states = {}, {}
    check(set(probes) == {f"q2-{arm}-0-probe" for arm in ARMS}, "missing probe")
    for arm in ARMS:
        name = f"q2-{arm}-0-probe"
        lines = (remote/(name+".stderr")).read_text().splitlines()
        trace = probes[name]
        grants = serial.intervals(lines, prompt_tokens=prompt_tokens)
        check(trace["gaps"] == [1]*7 and trace["owners"] == len(grants) == 8
              and trace["widths"][:8] == list(range(1, 9)), "interleaved turns")
        states[arm] = serial.typed_sections(lines, 128 if arm == "ar" else 135)
        result[arm] = dict(grants=grants, routes=trace["routes"], calls=len(trace["widths"]),
                           full_width=trace["widths"].count(8), log_sha256=sha(remote/(name+".stderr")))
    common = [serial.state_delta(a, b, prompt_tokens=prompt_tokens) for a, b in
              zip(states["ar"], states["mtp"], strict=True)]
    check(common == [127]*8 and states["mtp"] == states["mtpnarrow"], "prompt drift")
    return dict(arms=result, shared_sections=common, predictor_cursor=prompt_tokens-1)


def compare_calls(left, right):
    """Keep actual grants distinct from the per-row two-position target."""
    check(len(left) == len(right) and left, "missing call")
    changes = []
    for number, (a, b) in enumerate(zip(left, right, strict=True), 1):
        fixed = ("users", "width", "cursor", "target", "emitted")
        check(all(a[k] == b[k] for k in fixed), "different decode work")
        check(a["width"] == len(a["users"]) == len(a["cursor"]) == len(a["emitted"])
              == len(a["credit"]) == len(b["credit"]), "missing row")
        for item in (a, b):
            for pos, grant, used in zip(item["cursor"], item["credit"], item["emitted"], strict=True):
                check(2048 <= pos < 2176 and 0 < used <= grant <= min(8, 2176-pos),
                      "invalid initial credit")
                if item["width"] > 1:
                    check(used <= 2, "wrong emission depth")
            if item["width"] > 1:
                check(item["target"] == sum(min(c, 2) for c in item["credit"]),
                      "wrong target population")
        if a["credit"] == b["credit"]:
            continue
        # A singleton can use a different speculation policy. Never discount its grants.
        check(a["width"] > 1 and all(min(x, 2) == min(y, 2) for x, y in
              zip(a["credit"], b["credit"], strict=True)), "effective credit changed")
        changes.append(dict(call=number, users=a["users"], off=a["credit"], on=b["credit"]))
    return changes


def audit_failure(remote, plan, failure):
    """Reproduce the rejection and audit the sealed data without altering the receipt."""
    error = "different token budgets or emitted counts"
    check(failure == "Independent review failed"
          and read(remote/"review-exit.json")["actual_exit_code"] == 1
          and (remote/"review.stderr").read_text().splitlines()[-1] == "ValueError: "+error,
          "unexpected remote failure")
    script = remote/"review.py"
    check(sha(script) == plan["review_sha256"], "changed reviewer")
    ns = {"__name__": "local_2k"}
    exec(compile(script.read_bytes(), "review.py", "exec"), ns)
    try:
        ns["review_modes"](remote, PLAN)
    except ValueError as exc:
        check(str(exc) == error, "failure did not reproduce")
    else:
        raise ValueError("unexpected review success")

    def offline(root, pin, trials, probes):
        expected = ["q2-"+arm+"-0-probe" for arm in ARMS]
        check(list(trials) == expected + order() and list(probes) == expected, "wrong probes")
        calls = []
        for name in expected[1:]:
            events = probes[name]
            lines = (root/(name+".stderr")).read_text().splitlines()
            trace = ns["verify_transition"](lines, "narrow" in name)
            check([x["width"] for x in trace] == events["widths"], "wrong widths")
            calls.append(trace)
        changed = compare_calls(*calls)
        check(len(changed) == 7, "unexpected mismatch inventory")
        pairs = [sum(x["pair"] for x in trace) for trace in calls]
        check(pairs[1] > pairs[0] > 0, "missing specialization")
        ref = probes[expected[0]]
        for event in probes.values():
            check(len(event["routes"]) == 8 and event["routes"] == ref["routes"]
                  and [f["logits"] for f in event["frontiers"]] ==
                  [f["logits"] for f in ref["frontiers"]], "different prompt routes or scores")
        check(probes[expected[1]]["frontiers"] == probes[expected[2]]["frontiers"],
              "changed predictor state")
        for key, row in trials.items():
            control = trials[expected[0 if "-ar-" in key else 1]]
            check(row["counts"] == control["counts"] and row["outputs"] == control["outputs"],
                  "changed outputs or proposals")
        a, b = [trials[key]["outputs"] for key in expected[:2]]
        return dict(probes=probes, trials=trials, credit_differences=changed, pairs=pairs,
                    matched_ar_mtp_rows=sum(x == y for x, y in zip(a, b, strict=True)),
                    same_logits=True, same_mtp_state=True)

    ns["finish_review"] = offline
    return ns["review_modes"](remote, PLAN)


def ordinary_trials(remote, plan, review, control, run, *, prompt_tokens=2048):
    trials = []
    ordinary = [s for s in plan["work"] if s["name"].endswith("-bench") and not s["name"].startswith("preflight")]
    for item in ordinary:
        name = item["name"]
        arm = name.split("-")[1]
        mode = "ar" if arm == "ar" else "mtp"
        ref, = (s for s in control["work"] if s["name"] == f"q2-{mode}-1-bench")
        env = dict(ref["env"])
        if mode == "mtp":
            env["LIE_DIAG_QWEN_GDN_NARROW"] = str(int(arm == "mtpnarrow"))
        args = [s.replace(integrated.RUN, run).replace(ref["name"]+".jsonl", name+".jsonl")
                for s in ref["argv"]]
        for flag in ("--cohort-length", "--cohort-stride"):
            pos = args.index(flag) + 1
            check(args[pos] == "8192", "unexpected reference geometry")
            args[pos] = str(prompt_tokens)
        check(item["env"] == env and item["argv"] == args, "unexpected switch")
        path = remote/(name+".jsonl")
        sample, = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["event"] == "sample"]
        times = c8_pairs.clocks(sample, prompt_tokens=prompt_tokens)
        trial = review["trials"][name]
        service = trial["decode_service"]
        check(trial["prefill"] == 8e9*prompt_tokens/times["prefill"] and
              trial["decode"] == 1024e9/times["decode"], "different denominators")
        trials.append(dict(name=name, ns=times, service_ns=service["duration_ns"],
                           executor_calls=service["calls"], calls_by_user=[v[0] for v in trial["counts"]],
                           accepted=trial["accepted"], drafted=trial["drafted"],
                           historical_matching_rows=trial["exact_rows"], sha256=sha(path)))
    check(all(t["historical_matching_rows"] == 8 for t in trials)
          and review["matched_ar_mtp_rows"] == 8, "historical output drift")
    return trials


def report(evidence):
    root, prior, archive = evidence/RUN, evidence/previous.RUN, evidence/(WINDOW+"1")
    remote = root/"remote"
    plan, failure, record = closed_inventory(root, PLAN, read(prior/"post-release.json"))
    check(sha(prior/"plan.json") == plan["qualification"]["predecessor_plan"] == previous.PLAN
          and sha(archive/"plan.json") == plan["qualification"]["inputs_plan"] == FIRST
          and sha(archive/"tokens.json") == read(archive/"plan.json")["tokens_sha256"]
          == plan["tokens_sha256"] and plan["token_count"] == 16384, "changed inputs")
    control = read(evidence/integrated.RUN/"plan.json")
    check(sha(evidence/integrated.RUN/"plan.json") == plan["source_plan"] == integrated.PLAN
          and control["model_assets"] == plan["model_assets"] == read(archive/"plan.json")["model_assets"],
          "model identity")
    count = payloads(root, prior, plan)
    review = audit_failure(remote, plan, failure)
    turns = audit_turns(remote, review["probes"])
    trials = ordinary_trials(remote, plan, review, control, RUN)
    return dict(window=record, build=plan["qualification"]["source"], images=count,
                remote_review_exit=1, qualified=False, credit_differences=review["credit_differences"],
                tokens_sha256=plan["tokens_sha256"], turns=turns, paired_calls=review["pairs"],
                same_logits=review["same_logits"], same_mtp_state=review["same_mtp_state"],
                matching_rows=review["matched_ar_mtp_rows"], trials=trials, **summary(trials))


def table(data, *, prompt_tokens=2048):
    lines = [f"| Q2 C8, {prompt_tokens} per user | Runs | PP median [range] | Aggregate TG median [range] | PP pooled | TG pooled | Wall output pooled |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(row):
        return f"{row['median']:.2f} [{min(row['rates']):.2f}–{max(row['rates']):.2f}]"
    for arm, title in zip(ARMS, LABELS, strict=True):
        phases = data["phases"][arm]
        pp, tg = phases["prefill"], phases["decode"]
        lines.append(f"| {title} | {len(pp['rates'])} | {fmt(pp)} | {fmt(tg)} | "
                     f"{pp['pooled']:.2f} | {tg['pooled']:.2f} | {phases['wall']['pooled']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "stale table")
    print(json.dumps(data, sort_keys=True, indent=2))
