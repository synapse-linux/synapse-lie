#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify Q4 ready-peer handling on short and repetitive cohorts without a GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from q4_gate import sealed
from q4_seeds import PLAN as FIRST, SOURCE, SWITCH, groups, paired_rates, telemetry
from report import check, read, sha, verification

PLAN = "a1528eb4bc1e2bdcd20dbcac506166e8a1e5a1a19d55b93c343b7f7b3e7d2a3e"
PREVIOUS = dict(
    release_sha256="4667ac57d8c408df21caf1854b4519bf57370e25c7190b35e7aadffb8ad4dea7",
    strong_sha256="46303b6d6e974901ee2d1d57420ab5190913c035a05396738d15cd254bf90e85")
COHORTS = {"short": 2048, "repeat": 8192}
ARMS = {"ar": "AR", "a": "MTP A1", "b": "MTP B1", "c": "MTP B2", "d": "MTP A2"}


def oracle(path):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    check(records[0]["mode"] == "ar" and records[-1]["exit_code"] == 0, "missing AR control")
    return [r["output_ids"] for r in verification["rows"](records, "job")]


def decision(rows, historical):
    ar, a, b, c, d = (rows[arm] for arm in ARMS)
    stable = a["per_user"] == d["per_user"] and b["per_user"] == c["per_user"]
    matched = stable and a["per_user"] == b["per_user"]
    reached = b["reached"] == c["reached"] == list(range(2, 8))
    rates = paired_rates(a, b, c, d)
    for metric, rate in rates.items():
        rate["ar"] = ar[metric]
        rate["vs_ar"] = rate["candidate"]/ar[metric]-1
    return dict(stable=stable, matched=matched, all_reached=reached, **rates,
                follow_up=matched and reached and historical is not False
                and all(rate["passed"] for rate in rates.values()))


def trial(root, work, prompts, reference, enabled, mode, expected):
    name = work["name"]
    depth = len(prompts[0])
    log = root/(name+".stderr")
    reached = groups(log.read_text().splitlines(), enabled)
    row = verification["sample"](root/(name+".jsonl"), prompts, reference, SOURCE, mode, depth=depth)
    row.update(reached=reached, telemetry=telemetry(read(root/(name+"-exit.json"))),
               stderr_sha256=sha(log), pp=8e9*depth/row["prefill_ns"], tg=1024e9/row["decode_ns"])
    streams = [[r["calls"], r["offered"], r["accepted"]] for r in row["per_user"]]
    check(streams == expected["streams"] and expected["split_calls"] == len(reached)
          and expected["exact"] and expected["output_sha256"] ==
          sha256(json.dumps(reference, separators=(",", ":")).encode()).hexdigest()
          and all(row[k] == expected[k] for k in ("offered", "accepted", "calls", "prefill_ns",
                                                 "decode_ns", "pp", "tg")), "review mismatch")
    return row


def cohort(root, plan, checked, dataset, phases):
    depth = COHORTS[dataset]
    ref = plan["references"][dataset]
    file = root/ref["file"]
    tokens = read(file)
    check(ref["depth"] == depth and sha(file) == ref["sha256"]
          and len(tokens) == depth*8, "input drift")
    prompts = [tokens[i:i+depth] for i in range(0, len(tokens), depth)]
    check(len(set(map(tuple, prompts))) == 8, "duplicate prompts")
    reference = oracle(root/f"q4-{dataset}-ar.jsonl")
    historical = reference == ref["output"] if dataset == "repeat" else None
    trials = {}
    for arm, work in zip(ARMS, phases, strict=True):
        name = work["name"]
        args, env = list(work["argv"]), dict(work["env"])
        enabled = arm in ("b", "c")
        mode = "ar" if arm == "ar" else "mtp"
        stage = Path(plan["assets"]["candidate"]["path"]).parent
        check(name == f"q4-{dataset}-{arm}" and env.pop(SWITCH) == str(int(enabled))
              and args[0] == plan["assets"]["candidate"]["path"]
              and args[args.index("--model")+1] == plan["model_assets"]["qwen_q4"]["path"]
              and args[args.index("--tokens-file")+1] == str(stage/ref["file"])
              and args[args.index("--output")+1] == str(stage/(name+".jsonl"))
              and ("--mtp" in args) == (mode == "mtp"), "command drift")
        args[args.index("--output")+1] = "<log>"
        if mode == "ar":
            baseline = args, env
        else:
            args.remove("--mtp")
            check((args, env) == baseline, "other configuration changed")
        result = checked["results"][name]
        check(result["historical"] is historical, "historical output drift")
        trials[arm] = trial(root, work, prompts, reference, enabled, mode, result)
    summary = decision(trials, historical)
    for key, value in checked["summary"][dataset].items():
        if key in ("pp", "tg"):
            check(all(summary[key][k] == v for k, v in value.items()), "rate mismatch")
        else:
            check(summary[key] == value, "transfer gate mismatch")
    return dict(depth=depth, input_sha256=sha(file), matches_historical_ar=historical,
                trials=trials, **summary)


def report(scope):
    plan, receipt, checked = sealed(scope, PLAN, PREVIOUS)
    root = scope/"remote"
    first = scope.with_name("g01-unified-q4-seed-peers-c8-20261212-r1")
    original = read(first/"plan.json")
    check(sha(first/"plan.json") == FIRST and original["build_proof"] == plan["build_proof"]
          and receipt["binary_sha256"] == plan["build_proof"]["binary_sha256"]
          and plan["build_proof"]["identity"]["build_id"] == SOURCE, "changed build")
    check(sha(first/"tokens.json") == original["tokens_sha256"]
          and read(root/"tokens.json") == read(first/"tokens.json")[65536:81920],
          "short prompts overlap original cohort or differ from selected windows")
    check(sha(root/"dec04.json") == "99428656debce337659c75224c98dacf7cf6da170b3a17c53b5ee88c9c598fca",
          "repetitive input drift")
    check(len(plan["work"]) == 11 and plan["work"][0]["name"] == "preflight-candidate", "inventory")
    cohorts = {key: cohort(root, plan, checked, key, plan["work"][1+i*5:6+i*5])
               for i, key in enumerate(COHORTS)}
    follow = all(item["follow_up"] for item in cohorts.values())
    check(follow == checked["follow_up"], "overall transfer gate")
    return dict(**receipt, source=SOURCE, reference_plan=FIRST, cohorts=cohorts,
                historical_log_sha256=plan["references"]["repeat"]["log_sha256"],
                follow_up=follow, promoted=False)


def table(result):
    lines = ["| C8 cohort | Arm | PP | TG | Dispatches | Accepted / offered | Ready batches |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key in COHORTS:
        for arm, label in ARMS.items():
            r = result["cohorts"][key]["trials"][arm]
            drafts = f'{r["accepted"]} / {r["offered"]}' if r["offered"] else "—"
            lines.append(f'| {key} | {label} | {r["pp"]:,.2f} | {r["tg"]:.3f} | '
                         f'{r["calls"]} | {drafts} | {len(r["reached"])} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.scope)
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 transfer table drift")
    print(json.dumps(result, indent=2, sort_keys=True))
