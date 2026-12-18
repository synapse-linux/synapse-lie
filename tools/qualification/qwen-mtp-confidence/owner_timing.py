#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile reverse-order Q4 owner timing against the separate promotion diagnostic."""
import argparse
import json
from pathlib import Path

from q4_gate import sealed
from q4_seeds import telemetry
from q4_transfer import oracle
from reads import ARMS, PLAN as TRACED, rates, report as traced_report
from report import check, read, sha, verification

PLAN = "ea88d1e287b1b2abdf0aa6721ede37824f18ae24110df223c6f153f463c9c014"
ORDER = "badc"


def verify_policy(lines):
    check(lines.count("G01_OWNER cold-exclusive") == 1, "wrong or missing owner")
    check(not any(line.startswith(("G01_INTERVALS", "G01_READ", "G01_SEED", "G01_EVENT",
                                   "G01_INVALID")) for line in lines), "observer enabled")


def verify_trial(root, w, reference, prompts, revision, review, diagnostic):
    name = w["name"]
    path = root/(name+".jsonl")
    row = verification["sample"](path, prompts, reference, revision, "ar")
    records = [json.loads(s) for s in path.read_bytes().splitlines()]
    point, = [r for r in records if r["event"] == "sample"]
    prep = point["preparation"]
    check(prep["available"] and prep["timing_valid"] and
          prep["submitted"] == prep["bound"] == prep["consumed"] == prep["timed_reads"] == 32
          and prep["prepared_bytes"] == prep["consumed_bytes"] == diagnostic["preparation"]["prepared_bytes"]
          and not any(prep[k] for k in ("tickets", "io_outstanding", "discarded", "io_failures",
                                        "discarded_bytes")), "incomplete preparation")
    log = root/(name+".stderr")
    verify_policy(log.read_text().splitlines())
    check(point["wall_ns"] > 0 and review["exact"] and not review["split_calls"], "invalid timing")
    row.update(pp=65536e9/row["prefill_ns"], tg=1024e9/row["decode_ns"], wall_ns=point["wall_ns"],
               wall_rate=1024e9/point["wall_ns"], preparation=prep, stderr_sha256=sha(log),
               telemetry=telemetry(read(root/(name+"-exit.json"))))
    check(all(row[k] == diagnostic[k] for k in ("calls", "single_calls", "batch_rows", "per_user"))
          and all(row[k] == review[k] for k in ("pp", "tg", "prefill_ns", "decode_ns", "wall_ns",
                                                "calls", "offered", "accepted")), "dispatch or timer drift")
    return row


def report(scope):
    prior = scope.with_name("g01-unified-q4-owner-lookahead-20261212-r1")
    traced = traced_report(prior)
    old = read(prior/"plan.json")
    plan, receipt, checked = sealed(scope, PLAN, traced)
    root = scope/"remote"
    build = scope.with_name("g01-unified-q4-owner-timing-build-20261212-r1")
    proof = plan["build_proof"]
    check(checked["diagnostic"] and not checked["promoted"] and
          [w["name"] for w in plan["work"]] ==
          ["preflight-control", "preflight-candidate", *["q4-cold-"+k for k in ORDER]], "BAAB order")
    check(proof == read(build/"proof.json") and
          all(sha(build/f) == h for f, h in proof["inputs"].items()) and
          all(proof[k] == old["build_proof"][k] for k in
              ("sources", "original_core", "core", "hip_fatbin_sha256", "source_sha256")) and
          all(proof["inputs"][k] == old["build_proof"]["inputs"][k] for k in
              ("core_preparation.c.o", "core_owner_schedule.c.o", "cohort.o", "cli.o", "liblie_core.a")),
          "production objects changed")
    for arm in ("control", "candidate"):
        binary = plan["assets"][arm]
        check(sha(root/Path(binary["path"]).name) == binary["sha256"] == proof["binaries"][arm]["sha256"]
              and binary["sha256"] != old["assets"][arm]["sha256"] and
              read(root/("preflight-"+arm+".stdout")) == binary["identity"] == old["assets"][arm]["identity"],
              "binary identity")
        flags = read(build/(arm+"-link.argv.json"))
        check([s for s in flags if s.startswith("-Wl,--wrap=")] == ["-Wl,--wrap=lie_core_diagnostics_enable"]
              and any(s.endswith("/owner-policy.o") for s in flags), "unexpected wrapper")
    check(all(plan[k] == old[k] for k in ("model_assets", "references", "benchmark")), "backing or scope")
    corpus = plan["references"]["repeat"]
    path = root/corpus["file"]
    check(sha(path) == corpus["sha256"], "repetitive input drift")
    tokens = read(path)
    prompts = [tokens[i:i+8192] for i in range(0, len(tokens), 8192)]
    ref = oracle(prior/"remote/q4-cold-a.jsonl")
    rows = {}
    for key, w in zip(ORDER, plan["work"][2:], strict=True):
        baseline = next(x for x in old["work"] if x["name"] == w["name"])
        check(w["env"] == baseline["env"] and
              w["argv"] == [a.replace(old["label"], plan["label"]) for a in baseline["argv"]],
              "different invocation")
        revision = plan["assets"][ARMS[key]]["identity"]["build_id"]
        rows[key] = verify_trial(root, w, ref, prompts, revision, checked["results"][w["name"]],
                                 traced["trials"][key])
    summary = rates(rows)
    return dict(**receipt, source=traced["source"], control=traced["control"],
                control_binary_sha256=plan["assets"]["control"]["sha256"],
                reference_plan=TRACED, hip_fatbin_sha256=proof["hip_fatbin_sha256"],
                order=ORDER, trials=rows, rates=summary, traced_rates=traced["rates"],
                within_limits=all(r["both_within_loss_limit"] for r in summary.values()),
                promoted=False)


def table(result):
    lines = ["| C8 AR policy only | PP | TG | Wall s | Reader active ms | CPU peak °C |",
             "|---|---:|---:|---:|---:|---:|"]
    for key in ORDER:
        t = result["trials"][key]
        lines.append(f'| {key} {ARMS[key]} | {t["pp"]:,.2f} | {t["tg"]:.3f} | '
                     f'{t["wall_ns"]/1e9:.3f} | {t["preparation"]["reader_active_ns"]/1e6:,.1f} | '
                     f'{t["telemetry"]["peak_cpu_mc"]/1e3:.3f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.scope)
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "owner timing table drift")
    print(json.dumps(result, indent=2, sort_keys=True))
