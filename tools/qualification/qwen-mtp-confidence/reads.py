#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify exact consumption of preparation hints in the exclusive C8 owner."""
import argparse
import json
from pathlib import Path

from intervals import PLAN as INTERVALS, case
from q4_gate import sealed
from q4_seeds import SOURCE, pooled
from q4_transfer import oracle
from report import check, read, sha

PLAN = "7ac1407e2ff9898e7f41d01636148ba2a643bb0e132e9e5d90ca9db2464f31f2"
FIX = "a2c114c586206106e1ba5d093512c7ea2605db84"
PREVIOUS = dict(release_sha256="20a27da22920776570a68ff9936fcc6190de46cfc3bc3a5d83476f0d6b5da925",
                strong_sha256="3b56b93e17efffd1d7e3305c5ca18880ecdd5f01256c499e4ceabbd95737a99e")
ARMS = dict(a="control", b="candidate", c="candidate", d="control")


def consume(events):
    """A hint for the next physical chunk must be consumed by the next demand."""
    cursor = 0
    counts = dict(hints=0, refused=0, promotions=0)
    promoted = []
    for user in range(8):
        hits = 0
        for end in range(2048, 8193, 2048):
            expected = 0
            if cursor < len(events) and events[cursor][2]:
                row = events[cursor]
                check(end > 2048 and row[:4] == [user, end, 1, 0] and row[4] in (0, 7),
                      "invalid hint or frontier")
                counts["hints"] += 1
                expected = int(row[4] == 0)
                counts["refused"] += 1-expected
                cursor += 1
            check(cursor < len(events) and events[cursor] == [user, end, 0, expected, 0],
                  "missing or unexpected promotion")
            cursor += 1
            hits += expected
        promoted.append(hits)
    check(cursor == len(events), "extra read")
    counts.update(promotions=sum(promoted), per_prompt=promoted)
    return counts


def rates(rows):
    summary = {}
    for key in ("pp", "tg", "wall_rate"):
        a, b, c, d = (rows[k][key] for k in ARMS)
        control, candidate = pooled(a, d), pooled(b, c)
        pairs = [b/a-1, c/d-1]
        spread = max(a, d)/min(a, d)-1
        summary[key] = dict(control=control, candidate=candidate, paired=pairs,
                            control_spread=spread, gain=candidate/control-1,
                            both_above_spread=min(pairs) > spread,
                            both_within_loss_limit=min(pairs) >= -spread)
    return summary


def report(scope):
    plan, receipt, checked = sealed(scope, PLAN, PREVIOUS)
    prior = scope.with_name("g01-unified-q4-prefill-policy-20261212-r1")
    build = scope.with_name("g01-unified-q4-owner-lookahead-build-20261212-r1")
    root = scope/"remote"
    proof = plan["build_proof"]
    old = read(prior/"plan.json")
    check(sha(prior/"plan.json") == INTERVALS and proof == read(build/"proof.json")
          and old["build_proof"]["hip_fatbin_sha256"] == proof["hip_fatbin_sha256"]
          and old["build_proof"]["source_sha256"] == proof["source_sha256"]
          and old["assets"]["candidate"]["sha256"] == proof["original"]
          and all(sha(build/f) == h for f, h in proof["inputs"].items()), "build mismatch")
    check(plan["model_assets"] == old["model_assets"] and plan["references"] == old["references"]
          and plan["benchmark"] == old["benchmark"] and
          sha(prior/"remote/release.json") == PREVIOUS["release_sha256"] and
          sha(prior/"remote/strong-closure.json") == PREVIOUS["strong_sha256"],
          "control evidence drift")
    check(checked["diagnostic"] and not checked["promoted"] and
          [w["name"] for w in plan["work"]] ==
          ["preflight-control", "preflight-candidate", *["q4-cold-"+k for k in ARMS]], "work order")
    for arm, revision in (("control", SOURCE), ("candidate", FIX)):
        exe = plan["assets"][arm]
        check(exe["identity"] == dict(old["assets"]["candidate"]["identity"], build_id=revision)
              and proof["binaries"][arm]["sha256"] == exe["sha256"] == sha(root/Path(exe["path"]).name)
              and read(root/("preflight-"+arm+".stdout")) == exe["identity"], "masked identity")
    ref = oracle(prior/"remote/q4-cold-ar.jsonl")
    baseline = next(w for w in old["work"] if w["name"] == "q4-cold-ar")
    rows = {}
    for (key, arm), w in zip(ARMS.items(), plan["work"][2:], strict=True):
        name = w["name"]
        argv = [arg.replace(old["label"], plan["label"]).replace("q4-cold-ar.jsonl", name+".jsonl")
                for arg in baseline["argv"]]
        argv[0] = plan["assets"][arm]["path"]
        check(argv == w["argv"] and w["env"] == baseline["env"], "protocol drift")
        reviewed = checked["results"][name]
        row = case(root, plan, w, ref, reviewed, ar_build=FIX if arm == "candidate" else SOURCE)
        reads = consume([json.loads(s.split(" ", 1)[1]) for s in (root/(name+".stderr")).read_text().splitlines()
                         if s.startswith("G01_READ ")])
        check(all(reads[k] == reviewed[k] for k in ("hints", "promotions"))
              and row["wall_ns"] == reviewed["wall_ns"] and row["wall_ns"] > 0
              and row["widths_before_last_prompt"] == list(range(1, 8))
              and row["offered"] == row["accepted"] == 0, "orphan read or workload drift")
        clocks = read(root/(name+"-exit.json"))
        row.update(reads=reads, wall_rate=1024e9/row["wall_ns"],
                   minimum_available_bytes=clocks["lowest_available_memory_bytes"],
                   chunk_position_ns=[sum(c["ns"] for c in row["chunks"][i::4]) for i in range(4)])
        rows[key] = row
    prep = [trial["preparation"] for trial in rows.values()]
    check(all(p["prepared_bytes"] == p["consumed_bytes"] == prep[0]["prepared_bytes"] > 0
              and p["discarded_bytes"] == 0 for p in prep), "preparation byte mismatch")
    return dict(**receipt, source=FIX, control=SOURCE, reference_plan=INTERVALS,
                control_binary_sha256=plan["assets"]["control"]["sha256"],
                hip_fatbin_sha256=proof["hip_fatbin_sha256"], trials=rows, rates=rates(rows),
                diagnostic=True, promoted=False)


def table(result):
    lines = ["| C8 AR | Hints | Promoted | Refused | PP | TG | Wall s | Reader active ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, arm in ARMS.items():
        t = result["trials"][key]
        r = t["reads"]
        lines.append(f'| {key} {arm} | {r["hints"]} | {r["promotions"]} | {r["refused"]} | '
                     f'{t["pp"]:,.2f} | {t["tg"]:.3f} | {t["wall_ns"]/1e9:.3f} | '
                     f'{t["preparation"]["reader_active_ns"]/1e6:,.1f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.scope)
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 read table drift")
    print(json.dumps(result, indent=2, sort_keys=True))
