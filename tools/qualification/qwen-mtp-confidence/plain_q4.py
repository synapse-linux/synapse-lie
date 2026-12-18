#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the Q4 anchor-only expert witness with the C17 pricing decisions."""

import argparse
import json
from pathlib import Path
import re

from report import check, read, sha, verification
from target_widths import summarize, target_windows

BASE = Path(__file__).resolve().parents[3]
SOURCE = "301952cbdac479603d36aea1118d523d1c0d30fd"
PLAN = "c219aaee1c4b83329b79988885893f363b60133e87c37c09abfd78f41b9e7f70"
TIME_PLAN = "950537d8e67fadb8da008872fe76c2473c744746620ec4de1468944aa17ea32c"
IMAGE = "b20580d0fee22bedcd052e162450773be025a377675da8b5f2b5efde2baf1c70"


def plain_groups(lines, candidate, decisions):
    """Match one completion witness to every eligible group and forbid it elsewhere."""
    observed = {}
    pending = None
    for line in lines:
        if line.startswith("LIE_QWEN_Q4_PLAIN"):
            match = re.fullmatch(r"LIE_QWEN_Q4_PLAIN sessions=([2-8]) layers=48", line)
            check(match and candidate and pending is None, "invalid expert count or route")
            pending = int(match.group(1))
        elif pending and line.startswith("G01_DRAFT "):
            row = list(map(int, line.split()[1:]))
            check(row[1:4] == [pending, 0, 0] and row[6] == 1 and row[0] not in observed,
                  "misplaced expert witness")
            observed[row[0]] = pending
            pending = None
    expected = {g: n for g, n, k in decisions if k == 0} if candidate else {}
    check(not pending and observed == expected and bool(observed) == candidate,
          "plain witnesses differ from zero-draft observations")
    return observed


def paired_rates(trials):
    """Apply the predeclared ABBA follow-up gate, retaining both individual orders."""
    a, b, c, d = (trials["q4-mtp-"+suffix] for suffix in "abcd")
    check(all(r["per_user"] == a["per_user"] for r in (b, c, d)), "changed speculation")
    result = {}
    for key in ("pp", "tg"):
        spread = max(a[key], d[key]) / min(a[key], d[key]) - 1
        deltas = [b[key] / a[key] - 1, c[key] / d[key] - 1]
        result[key] = dict(control_spread_pct=100*spread,
                           paired_pct=[100*x for x in deltas],
                           passed=min(deltas) > spread if key == "tg" else min(deltas) >= -spread)
    result["follow_up"] = result["pp"]["passed"] and result["tg"]["passed"]
    return result


def audit(scope):
    digest = sha(scope / "plan.json")
    check(digest in (PLAN, TIME_PLAN), "unknown study")
    diagnostic = digest == PLAN
    plan, post, seal = verification["verified_release"](scope, digest, 0)
    root = scope / "remote"
    exe, proof = plan["assets"]["candidate"], plan["build_proof"]
    review = read(root / "matched-comparison.json")
    check(sha(scope / "plan.json") == review["plan_sha256"] == digest and
          plan["review_sha256"] == sha(scope / "review.py"), "review identity")
    check(proof["identity"] == exe["identity"] and proof["identity"]["build_id"] == SOURCE
          and (proof["parent_image"] == IMAGE if diagnostic else "trace_sha256" not in proof)
          and proof["hip_fatbin_sha256"] == IMAGE
          and sha(root / "synapse-lie-bench") == exe["sha256"] == proof["cohort_sha256"]
          and proof["plain_recipe"] == sha(BASE / "adapters/gufo-state/qwen-mtp-q4-plain-edits.json"),
          "unexpected image, recipe or binary")
    if diagnostic:
        orders = {"q4-mtp-a": False, "q4-mtp-b": True, "q2-mtp-a": True}
    else:
        orders = {"q4-mtp-"+s: s in "bc" for s in "abcd"}
    check([w["name"] for w in plan["work"]] ==
          ["preflight-candidate", *orders], "unexpected work")
    trials = {}
    q4_controls = []
    for phase in plan["work"][1:]:
        name = phase["name"]
        model = name.split("-")[0]
        candidate = name == "q4-mtp-b"
        record = review["results"][name]
        status = read(root / (name+"-exit.json"))
        command = read(root / (name+"-command.json"))
        env = command["env"]
        argv = command["argv"]
        check(status["actual_exit_code"] == 0 and status["error"] is None
              and argv == phase["argv"] and all(env.get(k) == v for k, v in phase["env"].items())
              and "--mtp" in argv and "--ignore-eos" in argv and argv[0] == exe["path"]
              and argv[argv.index("--model")+1] == plan["model_assets"]["qwen_"+model]["path"]
              and env["LIE_QWEN_MTP_DS4_DEPTH"] == "2", "wrong command")
        switches = dict(WITNESS=str(int(diagnostic)), COST_AWARE="1", KV_ONLY="0", FILTER="0", TWO_DRAFTS="0",
                        Q4_PLAIN=str(int(orders[name])))
        check(all(env["LIE_DIAG_QWEN_BATCH_"+s] == v for s, v in switches.items()), "switch drift")
        if model == "q4":
            args = argv.copy()
            args[args.index("--output")+1] = "out"
            q4_controls.append((args, {k: v for k, v in env.items() if k != "LIE_DIAG_QWEN_BATCH_Q4_PLAIN"}))
        ref = plan["references"][model]
        data = root / ref["file"]
        check(sha(data) == plan["tokens_sha256"] == ref["sha256"], "wrong input")
        ids = read(data)
        prompts = [ids[i:i+8192] for i in range(0, 65536, 8192)]
        stats = verification["sample"](root / (name+".jsonl"), prompts, ref["output"], SOURCE, "mtp")
        check(record["exact"] and all(stats[k] == record[k] for k in
              ("calls", "offered", "accepted", "prefill_ns", "decode_ns")), "review totals")
        stats.update(advances=1024-stats["accepted"], rejected=stats["offered"]-stats["accepted"],
                     peak_cpu_mc=verification["cpu_peak"](status))
        stats["target_positions"] = stats["advances"] + stats["offered"]
        lines = (root / (name+".stderr")).read_text().splitlines()
        if diagnostic:
            stats.update(verification["vector_decisions"](lines, ref["output"], stats, status, record))
            for key in ("prefill_ns", "decode_ns"):
                del stats[key]
            groups = plain_groups(lines, candidate, record["widths"])
            check({str(k): v for k, v in groups.items()} == record["plain_groups"], "different witness map")
            stats.update(plain_calls=len(groups), plain_layers=48*len(groups),
                         full_widths=summarize(target_windows(lines)))
        else:
            check(not any(line.startswith(("G01_", "LIE_QWEN_Q4_PLAIN", "LIE_QWEN_MTP_"))
                          for line in lines), "trace in timing")
            stats.update(pp=65536e9/stats["prefill_ns"], tg=1024e9/stats["decode_ns"])
            check(stats["pp"] == record["pp"] and stats["tg"] == record["tg"]
                  and 0 < stats["accepted"] <= stats["offered"] < stats["advances"]-8,
                  "rates or draft budget")
        trials[name] = stats
    check(all(row == q4_controls[0] for row in q4_controls), "more than one Q4 switch changed")
    if diagnostic:
        check(trials["q4-mtp-a"]["decisions_sha256"] == trials["q4-mtp-b"]["decisions_sha256"],
              "pricing decision drift")
    return dict(plan_sha256=digest, source=SOURCE, hip_image_sha256=IMAGE, bench_sha256=exe["sha256"],
                strong_sha256=post["strong_sha256"], release_sha256=post["release_sha256"],
                verified_files=len(seal["artifact_hashes"]), trials=trials, diagnostic_only=diagnostic,
                gates=None if diagnostic else paired_rates(trials),
                promoted=False, exact_ids=sum(r["exact_output_ids"] for r in trials.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(audit(parser.parse_args().scope), indent=2, sort_keys=True))
