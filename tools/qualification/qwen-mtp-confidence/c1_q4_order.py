#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the counterbalanced original-Q4 AR comparison from sealed evidence."""
import argparse
import json
from pathlib import Path
import runpy
from statistics import median

from c1_attention import release
from c1_integrated_walk import CAMPAIGNS, rates
from report import check, sha


NAME = "g01-q4-original-ar-order-20261218-r1"
PLAN = "f8480b223e0f9c3aa084f168e2600c88ca93c2687f1f218411385d91721dbcac"
ORDER = "abbabaab"


def compare(trials, order=ORDER, frontiers=(2048, 4096, 6144, 8192)):
    """Keep process-disjoint pairs and keep first loads visible."""
    check(len(trials) == len(order), "incomplete trial order")
    check("".join(row["arm"] for row in trials) == order, "wrong trial order")
    for run in trials:
        check(tuple(p["frontier"] for p in run["rows"]) == frontiers, "wrong trial points")
    check(all([point["ids"] for point in r["rows"]] ==
              [point["ids"] for point in trials[0]["rows"]] for r in trials), "output drift")
    rows = [dict(arm=t["arm"], initial=rates(t["rows"][:1]), total=rates(t["rows"]),
                 stages=[dict(frontier=r["frontier"], **rates([r])) for r in t["rows"]],
                 peak_cpu_mc=t["peak_cpu_mc"], seconds=t["trial_seconds"],
                 resident_model_before=t["resident_before"]["model"],
                 resident_model_after=t["resident_after"]["model"],
                 read_bytes=t["final_io"][2] if t["final_io"] else None,
                 major_faults=t["final_io"][3] if t["final_io"] else None)
            for t in trials]
    arms, pairs = {}, []
    for arm in "ab":
        chosen = [r for r in rows if r["arm"] == arm]
        arms[arm] = {point: {metric: dict(
            median=median(r[point][metric] for r in chosen),
            minimum=min(r[point][metric] for r in chosen),
            maximum=max(r[point][metric] for r in chosen))
            for metric in ("pp","tg")} for point in ("initial","total")}
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        a,b = (first,second) if first["arm"] == "a" else (second,first)
        pairs.append(dict(order=first["arm"]+second["arm"],
            whole_delta_pct={k:100*(b["total"][k]/a["total"][k]-1) for k in ("pp","tg")},
            first_delta_pct={k:100*(b["initial"][k]/a["initial"][k]-1) for k in ("pp","tg")},
            frontier_pp_delta_pct=[100*(y["pp"]/x["pp"]-1)
                                   for x,y in zip(a["stages"],b["stages"],strict=True)]))
    return dict(arms=arms, pairs=pairs, trials=rows)


def report(evidence):
    root = evidence / NAME
    earlier = evidence / "g01-unified-halo-walk8k-20261212-r1"
    recent = evidence / CAMPAIGNS["q4"][0]
    _, _, predecessor = release(recent, CAMPAIGNS["q4"][1])
    plan, review, record = release(root, PLAN, predecessor,
        retained_assets={"a": earlier/"bench-candidate", "b": recent/"bench"})
    check(sha(root/"review.py") == plan["review_sha256"], "local reviewer mismatch")
    replay = runpy.run_path(str(root/"review.py"))["review"](root/"remote",PLAN)
    check(replay == review, "independent replay differs")
    names = [entry["name"] for entry in plan["work"][2:]]
    check(set(names) == set(review["cases"]) and len(names) == 8, "wrong review cases")
    comparison = compare([review["cases"][name] for name in names])
    return dict(window=record, corpus_sha256=plan["tokens_sha256"], input_frontiers=[2048,4096,6144,8192],
                output_tokens=128, context_capacity=262273, row_storage="original-gguf",
                binaries={arm:{k:a[k] for k in ("source_plan","sha256")} |
                          {"build":a["identity"]["build_id"]} for arm,a in plan["assets"].items()},
                outputs_matching=32, **comparison)


def page_report(evidence):
    """Report the instrumented reader observations separately from throughput."""
    scope = evidence / "g01-q4-original-ar-ple-20261218-r1"
    build = evidence / "g01-q4-original-ar-ple-build-20261218-r1"
    digest = "c12267404bde93962897f22300a16ba4fb0b65d5a6238b104cb0285214073281"
    control = report(evidence)
    plan, review, record = release(scope, digest, control["window"])
    check(sha(scope / "review.py") == plan["review_sha256"], "local page reviewer mismatch")
    replay = runpy.run_path(str(scope / "review.py"))["review"](scope / "remote", digest)
    check(replay == review and replay["exact"], "page replay differs")

    proof = json.loads((build / "proof.json").read_bytes())
    check(sha(build / "proof.json") == plan["build_proof_sha256"]
          and proof["production"] == control["binaries"]["b"]["sha256"]
          and proof["observed"] == plan["assets"]["bench"]["sha256"]
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and plan["tokens_sha256"] == control["corpus_sha256"], "unexpected observer")
    first = [rows[0] for rows in review["runs"].values()]
    return dict(window=record, diagnostic=True, comparison_window=control["window"],
                original_binary=proof["production"], observer_binary=proof["observed"],
                hip_image=proof["image"], corpus_sha256=plan["tokens_sha256"],
                first_wait_share=[r["wait_ns"] / r["pp_ns"] for r in first],
                output_streams=sum(len(rows) for rows in review["runs"].values()),
                runs=review["runs"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence",type=Path)
    cli.add_argument("--pages", action="store_true", help="replay the separate observer scope")
    args = cli.parse_args()
    result = page_report(args.evidence) if args.pages else report(args.evidence)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
