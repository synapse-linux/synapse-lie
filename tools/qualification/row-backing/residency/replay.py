#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the private Q4 reader survey with the sealed 8K production controls."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
# report needs the confidence package's analyze. Keep this directory ahead
# of walk, whose replay and test_replay have the same names as ours.
sys.path[:0] = [str(HERE.parents[1]/"qwen-mtp-confidence"), str(HERE.parent)]
sys.path.append(str(HERE.parent/"walk"))
from report import check, read, sha
from c1_attention import release
from c1_model_order import ORIGINS, LENGTH
import c1_q4_quad_walk as prior
from residency.analyze import summarize

RUN = "g01-q4-residency-walk-20261216-r1"
BUILD = "g01-q4-residency-walk-build-20261216-r1"
PLAN = "af95f6115c918b0814d160ebde0edeb0a76beca608827241e24d48b651c42c45"
GATE = dict(diagnostic=True, pp_min_wait_ms=50, decode_min_wait_ms=50, read_share_pct=50)
PAIRS = {"AR a": ("ar-control-a", "ar-current-a"),
         "AR b": ("ar-control-b", "ar-current-b"),
         "MTP repeat": ("mtp-current-a", "mtp-current-b")}


def contrast(left, right, wa, wb, minimum_ms):
    """Signed right minus left. Attribute a strict majority in the slower direction."""
    check(0 <= wa <= left and 0 <= wb <= right and min(left, right) > 0, "invalid wait")
    elapsed = right-left
    delta = wb-wa
    slow = wb if elapsed > 0 else wa
    sign = 1 if elapsed > 0 else -1
    majority = (elapsed != 0 and slow >= minimum_ms*1_000_000 and
                sign*delta*100 > GATE["read_share_pct"]*abs(elapsed))
    return dict(elapsed_ns=elapsed, wait_ns=delta, majority=majority)


def compare(a, b):
    pp = contrast(a["pp_ns"], b["pp_ns"], a["pp"]["wait_ns"], b["pp"]["wait_ns"],
                  GATE["pp_min_wait_ms"])
    tg = contrast(a["tg_ns"], b["tg_ns"], a["tg_reads"]["exposed"], b["tg_reads"]["exposed"],
                  GATE["decode_min_wait_ms"])
    tg["cold_ns"] = b["tg_reads"]["cold"]-a["tg_reads"]["cold"]
    return dict(pp=pp, tg=tg)


def provenance(evidence, plan):
    root, build = evidence/RUN, evidence/BUILD
    b = read(build/"proof.json")
    prev = read(evidence/prior.RUN/"plan.json")
    base = prev["assets"]["bench"]
    image = read(evidence/"g01-q4-quad-auto-build-20261216-r1"/"proof.json")["binaries"]["bench"]["hip"]
    check(plan["source_plan"] == prior.PLAN and plan["label"] == RUN and not plan["rehearsal"]
          and plan["orders"] == dict(ar="ABBA", mtp="BB") and plan["qualification"] == GATE
          and all(plan[k] == prev[k] for k in ("archived_outputs", "expected_counts", "model_assets",
                                               "tokens_sha256", "isa_receipt_sha256"))
          and sha(root/"window.py") == plan["runner_sha256"]
          and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(root/"remote/review.stdout"), "source mismatch")
    check(sha(build/"proof.json") == plan["build_receipt_sha256"]
          and b["identity"] == base["identity"] == read(root/"remote/preflight-bench.stdout")
          and b["production"] == base["sha256"] and b["image"] == image
          and all(sha(HERE/k) == value for k, value in b["clocks"].items())
          and all((build/f"ctest-{mode}.exit").read_text().strip() == "0" for mode in ("ON", "OFF")),
          "observer image or instrumentation changed")
    new = json.loads(json.dumps(base).replace(prior.RUN, RUN))
    check(plan["assets"] == dict(bench=dict(new, sha256=b["observed"], bytes=b["bytes"])),
          "observer binary")
    a, b_rev, mtp = PAIRS.values()
    keys = ["preflight-bench"] + ["timing-q4-"+k for k in (*a, *reversed(b_rev), *mtp)]
    work = {step["name"]: step for step in prev["work"]}
    check(plan["work"] == json.loads(json.dumps([work[key] for key in keys]).replace(prior.RUN, RUN)),
          "unmatched diagnostic order or invocation")
    return keys[1:], {k: b[k] for k in ("production", "observed", "image", "clocks")}


def instrumented(remote, key, plan, tokens, reviewed, asset="bench"):
    path = remote/(key+".jsonl")
    build = plan["assets"][asset]["identity"]["build_id"]
    mode = key.split("-")[2]
    base = [{k:row[k] for k in ("pp", "tg", "counts")} for row in reviewed]
    prior.clocks(remote, key, build, tokens, plan["archived_outputs"], plan["expected_counts"]["q4-"+mode], base)
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    jobs = [r for r in rows if r["event"] == "job"]
    samples = [r["preparation"] for r in rows if r["event"] == "sample"]
    data = summarize((remote/(key+".stderr")).read_text().splitlines(), jobs, samples)
    stat = plan["model_assets"]["qwen_q4"]["stat"]
    check(data["view"] == [stat["device"], stat["inode"], ORIGINS["q4"], LENGTH], "PLE view")
    for point, seal in zip(data["points"], reviewed, strict=True):
        check(all(point["pp"][k] == seal[k] for k in
                  ("pages", "missing", "signature", "blocks", "survey_ns", "wait_ns")), "survey mismatch")
        point["counts"] = seal["counts"]
    return data["points"]


def replay(evidence):
    original = prior.report(evidence)
    root = evidence/RUN
    remote = root/"remote"
    plan, sealed, window = release(root, PLAN, original["window"])
    keys, binaries = provenance(evidence, plan)
    check(sealed["exact"] and set(sealed["runs"]) == set(keys), "incomplete review")
    tokens = read(remote/"tokens.json")
    runs, pressure = {}, {}
    for key in keys:
        name = key.removeprefix("timing-q4-")
        runs[name] = instrumented(remote, key, plan, tokens, sealed["runs"][key])
        pressure[name] = prior.ref.pressure(read(remote/(key+"-exit.json")))
    for rows in zip(*runs.values(), strict=True):
        check(len({(p["pp"]["pages"], p["pp"]["signature"]) for p in rows}) == 1, "different pages")
    pairs = {name: [compare(a, b) for a, b in zip(runs[left], runs[right], strict=True)]
             for name, (left, right) in PAIRS.items()}
    peak = max(r["peak_cpu_mc"] for r in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "thermal limit")
    return dict(window=window, original_plan=prior.PLAN, gate=GATE, build=binaries,
                tokens_sha256=plan["tokens_sha256"], output_ids_checked=len(runs)*4*128,
                peak_cpu_mc=peak, command_pressure=pressure, runs=runs, pairs=pairs)


def rows(report):
    for name, run in report["runs"].items():
        for i, point in enumerate(run, 1):
            pp = point["pp"]
            cells = [f'{name} {2*i}K', str(pp["pages"]), str(pp["missing"]), f'{pp["blocks"]/2048:.2f}']
            times = [point["pp_ns"], pp["survey_ns"], pp["wait_ns"], point["pp_remaining_ns"],
                     point["tg_ns"], point["tg_reads"]["exposed"], point["tg_reads"]["cold"], point["graph_ns"]]
            yield "| " + " | ".join(cells + [f"{ns/1e6:.2f}" for ns in times]) + " |"


def deltas(report):
    for name, pairs in report["pairs"].items():
        for i, pair in enumerate(pairs, 1):
            cells = [f'{name} {2*i}K']
            for phase in ("pp", "tg"):
                item = pair[phase]
                cells.extend(f"{item[k]/1e6:+.2f}" for k in ("elapsed_ns", "wait_ns"))
                if phase == "tg":
                    cells.append(f'{item["cold_ns"]/1e6:+.2f}')
                cells.append("yes" if item["majority"] else "no")
            yield "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = replay(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in [*rows(data), *deltas(data)]:
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print("\n".join([*rows(data), "", *deltas(data)]) if args.table else json.dumps(data, indent=2))
