#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline Q4 ten-frontier replay. Keep the failed diagnostic and its successor together."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import context_owner as base
import c1_factored_walk as historical
from c1_attention import release, retired_inventory
from c1_model_order import ORIGINS, LENGTH
from c1_release import verify_point
from c8_retained import id_hash
from decode_pairs import load
from report import check, read, sha
from residency.analyze import summarize

HERE = Path(__file__).resolve().parent
FAILED = "g01-q4-context-segments-20261217-r1"
RUN = "g01-q4-context-segments-20261217-r2"
FIRST = "97a3af85676cd3a92759bd19513e1349cc83a7cdf31c99663147a582536d49c3"
PLAN = "19e0a7426002cb24754e2128896dc8f78abfe0a94a343c1b8946a0c3a927948e"
COUNT = 10


def previous(evidence, validation):
    prior = base.report(evidence)
    root = evidence / FAILED
    remote = root / "remote"
    plan, error, record = retired_inventory(root, FIRST, prior["window"])
    key = "timing-q4-ar-eager-a"
    check(error == "Phase failed: "+key and read(remote/(key+"-exit.json"))["actual_exit_code"] == -6
          and read(remote/"preflight-bench-exit.json")["actual_exit_code"] == 0
          and len(list(remote.glob("timing-*-exit.json"))) == 1, "unexpected failed stage")
    rows = list(map(json.loads, (remote/(key+".jsonl")).read_bytes().splitlines()))
    jobs = [r for r in rows if r["event"] == "job"]
    points = [r for r in rows if r["event"] == "walk_point"]
    check(len(points) == 4 and [j["output_ids"] for j in jobs] == plan["archived_outputs"][:4],
          "failed stage prefix")
    for i, (job, point) in enumerate(zip(jobs, points, strict=True)):
        verify_point(point, job, i)
    probe = evidence / RUN
    trace = (remote/(key+".stderr")).read_text().splitlines()
    # SIGABRT prevented the end-of-process trace flush. The CPU fixture
    # records the rejecting index, the GPU run only the completed work.
    expected = sum(1+j["decode_calls"] for j in jobs)
    check(expected == 516 and not any(line.startswith("G01_WALK ") for line in trace)
          and (probe/"trigger-old-limit.exit").read_text().strip() == "86"
          and "generation=517 tickets=516 limit=516 rows=32768" in
          (probe/"trigger-old-limit.err").read_text().splitlines(), "observer limit")
    history = historical.verify(evidence, validation)
    tokens = read(remote/"tokens.json")
    check(history == read(root/"long-assets.log") and len(tokens) == COUNT*2048
          and plan["reference_plan_sha256"] == history["plan_sha256"]
          and [id_hash(tokens[:i*2048]) for i in range(1, COUNT+1)] == history["physical_prefixes"][:COUNT]
          and [id_hash(ids) for ids in plan["archived_outputs"]] == history["retained_outputs"]["q4-ar"][:COUNT],
          "historical tokens")
    record.update(failure=error, exit=-6, completed=len(points), expected_tickets=expected, cpu_probe_exit=86,
                  storage=base.mtp_waits.retained(root, evidence/base.CONTROL/"remote", plan))
    return plan, record, prior


def provenance(root, plan, first, prior):
    proof = read(root/"proof.json")
    old = root.with_name(FAILED)
    baseline = read(old/"proof.json")
    # Both sealed scripts have one extra empty line at EOF. Require the
    # exact original bytes, including that newline, for each run.
    sealed = (HERE/"context/segments_review.py").read_bytes() + b"\n"
    for path, receipt, scope in ((root, proof, plan), (old, baseline, first)):
        check(scope["build_receipt_sha256"] == sha(path/"proof.json")
              and receipt["binary_sha256"] == sha(path/"bench") == scope["assets"]["bench"]["sha256"]
              and scope["assets"]["bench"]["identity"] == receipt["identity"]
              and receipt["hip"] == prior["image"] and receipt["base"] == prior["build"]
              and (path/"remote/review.py").read_bytes() == sealed
              and scope["review_sha256"] == sha(path/"remote/review.py")
              and scope["runner_sha256"] == sha(path/"window.py")
              and scope["submit_sha256"] == sha(path/"submit.py"), "binary or runner drift")
        for field, name in (("generator", "generate.py"), ("source", "context.c"), ("header", "context.h")):
            check(receipt[field] == sha(HERE/"context"/name), "overlay drift")
    check(baseline["objects"].items() <= proof["objects"].items()
          and proof["identity"] == baseline["identity"] and not plan["rehearsal"]
          and plan["label"] == RUN and first["label"] == FAILED
          and plan["work"] == json.loads(json.dumps(first["work"]).replace(FAILED, RUN))
          and all(first[k] == plan[k] for k in ("archived_outputs", "expected_counts", "storage",
                                                  "model_assets", "tokens_sha256", "reference_plan_sha256")),
          "workload mismatch")
    observer = dict(frontiers=COUNT, reader_tickets_max=COUNT*129, decode_calls_max=COUNT*128,
                    files={name:sha(root/"ten"/name) for name in ("fixture.c", "survey.c", "owner.c")})
    check(plan["qualification"] == dict(first["qualification"], observer=observer)
          and observer["files"] == proof["observers"], "observer drift")
    return proof


def measure(remote, key, plan, reviewed):
    rows = list(map(json.loads, (remote/(key+".jsonl")).read_bytes().splitlines()))
    def events(kind):
        return [r for r in rows if r["event"] == kind]
    ready, = events("core_ready")
    jobs = events("job")
    status = read(remote/(key+"-exit.json"))
    lines = (remote/(key+".stderr")).read_text().splitlines()
    data = summarize(lines, jobs, [r["preparation"] for r in events("sample")], frontiers=COUNT)
    stat = plan["model_assets"]["qwen_q4"]["stat"]
    check(data["view"] == [stat["device"], stat["inode"], ORIGINS["q4"], LENGTH], "PLE view")
    points = []
    for i, (row, job, point, seal) in enumerate(zip(data["points"], jobs, events("walk_point"),
                                                  reviewed, strict=True)):
        verify_point(point, job, i)
        pp = row["pp"]
        check(job["prefill_capacity"] == 2048 and all(pp[k] == seal[k] for k in
              ("pages", "missing", "signature", "blocks", "survey_ns", "wait_ns")), "survey drift")
        points.append(dict(depth=point["prompt_tokens"], pp=row["pp_ns"], tg=row["tg_ns"],
                           wait=pp["wait_ns"], survey=pp["survey_ns"], missing=pp["missing"],
                           blocks=pp["blocks"], tg_wait=row["tg_reads"]["exposed"], graph=row["graph_ns"],
                           restore=point["checkpoint_restore_ns"], capture=point["checkpoint_capture_ns"],
                           request=job["total_ns"], payload=point["snapshot_payload_bytes"]))
    owner = [s["owner"] for s in reviewed if s["owner"]]
    clocks = load(remote, key.removeprefix("timing-q4-"), data["points"], frontiers=COUNT)
    return base.totals(points, owner, ready, status), clocks


def report(evidence, validation):
    first, failure, prior = previous(evidence, validation)
    root = evidence / RUN
    remote = root / "remote"
    plan, review, record = release(root, PLAN, failure)
    proof = provenance(root, plan, first, prior)
    raw = subprocess.check_output([sys.executable, "-I", "-B", str(HERE/"context/segments_review.py"),
                                   str(remote), PLAN])
    check(raw == (remote/"review.stdout").read_bytes() and review["exact"], "review mismatch")
    check([s["name"] for s in plan["work"]] ==
          ["preflight-bench"] + [f"timing-q4-{mode}-{name}" for mode in ("ar", "mtp")
                                 for name in base.ORDER], "order mismatch")
    storage = base.mtp_waits.retained(root, evidence/base.CONTROL/"remote", plan)
    controls = read(evidence/base.RUN/"plan.json")["work"][1]["env"]
    modes = base.abba(remote, plan, review, controls, measure)
    for result in modes.values():
        runs = result["runs"]
        result["initial_strata"] = {
            label: [name for name, run in runs.items() if bool(run["points"][0]["missing"]) == missing]
            for label, missing in (("positive", True), ("zero", False))}
    return dict(schema="g01.q4.context-segments.v1", failed=failure, window=record, storage=storage,
                build=proof["base"], binary=proof["binary_sha256"], image=proof["hip"],
                criterion=plan["qualification"]["criterion"], modes=modes, promoted=False)


def table(data):
    yield from base.table(data)
    yield ""
    yield "Mean milliseconds for two runs per arm. Growth identifies the operation that requested new pages."
    yield ""
    yield "| Mode | Depth | Growth | Drain and map ms | PP eager / pages | TG eager / pages | Restore eager / pages |"
    yield "|---|---:|---|---:|---:|---:|---:|"
    for mode, value in data["modes"].items():
        runs = value["runs"]
        for i in range(COUNT):
            growth = [runs["pages-"+tag]["owner"][i]["growth"] for tag in "ab"]
            check(len({g and g["phase"] for g in growth}) == 1, "growth phase mismatch")
            def elapsed(arm, metric):
                return median(runs[arm+"-"+t]["points"][i][metric] for t in "ab")/1e6
            cols = [mode.upper(), f"{2*(i+1)}K", "—", "—"]
            if growth[0]:
                cols[2:] = [growth[0]["phase"], f"{median(g['ns'] for g in growth)/1e6:.2f}"]
            cols += [f"{elapsed('eager', k):.2f} / {elapsed('pages', k):.2f}" for k in ("pp", "tg", "restore")]
            yield "| " + " | ".join(cols) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence, args.validation)
    if args.check_table:
        check(args.check_table.read_text().count("\n".join(table(result))) == 1, "table mismatch")
    print(json.dumps(result, indent=2))
