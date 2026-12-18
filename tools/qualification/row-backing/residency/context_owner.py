#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay both ABBA walks. No model or machine access."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

import mtp_waits
from c1_attention import closed_inventory
from report import check, read, sha

RUN = "g01-q4-context-owner-20261217-r1"
PLAN = "45e5deb88bbf4961276162e633e6cc1fe3d58d9df78dd12ee39f723312b9e22c"
CORRECTION = "7d79eed62700425e5577bcf202f821e868395c20b97258f7f8dbd07920b8e632"
PRIOR = dict(strong_sha256="7ccad508a365c9585d949bb2ccc82172503bb6ad86559130b9c8add3ca601da7",
             release_sha256="32ea315c87c0a0885b203054585d5220bb63957e0862f14e5b7281abaab26071")
CONTROL = "g01-q2-sparse-dpp-auto-walk8k-20261216-r1"
OVERLAY_REVISION = "1e0dc63e85edaf354b3cc442c9be9836160b0925"
SWITCH = "LIE_DIAG_Q4_CONTEXT_PAGES"
ORDER = ("eager-a", "pages-a", "pages-b", "eager-b")
METRICS = ("load", "capture", "restore", "pp", "wait", "tg", "tg_wait", "request")


def witness(lines, mode, enabled):
    records = [line for line in lines if line.startswith("G01_CONTEXT ")]
    check(len(records) == (4 if enabled else 0), "missing or unexpected owner record")
    result = []
    for i, line in enumerate(records, 1):
        match = re.fullmatch(r"G01_CONTEXT arrays=(\d+) logical=(\d+) first=(\d+) high=(\d+) grown=(\d+)", line)
        check(match is not None, "malformed owner record")
        count, logical, initial, end, grown = map(int, match.groups())
        n = 12 + int(mode == "mtp")
        check(count == 3*n and logical == n*(2*1024*262273 + 512*524288)
              and initial == n*2560*16384 and 128 <= end-2048*i <= (136 if mode == "mtp" else 128)
              and not grown, "wrong backing")
        result.append(dict(arrays=count, logical=logical, initial=initial, frontier=end, grown=grown))
    return result


def correction(source):
    """Expand the retired session check to each successive corpus frontier."""
    start = source.index("            line,=seen")
    end = source.index("        else: assert arm=='eager'", start)
    old = source[start:end]
    body = old.split("\n", 1)[1]
    check(body.count("8192<=high<=8328") == 1, "unexpected frontier check")
    body = body.replace("8192<=high<=8328", "128<=high-index*2048<=(136 if mode=='mtp' else 128)")
    return (source[:start] + "            assert len(seen)==4\n"
            "            for index,line in enumerate(seen,1):\n"
            + "".join("    "+s for s in body.splitlines(keepends=True)) + source[end:])


def recovered(root):
    plan, error, record = closed_inventory(root, PLAN, PRIOR)
    remote = root / "remote"
    source = (remote/"review.py").read_text()
    trace = (remote/"review.stderr").read_text()
    fixed = root/"review-fixed.py"
    check(error == "Independent review failed" and not (remote/"review.stdout").read_bytes()
          and read(remote/"review-exit.json")["actual_exit_code"] == 1
          and "line,=seen" in trace and "ValueError: too many values to unpack" in trace
          and sha(fixed) == CORRECTION and fixed.read_text() == correction(source),
          "unexpected original review failure or correction")
    replay = subprocess.check_output([sys.executable, "-I", "-B", str(fixed), str(remote), PLAN])
    check((root/"offline-review.exit").read_text().strip() == "0"
          and replay == (root/"offline-review.log").read_bytes() == (root/"offline-review.json").read_bytes(),
          "unverified correction")
    record.update(failure=error, review_exit=1, review_sha256=plan["review_sha256"],
                  corrected_review_sha256=sha(fixed), corrected_review_exit=0)
    return plan, read(root/"offline-review.json"), record


def compare(runs):
    check(set(runs) == set(ORDER), "incomplete ABBA")
    def delta(tag, metric):
        return runs["pages-"+tag]["ns"][metric] - runs["eager-"+tag]["ns"][metric]
    pairs = {tag: {m: delta(tag, m) for m in METRICS} for tag in "ab"}
    center = {m: median(d[m] for d in pairs.values()) for m in METRICS}
    gates = {m: all(d[m] < 0 for d in pairs.values()) for m in ("wait", "pp")}
    gates.update({m: center[m] <= 0 for m in ("load", "tg", "restore")})
    return dict(candidate_minus_control_ns=pairs, median_delta_ns=center, gates=gates,
                diagnostic_pass=all(gates.values()))


def measure(remote, key, plan, reviewed):
    _, _, mode, arm, tag = key.split("-")
    steps, traces = mtp_waits.inspect(remote, key, plan, reviewed)
    rows = [json.loads(row) for row in (remote/(key+".jsonl")).read_bytes().splitlines()]
    status = read(remote/(key+"-exit.json"))
    def events(name):
        return [r for r in rows if r["event"] == name]
    ready, = events("core_ready")
    owner = witness((remote/(key+".stderr")).read_text().splitlines(), mode, arm == "pages")
    by_depth = []
    for step, point, job in zip(steps, events("walk_point"), events("job"), strict=True):
        check(point["prompt_tokens"] == step["depth"] and step["tokens"] == 128
              and point["prefill_ns"] == step["pp_ns"] and point["decode_ns"] == step["tg_ns"]
              and job["prefill_capacity"] == 2048, "timing or capacity changed")
        by_depth.append(dict(depth=step["depth"], pp=step["pp_ns"], tg=step["tg_ns"],
                             wait=step["pp_wait_ns"], survey=step["pp_survey_ns"],
                             missing=step["pp_missing"], blocks=step["pp_blocks"],
                             tg_wait=step["exposed_ns"], graph=step["graph_ns"],
                             restore=point["checkpoint_restore_ns"],
                             capture=point["checkpoint_capture_ns"], request=job["total_ns"],
                             payload=point["snapshot_payload_bytes"]))
    return totals(by_depth, owner, ready, status), traces


def totals(by_depth, owner, ready, status):
    ns = {m: sum(r[m] for r in by_depth) for m in METRICS if m != "load"}
    ns["load"] = ready["load_to_ready_ns"]
    scans = [status["vm_"+stage]["counters"]["pgscan_kswapd"] for stage in ("before", "after")]
    return dict(owner=owner, ns=ns, points=by_depth, peak_cpu_mc=status["peak_cpu_mc"],
                lowest_available_bytes=status["lowest_available_memory_bytes"],
                system_scans=scans[1]-scans[0], elapsed_s=status["seconds"])


def report(evidence):
    root, source = evidence/RUN, evidence/CONTROL/"remote"
    remote = root/"remote"
    plan, review, record = recovered(root)
    prior = read(evidence/mtp_waits.RUN/"plan.json")
    proof = read(root/"proof.json")
    overlay = Path(__file__).parent / "context"
    for key, name in (("generator", "generate.py"), ("source", "context.c"), ("header", "context.h")):
        # This receipt predates segmented growth. Bind to the actual 8K source.
        original = subprocess.check_output(
            ["git", "show", f"{OVERLAY_REVISION}:./{name}"], cwd=overlay)
        check(proof[key] == hashlib.sha256(original).hexdigest(), "private overlay mismatch " + name)
    asset = plan["assets"]["bench"]
    check(plan["label"] == RUN and plan["schema"] == "synapse-lie.q4-context-owner.v1"
          and plan["build_receipt_sha256"] == sha(root/"proof.json")
          and proof["binary_sha256"] == asset["sha256"] == sha(root/"bench")
          and asset["identity"] == prior["assets"]["bench"]["identity"] == proof["identity"]
          and proof["hip"] == "5c35550494573b92b04e1458e128a4679d8b77fddb7a3c0eafb9f794890753d3"
          and sha(root/"window.py") == plan["runner_sha256"]
          and sha(root/"submit.py") == plan["submit_sha256"]
          and review["plan_sha256"] == PLAN
          and review["exact"] and not plan["rehearsal"], "scope mismatch")
    check(all(plan[k] == prior[k] for k in ("archived_outputs", "expected_counts", "storage",
                                           "model_assets", "tokens_sha256")), "input mismatch")
    check([s["name"] for s in plan["work"]] ==
          ["preflight-bench"] + [f"timing-q4-{mode}-{name}" for mode in ("ar", "mtp")
                                 for name in ORDER], "order mismatch")
    storage = mtp_waits.retained(root, source, plan)
    result = abba(remote, plan, review, prior["work"][2]["env"], measure)
    return dict(schema="g01.q4.context-owner.v1", window=record, storage=storage,
                build=proof["base"], binary=asset["sha256"], image=proof["hip"],
                criterion=plan["qualification"]["criterion"], modes=result, promoted=False)


def abba(remote, plan, review, controls, measure):
    result = {}
    for mode in ("ar", "mtp"):
        runs, clocks = {}, {}
        for step in plan["work"][1:]:
            key = step["name"]
            if not key.startswith("timing-q4-"+mode+"-"):
                continue
            name = key.removeprefix("timing-q4-"+mode+"-")
            expect = dict(controls)
            if name.startswith("pages-"):
                expect[SWITCH] = "1"
            check(step["env"] == expect and ("--mtp" in step["argv"]) == (mode == "mtp"),
                  "changed dispatch controls")
            runs[name], clocks[name] = measure(remote, key, plan, review["runs"][key])
        changes = {}
        for suffix in "ab":
            a, b = "eager-"+suffix, "pages-"+suffix
            check([p["payload"] for p in runs[a]["points"]] ==
                  [p["payload"] for p in runs[b]["points"]], "different snapshot bytes")
            changes[suffix] = []
            for left, right in zip(clocks[a], clocks[b], strict=True):
                reads, credits = mtp_waits.differences(left, right)
                changes[suffix].append(dict(read_offsets=reads, credits=credits))
        result[mode] = dict(runs=runs, changes=changes, **compare(runs))
    return result


def table(data):
    yield "| Mode | Arm | First missing pages | Load ms | PP ms | PP wait ms | TG ms | TG wait ms | Restore ms |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for mode, value in data["modes"].items():
        for label, run in value["runs"].items():
            cols = [mode.upper(), label, str(run["points"][0]["missing"])]
            cols += [f"{run['ns'][k]/1e6:.2f}" for k in ("load", "pp", "wait", "tg", "tg_wait", "restore")]
            yield "| " + " | ".join(cols) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count("\n".join(table(data))) == 1, "table mismatch")
    print(json.dumps(data, indent=2))
