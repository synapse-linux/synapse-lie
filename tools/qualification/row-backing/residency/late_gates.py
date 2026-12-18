#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 late prefill factorial against the same physical ten chunks."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import horizon
import lifecycle
import segments
import geometry
import residence_cost
from c1_attention import release
from late import generate, review
from report import check, read, sha

RUN = "g01-q4-late-prefill-20261217-r1"
PLAN = "fc18b7b5694c4d2d7f0e340d99396d6ed09b5f0c3fd9aa039ee4aaa2fb6f02bc"
HERE = Path(__file__).resolve().parent
ARMS = ("base", "panel", "hc", "both")
ORDER = [arm+"-a" for arm in ARMS] + [arm+"-b" for arm in reversed(ARMS)]


def host_overlay(root, plan, prior, *, label, schema, header, generator):
    """Verify a pinned host-only change on the same ten-increment control."""
    parent = root.with_name(horizon.RUN)
    before = read(parent/"plan.json")
    proof = read(root/"proof.json")
    old = read(parent/"proof.json")
    check(plan["label"] == label and plan["schema"] == schema
          and not plan["rehearsal"] and plan["historical_plan_sha256"] == horizon.PLAN
          and proof["parent"] == sha(parent/"proof.json"), "unexpected parent")
    for field in ("archived_outputs", "expected_counts", "storage", "model_assets",
                  "tokens_sha256", "reference_plan_sha256", "cpu_limit_mc", "time_limit_s"):
        check(plan[field] == before[field], "changed control "+field)
    for k in ("header", "generator", "source", "horizon", "generated",
              "objects", "identity", "base", "hip", "bytes"):
        check(proof[k] == old[k], "control mismatch "+k)
    check(old["retained"] == {**proof["retained"], "executor.o": proof["control_executor"]},
          "unexpected executor control")
    check(plan["build_receipt_sha256"] == sha(root/"proof.json")
          and proof["binary_sha256"] == sha(root/"bench") == plan["assets"]["bench"]["sha256"]
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and proof["hip"] == prior["image"] and proof["base"] == prior["build"]
          and plan["runner_sha256"] == sha(root/"window.py")
          and plan["submit_sha256"] == sha(root/"submit.py"), "build mismatch")
    script = Path(generator.__file__)
    for f, source in (("executor.cpp", root), ("executor.o", root),
                      (header, script.parent), (script.name, script.parent)):
        check(sha(source/f) == proof["diagnostic"][f], "diagnostic mismatch "+f)
    original = root.with_name("g01-q4-context-segments-20261217-r1")/"src/executor.cpp"
    check(generator.generate(original.read_bytes()) == (root/"executor.cpp").read_bytes(),
          "unexpected source overlay")
    check(plan["retention"]["stage_offset"] == proof["stage_offset"], "offset drift")
    with (root/"bench").open("rb") as binary:
        binary.seek(proof["stage_offset"])
        image = binary.read(proof["bytes"])
    check(len(image) == proof["bytes"] and hashlib.sha256(image).hexdigest() == proof["hip"],
          "changed device image")
    return proof, json.loads(json.dumps(before["work"]).replace(horizon.RUN, label))


def binding(root, plan, prior):
    proof, expected = host_overlay(root, plan, prior, label=RUN, schema="synapse-lie.q4-late-prefill.v1",
                                   header="selection.h", generator=generate)
    work = [expected[0]]
    check(expected[5]["name"] == "timing-q4-mtp-fixed-a", "missing fixed control")
    for arm in ORDER:
        step = json.loads(json.dumps(expected[5]).replace("timing-q4-mtp-fixed-a", "timing-q4-mtp-"+arm))
        key = arm.split("-")[0]
        step["env"][generate.PANEL] = str(int(key in ("panel", "both")))
        step["env"][generate.HC] = str(int(key in ("hc", "both")))
        work.append(step)
    check(work == plan["work"], "changed command, environment or order")
    return proof


def dispatch(samples):
    check(len(samples) == 10 and all(len(r) == 2 for r in samples), "incomplete dispatch")
    return dict(early=samples[:4], late=samples[4:])


def validate_runs(runs):
    check(list(runs) == ORDER, "wrong order")
    ref = runs[ORDER[0]]
    check(all(ref["dispatch"]["early"][0]), "missing early positive control")
    for name, run in runs.items():
        check(ref["dispatch"]["early"] == run["dispatch"]["early"], "early dispatch changed")
        check([r["depth"] for r in run["points"]] == list(range(2048, 20481, 2048))
              and [r["depth"] for r in run["points"] if r["growth_ns"]] ==
              [12288, 14336, 16384, 18432, 20480], "growth drift")
        check([(p["mapped"], p["payload"]) for p in run["points"]] ==
              [(p["mapped"], p["payload"]) for p in ref["points"]], "allocation or snapshot drift")
        arm = name.split("-")[0]
        for j, enabled in enumerate((("panel", "both"), ("hc", "both"))):
            counts = {row[j] for row in run["dispatch"]["late"]}
            check(len(counts) == 1 and (min(counts) > 0) == (arm in enabled),
                  "unwitnessed or unexpected path "+name)
        if name.endswith("-b"):
            check(run["dispatch"] == runs[arm+"-a"]["dispatch"], "dispatch varies by order")


def measure_step(remote, key, plan, reviewed, layouts, targets, summarize_calls):
    job, clocks = segments.measure(remote, key, plan, reviewed)
    sample = lifecycle.arm(remote/key, job)
    phases = horizon.phases(job, sample)
    job.update(start_residency=sample["start_residency"], ready_io_bounds=sample["ready_io_bounds"])
    summary = residence_cost.inspect(remote/key, job, layouts, targets)
    summary.update(dispatch=summarize_calls([r["calls"] for r in reviewed]),
                   peak_cpu_mc=job["peak_cpu_mc"], lowest_available_bytes=job["lowest_available_bytes"])
    for row, point, owner, phase in zip(summary["points"], job["points"], job["owner"], phases, strict=True):
        row.update(growth_ns=phase["growth"], mapped=owner["mapped"], payload=point["payload"],
                   request_ns=point["request"])
    return summary, clocks


def times(points):
    check(len(points) in (4, 6), "incomplete timing group")
    fields = ("pp_ns", "tg_ns", "request_ns", "pp_wait_ns", "survey_ns", "pp_other_ns",
              "tg_wait_ns", "tg_other_ns", "worker_bytes", "missing")
    sums = {field:sum(p[field] for p in points) for field in fields}
    check(sums["pp_ns"] == sums["pp_wait_ns"]+sums["survey_ns"]+sums["pp_other_ns"]
          and sums["tg_ns"] == sums["tg_wait_ns"]+sums["tg_other_ns"], "clock overlap")
    sums["median_other_ns"] = median(p["pp_other_ns"] for p in points)
    return sums


def compare(control, candidate):
    delta = {k:candidate[k]-v for k, v in control.items()}
    passed = delta["median_other_ns"] < 0 and delta["pp_ns"] < 0 and delta["tg_ns"] <= 0
    return dict(delta=delta, passed=passed)


def pairs(runs, clocks):
    validate_runs(runs)
    summary = {}
    for name in ORDER:
        run = runs[name]
        run["early"] = times(run["points"][:4])
        run["late"] = times(run["points"][4:])
    for arm in ARMS[1:]:
        repeats = {}
        for tag in "ab":
            a, b = "base-"+tag, arm+"-"+tag
            compare_clocks = []
            for x, y in zip(clocks[a], clocks[b], strict=True):
                reads, credits = horizon.base.mtp_waits.differences(x, y)
                compare_clocks.append(dict(read_offsets=reads, credits=credits))
            repeats[tag] = dict(compare(runs[a]["late"], runs[b]["late"]),
                                decode_changes=compare_clocks)
        summary[arm] = dict(repeats=repeats, passed=all(r["passed"] for r in repeats.values()))
    return summary


def fixed_reference(evidence, validation, prior, layouts, targets):
    """Keep earlier AR observations outside the paired MTP decision."""
    root = evidence / horizon.RUN / "remote"
    saved = read(validation/"g01-halo-q4-residence-cost-2026-12-17.json")
    check(saved["window"] == prior["window"] and layouts == saved["chunks"],
          "unrelated historical run")
    arms = {}
    for tag in "ab":
        name = "fixed-" + tag
        job = prior["modes"]["ar"]["runs"][name]
        result = residence_cost.inspect(root/("timing-q4-ar-"+name), job, layouts, targets)
        check(result == saved["modes"]["ar"][name], "AR reference drift")
        arms[name] = [row["pp_other_ns"] for row in result["points"]]
    return dict(window=prior["window"], remaining_ns=arms)


def report(evidence, validation):
    prior = horizon.report(evidence, validation)
    check(prior == read(validation/"g01-halo-q4-context-horizon-2026-12-17.json"), "parent mismatch")
    root = evidence/RUN
    remote = root/"remote"
    plan, receipt, record = release(root, PLAN, prior["window"])
    proof = binding(root, plan, prior)
    check(review.compose((evidence/horizon.RUN/"review.py").read_bytes()).encode()
          == (remote/"review.py").read_bytes() and plan["review_sha256"] == sha(remote/"review.py"),
          "unexpected reviewer")
    replay = subprocess.check_output([sys.executable, "-I", "-B", str(remote/"review.py"),
                                      str(remote), PLAN])
    check(replay == (remote/"review.stdout").read_bytes() and receipt["exact"], "review mismatch")
    storage = horizon.base.mtp_waits.retained(root, evidence/horizon.base.CONTROL/"remote", plan)
    layouts, targets = geometry.geometry(read(remote/"tokens.json"),
                                        evidence/"g01-unified-ple-hold-20261216-r1/rows.json")
    runs, clocks = {}, {}
    for name in ORDER:
        checked = receipt["runs"]["timing-q4-mtp-"+name]
        runs[name], clocks[name] = measure_step(remote, "timing-q4-mtp-"+name, plan, checked,
                                                layouts, targets, dispatch)
    comparisons = pairs(runs, clocks)
    return dict(schema="g01.q4.late-prefill.v1", promoted=False, build=proof["base"],
                binary=proof["binary_sha256"], image=proof["hip"], window=record, storage=storage,
                criterion=plan["qualification"]["criterion"], runs=runs, comparisons=comparisons,
                historical_ar=fixed_reference(evidence, validation, prior, layouts, targets))


def table(data):
    yield "| Arm | Load s | GDN / HC per late block | PP tok/s | TG tok/s | PP wait ms | TG wait ms | Remaining PP median ms | Missing pages |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name in ORDER:
        run = data["runs"][name]
        s = run["late"]
        panel, hc = run["dispatch"]["late"][0]
        yield (f'| {name} | {run["load_ns"]/1e9:.2f} | {panel} / {hc} | '
               f'{6*2048e9/s["pp_ns"]:.2f} | {6*128e9/s["tg_ns"]:.3f} | '
               f'{s["pp_wait_ns"]/1e6:.2f} | {s["tg_wait_ns"]/1e6:.2f} | '
               f'{s["median_other_ns"]/1e6:.2f} | {s["missing"]:,} |')
    yield ""
    yield "Changes in milliseconds versus the control in the same half. Negative time differences favor the candidate."
    yield ""
    yield "| Arm | PP total | PP wait | PP survey | Remaining PP median | TG total | TG wait | Request total | Gate |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---|"
    for arm, pair in data["comparisons"].items():
        for tag, rep in pair["repeats"].items():
            fields = ("pp_ns", "pp_wait_ns", "survey_ns", "median_other_ns", "tg_ns", "tg_wait_ns", "request_ns")
            ms = " | ".join(f"{rep['delta'][k]/1e6:+.2f}" for k in fields)
            verdict = "pass" if rep["passed"] else "fail"
            yield f"| {arm}-{tag} | {ms} | {verdict} |"
    yield ""
    yield "Median remaining PP time in ms across two walks at each depth. Earlier AR is context only."
    yield ""
    yield "| Depth | Earlier AR fixed | MTP base | MTP both | Both minus base | Both minus earlier AR |"
    yield "|---|---:|---:|---:|---:|---:|"
    for i in range(4, 10):
        ar = median(v[i] for v in data["historical_ar"]["remaining_ns"].values())/1e6
        base, both = (median(data["runs"][arm+"-"+tag]["points"][i]["pp_other_ns"]
                             for tag in "ab")/1e6 for arm in ("base", "both"))
        yield (f"| {2*(i+1)}K | {ar:.2f} | {base:.2f} | {both:.2f} | "
               f"{both-base:+.2f} | {both-ar:+.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence, args.validation)
    if args.check_table:
        check(args.check_table.read_text().count("\n".join(table(data))) == 1, "table mismatch")
    print(json.dumps(data, indent=2))
