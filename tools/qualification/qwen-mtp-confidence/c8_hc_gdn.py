#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile wide HC up with deferred GDN, including the aborted capture and storage."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from c1_attention import retired_inventory
from c8_decode_work import DRAFT
import c8_dispatch as dispatch
import c8_gdn_recovery as gdn
import c8_mixed_head as mixed
import c8_pairs as pairs
import c8_pending_head as pending
import c8_start
from halo_storage import budget, inventory
from report import check, read, sha

PLAN = "c76f30a14f98936c62e075ab50616a7fa37ab787449c7e70cdf782493afb5299"
FAILED = "caa56ed47ccf5165a0abfb28fafcafefc8fb303ca10e3970a0ee362e1b68e90e"
RUN = "g01-q2-hc-gdn-c8-20261217-r2"
ABORTED = RUN[:-1]+"1"
ORDER = ("witness", "ar", "off", "on", "on", "off", "on", "off", "off", "on", "ar")
NAMES = tuple(f"q2-{'ar' if v == 'ar' else 'mtp'}-{letter}-bench"
              for v, letter in zip(ORDER, ("witness", *"abcdefghij"), strict=True))
FLAG = "LIE_DIAG_QWEN_BATCH_HC_UP"
PACKED = "HcF16Batch8PackedKernel"


def flags(mode):
    if mode == "ar":
        return gdn.flags("ar")
    return {**gdn.flags("witness" if mode == "witness" else "on"), FLAG: str(int(mode != "off"))}


def controls(source, plan):
    previous = json.loads(json.dumps(source["work"]).replace(gdn.RUN, RUN))
    check(plan["orders"] == list(ORDER) and plan["work"][0] == previous[0], "different controls")
    for field in ("tokens_sha256", "model_assets", "boot_id", "expected", "storage",
                  "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(source[field] == plan[field], "changed "+field)
    ordinary = []
    for step, name, mode in zip(plan["work"][1:], NAMES, ORDER, strict=True):
        base = previous[2 if mode == "ar" else 4]
        argv = [arg.replace(base["name"], name) for arg in base["argv"]]
        expected = dict(base, name=name, argv=argv, env={**base["env"], **flags(mode)})
        prefix = []
        if mode == "witness":
            prefix = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "--output-format", "csv",
                      "--output-file", name, "--output-directory", str(Path(argv[0]).parent), "--"]
        check(step == dict(expected, argv=prefix+argv), "workload or selector drift "+name)
        ordinary.append(expected)
    return ordinary


def failed_capture(scope, predecessor, replacement):
    remote = scope/"remote"
    plan, error, record = retired_inventory(scope, FAILED, predecessor)
    status = read(remote/(NAMES[0]+"-exit.json"))
    check(error == "Phase failed: "+NAMES[0] and status["actual_exit_code"] == -9
          and status["error"] == "unexpected cold stage entry .rocprofv3"
          and read(remote/"preflight-bench-exit.json")["actual_exit_code"] == 0
          and not any((remote/(name+"-command.json")).exists() for name in NAMES[1:]),
          "unexpected first attempt")
    check(json.loads(json.dumps(plan["work"]).replace(ABORTED, RUN)) == replacement["work"],
          "retry changed workload")
    return dict(**record, failure=error, cause=status["error"], exit=status["actual_exit_code"],
                peak_cpu_mc=status["peak_cpu_mc"], timed_trials=0)

def storage(scope, plan, parent, predecessor):
    remote = scope/"remote"
    cfg, log = plan["retention"], read(remote/"storage.json")
    before, after = parent["assets"]["bench"], plan["assets"]["bench"]
    check(before == dict(after, path=before["path"]) and after["identity"]["build_id"] == pending.BUILD
          and read(remote/"preflight-bench.stdout") == after["identity"]
          and log["source"] == cfg["source"] == before["path"] and log["method"] == "FICLONE"
          and cfg["source_release"] == predecessor["release_sha256"]
          and cfg["source_strong"] == predecessor["strong_sha256"] and log["quota"] == 0,
          "wrong stage identity or executable source")
    for label in ("collection", "space-settled", "current-match", "reserve", "post-release", "inventory-final"):
        check((scope/(label+".exit")).read_text().strip() == "0", "failed "+label)
    scratch = cfg["profiler_scratch_bytes"]
    budget(cfg, log["before_bytes"]-scratch)
    used = inventory(remote)
    final = read(scope/"inventory-final.log")
    check(final["logical_bytes"] == used and final["profiler_bytes"] == 0
          and final["profiler_limit_bytes"] == scratch and final["min_free_bytes"] == cfg["min_free_bytes"]
          and final["remaining_bytes"] == budget(cfg, final["available_bytes"]-scratch, used),
          "unreconciled stage or leftover scratch")
    sampled = [read(remote/(key+"-exit.json")) for key in NAMES]
    for i, status in enumerate(sampled):
        check(0 <= status["sampled_profiler_bytes"] <= (0 if i else scratch)
              and 0 < status["sampled_inventory_bytes"] <= cfg["max_run_bytes"]-(4<<20),
              "unexpected stage or profiler usage")
    start = (scope.parent/ABORTED/"space-settled.log").read_text().splitlines()[-1]
    end = (scope/"space-settled.log").read_text()
    delta = pending.volume_delta(start, log["before_bytes"], end, cfg["min_free_bytes"])
    return dict(binary=log["method"], cache_budget_bytes=0, logical_inventory_bytes=used,
                retained_limit_bytes=cfg["max_run_bytes"], scratch_limit_bytes=scratch,
                sampled_profiler_bytes=sampled[0]["sampled_profiler_bytes"],
                min_free_bytes=cfg["min_free_bytes"], admission_bytes=log["before_bytes"],
                home_free_change_bytes=delta, settled_bytes=log["before_bytes"]+delta)


def projections(block, width, tails):
    """Match the producer and consumer by dispatch order without inferring GPU time."""
    check(8 < width <= 16, "target width")
    packed = [i for i, row in enumerate(block) if row[1] == PACKED and row[2] == 10240*32]
    check(len(packed) == 97, "missing wide HC up")
    tail = width % 8
    for i in packed:
        expected = ["SiluScaleKernel", PACKED] + (["SmallGemmKernel"] if tail else [])
        expected.append("HcMixEpilogueKernel")
        chain = block[i-1:i-1+len(expected)]
        check([r[1] for r in chain] == expected and len({r[5] for r in chain}) == 1
              and block[i][2] == 10240*32, "wrong packed stream, producer or consumer")
        if tail:
            tails[block[i+1][0]] = (tail, "false", 1)


def profile(path, review):
    check(sha(path) == review["sha256"], "wrong capture")
    rows = dispatch.launches(path)
    check(len(rows) == review["total"] and all(r[0] == i and r[3] > 0
          for i, r in enumerate(rows, 1)), "incomplete capture")
    starts = [i for i, r in enumerate(rows) if r[1] == "EmbedKernel"] + [len(rows)]
    tails, targets, prompts = {}, Counter(), []
    for start, end in zip(starts, starts[1:]):
        block = rows[start:end]
        width, rem = divmod(rows[start][2], 256)
        check(not rem, "invalid embedding extent")
        if width == 2048:
            prompts.append(dispatch.costs(block))
        elif width > 8 and all(r[1] != DRAFT for r in block):
            projections(block, width, tails)
            targets[width] += 1
    check(len(prompts) == 32 and all(p["panel"] and p["resume"] for p in prompts),
          "unexpected prompt path")
    check(targets[16] == 76 and sum(targets.values()) == 86 and len(tails) == 970
          and sum(r[1] == PACKED and r[2] == 10240*32 for r in rows) == 86*97
          and review["packed"] == {"1": 970, "2": 7372}, "packed group totals")
    with path.open(newline="") as stream:
        mixed.check_symbols(csv.DictReader(stream), {}, tails)
    return dict(**review, widths=dict(targets), generic_tails=len(tails), prompt_chunks=len(prompts),
                diagnostic_only=True)

def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    parent = evidence/pending.RUN
    receipt = pending.report(evidence)["window"]
    failed = failed_capture(evidence/ABORTED, receipt, read(scope/"plan.json"))
    plan, review, record = pairs.release(scope, PLAN, failed)
    src = evidence/gdn.RUN/"plan.json"
    check(sha(src) == gdn.PLAN and read(scope/"preflight.log") == read(evidence/ABORTED/"post-release.json"),
          "unexpected control or prior release")
    steps = controls(read(src), plan)
    storage_report = storage(scope, plan, read(parent/"plan.json"), receipt)
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and review["matched_rows"] == 88 and review["exact"] and review["exact_drafts"]
          and review["timings_ok"] and review["witness_verified"]
          and review["full_pairs"] == 76 and review["full_groups"] == 77, "independent gate")
    reviewed = [v for group in review["trials"].values() for v in group]
    checked = {r["name"]: r for r in reviewed}
    check(len(reviewed) == len(NAMES) and set(checked) == set(NAMES), "incomplete review")
    archived, = [evidence/pairs.ORIGINAL/"receipts"/n for n in pairs.PLAN_RELEASE if "-q2-" in n]
    original = read(archived/"plan.json")
    inputs = pairs.id_hash(read(remote/"tokens.json")[:65536])
    check(pairs.rebuild(archived)["token_digest"] == plan["tokens_sha256"]
          and original["model_assets"] == plan["model_assets"]
          and inputs == plan["qualification"]["physical_sha256"], "archive mismatch")
    reference = {s["name"]: s for s in original["work"]}
    trials = []
    for step, mode in zip(steps, ORDER, strict=True):
        name = step["name"]
        ref = reference["q2-"+name.split("-")[1]+"-a"]
        baseline = dict(ref, env={**ref["env"], **flags(mode)})
        gdn.check_lines((remote/(name+".stderr")).read_text().splitlines(), mode == "witness")
        t = pairs.rebuild_trial(remote, archived, step, baseline, checked[name])
        if mode != "witness":
            t["observations"] = c8_start.telemetry(remote, t, plan)
        trials.append(t)
    analysis = gdn.summarize(trials, NAMES, ORDER)
    # Row-reader bytes may come from the page cache. Keep them separate
    # from process I/O samples and from the retained volume measurement.
    preparation = c8_start.row_stages(remote, trials[1:])
    trace = profile(remote/(NAMES[0]+"_kernel_trace.csv"), review["profile"])
    return dict(window=record, aborted=failed, storage=storage_report, build=pending.BUILD, inputs=inputs,
                binary=plan["assets"]["bench"]["sha256"], witness=trace, order=ORDER,
                trials=trials, preparation=preparation, **analysis)


def table(data):
    return gdn.table(data).replace("MTP ordinary", "MTP HC default").replace("MTP deferred", "MTP HC packed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "HC comparison table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
