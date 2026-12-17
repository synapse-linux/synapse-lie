#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the fixed-build Q4 MTP triple vs quad comparison from local receipts."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_bitmap_auto as build
import c1_long_quad as quad
from c1_attention import release
from c1_q4_quad_walk import read_trace
from c1_ssm import name as symbol
from c1_ssm_walk_trace import blocks, costs
from c8_pending_head import volume_delta
from halo_storage import budget, inventory, profiler_prefix
from report import check, read, sha

RUN = "g01-q4-mtp-quad-first2k-20261217-r1"
PLAN = "a6351afcff531fe3a6c77d46978027d62065734115ca92e10e632bf86a16c51d"
HISTORICAL = "g01-unified-long-quad-first2k-20261213-r1"
PREVIOUS = dict(strong_sha256="b19414c7a7099dd86e3358c6ccb0fffeb4a898ceaeadbc9af272f2f04d86343a",
                release_sha256="1f7db0aa051c72fff72a627b8dcc83b8e6b95f22b93498e87db758c04ad91f2d")
LABEL = "q4-mtp"


def commands(parent, run, prefix):
    """Preserve the historical cell, adding file limits only to its two traces."""
    subset = []
    for work in parent["work"]:
        if work["name"] != "preflight-bench" and "-q4-mtp-" not in work["name"]:
            continue
        step = json.loads(json.dumps(work).replace(parent["label"], run))
        if step["name"].startswith("trace-"):
            check(step["argv"][0] == "/opt/rocm/bin/rocprofv3", "unexpected profiler")
            step["argv"] = prefix + step["argv"]
        subset.append(step)
    return subset


def capacity(policy, snapshot, *, stage_mib=80, scratch_mib=8):
    remaining = budget(policy, snapshot["available_bytes"] - policy["profiler_scratch_bytes"],
                       snapshot["logical_bytes"], snapshot["closeout_bytes"])
    check(snapshot["profiler_bytes"] == snapshot["logical_bytes"] == 0
          and snapshot["min_free_bytes"] == policy["min_free_bytes"] == 300 << 30
          and snapshot["profiler_limit_bytes"] == policy["profiler_scratch_bytes"] == scratch_mib << 20
          and snapshot["remaining_bytes"] == remaining == stage_mib << 20
          and snapshot["closeout_bytes"] == 4 << 20, "invalid initial stage")
    check(min(snapshot["campaign_bytes"], snapshot["campaign_headroom_bytes"]) >= 0
          and snapshot["campaign_limit_bytes"] == policy["campaign_limit_bytes"] == 28 << 30
          and snapshot["campaign_bytes"] + remaining + snapshot["profiler_limit_bytes"]
          + snapshot["campaign_headroom_bytes"] == policy["campaign_limit_bytes"], "campaign budget")
    return profiler_prefix(snapshot) if scratch_mib else []


def storage(root, prior, plan, snapshot, *, stage_mib=80, scratch_mib=8):
    remote = root / "remote"
    policy = plan["retention"]
    info = read(remote / "storage.json")
    asset = plan["assets"]["bench"]
    check(info["method"] == "FICLONE" and info["quota"] == policy["stores"] == policy["ssd_max_bytes"] == 0
          and info["source"] == policy["source"] == read(prior / "plan.json")["assets"]["bench"]["path"]
          and policy["source_release"] == sha(prior / "release.json")
          and policy["source_strong"] == sha(prior / "strong-closure.json")
          and sha(prior / "bench") == sha(remote / "bench") == asset["sha256"]
          and (remote / "bench").stat().st_size == asset["bytes"], "clone identity")
    used = inventory(remote)
    check(used <= policy["max_run_bytes"], "retained inventory")
    for label in ("check-link", "space-settled", "settled-audit"):
        check((root / (label + ".exit")).read_text().strip() == "0", "disk check " + label)
    start = (root / "check-link.log").read_text().splitlines()[2]
    volume = volume_delta(start, info["before_bytes"], (root / "space-settled.log").read_text(),
                          policy["min_free_bytes"])
    latest = (root / "settled-audit.log").read_text()
    after = json.loads(latest.splitlines()[-1])
    capacity(policy, after, stage_mib=stage_mib, scratch_mib=scratch_mib)
    delta = volume_delta(start, info["before_bytes"], latest, policy["min_free_bytes"])
    check(after["available_bytes"] == info["before_bytes"] + delta and
          after["campaign_bytes"] == snapshot["campaign_bytes"] + used, "unreconciled campaign")
    return dict(inventory_bytes=used, executable_bytes=asset["bytes"], admission=snapshot,
                method=info["method"], volume_change_bytes=volume, post_release_check=after)


def read_interval(samples, ready):
    """Bracket concurrent process I/O conservatively between ready and input publication."""
    check(all(len(s) == 6 and all(type(x) is int and x >= 0 for x in s[:3])
              for s in samples), "sample layout")
    check(all(a[0] < b[0] and a[1] <= b[1] and a[2] <= b[2] for a, b in zip(samples, samples[1:])),
          "regressing counters")
    # /proc/io is sampled before file size. The first size witness cannot
    # establish that its own I/O counter was taken after publication.
    inside = [s for s in samples if s[1] == ready][1:]
    if len(inside) < 2:
        return None
    return dict(start_ms=inside[0][0], end_ms=inside[-1][0], read_bytes=inside[-1][2]-inside[0][2])


def phase_io(samples, ready_size, ready_ns, upper_ns, pp_ns, tg_ns):
    """Bound process reads strictly inside each serial checkpoint phase."""
    # The launch precedes the bench's ready timer. It must finish both phases
    # before emitting input. The supervisor's elapsed time includes launch.
    # Round millisecond stamps outwards and allow all unassigned time before
    # OR after the phase, including session creation and checkpoint work.
    ms = 1_000_000
    end = min([upper_ns] + [(s[0]+1)*ms for s in samples if s[1] > ready_size])
    slack = end - ready_ns - pp_ns - tg_ns
    check(slack >= 0 and min(ready_ns, pp_ns, tg_ns) > 0, "impossible phase bounds")

    def inner(start, length):
        # /proc/io is read between the previous and current timestamp.
        rows = [s for prev, s in zip(samples, samples[1:])
                if prev[0]*ms >= start + slack and (s[0]+1)*ms <= start + length]
        if len(rows) < 2:
            return None
        check(all(s[1] == ready_size for s in rows), "phase outside ready interval")
        return dict(samples=len(rows), first_ms=rows[0][0], last_ms=rows[-1][0],
                    read_bytes=rows[-1][2]-rows[0][2])

    return dict(slack_ns=slack, prefill=inner(ready_ns, pp_ns), decode=inner(ready_ns + pp_ns, tg_ns))


def host(remote, name):
    outcome = read(remote / (name+"-exit.json"))
    with (remote / (name+".jsonl")).open("rb") as stream:
        first = stream.readline()
        second = stream.readline()
        ready = json.loads(second)
        check(json.loads(first)["event"] == "identity" and ready["event"] == "core_ready"
              and json.loads(stream.readline())["event"] == "input", "unexpected event order")
        point, = (r for r in map(json.loads, stream) if r["event"] == "walk_point")
    # The pre-launch residency scan lies outside the sampler's time origin.
    # The supervisor reports elapsed seconds to four decimal places.
    upper = round(outcome["seconds"] * 1e9) + 100_000 - outcome["resident_before"]["elapsed_ns"]
    samples, published = outcome["io_samples"], len(first) + len(second)
    return dict(ready_ns=ready["load_to_ready_ns"],
                resident_before_bytes=outcome["resident_before"]["bytes"],
                resident_after_bytes=outcome["resident_after"]["bytes"],
                sampled_post_ready=read_interval(samples, published),
                phase_read_bounds=phase_io(samples, published, ready["load_to_ready_ns"], upper,
                                           point["prefill_ns"], point["decode_ns"]))


def device(path, expected, time_ns):
    """Account for device gaps without claiming their cause or timing a profiled job."""
    (rows, span), = blocks(read_trace(path), 1)
    cost = costs(rows, span)
    check(cost["by_symbol"][expected]["ns"] == time_ns, "attention clock mismatch")
    width, i = max((int(b["Start_Timestamp"]) - int(a["End_Timestamp"]), i)
                   for i, (a, b) in enumerate(zip(rows, rows[1:])))
    names = [symbol(r) for r in rows]
    return dict(span_ns=span, device_ns=cost["device_ns"], gaps_ns=cost["gaps_ns"],
                max_internal_gap_ns=width, after=names[i], before=names[i+1],
                preceding_dispatches=i+1, preceding_routers=names[:i+1].count("RouterTopKKernel"),
                following_dispatches=names[i+1:i+7])


def report(evidence):
    root, old = evidence / RUN, evidence / HISTORICAL
    remote = root / "remote"
    plan, review, record = release(root, PLAN, PREVIOUS)
    parent, prior_review, _ = release(old, quad.PLAN)
    source = evidence / build.RUN / "remote"
    check(sha(source / "plan.json") == build.PLAN == plan["source_plan"], "source plan")
    base = read(source / "plan.json")
    ref, = (w for w in base["work"] if w["name"] == "trace-q4-mtp-current")
    check(plan["label"] == RUN and plan["historical_plan_sha256"] == quad.PLAN
          and not plan["rehearsal"] and plan["cpu_limit_mc"] == 100000
          and plan["model_assets"] == base["model_assets"] == parent["model_assets"]
          and plan["isa_receipt_sha256"] == base["isa_receipt_sha256"]
          and plan["qualification"] == parent["qualification"]
          and sha(root/"window.py") == plan["runner_sha256"]
          and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "unmatched plan")
    asset = plan["assets"]["bench"]
    check(asset == dict(base["assets"]["bench"], path=base["assets"]["bench"]["path"].replace(build.RUN, RUN))
          and asset["identity"]["build_id"] == build.SOURCE
          and read(remote/"preflight-bench.stdout") == asset["identity"], "masked image")
    check(plan["expected_counts"] == parent["expected_counts"]
          and plan["archived_outputs"] == parent["archived_outputs"], "changed reference IDs or counts")
    tokens = read(remote/"tokens.json")
    check(tokens == read(old/"remote/tokens.json") == read(source/"tokens.json")[:2048], "physical input")
    snap = read(remote/"admission.json")["storage"]
    prefix = capacity(plan["retention"], snap)
    check(plan["work"] == commands(parent, RUN, prefix) and len(plan["work"]) == 11, "changed workload")
    result = quad.compare_cell(remote, LABEL, tokens, plan, ref, plan["expected_counts"],
                               review["workloads"][LABEL], build.SOURCE)
    check(result["passed"] == review["qualified"] and set(review["workloads"]) == {LABEL}, "joint decision")
    phases = read(remote/"strong-closure.json")["phases"]
    peak = max(v["peak_cpu_mc"] for v in phases.values())
    check(peak <= plan["cpu_limit_mc"] and
          all(v.get("sampled_profiler_bytes", 0) <= snap["profiler_limit_bytes"] and
              v.get("sampled_inventory_bytes", 0) <= snap["remaining_bytes"] for v in phases.values()),
          "temperature or stage budget")
    for arm in quad.ARMS:
        for i, sample in enumerate("abcd"):
            result["observations"][arm][i].update(host(remote, f"timing-{LABEL}-{arm}-{sample}"))
    for step in plan["work"][1:]:
        log = (remote / (step["name"] + ".stderr")).read_text().splitlines()
        check([line for line in log if line.startswith("LIE_QWEN_ROW_STORAGE ")] == [
            "LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 "
            "scratch_bytes=0 reader_status=0 close_status=0"], "changed PLE storage")
    traces = {arm: device(remote/f"trace-{LABEL}-{arm}_kernel_trace.csv",
                          result["kernels"][arm], result["attention_ns"][arm]) for arm in quad.ARMS}
    previous = prior_review["workloads"][LABEL]
    return dict(window=record, build=build.SOURCE, executable=asset["sha256"], peak_cpu_mc=peak,
                storage=storage(root, source, plan, snap), qualification=plan["qualification"],
                historical_median_pp_pct=median(previous["pp_pairs_percent"]),
                traced_first_blocks=traces, comparison=result)


def table(data):
    cell = data["comparison"]
    lines = ["| Arm | PP median | PP range | TG median | TG range | Attention ms | Trace gap ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in quad.ARMS:
        pp, tg = cell["pp"][arm], cell["tg"][arm]
        attention = cell["attention_ns"][arm] / 1e6
        gaps = data["traced_first_blocks"][arm]["gaps_ns"] / 1e6
        lines.append(f"| {arm} | {median(pp):.2f} | {min(pp):.2f}–{max(pp):.2f} | {median(tg):.3f} | "
                     f"{min(tg):.3f}–{max(tg):.3f} | {attention:.2f} | {gaps:.2f} |")
    lines += ["", "| Arm | Trial | PP tok/s | TG tok/s | PP reads ≥ MiB | TG reads ≥ MiB |",
              "|---|---|---:|---:|---:|---:|"]
    for arm in quad.ARMS:
        for i, sample in enumerate(cell["observations"][arm]):
            bounds = sample["phase_read_bounds"]
            # Round down so the tabulated bound is still a lower bound.
            counts = ["unknown" if phase is None else str(phase["read_bytes"] >> 20)
                      for phase in (bounds["prefill"], bounds["decode"])]
            lines.append(f"| {arm} | {'abcd'[i]} | {cell['pp'][arm][i]:.2f} | "
                         f"{cell['tg'][arm][i]:.3f} | {counts[0]} | {counts[1]} |")
    return lines


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    lines = table(data)
    if args.check_table:
        document = args.check_table.read_text()
        check(document.count("\n".join(lines)) == 1, "missing, edited or repeated Q4 MTP tables")
    print("\n".join(lines) if args.table else json.dumps(data, indent=2))
