#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recheck the two failed first-block cells, with separate A/A and owner observations."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import matched, release, workload
from c1_integrated import verify_order
from c1_intervals import c1_calls
from c1_long_quad import ARMS, PLAN as PREVIOUS, SOURCE, SWITCH, decode_accounting, report as original
from c1_release import pressure, verify_point
from decode_waits import KINDS, LIMIT, decode_record
from ple_intervals import io_deltas, measure
from report import check, read, sha

PLAN = "1f9e168bb748f9322425e321d039baee2a6c021b581dbf9b0881fdc8ecf1a285"
ORDERS = {"q2-mtp": "BAABABBA", "q4-ar": "ABBABAAB"}
PARTS = (*KINDS, "other", "outside")


def prefill(lines):
    """Keep process read counters inside the prefill probe, separate from TG waits."""
    events = [json.loads(s[10:]) for s in lines if s.startswith("G01_EVENT ")]
    start, stop = (e for e in events if e[1] in (1, 2))
    stage, = (json.loads(s[8:]) for s in lines if s.startswith("G01_PLE "))
    counters, = io_deltas([json.loads(s[7:]) for s in lines if s.startswith("G01_IO ")], users=1)
    check(stage[-1] <= stop[2], "stage exceeds prefill")
    chunk = dict(user=0, offset_ns=0, ns=stop[3])
    return dict(process_io=counters, service_ns=stop[3], **measure(stage, 0, chunk, start[2]))


def owner(lines, job):
    """Match the observer's nested calls to the very same scheduler interval."""
    ledger = c1_calls(lines, job)
    check(job["decode_ns"] == ledger["decode_service_ns"], "wrong service clock")

    def rows(prefix):
        return [json.loads(s[len(prefix):]) for s in lines if s.startswith(prefix)]

    events = [r for r in rows("G01_EVENT ") if r[1] in (3, 4)]
    calls = []
    pos = 2048
    for i, (start, end, record) in enumerate(zip(events[::2], events[1::2], rows("G01_TG "), strict=True)):
        _, before, reserved, _ = start[5][0]
        _, after, emitted, _ = end[5][0]
        check(pos == before and after == pos + emitted and 0 < emitted <= reserved, "decode frontier")
        check(all(type(n) is int and n >= 0 for item in record
                  for n in (item if isinstance(item, list) else [item])), "invalid observer counter")
        parts = decode_record(record, i, start, end)
        check(sum(parts[k+"_ns"] for k in PARTS) == end[3], "decode partition")
        calls.append(dict(position=pos, reserved=reserved, emitted=emitted, service_ns=end[3], **parts))
        pos = after
    check(pos == 2176 and len(calls) == job["decode_calls"], "incomplete observation")
    return calls


def aligned(series):
    """Use only the four observed runs of one mode. CPU overlaps wall-clock categories."""
    check(len(series) == 4, "incomplete probe quartet")
    results = {}
    for name, calls in series.items():
        results[name] = dict(calls=len(calls), totals_ns={
            k: sum(row[k+"_ns"] for row in calls) for k in (*PARTS, "service", "cpu")},
            longest_ns={k: max(row[k+"_max_ns"] for row in calls) for k in KINDS},
            calls_by_kind={k: sum(row[k+"_calls"] for row in calls) for k in KINDS},
            median_service_ns=median(row["service_ns"] for row in calls),
            longest_service_ns=max(row["service_ns"] for row in calls), outliers=[])
    for index, group in enumerate(zip(*series.values(), strict=True)):
        check(len({(r["position"], r["emitted"], r["reserved"]) for r in group}) == 1,
              "unmatched decode work")
        reference = median(r["service_ns"] for r in group)
        for name, row in zip(series, group, strict=True):
            excess = row["service_ns"] - reference
            if excess > LIMIT:
                differences = {part: row[part+"_ns"] - median(other[part+"_ns"] for other in group)
                               for part in (*PARTS, "cpu")}
                results[name]["outliers"].append(dict(index=index, excess_ns=excess,
                                                       vs_category_medians_ns=differences, **row))
    return results


def validate_build(plan, previous, obs, build, remote):
    proof = read(obs/"proof.json")
    check(sha(obs/"proof.json") == plan["observer_build_sha256"]
          and proof["image"] == read(build/"proof.json")["binaries"]["bench"]["hip"]
          and proof["production"] == previous["assets"]["bench"]["sha256"]
          and proof["observed"] != proof["production"], "observer image")
    inputs = proof["inputs"]
    check(set(inputs) == {"observer.c", "intervals.c", "decode-waits.c", "ple-intervals.c"},
          "wrong wrappers")
    for name, digest in inputs.items():
        check(sha(Path(__file__).parent/"seed_peers"/name) == sha(obs/name) == digest, name)
    for name, key in (("bench", "production"), ("observed", "observed")):
        asset = plan["assets"][name]
        check(asset["sha256"] == proof[key]
              and read(remote/("preflight-"+name+".stdout")) == asset["identity"], name)
    return {k: proof[k] for k in ("production", "observed", "inputs", "image")}


def check_command(step, reference, arm, observed):
    env = dict(reference["env"])
    check(SWITCH not in env, "unexpected switch")
    if arm == "quad":
        env[SWITCH] = "1"
    if observed:
        env["G01_COHORT_POLICY"] = "inherited"
    ref = reference["argv"].copy()
    argv = step["argv"]
    check(Path(argv[0]).name == ("observed" if observed else "bench"), "binary")
    for flag in ("--tokens-file", "--output"):
        i = ref.index(flag) + 1
        path = Path(argv[i])
        filename = "tokens.json" if flag == "--tokens-file" else step["name"]+".jsonl"
        check(path.parent == Path(argv[0]).parent and path.name == filename, "wrong file")
        ref[i] = argv[i]
    if observed:
        ref.append("--diagnostics")
    check(step["env"] == env and argv[1:] == ref[1:], "command drift")


def preparation(sample):
    """The lifetime timer may extend through confirmation. Never subtract it as I/O."""
    info = sample["preparation"]
    check(info["available"] and info["timing_valid"] and info["observed_wait_ns"] > 0
          and info["submitted"] == info["bound"] == info["consumed"] == 1
          and info["tickets"] == info["io_outstanding"] == info["io_failures"] == 0
          and info["discarded"] == info["cache_hits"] == 0
          and info["prepared_bytes"] == info["consumed_bytes"] == 20971520
          and info["read_bytes"] == info["read_calls"] * 320 == 10257600, "PLE workload drift")
    dispatch = sample["prefill_attention_dispatch"]
    check(dispatch["supported"] and dispatch["exact"] and not dispatch["pending"]
          and not dispatch["overflowed"] and dispatch["confirmed_batches"] == 1
          and dispatch["unconfirmed_batches"] == 0 and dispatch["confirmed"] == dict(
              matrix_dense=0, matrix_sparse=0, scalar_dense=12, scalar_sparse=0,
              geometry_refusals=0, mask_pitch_refusals=0, attention_rows=24576), "attention dispatch")
    return {key: info[key] for key in ("observed_wait_ns", "read_bytes", "read_calls")}


def one_job(remote, name, tokens, mode, ids, counts):
    job = workload(remote, name, tokens, 128, mode, release_geometry=True)
    check(job["output_ids"] == ids and counts == [job[k] for k in
          ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")], "output or MTP drift")
    with (remote/(name+".jsonl")).open() as stream:
        check(json.loads(stream.readline())["build_id"] == SOURCE, "wrong build")
        events = [row for row in map(json.loads, stream) if row["event"] in ("sample", "walk_point")]
    point, = (r for r in events if r["event"] == "walk_point")
    sample, = (r for r in events if r["event"] == "sample")
    verify_point(point, job, 0)
    note = dict(preparation=preparation(sample), prefill_ns=job["checkpoint_prefill_ns"],
                **decode_accounting(job, sample["decode_service"]), **pressure(read(remote/(name+"-exit.json"))))
    return job, note


def lifetime_gap(prior):
    """Reconstruct the original screen's timer difference without a blocking assumption."""
    gaps = []
    for path in sorted((prior/"remote").glob("timing-*.jsonl")):
        with path.open() as stream:
            data = {r["event"]: r for r in map(json.loads, stream)}
        gaps.append(data["job"]["checkpoint_prefill_ns"] - preparation(data["sample"])["observed_wait_ns"])
    check(len(gaps) == 32, "original timing inventory")
    return dict(count=len(gaps), minimum_ns=min(gaps), maximum_ns=max(gaps))


def cell(label, plan, ref, remote, review, prior):
    model, mode = label.split("-")
    verify_order(label, plan["work"], ORDERS, arms=ARMS)
    check(ORDERS[label] == prior["order"].translate(str.maketrans("AB", "BA")), "order repeated")
    control, = (w for w in ref["work"] if w["name"] == f"timing-{label}-control-a")
    tokens = read(remote/"tokens.json")
    ids = ref["archived_outputs"][model]
    counts = ref["expected_counts"][label]
    jobs, notes, probes, stages = {}, {}, {}, {}
    for step in plan["work"]:
        name = step["name"]
        if "-"+label+"-" not in name:
            continue
        category, tag = name.split("-"+label+"-")
        arm, _ = tag.split("-")
        observed = category == "observe"
        check_command(step, control, arm, observed)
        check(step["argv"][0] == plan["assets"]["observed" if observed else "bench"]["path"],
              "binary not in plan")
        job, note = one_job(remote, name, tokens, mode, ids, counts)
        if observed:
            lines = (remote/(name+".stderr")).read_text().splitlines()
            probes[tag] = owner(lines, job)
            stages[tag] = dict(**prefill(lines), preparation=note["preparation"])
            check(review["probes"][name] == dict(calls=len(probes[tag]), executor_ns=job["decode_ns"],
                  duration_ns=job["checkpoint_decode_ns"]), "observer review")
            continue
        key = category+"-"+tag
        jobs[key], notes[key] = job, note
        check(review["timings"][name] == dict(pp=2048e9/job["checkpoint_prefill_ns"],
              tg=128e9/job["checkpoint_decode_ns"]), "timing review")

    check(len(jobs) == 12 and set(probes) == {a+"-"+s for a in ARMS for s in "ab"}, "incomplete cell")
    checked = review["workloads"][label]
    rates = matched(*([jobs["timing-"+arm+"-"+s] for s in "abcd"] for arm in ARMS),
                    ids, plan["qualification"], mode)
    same = {}
    for key in ("pp", "tg"):
        def rate(tag):
            return review["timings"]["same-"+label+"-"+tag][key]

        same[key] = [100*(rate("right-"+s)/rate("left-"+s)-1) for s in "ab"]
        check(same[key] == checked["unchanged"][key]
              and checked[key+"_pairs_percent"] == rates[key]["paired_pct"], "pair disagreement")
    check(rates["timing_pass"] == checked["timing_pass"], "timing gate")
    return dict(order=ORDERS[label], **rates, unchanged_pct=same, timed=notes,
                prefill_probes=stages, probes=aligned(probes),
                counts=counts, original_pass=prior["passed"], original_worst_tg_pct=min(prior["tg"]["paired_pct"]))


def report(scope, observer, prior, build, baseline, archive):
    first = original(prior, build, baseline, archive)
    ref = read(prior/"plan.json")
    plan, review, record = release(scope, PLAN, read(prior/"post-release.json"))
    remote = scope/"remote"
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and plan["reference_plan_sha256"] == PREVIOUS and plan["orders"] == ORDERS
          and len(plan["work"]) == 34 and all(plan[k] == ref[k] for k in (
              "model_assets", "tokens_sha256", "isa_receipt_sha256", "archived_outputs",
              "expected_counts", "qualification", "boot_id")), "scope changed")
    proof = validate_build(plan, ref, observer, build, remote)
    peak = max(read(remote/(s["name"]+"-exit.json"))["peak_cpu_mc"] for s in plan["work"])
    check(peak <= plan["cpu_limit_mc"], "thermal limit")
    results = {label: cell(label, plan, ref, remote, review, first["results"][label]) for label in ORDERS}
    return dict(window=record, previous=first["window"], binary=proof, build=first["build"],
                original_pp_minus_observed_wait=lifetime_gap(prior),
                peak_cpu_mc=peak, gate=plan["qualification"], results=results, outlier_cutoff_ns=LIMIT,
                both_orders_pass=first["passed"] and all(r["timing_pass"] for r in results.values()))


def table(data):
    for label in ORDERS:
        r = data["results"][label]
        cols = [label.upper(), r["order"]]
        for k in ("pp", "tg"):
            cols.extend([f'{median(r[k]["control"]):.2f} → {median(r[k]["candidate"]):.2f}',
                         f'{r[k]["median_pct"]:+.3f}%'])
        cols += [f'{min(r["tg"]["paired_pct"]):+.3f}%',
                 " / ".join(f"{n:+.3f}%" for n in r["unchanged_pct"]["tg"]),
                 "Pass" if r["timing_pass"] else "Fail"]
        yield "| " + " | ".join(cols) + " |"


def diagnostic_table(data):
    for label in ORDERS:
        r = data["results"][label]
        for i, arm in enumerate(r["order"][:4]):
            name = ARMS[arm == "B"]+"-"+"ab"[i//2]
            stage, calls = r["prefill_probes"][name], r["probes"][name]
            totals = calls["totals_ns"]
            times = [stage["wait_ns"], stage["service_ns"]-stage["wait_ns"],
                     totals["service"], totals["reader"], totals["stream"]]
            late = calls["outliers"]
            reader = sum(max(PARTS, key=lambda k: row["vs_category_medians_ns"][k]) == "reader"
                         for row in late)
            cols = [label.upper(), name, *(f"{value/1e6:.2f}" for value in times),
                    f"{reader} of {len(late)}"]
            yield "| " + " | ".join(cols) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "observer", "prior", "build", "baseline", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.scope, args.observer, args.prior, args.build, args.baseline, args.archive)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for line in (*table(data), *diagnostic_table(data)):
            check(lines.count(line) == 1, "stale or duplicate row " + line)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
