#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C1 row-worker service with direct prefill and decode observations."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import release
from c1_reverse import PLAN as PREVIOUS, check_command, one_job, owner, prefill
from decode_waits import LIMIT
from report import check, read, sha
from row_clock.instrument import PIN, instrument
from row_clock.spans import clocks

PLAN = "b88703619620ab18fd3c37e253a356289662e37aafb6cab04da9b27809d40928"
PAGE_PLAN = "965359781d55690913e1de99fb6253dfb2827a5c9b354e2329c9eadd9e9d99ae"
ORDERS = {"q4-ar": "ABBAAB", "q2-mtp": "BAABBA"}
HERE = Path(__file__).resolve().parent


def offsets(ticket):
    fields = ("submitted_ns", "ready_ns", "collected_ns")
    submitted, ready, collected = (ticket[k] for k in fields)
    span = {k: v for k, v in ticket.items() if k not in fields}
    return dict(**span, total_ns=ready-submitted, ready_to_collect_ns=collected-ready)


def reconcile(lines, calls, stage):
    """The ticket can be ready before the owner explicitly asks for it."""
    tickets = clocks(lines)
    check(len(tickets) == len(calls)+1, "wrong reader count")
    ple, = (json.loads(s[8:]) for s in lines if s.startswith("G01_PLE "))
    first = tickets[0]
    check(first["submitted_ns"] == ple[4] and first["ready_ns"] == ple[5] and
          first["calls"] == 32055 and first["bytes"] == 10257600 and
          first["collected_ns"] <= ple[10], "prompt ticket mismatch")
    initial = offsets(first)
    check(initial["total_ns"] == stage["reader_ns"], "prompt reader sum")
    probes = (json.loads(s[7:]) for s in lines if s.startswith("G01_TG "))
    result = []
    for ticket, point, call in zip(tickets[1:], probes, calls, strict=True):
        check(point[2] <= ticket["submitted_ns"] <= ticket["collected_ns"] <= point[3] and
              call["reader_calls"] == 1, "decode reader ownership")
        check(ticket["rows"] < 1024, "unexpected decode rows")
        result.append(dict(**offsets(ticket), position=call["position"], emitted=call["emitted"],
                           reserved=call["reserved"], service_ns=call["service_ns"],
                           reader_ns=call["reader_ns"], stream_ns=call["stream_ns"]))
    return initial, result


def compare(series):
    """Keep every measurement in the totals and retain individual long waits."""
    check(len(series) == 6, "incomplete diagnostic series")
    groups = list(zip(*series.values(), strict=True))
    for group in groups:
        check(len({(v["position"], v["rows"], v["copies"], v["emitted"])
                   for v in group}) == 1, "different decode work")
    medians = [median(v["service_ns"] for v in group) if len({v["reserved"] for v in group}) == 1
               else None for group in groups]
    report = {}
    for key, items in series.items():
        fields = ("total_ns", "service_ns", "reader_ns", "stream_ns", "ready_to_collect_ns",
                  "longest_read_union_ns", "sum_pread_ns", "bytes", "harvested", "calls", "rows", "copies")
        sums = {field: sum(row[field] for row in items) for field in fields}
        parts = {part: sum(row["parts_ns"][part] for row in items) for part in items[0]["parts_ns"]}
        check(sum(parts.values()) == sums["total_ns"], "inconsistent totals")
        outliers, unmatched = [], []
        for i, row in enumerate(items):
            if medians[i] is None:
                # Preserve all six observations in the sums and in a separate
                # record. Do not rank any of them against unequal reservations.
                unmatched.append(dict(index=i, **row))
                continue
            excess = row["service_ns"] - medians[i]
            if excess > LIMIT or row["reader_ns"] > LIMIT or row["largest_pread_ns"] > LIMIT:
                outliers.append(dict(index=i, service_excess_ns=excess, **row))
        report[key] = dict(totals=sums, parts_ns=parts,
                           longest_pread_ns=max(row["largest_pread_ns"] for row in items),
                           longest_wait_ns=max(row["reader_ns"] for row in items),
                           late_calls=sum(r["service_excess_ns"] > LIMIT for r in outliers),
                           observations=outliers, unmatched_reservations=unmatched)
    return report


def summary(prompts, decode):
    """Aggregate intervals only across sequential tickets, keeping the phases separate."""
    first = [r["ticket"] for r in prompts.values()]
    tail = [r["totals"] for r in decode.values()]
    late = [row for d in decode.values() for row in d["observations"] if row["service_excess_ns"] > LIMIT]
    unmatched = {row["index"] for d in decode.values() for row in d["unmatched_reservations"]}

    def totals(rows):
        return {key: sum(r[key] for r in rows) for key in ("longest_read_union_ns", "total_ns")}

    return dict(prefill=totals(first), decode=totals(tail), late_calls=len(late),
                unmatched_indices=sorted(unmatched),
                late_with_wait_and_reads_over_5ms=sum(
                    min(row["reader_ns"], row["longest_read_union_ns"]) > 5_000_000 for row in late))


def proof_receipt(build, plan, ref):
    proof = read(build/"proof.json")
    asset = plan["assets"]["observed"]
    check(sha(build/"proof.json") == plan["observer_build_sha256"]
          and proof["production"] == ref["assets"]["bench"]["sha256"]
          and proof["observed"] == asset["sha256"]
          and proof["identity"] == asset["identity"]
          and proof["image"] == "ee63c867bd9c938b9cf2da6c3dfac525bc998b00b16d7155c4905d61ee990737",
          "build proof")
    for name, digest in proof["inputs"].items():
        check(sha(HERE/"seed_peers"/name) == digest, name)
    for name, digest in proof["clocks"].items():
        check(sha(build/name) == digest, name)
        if name not in ("spans.py", "check_fixture.py"):
            check(sha(HERE/"row_clock"/name) == digest, name)
    generate = instrument
    tests = ["reference", "baseline", "link", "relink", "ctest-ON", "ctest-OFF"]
    if "clock_plan_sha256" in plan:
        from row_pages.instrument import page_reader
        generate = page_reader
        check(plan["clock_plan_sha256"] == PLAN and
              set(proof["pages"]) == {"instrument.py", "pages.inc", "check_fixture.py",
                                      "CMakeLists.txt", "reads.py"}, "page probe")
        for name, digest in proof["pages"].items():
            check(sha(HERE/"row_pages"/name) == digest, name)
    else:
        tests.extend(("cache-ctest-ON", "cache-ctest-OFF"))
    source = HERE.parents[2]/"src/row_reader.c"
    check(sha(source) == PIN and generate(source.read_bytes()) == (build/"trial-reader.c").read_text()
          and sha(build/"trial-reader.c") == proof["trial_sha256"], "reader drift")
    check(sha(build/"reference.o") == proof["baseline_object"] ==
          "a60f62217a798428b7b05aae2c2bdb1f9b8509e86e5e13f3475f09af0b3be6fb"
          and sha(build/"trial-reader.o") == proof["trial_object"], "reader object")
    for name in tests:
        check((build/(name+".exit")).read_text().strip() == "0", name)
    return {k: proof[k] for k in ("observed", "production", "image", "baseline_object",
                                  "trial_sha256", "trial_object")}


def report(scope, build, previous, page_parent=None):
    ref = read(previous/"plan.json")
    check(sha(previous/"plan.json") == PREVIOUS, "wrong prior window")
    if page_parent is None:
        plan, review, record = release(scope, PLAN, read(previous/"post-release.json"))
    else:
        from row_pages.summary import characterize
        release(page_parent, PLAN, read(previous/"post-release.json"))
        plan, review, record = release(scope, PAGE_PLAN, read(page_parent/"post-release.json"))
    remote = scope/"remote"
    check(plan["reference_plan_sha256"] == PREVIOUS and plan["orders"] == ORDERS
          and read(remote/"preflight-observed.stdout") == plan["assets"]["observed"]["identity"]
          and sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and all(plan[k] == ref[k] for k in ("archived_outputs", "expected_counts", "model_assets",
                                               "tokens_sha256", "boot_id")), "trial mismatch")
    proof = proof_receipt(build, plan, ref)
    tokens = read(remote/"tokens.json")
    peak = max(read(remote/(step["name"]+"-exit.json"))["peak_cpu_mc"] for step in plan["work"])
    check(peak <= plan["cpu_limit_mc"], "temperature")
    orders, rows = [], {}
    for label, order in ORDERS.items():
        model, mode = label.split("-")
        base, = (w for w in ref["work"] if w["name"] == f"timing-{label}-control-a")
        series, prompt, pages = {}, {}, {}
        for i, letter in enumerate(order):
            arm = "quad" if letter == "B" else "control"
            tag = arm+"-"+"abc"[i//2]
            name = f"observe-{label}-{tag}"
            orders.append((i, label, name))
            step, = (w for w in plan["work"] if w["name"] == name)
            check_command(step, base, arm, True)
            check(step["argv"][0] == plan["assets"]["observed"]["path"], "diagnostic binary")
            job, note = one_job(remote, name, tokens, mode, ref["archived_outputs"][model],
                                ref["expected_counts"][label])
            lines = (remote/(name+".stderr")).read_text().splitlines()
            calls = owner(lines, job)
            stage = prefill(lines)
            first, series[tag] = reconcile(lines, calls, stage)
            validated = review["probes"][name]
            if page_parent is not None:
                pages[tag] = characterize(lines, series[tag], validated, plan["model_assets"]["qwen_"+model])
            check(validated["executor_ns"] == note["executor_ns"] and
                  validated["tickets"] == len(calls)+1 and validated["issued"] ==
                  first["calls"]+sum(t["calls"] for t in series[tag]), "independent disagreement")
            prompt[tag] = dict(stage=stage, ticket=first, outside_decode_ns=note["outside_calls_ns"])
        decode = compare(series)
        rows[label] = dict(prefill=prompt, decode=decode, counts=ref["expected_counts"][label],
                           summary=summary(prompt, decode))
        if pages:
            rows[label]["pages"] = pages
    check([w["name"] for w in plan["work"]] ==
          ["preflight-observed"]+[n for _, _, n in sorted(orders, key=lambda x: x[0])], "command order")
    return dict(window=record, peak_cpu_mc=peak, proof=proof, results=rows, cutoff_ns=LIMIT)


def table(data):
    for label, order in ORDERS.items():
        info = data["results"][label]
        if "pages" in info:
            from row_pages.summary import page_rows
            yield from page_rows(label, info["pages"])
            continue
        for i, letter in enumerate(order):
            key = ("control" if letter == "A" else "quad")+"-"+"abc"[i//2]
            pp, tg = info["prefill"][key], info["decode"][key]
            t = pp["ticket"]
            values = [pp["stage"]["wait_ns"], t["parts_ns"]["worker_union"], t["longest_read_union_ns"],
                      tg["totals"]["reader_ns"], tg["parts_ns"]["worker_union"],
                      tg["totals"]["longest_read_union_ns"], tg["longest_pread_ns"]]
            yield "| " + " | ".join([label.upper(), key, *(f"{v/1e6:.2f}" for v in values),
                                      str(tg["late_calls"])]) + " |"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("scope", "build", "previous"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--check-table", type=Path)
    cli.add_argument("--page-parent", type=Path, help="Preceding clock window for the decode page study")
    opts = cli.parse_args()
    data = report(opts.scope, opts.build, opts.previous, opts.page_parent)
    if opts.check_table:
        lines = opts.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
