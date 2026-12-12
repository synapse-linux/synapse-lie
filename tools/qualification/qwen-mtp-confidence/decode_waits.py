#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the Q4 C8 MTP timing outliers and the independent owner probe."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from intervals import TG_BEGIN, TG_END, samples
from ple_intervals import report
from report import check, read

KINDS = ("reader", "stream", "event", "graph", "copy", "device")
LIMIT = 10_000_000  # ns, diagnostic threshold only
DEPTH = 2  # one anchor and at most one draft in the sealed comparisons


def decode_record(row, index, begin, end):
    ordinal, width, start, stop, cpu, *parts = row
    check(index == ordinal and 1 <= width == len(end[5]) <= 8 and begin[2] <= start < stop <= end[2]
          and stop-start <= end[3] and cpu >= 0 and len(parts) == len(KINDS), "decode span")
    data = dict(cpu_ns=cpu, outside_ns=end[3]-(stop-start))
    for kind, (count, total, longest) in zip(KINDS, parts, strict=True):
        check(count >= 0 and 0 <= longest <= total <= count*longest, "impossible call sum")
        data[kind+"_ns"] = total
        data[kind+"_max_ns"] = longest
        data[kind+"_calls"] = count
    data["other_ns"] = stop-start-sum(p[1] for p in parts)
    check(data["other_ns"] >= 0, "nested times counted twice")
    return data


def ledger_rows(before, after):
    """Keep row order and effective capacity. Raw reservations depend on the consumer."""
    signature = []
    for (job, pos, credit, status), end in zip(before, after, strict=True):
        bound = min(credit, DEPTH)
        check(job == end[0] and status == end[3] == 0 and end[1] == pos + end[2]
              and 0 < end[2] <= bound and credit <= 8, "invalid credit or frontier")
        signature.append((job, pos, bound, end))
    return signature


def dispatches(root, label, trial, observed):
    name = "q4-short-"+label
    lines = (root/(name+".stderr")).read_text().splitlines()
    events = [json.loads(s[10:]) for s in lines if s.startswith("G01_EVENT ")]
    marked = [json.loads(s[7:]) for s in lines if s.startswith("G01_TG ")]
    begin = [e for e in events if e[1] == TG_BEGIN]
    end = [e for e in events if e[1] == TG_END]
    check(len(marked) == (97 if observed else 0) and len(end) == trial["calls"] == 97 and
          sum(e[3] for e in end) == trial["decode_ns"], "missing decode")
    records, signature = [], []
    for i, (a, b) in enumerate(zip(begin, end, strict=True)):
        signature.append(ledger_rows(a[5], b[5]))
        record = dict(index=i, width=len(b[5]), start_ns=a[2], end_ns=b[2], ns=b[3],
                      credits=[row[2] for row in a[5]], emitted=[row[2] for row in b[5]])
        if observed:
            record.update(decode_record(marked[i], i, a, b))
        records.append(record)
    samples(records, read(root/(name+"-exit.json")))
    return records, signature


def reservations(runs):
    columns = zip(*([x for row in series for x in row["credits"]]
                    for group in runs.values() for series in group.values()), strict=True)
    cells = list(columns)
    changed = [c for c in cells if len(set(c)) > 1]
    return dict(rows=len(cells), changed=len(changed), depth=DEPTH,
                min_changed=min(map(min, changed), default=None),
                max_changed=max(map(max, changed), default=None))


def summarize(series, reference):
    """Keep every dispatch in the totals and list the large positive differences."""
    for item, control in zip(series, reference, strict=True):
        item["excess_ns"] = item["ns"]-control
    late = series[7:]
    clocks = [r["sclk_hz"] for r in late if r["samples"]]
    result = dict(total_ns=sum(r["ns"] for r in series),
                  late_ns=sum(r["ns"] for r in late), late_samples=len(clocks),
                  late_median_sclk_hz=median(clocks) if clocks else None,
                  late_median_excess_ns=median(r["excess_ns"] for r in late),
                  excess_calls=[r for r in series if r["excess_ns"] >= LIMIT])
    if "cpu_ns" in series[0]:
        for key in ["cpu_ns", "other_ns", "outside_ns"] + [k+"_ns" for k in KINDS]:
            result[key] = sum(r[key] for r in series)
        for k in KINDS:
            result[k+"_calls"] = sum(r[k+"_calls"] for r in series)
            result[k+"_max_ns"] = max(r[k+"_max_ns"] for r in series)
        check(result["stream_calls"] > 0 and result["reader_calls"] > 0,
              "missing owner calls")
    return result


def paired(series, control, candidate):
    """Per-index contrast. Each order has two controls and two candidates."""
    delta = [mean(series[k][i]["ns"] for k in candidate)-mean(series[k][i]["ns"] for k in control)
             for i in range(97)]
    late = delta[7:]
    peak = 7+late.index(max(late))
    return dict(early_ns=sum(delta[:7]), late_ns=sum(late), median_late_ns=median(late),
                positive_late=sum(v > 0 for v in late), largest_late_index=peak,
                largest_late_ns=delta[peak])


def replay(scope):
    previous = scope.with_name("g01-unified-q4-c8-f32-timing-20261212-r1")
    original = report(previous, unprofiled=True)
    probe = report(scope, owner_waits=True)
    check(not original["follow_up"] and not probe["promoted"], "unexpected decision")
    plans = [read(p/"plan.json") for p in (previous, scope)]
    for plan in plans:
        for item in plan["work"]:
            if item["name"].startswith("q4-short-"):
                env = item["env"]
                check(env["LIE_QWEN_MTP_DS4_DEPTH"] == str(DEPTH) and
                      env["LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT"] ==
                      env["LIE_DIAG_QWEN_BATCH_TWO_DRAFTS"] == "0", "depth drift")
    a, b = [p["build_proof"] for p in plans]
    check(a["attention_probe"]["generated"] == b["attention_probe"]["generated"] and
          a["hip_fatbin_sha256"] == b["hip_fatbin_sha256"], "provider drift")
    ledger = None
    runs = {}
    for group, folder, proof in (("timing", previous, original), ("probe", scope, probe)):
        runs[group] = {}
        for label, trial in proof["trials"].items():
            check(trial["per_user"] == original["trials"]["a"]["per_user"] and not trial["splits"]
                  and trial["decode_partition"]["calls_before"] == 7, "generation drift")
            rows, signature = dispatches(folder/"remote", label, trial, group == "probe")
            if ledger is None:
                ledger = signature
            check(ledger == signature, "dispatch row drift")
            runs[group][label] = rows
    control = [median(runs["timing"][key][i]["ns"] for key in "adfg") for i in range(97)]
    result = dict(timing_plan=original["plan_sha256"], threshold_ns=LIMIT, reference_ns=control,
                  reservations=reservations(runs),
                  ABBA=paired(runs["timing"], "ad", "bc"), BAAB=paired(runs["timing"], "fg", "eh"),
                  **{k: v for k, v in probe.items() if k != "trials"})
    for group, series in runs.items():
        result[group] = {k: summarize(rows, control) for k, rows in series.items()}
    return result


def table(result):
    """Keep instrumented owner spans separate from the original timing decision."""
    lines = ["| Probe arm | Decode ms | Stream calls | Stream ms | Stream share | Reader calls | Reader ms | Longest read wait ms | Excess calls |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in "abcd":
        r = result["probe"][key]
        arm = "generic" if key in "ad" else "automatic"
        lines.append(f'| {key} {arm} | {r["total_ns"]/1e6:.2f} | {r["stream_calls"]} | '
                     f'{r["stream_ns"]/1e6:.2f} | {100*r["stream_ns"]/r["total_ns"]:.2f}% | '
                     f'{r["reader_calls"]} | {r["reader_ns"]/1e6:.2f} | '
                     f'{r["reader_max_ns"]/1e6:.3f} | {len(r["excess_calls"])} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = replay(args.scope.resolve())
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 owner table drift")
    print(json.dumps(result, sort_keys=True, indent=2))
