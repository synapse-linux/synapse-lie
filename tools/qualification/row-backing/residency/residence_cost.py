#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cross-check Halo C1 reads against each physical prompt. Uses sealed logs only."""
import argparse
import json
from pathlib import Path
from statistics import median

import horizon
import geometry
from c1_model_order import ORIGINS
from report import check, read, sha
from timeline import records, ticket_log


def interval(samples, start, end):
    """Bound the process delta with polls wholly inside and wholly outside."""
    previous = total = 0
    before = after = None
    inner = []
    check(0 < start < end, "invalid reader timestamps")
    for row in samples:
        _, _, count, _, _, _, left, right = row
        check(previous <= left <= right and total <= count, "invalid poll stream")
        previous, total = right, count
        if right <= start:
            before = count
        elif left >= end and after is None:
            after = count
        elif start <= left and right <= end:
            inner.append(count)
    check(before is not None and after is not None, "unbracketed worker activity")
    lo = inner[-1]-inner[0] if len(inner) > 1 else 0
    check(0 <= lo <= after-before, "inconsistent I/O bracket")
    return [lo, after-before]


def match(point, ticket, layout, surveyed, previous):
    check(ticket["g"] == surveyed[0] and ticket["jobs"] == layout["jobs"]
          and ticket["submit"] <= surveyed[1] < surveyed[2] <= ticket["ready"]
          and surveyed[2]-surveyed[1] == point["survey"]
          and (not ticket["start"] or ticket["start"] >= surveyed[2])
          and surveyed[3] == layout["pages"] and surveyed[5] == layout["signature"]
          and point["depth"] == layout["depth"] and point["wait"] == ticket["exposed"]
          and point["missing"] == surveyed[4] and point["blocks"] == surveyed[6],
          "wrong prompt or clock")
    count = layout["pages"]
    missing = point["missing"]
    check(0 <= previous <= count and 0 <= missing <= count and point["blocks"] >= 0, "page population")
    check(0 <= point["wait"] <= point["pp"] - point["survey"] and
          0 <= point["tg_wait"] <= point["tg"], "overlapping elapsed time")
    return dict(depth=point["depth"], jobs=ticket["jobs"], read_calls=ticket["reads"],
                earlier_pages=previous, missing=missing, new_missing_min=max(0, missing-previous),
                new_missing_max=min(missing, count-previous),
                worker_bytes=point["blocks"]*512, survey_ns=point["survey"],
                pp_wait_ns=point["wait"], pp_ns=point["pp"], tg_ns=point["tg"],
                pp_other_ns=point["pp"]-point["survey"]-point["wait"],
                tg_wait_ns=point["tg_wait"], tg_other_ns=point["tg"]-point["tg_wait"])


def inspect(path, run, layouts, pages):
    lines = path.with_suffix(".stderr").read_text().splitlines()
    view, jobs = ticket_log(lines, frontiers=10)
    check(view[2] == ORIGINS["q4"] and view[2] % geometry.PAGE == 0, "GGUF view")
    requests = [j for j in jobs if j["rows"] == 32768]
    decode = {}
    for g, _, offset, *_ in records(lines, "G01_READ", 14):
        decode.setdefault(g, set()).add((offset - view[2]) // geometry.STRIDE)
    status = read(path.parent/(path.name+"-exit.json"))
    samples = status["io_samples"]
    details = []
    previous = set()
    seen = 0
    for point, ticket, layout, survey, wanted in zip(run["points"], requests, layouts,
            records(lines, "G01_PREFILL_PAGES", 8), pages, strict=True):
        while seen < ticket["g"]-1:
            previous.update(geometry.pages(decode.pop(seen+1, ())))
            seen += 1
        check(ticket["g"] not in decode, "prompt listed as decode")
        seen += 1
        row = match(point, ticket, layout, survey, len(previous & wanted))
        lo, hi = interval(samples, survey[2], ticket["ready"])
        # During this interval other process threads may also read.
        check(row["worker_bytes"] <= hi, "worker reads exceed process bracket")
        row.update(read_bounds=[lo, hi], reader_ns=ticket["ready"]-survey[2],
                   consumer_lead_ns=ticket["start"]-survey[2] if ticket["start"] else None)
        details.append(row)
        previous.update(wanted)
    check(len(details) == 10, "missing frontiers")
    final = status["final_io"][2]
    first = run["ready_io_bounds"]
    worker = sum(r["worker_bytes"] for r in details)
    check(0 <= first[0] <= first[1] <= final and first[0]+worker <= final, "read accounting")
    return dict(resident_before=run["start_residency"]["model"], load_ns=run["ns"]["load"],
                process_bytes_at_ready=first, process_total_bytes=final,
                worker_bytes=worker, points=details)


def report(evidence, validation):
    prior = horizon.report(evidence, validation)
    check(prior == read(validation/"g01-halo-q4-context-horizon-2026-12-17.json"), "receipt drift")
    root = evidence / horizon.RUN / "remote"
    tokens = read(root/"tokens.json")
    first = evidence/"g01-unified-ple-hold-20261216-r1/rows.json"
    layouts, pages = geometry.geometry(tokens, first)
    modes = {}
    for mode, group in prior["modes"].items():
        runs = {name:inspect(root/f"timing-q4-{mode}-{name}", group["runs"][name], layouts, pages)
                for name in horizon.ORDER}
        modes[mode] = runs
    return dict(schema="g01.q4.ple-residency.v1", window=prior["window"], rows_sha256=sha(first),
                token_sha256=sha(root/"tokens.json"), chunks=layouts, modes=modes, promoted=False)


def table(data):
    yield "| Depth | Pages | Used by earlier PP | AR PP ms | MTP PP ms | AR wait ms | MTP wait ms | AR remaining ms | MTP remaining ms | Difference ms |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for i, layout in enumerate(data["chunks"]):
        samples = [[run["points"][i] for run in data["modes"][mode].values()] for mode in ("ar", "mtp")]
        check(all(len(rows) == 4 for rows in samples), "incomplete mode")
        ms = [median(row[key] for row in rows) / 1e6
              for key in ("pp_ns", "pp_wait_ns", "pp_other_ns") for rows in samples]
        yield (f'| {layout["depth"]//1024}K | {layout["pages"]:,} | {layout["earlier_pages"]:,} | '
               + " | ".join(f"{n:.2f}" for n in ms) + f" | {ms[-1]-ms[-2]:+.2f} |")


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
