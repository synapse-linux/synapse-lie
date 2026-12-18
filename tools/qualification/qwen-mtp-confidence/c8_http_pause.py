#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recover the two pauses from each released staggered stream, on the owner clock."""
import argparse
import json
from pathlib import Path

import c8_http_ssd_result as ssd
import c8_http_turns_result as ram
from report import check, read, sha


def spans(rows, offset):
    """The seed belongs to a different process on SSD, shifting IDs by one."""
    out = {}
    peers = {j-offset for j in range(3,9)}
    widths = {n:{r[0] for r in batch} for n,_,kind,_,batch in rows if kind == 3}
    times = {n:t for n,t,*_ in rows}
    for task,job in (("cancel",9-offset),("replacement",11-offset)):
        cancelled = task == "cancel"
        ready = peers if cancelled else peers | {10-offset}
        events = [(n,k,s) for n,_,k,s,b in rows if b[0][0] == job]
        grant, = [n for n,k,_ in events if k == 12]
        end, = [n for n,k,status in events if k == 13 and status == (4 if cancelled else 0)]
        before = max(n for n,_,kind,_,_ in rows if kind == 4 and n < grant)
        after = min(n for n in widths if n > end)
        check({r[0] for r in rows[before-1][4]} == ready and ready <= widths[after],
              "lost a peer across cold release")
        check(not any(k in (3,4) and before < n < after for n,_,k,_,_ in rows)
              and all(len(b) == 1 and b[0][0] == job for n,_,k,_,b in rows
                      if grant < n < end and k in (1,2)), "owner overlap")
        first = next(n for n,k,_ in events if k == 1)
        last = max(n for n,k,_ in events if k == 2)
        check(before < grant < first < last < end < after, "incorrect boundaries")
        row = dict(job=job, previous_return=before, grant=grant, release=end, first_batch=after,
                   width=len(widths[after]), cold_ns=times[end]-times[grant],
                   resume_ns=times[after]-times[end], gap_ns=times[after]-times[before])
        if cancelled:
            check(widths[after] == ready and not any(job in ids for ids in widths.values()),
                  "cancelled peer advanced")
        else:
            wide = min(n for n,ids in widths.items() if job in ids)
            capture = max(n for n,k,_ in events if k == 7)
            captured = max(n for n,k,_ in events if k == 8)
            check(widths[wide] == ready | {job} and last < capture < captured < wide
                  and all(ids == ready for n,ids in widths.items() if end < n < wide),
                  "invalid capture or membership")
            row.update(first_wide=wide, wide_ns=times[wide]-times[end],
                       intervening=sum(end < n < wide for n in widths), capture=capture,
                       captured=captured, capture_ns=times[captured]-times[capture])
        out[task] = row
    return out


def report(evidence):
    # This first checks the raw evidence, predecessor chain and both RAM and SSD audits.
    verified = ssd.report(evidence)
    data = {}
    for mode,(label,pin) in ssd.WINDOWS.items():
        for tier,scope,base in (("RAM",ram.RUN,mode),("SSD",label,"resume")):
            root = evidence/scope/"remote"
            log = root/(base+".server.log")
            trial = spans(list(ram.audit.events(log.read_text().splitlines())), int(tier == "SSD"))
            after = trial["replacement"]
            check((after["capture"] > after["release"]) == (tier == "SSD")
                  and (after["intervening"] > 0) == (tier == "SSD"), "capture order changed")
            data[f"{mode.upper()} {tier}"] = dict(**trial,trace=sha(log),
                plan_sha256=pin if tier == "SSD" else verified["reference"])
    return data


def table(data):
    lines = ["| HTTP Q2 | Cancelled turn (s) | Six peers resume (µs) | Replacement turn (s) | First batch width | Batches before eight | Release to eight (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("AR RAM","AR SSD","MTP RAM","MTP SSD"):
        c,r = data[key]["cancel"], data[key]["replacement"]
        lines.append(f'| {key} | {c["cold_ns"]/1e9:.3f} | {c["resume_ns"]/1e3:.2f} | '
                     f'{r["cold_ns"]/1e9:.3f} | {r["width"]} | {r["intervening"]} | {r["wide_ns"]/1e6:.3f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "pause table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
