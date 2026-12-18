#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile private SSD restarts with the released RAM controls. No host access."""
import argparse
from itertools import groupby
import json
from pathlib import Path

from c1_attention import release
import c8_http_ssd as ssd
import c8_http_turns_result as ram
from report import check, read, sha

WINDOWS = {
    "ar": ("g01-q2-c8-http-ssd-20261217-r1", "0cadc72169250ffd586186a8537212f06c754d46791c38e7958fc7a05c348366"),
    "mtp": ("g01-q2-c8-http-ssd-20261217-r2", "0c27635d3c275b3701dd2da9c6e626a8762dc83cb1cda4480ca0321b3d148c9a"),
}


def intervals(lines):
    """Check original per-process events before any cross-run renumbering."""
    rows = list(ssd.audit.events(lines))
    grants, releases, starts, ends, visits = {}, {}, [], [], []
    for seq, _, kind, _, batch in rows:
        job = batch[0][0]
        if kind == 12:
            grants[job] = seq
        elif kind == 13:
            releases[job] = seq
        elif kind == 1:
            visits.append(job)
        elif kind == 3:
            starts.append([seq, len(batch)])
        elif kind == 4:
            ends.append(seq)
    groups = [job for job, _ in groupby(visits)]
    check(len(set(groups)) == len(groups) and grants.keys() == releases.keys(), "interrupted prefill")
    cold = [[n, releases[k]] for k,n in grants.items()]
    check(all(a < b and not any(a <= n <= b for n in [*(x[0] for x in starts), *ends]) for a,b in cold), "cold overlap")
    chunks = [[n,b[0][0],b[0][1],b[0][2]] for n,_,k,_,b in rows if k == 1]
    returned = [[n,status] for n,_,k,status,_ in rows if k == 2]
    return dict(records=len(rows), calls=len(visits), groups=groups, cold=cold, decode=starts,
                chunks=[a+b for a,b in zip(chunks,returned,strict=True)])


def storage(scope, plan, record):
    remote = scope/"remote"
    admission = read(remote/"admission.json")["storage"]
    quota = plan["scratch"]["quota_bytes"]
    post = read(scope/"post-release.json")
    settled = read(scope/"post-count.log")
    copies = read(scope/"copies.log")
    audit = read(scope/"audit.log")
    retired = read(scope/"retire.log")
    files = read(remote/"resume-store.json")
    total = sum(v["bytes"] for v in files.values())
    check(admission["campaign_headroom_bytes"] >= quota == 440 << 20
          and admission["available_bytes"] >= (300 << 30) + quota + admission["remaining_bytes"]
          and settled["available_bytes"] >= (300 << 30) and settled["headroom"] >= 0
          and post["registry_sha256"] == settled["registry"] == copies["registry_sha256"]
          and copies["raw_copies"] == 2 and copies["stored_files"] == record["hashes"]
          and copies == read(scope/"copies-final.log") and 0 < total == copies["scratch_bytes"] <= quota
          and audit == dict(mode="audit",verified=len(files),removed=0,bytes=total,
                            registry_sha256=post["registry_sha256"],plan_sha256=record["plan_sha256"])
          and retired == dict(audit,mode="retire",removed=len(files)), "private cache retirement")
    return dict(disposable_bytes=total, files=len(files), remaining_bytes=settled["headroom"],
                quota_bytes=quota, free_bytes=settled["available_bytes"])


def trial(evidence, mode, baseline, prior):
    name, pin = WINDOWS[mode]
    scope = evidence/name
    remote = scope/"remote"
    p, review, record = release(scope, pin, prior)
    ref = evidence/ram.RUN/"remote"
    control = read(ref/"plan.json")
    root = Path(p["server"]["path"]).parent.with_name(name)
    check(p["server"] == control["assets"]["server"] and p["reference_plan_sha256"] == ram.PLAN
          and p["reference"] == {k:sha(ref/k) for k in ("release.json","strong-closure.json","plan.json")}
          and all(p[k] == control[k] for k in ("model_assets","storage","ports","tokens_sha256","boot_id"))
          and p["mode"] == mode and p["qualification"]["counts"] == baseline["counts"]
          and p["qualification"]["argv"] == ssd.disk_args(control["qualification"]["argv"][mode], root)
          and all(w["env"] == next(r["env"] for r in control["work"] if r["name"] == mode)
                  for w in p["work"][1:]), "changed comparison")
    check((remote/"serve-staggered.py").read_text() == ssd.driver()
          and (remote/"review.py").read_text() == ssd.reviewer(), "witness source drift")
    namespace = {"__name__":"offline"}
    exec(compile(ssd.reviewer(), "<reviewer>", "exec"), namespace)
    check(review == namespace["review"](remote, pin), "review replay")
    reference = baseline["trials"][mode]
    check(p["ram"] == {k:reference[k] for k in ("text","ids","generated")}, "RAM baseline drift")
    phases = {}
    for key in ("seed","resume"):
        raw = remote/(key+".server.log")
        row = intervals(raw.read_text().splitlines())
        phases[key] = dict(**row, trace=sha(raw), replies=sha(remote/(key+".result.json")),
                           wall_s=read(remote/(key+"-exit.json"))["seconds"])
    trace = review["schedule"]
    check(sum(len(t["cold"]) for t in phases.values()) == 10
          and sum(t["calls"] for t in phases.values()) == 21 and trace["peak"] == 8
          and trace["wide"] > 0 and trace["suffix_batches"], "incomplete coverage")
    restored = {}
    responses = read(remote/"resume.result.json")
    for key in ("full","suffix"):
        timings, = [f["lie_timings"] for _,f in responses[key]["frames"] if "lie_timings" in f]
        restored[key] = {k:timings[k] for k in ("ssd_read_ms","cache_restore_ms","prefill_ms",
                                               "prefill_tokens","ssd_cached_tokens","prefill_calls")}
    check(restored["full"]["prefill_calls"] == restored["full"]["prefill_tokens"] == 0
          and restored["suffix"]["prefill_tokens"] == 5428 and restored["suffix"]["prefill_calls"] == 4,
          "incorrect suffix boundary")
    check(trace["wide"] == sum(w == 8 for _,w in phases["resume"]["decode"]), "eight-row count")
    return dict(window=record, storage=storage(scope,p,record), phases=phases, restored=restored, ssd=review["disks"], wide=trace["wide"],
                suffix_batches=[n-phases["seed"]["records"] for n in trace["suffix_batches"]], ids=review["ids"], generated=p["ram"]["generated"],
                cached={k:v["cached"] for k,v in review["replies"].items() if v["cached"]},
                accepted=sum(v["accepted"] for v in review["replies"].values()),
                drafted=sum(v["drafted"] for v in review["replies"].values()))


def report(evidence):
    control = ram.report(evidence)
    data = dict(build=control["build"], server=control["server"], reference=ram.PLAN, trials={})
    prior = control["window"]
    for mode in WINDOWS:
        result = trial(evidence, mode, control, prior)
        data["trials"][mode] = result
        prior = result["window"]
    return data


def table(data):
    lines = ["| HTTP Q2 SSD | Cold turns | Prefill calls | Decode starts inside cold | Full / partial reuse | Suffix batches | Eight-wide batches | IDs matching RAM |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode,t in data["trials"].items():
        rows = list(t["phases"].values())
        overlaps = sum(a < n < b for row in rows for n,_ in row["decode"] for a,b in row["cold"])
        lines.append(f'| {mode.upper()} | {sum(len(r["cold"]) for r in rows)} | {sum(r["calls"] for r in rows)} | '
                     f'{overlaps} | {t["cached"]["full"]} / {t["cached"]["suffix"]} | '
                     f'{len(t["suffix_batches"])} | {t["wide"]} | {t["generated"]} |')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "SSD C8 table drift")
    print(table(result) if args.table else json.dumps(result, sort_keys=True, indent=2))
