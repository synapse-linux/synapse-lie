#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile per-prompt timers, decode placement and the Q4 subgroup witness."""
import argparse
import json
from pathlib import Path
from statistics import median

from q4_gate import sealed
from q4_seeds import SOURCE, SWITCH, groups
from q4_transfer import PLAN as TRANSFER, oracle
from report import check, read, sha, verification

PLAN = "220cfd3be22e3349623e725c22e39d1e1ad032154798cfe4757bed6af957dc8b"
PREVIOUS = dict(
    release_sha256="1fa15f889e4bbb8825be486782b160554500c565b6004bdc639511c631c2759c",
    strong_sha256="13cfd85f438b4c19bccbf79aaa829733d8612ab26f2cd73da7abbb447c758354")
ORDER = "short-a short-b short-c short-d repeat-ar repeat-a repeat-b cold-ar cold-b cold-a".split()
ADMITTED, PP_BEGIN, PP_END, TG_BEGIN, TG_END = range(5)
RETIRED, ACQUIRE, RELEASE = 11, 12, 13


def timeline(lines, depth, exclusive):
    """Return only synchronous C8 service intervals with exact ownership and token accounting."""
    meta, = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("G01_INTERVALS ")]
    events = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("G01_EVENT ")]
    mode, count, lost, calls = meta
    check(mode == (2 if exclusive else 0) and count == len(events) and not lost, "trace coverage")
    pending = owner = None
    last = 0
    admitted, retired, owners, chunks, batches = [], set(), [], [], []
    fed, generated = {}, {}
    for i, (serial, kind, when, duration, status, rows) in enumerate(events, 1):
        ids = [row[0] for row in rows]
        check(serial == i and when >= last and status == 0 and duration >= 0
              and 1 <= len(set(ids)) == len(ids) <= 8 and all(row[3] == 0 for row in rows),
              "lost, failed or unordered event")
        last = when
        job = ids[0]
        if kind == ADMITTED:
            check(len(ids) == 1 and job not in fed, "duplicate admission")
            admitted.append(job)
            fed[job] = generated[job] = 0
            continue
        check(all(j in fed and j not in retired for j in ids), "unknown or retired session")
        if kind == ACQUIRE:
            check(exclusive and len(ids) == 1 and owner is None and not pending and not fed[job]
                  and admitted[len(owners)] == job, "non-FIFO acquisition")
            owners.append(job)
            owner = job
        elif kind == RELEASE:
            check(owner == job and not pending and fed[job] == depth, "early release")
            owner = None
        elif kind in (PP_BEGIN, TG_BEGIN):
            check(pending is None, "overlapping service")
            if kind == PP_BEGIN:
                check(len(ids) == 1 and (not exclusive or owner == job)
                      and rows[0][1:3] == [fed[job], 2048], "foreign or invalid prefill")
            else:
                check(owner is None and all(fed[j] == depth for j in ids), "decode inside cold prompt")
            pending = (kind, when, ids)
        elif kind in (PP_END, TG_END):
            check(pending is not None and pending[0]+1 == kind and ids == pending[2]
                  and 0 < duration <= when-pending[1], "unpaired service")
            if kind == PP_END:
                fed[job] += 2048
                check(fed[job] <= depth and rows[0][1:3] == [fed[job], 2048], "bad frontier")
                chunks.append(dict(user=admitted.index(job), frontier=fed[job],
                                   start_ns=pending[1], end_ns=when, ns=duration,
                                   decodes_before=len(batches)))
            else:
                for j, _, tokens, _ in rows:
                    check(tokens > 0, "empty decode")
                    generated[j] += tokens
                batches.append((len(ids), duration))
            pending = None
        elif kind == RETIRED:
            check(generated[job] == 128 and owner != job, "early retirement")
            retired.add(job)
        else:
            check(kind in (5, 6), "unexpected cache event")
    check(owner is None and pending is None and len(admitted) == 8 and retired == set(admitted)
          and owners == (admitted if exclusive else []) and len(batches) == calls
          and max(n for n, _ in batches) == 8, "incomplete C8 trace")
    return chunks, batches, count


def samples(chunks, status):
    """Associate polling samples strictly inside each prompt call. Keep unobserved values null."""
    base = status["started_monotonic_ns"]
    points = [(base+round(row["s"]*1e9), row) for row in status["hwmon"]]
    check(len(points) > 20 and all(a[0] < b[0] for a, b in zip(points, points[1:])), "clock order")
    for chunk in chunks:
        start, end = chunk.pop("start_ns"), chunk.pop("end_ns")
        inside = [row for t, row in points if start < t < end]
        chunk.update(offset_ns=start-base, samples=len(inside))
        for key in ("sclk_hz", "ppt_uw", "edge_mc", "cpu_mc"):
            chunk[key] = median(row[key] for row in inside) if inside else None
    return verification["cpu_peak"](status)


def case(root, plan, w, reference, reviewed, *, ar_build=None, mtp_build=None,
         split_roles=("b", "c", "q"), exclusive_short=False):
    name = w["name"]
    _, group, role = name.split("-")
    check(not exclusive_short or group == "short", "wrong cold dataset")
    cold = group == "cold" or exclusive_short
    mode = "ar" if role == "ar" or ar_build else "mtp"
    enabled = mode == "mtp" and role in split_roles
    short = group == "short"
    depth = 2048 if short else 8192
    source = plan["references"]["short" if short else "repeat"]
    path = root/source["file"]
    check(sha(path) == source["sha256"] and w["env"][SWITCH] == str(int(enabled))
          and w["env"]["G01_COHORT_POLICY"] == ("cold-exclusive" if cold else "inherited")
          and ("--mtp" in w["argv"]) == (mode == "mtp"), "protocol drift")
    ids = read(path)
    prompts = [ids[i:i+depth] for i in range(0, len(ids), depth)]
    raw = root/(name+".jsonl")
    data = verification["sample"](raw, prompts, reference, ar_build or mtp_build or SOURCE, mode, depth=depth)
    records = [json.loads(s) for s in raw.read_bytes().splitlines()]
    jobs = verification["rows"](records, "job")
    point, = [r for r in records if r["event"] == "sample"]
    prep = point["preparation"]
    check(prep["available"] and prep["timing_valid"] and
          prep["submitted"] == prep["bound"] == prep["consumed"] == prep["timed_reads"]
          == 8 * depth // 2048 and not any(prep[k] for k in
                                          ("discarded", "io_failures", "io_outstanding", "tickets")),
          "incomplete preparation")
    check(all(job["prefill_scope"] == "prepared_phase_elapsed" for job in jobs), "job timer scope")
    log = root/(name+".stderr")
    lines = log.read_text().splitlines()
    splits = groups(lines, enabled)
    chunks, batches, events = timeline(lines, depth, cold)
    data.update(pp=8e9*depth/data["prefill_ns"], tg=1024e9/data["decode_ns"])
    check(reviewed["exact"] and reviewed["policy"] == (2 if cold else 0)
          and reviewed["split_calls"] == len(splits)
          and reviewed["streams"] == [[r["calls"], r["offered"], r["accepted"]] for r in data["per_user"]]
          and all(data[k] == reviewed[k] for k in ("offered", "accepted", "calls", "prefill_ns",
                                                  "decode_ns", "pp", "tg")), "review mismatch")
    check(sum(c["ns"] for c in chunks) == data["prefill_ns"]
          and sum(d for _, d in batches) == data["decode_ns"]
          and len(batches) == data["calls"] and events == reviewed["events"]
          and [c["ns"] for c in chunks] == reviewed["pp_ns"]
          and [c["user"] for c in chunks] == reviewed["pp_order"]
          and [c["decodes_before"] for c in chunks] == reviewed["decode_before"], "timer ledger")
    overhead = [job["prefill_ns"]-sum(c["ns"] for c in chunks if c["user"] == i)
                for i, job in enumerate(jobs)]
    first_possible = next((i+1 for i, (width, _) in enumerate(batches) if width >= 3), None)
    check(first_possible is not None, "missing three-user dispatch")
    early = [c["ns"] for c in chunks if c["decodes_before"] < first_possible]
    peak = samples(chunks, read(root/(name+"-exit.json")))
    return dict(**data, peak_cpu_mc=peak, events=events, stderr_sha256=sha(log), chunks=chunks,
                preparation=prep, wall_ns=point["wall_ns"],
                job_minus_executor_ns=overhead, splits=splits, before_three_rows_ns=sum(early),
                before_three_rows_chunks=len(early), widths_before_last_prompt=[
                    n for n, _ in batches[:chunks[-1]["decodes_before"]]])


def report(scope):
    plan, receipt, checked = sealed(scope, PLAN, PREVIOUS)
    prior = scope.with_name("g01-unified-q4-seed-transfer-c8-20261212-r1")
    check(sha(prior/"plan.json") == TRANSFER and checked["diagnostic"] and not checked["promoted"],
          "unrecognized reference")
    prior_plan = read(prior/"plan.json")
    proof = plan["build_proof"]
    check(proof["identity"]["build_id"] == SOURCE and proof["binary_sha256"] == receipt["binary_sha256"]
          and proof["hip_fatbin_sha256"] == prior_plan["build_proof"]["hip_fatbin_sha256"],
          "device drift")
    retained = scope.with_name("g01-unified-q4-prefill-forensics-20261212-r1")
    check(all(sha(retained/k) == digest for k, digest in proof["inputs"].items()), "build input drift")
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", *["q4-"+key for key in ORDER]],
          "work order")
    trials = {}
    for w in plan["work"][1:]:
        name = w["name"]
        tag = "short" if "-short-" in name else "repeat"
        arm = name.rsplit("-", 1)[1]
        baseline = next(x for x in prior_plan["work"] if x["name"] == f"q4-{tag}-{arm}")
        args, env = list(w["argv"]), dict(w["env"])
        env.pop("G01_COHORT_POLICY")
        check(env == baseline["env"] and
              [arg.replace(plan["label"], prior_plan["label"]).replace(name+".jsonl", baseline["name"]+".jsonl")
               for arg in args] == baseline["argv"], "changed frontend invocation")
        ref = oracle(prior/"remote"/f"q4-{tag}-ar.jsonl")
        trials[name] = case(scope/"remote", plan, w, ref, checked["results"][name])
    return dict(**receipt, source=SOURCE, reference_plan=TRANSFER, diagnostic=True,
                promoted=False, trials=trials)


def table(result):
    lines = ["| C8 run | PP | TG | PP calls before width ≥3 | Mean early PP ms | Mean later PP ms | Reader active ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key in ORDER:
        row = result["trials"]["q4-"+key]
        early = row["before_three_rows_ns"]
        count = row["before_three_rows_chunks"]
        rest = len(row["chunks"])-count
        later = f'{(row["prefill_ns"]-early)/rest/1e6:,.1f}' if rest else "—"
        lines.append(f'| {key} | {row["pp"]:,.2f} | {row["tg"]:.3f} | {count} | '
                     f'{early/count/1e6:,.1f} | {later} | {row["preparation"]["reader_active_ns"]/1e6:,.1f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scope", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.scope)
    if args.check_table:
        check(args.check_table.read_text().count(table(result)) == 1, "Q4 interval table drift")
    print(json.dumps(result, indent=2, sort_keys=True))
