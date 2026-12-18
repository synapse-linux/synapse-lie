#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the staggered HTTP trial, including provider calls and output token IDs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from c1_attention import release, retired_inventory
import c8_http_turns as driver
import c8_http_turns_review as audit
import c8_mixed_turns_result as previous
from report import check, read, sha

FIRST = "g01-q2-c8-http-turns-20261217-r1"
FIRST_PLAN = "1f3a9eb5adb46b28b5db53726c0368c3280f115e099694e0d4c7606b769b2a71"
RUN = "g01-q2-c8-http-turns-20261217-r2"
PLAN = "6061b9380d22b79de8798598154eec28b8ead755face4468e3517ec315fa7978"
HERE = Path(__file__).parent


def calls(lines):
    """Reconstruct provider intervals without relying on the grant/release count."""
    provider = None
    visits, tokens, advances = [], defaultdict(list), Counter()
    for line in lines:
        if not line.startswith("G01_HTTP "):
            continue
        _, tag, *fields = line.split()
        if tag == "trace":
            seq, kind, status, size, *rows = map(int, fields)
            job, pos, count, _ = rows[:4]
            if kind == 1:
                check(provider is None, "second prefill")
                provider = ("pending", job, pos+count)
                visits.append(job)
            elif kind == 2:
                check(provider == ("returned", job, status), "unconfirmed prefill")
                provider = None
            elif kind in (3, 4):
                check(provider is None, "decode in provider call")
                if kind == 4:
                    advances.update(dict(zip(rows[::4], rows[2::4], strict=True)))
        elif tag == "begin":
            check(provider and provider[0] == "pending" and fields == [str(provider[2])],
                  "provider received the wrong frontier")
            provider = ("active", provider[1], provider[2])
        elif tag == "end":
            check(provider and provider[0] == "active", "unpaired provider return")
            provider = ("returned", provider[1], int(fields[0]))
        elif tag == "id":
            job, token = map(int, fields)
            check(provider is None and token >= 0 and job != 9, "invalid publication")
            tokens[job].append(token)
    check(provider is None and visits == sorted(visits) and set(visits) == set(range(1, 13))-{2},
          "overlapping or incomplete turns")
    check(set(tokens) == set(range(1, 13))-{9} and advances == Counter({k: len(v) for k,v in tokens.items()}),
          "physical token accounting")
    return {str(k): sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()
            for k, v in tokens.items()}


def measure(remote, mode, trial):
    trace, responses = trial["schedule"], trial["replies"]
    lines = (remote/(mode+".server.log")).read_text().splitlines()
    ids = calls(lines)
    rows = list(audit.events(lines))
    times = {seq: ns for seq, ns, *_ in rows}
    starts = {seq: len(batch) for seq, _, kind, _, batch in rows if kind == 3}
    ends = [seq for seq, _, kind, *_ in rows if kind == 4]
    grants = dict(trace["grants"])
    release_at = {key: pair[0] for key, pair in trace["releases"]}
    intervals = [(grants[k], release_at[k]) for k in grants]
    check(all(a < b and not any(a <= n <= b for n in [*starts, *ends]) for a,b in intervals),
          "cold overlap")
    check(max(n for n in starts if n < grants[9]) < max(n for n in ends if n < grants[9])
          and trace["resume"] == min(n for n in starts if n > release_at[9])
          and trace["resume"] < trace["turns"][9]["chunks"][0][0], "no immediate resumption")
    metrics = read(remote/(mode+".final.json"))["scheduler"]["executor"]
    check(metrics["decode_started"] == metrics["decode_returned"] == len(starts) == len(ends)
          and metrics["decode_batch_rows"] == sum(n for n in starts.values() if n > 1)
          and metrics["decode_single_calls"] == list(starts.values()).count(1)
          and metrics["mtp_accepted_tokens"] == sum(r["accepted"] for r in responses.values())
          and metrics["mtp_drafted_tokens"] == sum(r["drafted"] for r in responses.values())
          and (metrics["mtp_accepted_tokens"] > 0) == (mode == "mtp"), "executor counter drift")
    # Do not assign arbitrary peer names to simultaneous arrivals.
    check(len({ids[str(i)] for i in audit.PEERS}) == 1
          and len({responses[k]["output"] for k in driver.PEERS}) == 1, "peer identities ambiguous")
    return dict(records=len(rows), calls=metrics["prefill_returned"], cold=intervals,
                turns=[dict(job=t["job"], cached=t["cached"], chunks=[[n, pos, size, end[0], end[2]]
                            for (n, _, pos, size), end in zip(t["chunks"], t["ends"], strict=True)])
                       for t in trace["turns"]], decode=[[n, width] for n, width in starts.items()],
                suffix=trace["suffix_batches"], resume=trace["resume"], wide=trace["wide"],
                disconnect_ns=trace["cancelled"][1]-trace["disconnect"],
                release_to_decode_ns=times[trace["resume"]]-times[release_at[9]],
                ids=ids, text={k: v["output"] for k,v in responses.items()},
                generated=sum(v["generated"] for v in responses.values()),
                accepted=metrics["mtp_accepted_tokens"], drafted=metrics["mtp_drafted_tokens"],
                trace=trial["trace"], results=trial["results"])


def report(evidence):
    prior = previous.report(evidence)
    first, scope = evidence/FIRST, evidence/RUN
    failed, reason, old = retired_inventory(first, FIRST_PLAN, prior["window"])
    check(reason == "Phase failed: ar" and read(first/"remote/ar.server-exit.json") == {"exit": -25}
          and read(first/"remote/ar.result.json") == {}, "unaccounted first trial")
    plan, review, record = release(scope, PLAN, old)
    remote = scope/"remote"
    check(plan["reference_plan_sha256"] == FIRST_PLAN and plan["source_plan"] == previous.PLAN
          and all(plan[k] == failed[k] for k in ("model_assets", "boot_id", "driver_sha256",
              "review_sha256", "tokens_sha256", "ports", "storage", "cpu_limit_mc")), "scope changed")
    proof, images = read(scope/"proof.json"), read(scope/"images.json")
    observer = driver.observer((HERE/"seed_peers/c8-http.c").read_text())
    check(proof["server"] == images["sha256"] == plan["assets"]["server"]["sha256"]
          and sha(scope/"proof.json") == plan["build_receipt_sha256"]
          and proof["images"] == sha(scope/"images.json") == plan["isa_receipt_sha256"]
          and proof["source"] == plan["assets"]["server"]["identity"]["build_id"] == prior["build"]
          and proof["observer"] == sha256(observer.encode()).hexdigest()
          and proof["native"] == read(first/"proof.json")["native"]
          and sha(first/"server-compact.json") == failed["isa_receipt_sha256"]
          and images["images"] == [o["image"] for o in read(first/"server-compact.json")["objects"]]
          and len(images["images"]) == 47 and images["partial"] in (scope/"fresh-tail.err").read_text(),
          "different observation build")
    check(sha(Path(driver.__file__)) == sha(remote/"serve-staggered.py") == plan["driver_sha256"]
          and sha(Path(audit.__file__)) == sha(remote/"review.py") and read(remote/"tokens.json") == driver.fixture()
          and read(scope/"counts-san.json") == read(scope/"counts.json") == plan["qualification"]["counts"]
          and review == audit.review(remote, PLAN), "driver or review drift")
    trials = {mode: measure(remote, mode, review["trials"][mode]) for mode in ("ar","mtp")}
    check(all(trials["ar"][key] == trials["mtp"][key] for key in ("ids","text","generated")),
          "output divergence")
    return dict(build=prior["build"], server=proof["server"], reference=previous.PLAN,
                failed=old, window=record, counts=plan["qualification"]["counts"], trials=trials)


def table(data):
    lines = ["| HTTP Q2 C8 | Cold turns | Prefill calls | Decode starts during cold turns | Suffix batches | Eight-row batches | Disconnect to retirement (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("ar", "mtp"):
        t = data["trials"][mode]
        overlaps = sum(a < n < b for n,_ in t["decode"] for a,b in t["cold"])
        lines.append(f'| {mode.upper()} | {len(t["cold"])} | {t["calls"]} | {overlaps} | '
                     f'{len(t["suffix"])} | {t["wide"]} | {t["disconnect_ns"]/1e6:.2f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "HTTP C8 table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
