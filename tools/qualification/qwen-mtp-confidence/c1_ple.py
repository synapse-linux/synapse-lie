#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the eight instrumented C1 requests with lossless row and owner records."""
import argparse
import json
from pathlib import Path
import runpy
from statistics import median

from c1_attention import release, workload
from c1_intervals import c1_calls
from c1_order import REVERSE
from report import check, read, sha

PLAN = "8682baf4f305aaebc2e1051a9461412a919e3b13088ce91bf9be5d1ff5ab297d"
COLD = "79118a2de2c14618bd28eb31ffcaabac945228a47e749ba0b565ca303ea6abb1"
HERE = Path(__file__).resolve().parent
read_frames = runpy.run_path(str(HERE.parent / "row_residency_records.py"))["read_frames"]


def stage_times(lines, path, bound, pp_ns):
    """Charge only the part of reader service still exposed when the owner asks for the rows."""
    def rows(key):
        return [json.loads(line) for line in lines if line.startswith('{"'+key+'":true,')]

    binding, = rows("row_residency_bind")
    end, = rows("row_residency_close")
    check(binding["valid"] and binding["file_owned_by_process_user"] and not binding["payload_touched"]
          and binding["page_bytes"] == 4096 and end["valid"] and end["frames"] == 1
          and 0 < binding["offset"] < binding["offset"] + binding["bytes"] <= bound, "binding")
    frame, = read_frames(path, offset=binding["offset"], table_bytes=binding["bytes"])
    marks, = rows("row_residency_probe")
    stages = rows("ple_dependency_probe")
    submit, = (r for r in stages if r["event"] == "submit_prefetch")
    done, = (r for r in stages if r["event"].startswith("stage_finish_") and r["rows"] >= 512)
    for k in ("instance", "generation", "slot", "rows"):
        check(submit[k] == frame[k] == done[k], "different reader ticket")
    check(frame["rows"] == 32768 and marks["valid"] and marks["errors_or_EOF"] == 0
          and frame["reads"]["calls"] == marks["records"] > 0
          and frame["reads"]["returned_bytes"] == marks["records"] * 320, "truncated reads")
    check(all(r["clock_valid"] and r["status"] == r["io_status"] == 0 for r in (submit, done))
          and done["submitted_ns"] == frame["submitted_ns"] <= done["start_ns"] <= done["end_ns"]
          and done["ready_ns"] == frame["ready_ns"] <= done["end_ns"], "wrong stage times")
    groups = {k: v["calls"] for k, v in frame["by_residency"].items()}
    check(groups == {k: marks[k+"_before"] for k in ("resident", "partial", "absent")}, "page masks")
    blocked = max(0, done["ready_ns"] - done["start_ns"])
    tail = done["end_ns"] - max(done["start_ns"], done["ready_ns"])
    check(0 <= blocked + tail <= pp_ns, "unbounded stage")
    return dict(blocked_ns=blocked, tail_ns=tail, other_prefill_ns=pp_ns-blocked-tail,
                service_ns=frame["service_ns"], pages_before=groups,
                read_calls=marks["records"], read_union_ns=frame["read_interval_union_ns"])


def cold_pairs(root, plan):
    """Cold backing changed on the older integrated build. Do not mix it into the new gates."""
    archive = root.parents[2] / "g01-halo-serving/evidence/g01-halo-q4-short-mtp-ple-cold-20261212-r1"
    pre, review, record = release(archive, COLD)
    check(pre["tokens_sha256"] == plan["tokens_sha256"] and pre["model_assets"] == plan["model_assets"]
          and pre["reference_output_ids"] == plan["archived_outputs"]["q4"]
          and pre["assets"]["observer"]["identity"]["build_id"] == plan["assets"]["bench"]["identity"]["build_id"],
          "wrong historical comparison")
    pairs = []
    for pair in ("a", "b"):
        times = []
        for prefix in ("probe-", "cold-"):
            name = prefix + pair
            job = workload(archive / "remote", name, read(archive / "remote/tokens.json"), 128)
            ref = review["runs"][name]
            check(job["checkpoint_decode_ns"] == ref["decode_ns"]
                  and job["checkpoint_prefill_ns"] == ref["prefill_ns"]
                  and job["output_ids"] == pre["reference_output_ids"]
                  and [job[key] for key in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
                  == plan["speculation"]["q4"], "historical drift")
            times.append(ref["decode_ns"])
        a, b = times
        pairs.append(dict(original_ns=a, cold_ns=b, extra_ns=b-a, tg_pct=100*(a/b-1)))
    return dict(archive=record, pairs=pairs)


def observed(root):
    check(__debug__, "enable validation in the residency decoder")
    prior = root.with_name("g01-unified-c1-softmax-order-20261212-r1")
    build = root.with_name("g01-unified-c1-softmax-observer-build-20261212-r1")
    parent, prior_review, predecessor = release(prior, REVERSE)
    p, review, record = release(root, PLAN, predecessor)
    remote = root / "remote"
    token_ids = read(remote / "tokens.json")
    proof = read(build / "build-proof.json")
    meta = proof["observed"]
    check(sha(build / "build-proof.json") == p["observer_proof_sha256"]
          and meta["base_sha256"] == parent["assets"]["bench"]["sha256"]
          and meta["observed_sha256"] == p["assets"]["bench"]["sha256"]
          and meta["identity"] == parent["assets"]["bench"]["identity"]
          and p["reference_plan_sha256"] == REVERSE and p["tokens_sha256"] == parent["tokens_sha256"]
          and p["model_assets"] == parent["model_assets"] and p["archived_outputs"] == parent["archived_outputs"],
          "observer mismatch")
    for src in (build / "row-dependency-probe.c", HERE.parent / "row-residency-probe.c",
                HERE / "seed_peers/intervals.c"):
        check(sha(src) == proof["observer_source_sha256"][src.name], "source mismatch")
    runs = {}
    for step in p["work"]:
        name = step["name"]
        if name.startswith("preflight"):
            continue
        _, model, arm, pair = name.split("-")
        base_name = name.replace("probe-", "timing-")
        base, = (s for s in parent["work"] if s["name"] == base_name)
        path = str(Path(p["assets"]["bench"]["path"]).with_name(name+".residency"))
        check(step["env"] == {**base["env"], "G01_COHORT_POLICY": "inherited", "LIE_DIAG_ROW_SERVICE_EVENTS": path}
              and step["argv"] == [x.replace(prior.name, root.name).replace(base_name, name)
                                   for x in base["argv"]] + ["--diagnostics"], "observer arguments")
        job = workload(remote, name, token_ids, 128)
        spec = [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
        ref = prior_review["workloads"][model]["arms"][arm]
        check(job["output_ids"] == p["archived_outputs"][model] and spec == p["speculation"][model]
              == ref["speculation"][ord(pair)-ord("a")], "MTP drift")
        lines = (remote / (name+".stderr")).read_text().splitlines()
        calls = c1_calls(lines, job)
        pp = job["checkpoint_prefill_ns"]
        marks = stage_times(lines, remote / (name+".residency"), p["model_assets"]["qwen_"+model]["stat"]["bytes"], pp)
        witness = review["runs"][name]
        check(witness["calls"] == calls and all(witness[k] == marks[k] for k in
              ("blocked_ns", "tail_ns", "other_prefill_ns")), "interval discrepancy")
        durations = calls["decode_call_ns"]
        runs[name] = dict(**marks, pp_ns=pp, decode_ns=job["checkpoint_decode_ns"],
                          dispatches=len(durations), median_call_ns=median(durations), max_call_ns=max(durations),
                          decode_service_ns=calls["decode_service_ns"], outside_ns=calls["outside_decode_service_ns"],
                          small_stages=calls["small_stages"],
                          small_wait_ns=calls["small_wait_ns"] if calls["small_stages"] else None,
                          small_inside_decode=calls["small_inside_decode"], matched_ids=128)
    check(len(runs) == 8 and review["exact_ids"] == len(runs)*128 and review["diagnostic_only"], "missing call")
    return dict(window=record, earlier_cold_q4=cold_pairs(root, p),
                device_sha256=meta["hip_fatbin_sha256"],
                observed_sha256=meta["observed_sha256"], acquisition_order=list(runs),
                diagnostic_only=True, runs=runs)


def rows(data):
    for name in data["acquisition_order"]:
        r = data["runs"][name]
        yield (f'| {name[6:]} | {r["pages_before"]["absent"]:,} | {r["pp_ns"]/1e6:.2f} | '
               f'{r["blocked_ns"]/1e6:.2f} | {r["decode_ns"]/1e6:.2f} | '
               f'{r["max_call_ns"]/1e6:.2f} | {r["outside_ns"]/1e6:.2f} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = observed(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
