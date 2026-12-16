#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay matched six-plus-two HTTP timings separately from owner trace witnesses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import c1_bitmap_quality as quality
from c1_attention import release
from report import check, read, sha
import serving_controls as controls
from serving_controls import tails

RUN = "g01-scheduler-metrics-20261216-r1"
PLAN = "6e19124d5f7654cc99d29ac4a6ab8cc179b165cf47509a4c7437ecfb12aa2fb0"
CLIENTS = [f"peer-{i}" for i in range(6)] + ["cold-A", "cold-B"]
RATES = ("prefill_tps", "aggregate_decode_tps", "cohort_goodput_tps")
SCOPES = dict(prefill="prepared_phase_union", decode="completed_executor_calls")


def client(sample, mode):
    """Rebuild the caller's visible answer and gaps directly from the SSE frames."""
    cold = sample["case"] in CLIENTS[-2:]
    prompt, output, calls = (1916, 48, 4) if cold else (47, 96, 1)
    usage, clock = sample["usage"], sample["timings"]
    check(sample["status"] == 200 and usage["prompt_tokens"] == clock["prefill_tokens"] == prompt
          and usage["completion_tokens"] == clock["decode_tokens"] == output and clock["valid"]
          and clock["queue_timing_valid"] and clock["prefill_calls"] == calls and
          clock["cached_tokens"] == clock["ssd_cached_tokens"] == 0, "prompt, output or retention")
    check(clock["decode_mode"] == mode and 0 <= clock["mtp_accepted_tokens"] <= clock["mtp_drafted_tokens"]
          and (clock["mtp_drafted_tokens"] > 0) == (mode == "mtp"), "speculation counters")
    times, content, finishes = [], [], []
    previous = sample["start_ns"]
    for when, frame in sample["frames"]:
        check(previous <= when <= sample["end_ns"] and frame["id"] == sample["id"], "frame clock or ID")
        previous = when
        for choice in frame["choices"]:
            delta = choice["delta"]
            check(not delta.get("reasoning_content") and not delta.get("tool_calls"), "non-text frame")
            if delta.get("content"):
                times.append(when)
                content.append(delta["content"])
            if choice["finish_reason"]:
                finishes.append(choice["finish_reason"])
                check(frame["lie_timings"] == clock, "terminal metrics")
    check(finishes == ["length"] and sample["frames"][-1][1]["usage"] == usage and
          times and times == sample["sse_content_ns"] and times[0] == sample["first_ns"], "stream accounting")
    return sha256("".join(content).encode()).hexdigest()


def role_summary(rows):
    gaps = [(b-a)/1e6 for row in rows for a, b in zip(row["sse_content_ns"], row["sse_content_ns"][1:])]
    rates = [r["usage"]["completion_tokens"] * 1e9 / (r["end_ns"] - r["first_ns"]) for r in rows]
    return dict(ttft=tails([(r["first_ns"]-r["start_ns"])/1e6 for r in rows]),
                sse_inter_content_ms=tails(gaps),
                end_to_end_ms=tails([(r["end_ns"]-r["start_ns"])/1e6 for r in rows]),
                admission_queue_ms=tails([r["timings"]["queue_admission_ms"] for r in rows]),
                experienced_tg_tps=tails(rates),
                jain_fairness=sum(rates)**2/(len(rates)*sum(x*x for x in rates)))


def phase(trial, key, tokens):
    a, b = [trial[t]["throughput"][key] for t in ("initial", "final")]
    ns = b["duration_ns"] - a["duration_ns"]
    check(ns > 0 and b["tokens"]-a["tokens"] == tokens and a["scope"] == b["scope"] == SCOPES[key]
          and a["valid"] and b["valid"] and a["failed_calls"] == b["failed_calls"] == 0,
          "invalid phase "+key)
    return dict(tokens=tokens, duration_ns=ns, tps=tokens*1e9/ns, scope=SCOPES[key])


def trial_metrics(trial, policy, mode):
    rows = trial["completed"]
    check([r["case"] for r in rows] == CLIENTS and len({r["id"] for r in rows}) == 8,
          "cohort membership")
    check(trial["overflow"]["status"] == 429 and
          trial["overflow"]["body"]["error"]["code"] == "queue_full", "ninth request")
    occupancy = [trial[k]["active"]+trial[k]["queued"] for k in ("pre_cold", "a_admitted", "b_admitted")]
    check(occupancy == [6, 7, 8] and max(r["first_ns"] for r in rows[:6]) < rows[6]["start_ns"] <
          rows[7]["start_ns"], "missing staggered arrivals")
    before, after = [trial[t]["scheduler"] for t in ("initial", "final")]
    check(all(s["max_active"] == 8 and s["policy"] == policy and
              not any(s[k] for k in ("active", "queued", "failed", "cancelled", "output_validation_errors"))
              for s in (before, after)) and after["completed"]-before["completed"] == 8, "retirement")
    hashes = [client(r, mode) for r in rows]
    keys = ("decode_batches", "decode_single_calls", "decode_batch_rows", "mtp_drafted_tokens",
            "mtp_accepted_tokens", "prefill_started", "prefill_returned", "decode_started", "decode_returned")
    delta = {k: after["executor"][k]-before["executor"][k] for k in keys}
    check(delta["prefill_started"] == delta["prefill_returned"] == 14 and
          delta["decode_started"] == delta["decode_returned"] ==
          delta["decode_batches"] + delta["decode_single_calls"] and
          sum(r["timings"]["decode_calls"] for r in rows) ==
          delta["decode_batch_rows"] + delta["decode_single_calls"] and
          all(sum(r["timings"][k] for r in rows) == delta[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens")),
          "executor accounting")
    span = max(r["end_ns"] for r in rows)-min(r["start_ns"] for r in rows)
    checks = dict(prefill=phase(trial, "prefill", 4114), decode=phase(trial, "decode", 672),
                  cohort_goodput_tps=672*1e9/span, cohort_wall_ms=span/1e6,
                  peer=role_summary(rows[:6]), cold=role_summary(rows[6:]))
    return checks, dict(visible_sha256=hashes, counts=delta, wall_ns=span)


def statistics(samples):
    """A cohort's phase durations count shared calls once. Exclude only the first warm-up."""
    data = samples[1:]
    values = dict(prefill_tps=[s["prefill"]["tps"] for s in data],
                  aggregate_decode_tps=[s["decode"]["tps"] for s in data],
                  cohort_goodput_tps=[s["cohort_goodput_tps"] for s in data],
                  peer_sse_gap_p99_ms=[s["peer"]["sse_inter_content_ms"]["p99"] for s in data],
                  peer_sse_gap_max_ms=[s["peer"]["sse_inter_content_ms"]["max"] for s in data],
                  cold_ttft_p50_ms=[s["cold"]["ttft"]["p50"] for s in data])
    return dict(samples=samples, medians={k:median(v) for k,v in values.items()},
                ranges={k:[min(v), max(v)] for k,v in values.items()})


def cell(folder, step, reviewed, strong):
    name = step["name"]
    _, quant, mode, policy = name.split("-", 3)
    result = read(folder/(name+".result.json"))
    trials = result["trials"]
    check(not result["witness"] and result["mode"] == mode and result["policy"] == policy and
          [t["repetition"] for t in trials] == list(range(4)) and
          [t["warmup"] for t in trials] == [True, False, False, False], "wrong trial order")
    check(read(folder/(name+".server-identity.json")) in strong["owned_identities"] and
          read(folder/(name+".server-exit.json"))["returncode"] == 0, "server did not retire")
    command = read(folder/(name+"-command.json"))
    check(command["argv"] == step["argv"] and {k:v for k,v in command["env"].items()
          if k.startswith("LIE_")} == step["env"], "driver environment")
    status = read(folder/(name+"-exit.json"))
    check(status == strong["phases"][name] and status["actual_exit_code"] == 0 and not status["error"]
          and status["peak_cpu_mc"] <= 100000, "phase failure")
    samples, raw = zip(*(trial_metrics(t, policy, mode) for t in trials))
    check(statistics(list(samples)) == reviewed, "independent timing discrepancy "+name)
    return dict(**reviewed, raw=raw, peak_cpu_mc=status["peak_cpu_mc"],
                lowest_host_available=status["lowest_available_memory_bytes"])


def series(folder, plan, reviewed):
    steps = plan["work"][1:]
    strong = read(folder/"strong-closure.json")
    check(len(steps) == 12 and {w["name"] for w in steps} == set(reviewed["results"]) ==
          {f"metric-{q}-{m}-{p}" for q in ("q2","q4") for m in ("ar","mtp") for p in controls.POLICIES},
          "incomplete policy matrix")
    check(reviewed["measurements_per_arm"] == 3 and reviewed["warmups_per_arm"] == 1, "wrong sample count")
    return {s["name"]:cell(folder, s, reviewed["results"][s["name"]], strong) for s in steps}


def compare(prior, current):
    """Mark disjoint ranges for follow-up, including changes in either direction."""
    result = {}
    for key, base in prior["medians"].items():
        value = current["medians"][key]
        a, b = prior["ranges"][key], current["ranges"][key]
        relation = "below" if b[1] < a[0] else "above" if b[0] > a[1] else "overlap"
        result[key] = dict(before=base, now=value, before_range=a, now_range=b,
                           relation=relation, delta_pct=100*(value/base-1) if base else None)
    return result


def summarize(cell):
    """Retain the integer denominators and distribution samples without publishing prompts."""
    samples = []
    for row, raw in zip(cell["samples"], cell["raw"], strict=True):
        sample = dict(wall_ns=raw["wall_ns"], counts=raw["counts"],
                      pp_ns=row["prefill"]["duration_ns"], tg_ns=row["decode"]["duration_ns"])
        for role in ("peer", "cold"):
            sample[role] = row[role]
        samples.append(sample)
    return dict(samples=samples, peak_cpu_mc=cell["peak_cpu_mc"],
                lowest_host_available=cell["lowest_host_available"])


def verify_protocol(evidence, old, new):
    archive = evidence/controls.ARCHIVE/controls.METRICS
    root = evidence/RUN
    remote = root/"remote"
    parent = evidence/quality.SCOPE
    proof = evidence/quality.timing.BUILD/"proof.json"
    server = read(proof)["binaries"]["server"]
    check(new["label"] == RUN and not new["rehearsal"] and not new["future_grant"]
          and new["parent_plan"] == sha(parent/"plan.json") == quality.PLAN
          and new["reference_plan"] == controls.DIGESTS[controls.METRICS][0]
          and new["source"] == quality.timing.SOURCE and sha(proof) == new["build_proof_sha256"]
          and sha(root/"window.py") == new["runner_sha256"], "current build or plan drift")
    check(sha(remote/"review.stdout") == sha(root/"offline-review.json") and
          (remote/"review.py").read_text() == (archive/"review.py").read_text().replace(
              "with root.joinpath('serving-metrics-review.json').open('x') as out:", "if True:\n    out = sys.stdout"),
          "historical review changed")
    for key in ("tokens_sha256", "model_assets", "cpu_limit_mc", "ports", "time_limit_s"):
        check(old[key] == new[key], "protocol drift "+key)
    check(old["assets"]["driver"]["sha256"] == sha(remote/"serve-staggered.py") ==
          new["assets"]["driver"]["sha256"], "HTTP driver drift")
    check(server["sha256"] == new["assets"]["server"]["sha256"] and server["identity"] ==
          read(remote/"preflight-server.stdout") == new["assets"]["server"]["identity"] ==
          dict(old["assets"]["server"]["identity"], build_id=quality.timing.SOURCE), "server identity")
    check(new["work"] == json.loads(json.dumps(old["work"]).replace(controls.METRICS, RUN)),
          "driver order or command drift")
    for step in new["work"][1:]:
        args = step["name"] + ".argv.json"
        check(read(remote/args) == json.loads((archive/args).read_text().replace(controls.METRICS, RUN)),
              "server argument drift "+args)
    for folder in (archive, remote):
        scans = read(folder/"strong-closure.json")["scans"]
        check(len(scans) == 2 and all(not any(s["groups"].values()) and not s["kfd"] and
              not s["owned_pids"] and not s["listening_ports"] for s in scans), "retirement scans")


def report(evidence):
    archive = evidence/controls.ARCHIVE/controls.METRICS
    old, graded, n = controls.reference(archive)
    prior = series(archive, old, graded)
    root = evidence/RUN
    new, reviewed, window = release(root, PLAN, read(evidence/quality.SCOPE/"post-release.json"))
    verify_protocol(evidence, old, new)
    current = series(root/"remote", new, reviewed)
    comparisons, changed = {}, []
    for name in sorted(prior):
        before, now = prior[name], current[name]
        for rep, (a, b) in enumerate(zip(before["raw"], now["raw"], strict=True)):
            for case, x, y in zip(CLIENTS, a["visible_sha256"], b["visible_sha256"], strict=True):
                if x != y:
                    changed.append([name, rep, case])
        comparisons[name] = dict(metrics=compare(before, now), before=summarize(before), now=summarize(now))
    def identity(plan):
        item = plan["assets"]["server"]
        return dict(build=item["identity"]["build_id"], sha256=item["sha256"])
    return dict(window=window, reference=dict(hashes=n, digests=controls.DIGESTS[controls.METRICS]),
                historical_traces=controls.trace_report(evidence), before=identity(old), now=identity(new),
                driver_sha256=new["assets"]["driver"]["sha256"], client_order=CLIENTS,
                pp_tokens=4114, tg_tokens=672, scopes=SCOPES, warmup_index=0,
                visible_answers_compared=len(current)*4*len(CLIENTS), changed_visible=changed,
                cases=comparisons)


def rows(data):
    for quant in ("q2", "q4"):
        for mode in ("ar", "mtp"):
            for policy in controls.POLICIES:
                cell = data["cases"][f"metric-{quant}-{mode}-{policy}"]["metrics"]
                values = [quant.upper(), mode.upper(), policy]
                for key in (*RATES, "cold_ttft_p50_ms", "peer_sse_gap_p99_ms"):
                    metric = cell[key]
                    values.append(f"{metric['before']:.2f} / {metric['now']:.2f}")
                yield values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    lines = ["| " + " | ".join(row) + " |" for row in rows(data)]
    if args.check_table:
        document = args.check_table.read_text().splitlines()
        for line in lines:
            check(document.count(line) == 1, "stale or duplicate row "+line)
    print("\n".join(lines) if args.table else json.dumps(data, sort_keys=True, allow_nan=False, indent=1))
