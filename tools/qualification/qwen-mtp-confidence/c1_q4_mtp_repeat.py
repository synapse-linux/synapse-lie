#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the first and three repeated Q4 MTP requests within each release-capacity process."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_bitmap_auto as build
import c1_q4_mtp_quad as first
from c1_attention import closed_inventory, release
from report import check, read, sha

RUN = "g01-q4-mtp-quad-repeat-20261217-r1"
PLAN = "410dfa5c55715b5107a510d633d8ff8b8e8421062e117ff7c9b5ebbf4e2541f5"
HISTORY = "d5e896c90de2cb811dbc01de9d7d5a2c2d384b24cc0f08ff7fe1885bf45874ab"
COUNTERS = ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")
ARMS = ("control", "quad")
MS = 1_000_000


def environment(step, observed):
    fixed = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
    check(not fixed.keys() & step["env"].keys() and observed == {**fixed, **step["env"]},
          "unexpected environment")


def diagnostic(root, previous):
    """Keep the original review failure and prove the exact offline correction."""
    plan, error, record = closed_inventory(root, PLAN, previous)
    remote = root / "remote"
    bad = "assert {k for k in cmd['env'] if k.startswith('LIE_')}==set(step['env'])"
    good = "assert cmd['env']==dict(PATH='/usr/bin:/bin',LANG='C',LC_ALL='C',LD_LIBRARY_PATH='/opt/rocm/lib',**step['env'])"
    source = (remote/"review.py").read_text()
    trace = (remote/"review.stderr").read_text()
    fixed = root/"review-fixed.py"
    check(error == "Independent review failed" and not (remote/"review.stdout").read_bytes()
          and read(remote/"review-exit.json")["actual_exit_code"] == 1
          and bad in trace and trace.rstrip().endswith("AssertionError")
          and source.count(bad) == 1 and fixed.read_text() == source.replace(bad, good)
          and sha(fixed) == "a08a7a35a7038a4f2b29753ed069981465c864e76783b87bd50f903232289cfc",
          "unexpected review failure or changed offline correction")
    for step in plan["work"]:
        environment(step, read(remote/(step["name"]+"-command.json"))["env"])
    check((root/"offline-fixed.exit").read_text().strip() == "0" and
          sha(root/"offline-fixed.log") == "d0f9bd320bc429efd876dd4e536c0fddc31de0f7716263fbbb3d2097955ec779",
          "missing corrected review")
    record.update(failure=error, review_exit=1, review_sha256=plan["review_sha256"],
                  offline_review_sha256=sha(fixed), offline_review_exit=0)
    return plan, read(root/"offline-fixed.log"), record


def read_bounds(samples, final, start_size, end_size, duration_ns, earliest_ns):
    """Bound /proc read_bytes during submission through TURN_END.

    The byte counter precedes the output-size observation in each poll.
    Two bounds on an entire job need no synchronization between machines.
    """
    check(0 < start_size < end_size and duration_ns > 0, "job boundaries")
    before = [i for i, s in enumerate(samples) if s[1] < start_size]
    after = [i for i, s in enumerate(samples) if s[1] >= end_size]
    # The last counter before publication of the previous sample precedes
    # submission. After publication of the job we need *another* counter.
    left = samples[before[-1]][2] if before else 0
    right = (samples[after[0]+1][2] if after and after[0]+1 < len(samples)
             else final[2] if final else None)
    upper = None if right is None else right - left
    lower = 0
    if after:
        # The next job can only start after the previous sample was emitted.
        # Its end precedes publication of its job record. Enclose full poll
        # brackets within the intersection of all possible job intervals.
        if before and before[-1] > 0:
            earliest_ns = max(earliest_ns, samples[before[-1]-1][0] * MS)
        latest_end = (samples[after[0]][0]+1)*MS
        check(latest_end >= earliest_ns + duration_ns, "impossible job duration")
        enclosed = [curr[2] for prev, curr in zip(samples, samples[1:])
                    if prev[0]*MS >= latest_end-duration_ns
                    and (curr[0]+1)*MS <= earliest_ns+duration_ns]
        if len(enclosed) >= 2:
            lower = enclosed[-1]-enclosed[0]
    check(upper is None or 0 <= lower <= upper, "inconsistent I/O bounds")
    return [lower, upper]


def after_first_token(samples, size, earliest, latest, job):
    """Keep polls wholly inside first observed token through TURN_END."""
    check(0 < job["first_token_ns"] <= job["total_ns"], "invalid first token clock")
    # Emitting 'input' after completion and the supervisor's exit timer
    # independently bound TURN_END from above. Load time bounds it below.
    end = min([latest] + [(s[0]+1)*MS for s in samples if s[1] >= size])
    start = end - job["total_ns"]
    check(start >= earliest, "inconsistent first token interval")
    inside = [curr for prev, curr in zip(samples, samples[1:])
              if prev[0]*MS >= start + job["first_token_ns"]
              and (curr[0]+1)*MS <= earliest + job["total_ns"]]
    if len(inside) < 2:
        return None
    check(all(type(s[4]) is int and 0 <= s[4] <= 100 and type(s[5]) is int and s[5] > 0
              for s in inside), "invalid GPU sample")
    return dict(polls=len(inside), busy_pct=median(s[4] for s in inside),
                freq1_hz=median(s[5] for s in inside), read_bytes=inside[-1][2]-inside[0][2],
                after_token_ns=job["total_ns"]-job["first_token_ns"])


def first_window(remote, name):
    log = (remote / (name+".jsonl")).read_bytes().splitlines(keepends=True)
    _, ready, inputs, job = map(json.loads, log[:4])
    status = read(remote/(name+"-exit.json"))
    check([ready["event"], inputs["event"], job["event"]] == ["core_ready", "input", "job"],
          "first job events")
    polls = status["io_samples"]
    first.read_interval(polls, len(log[0])+len(log[1]))
    upper = round(status["seconds"]*1e9) + 100_000 - status["resident_before"]["elapsed_ns"]
    return after_first_token(polls, sum(map(len, log[:3])), ready["load_to_ready_ns"], upper, job)


def validate_job(job, sample, rep, ids):
    check(job["rep"] == sample["rep"] == rep and job["user"] == 0 and sample["users"] == 1
          and job["warmup"] == sample["warmup"] == int(rep == 0), "repetition")
    check(job["output_ids"] == ids and job["output_tokens"] == sample["output_tokens"] == len(ids) == 128
          and job["finish"] == "length" and [job[key] for key in COUNTERS] == [77, 57, 71],
          "changed output or speculation")
    check(job["prefill_tokens"] == job["prompt_tokens"] == job["prefill_chunk"] == 2048
          and job["prefill_calls"] == 1 and job["prefill_scope"] == "prepared_phase_elapsed"
          and 0 < job["prefill_ns"] <= job["total_ns"] and 0 < job["decode_ns"] <= job["total_ns"],
          "wrong phase")
    check(all(job[key] == 0 for key in ("cached_tokens", "live_cached_tokens", "ssd_cached_tokens",
          "checkpoint_restore_ns", "checkpoint_capture_ns", "checkpoint_replayed_tokens",
          "checkpoint_replay_calls", "cache_restore_ns", "cache_capture_ns",
          "checkpoint_decode_ns", "checkpoint_prefill_ns")) and
          all(sample[key] == 0 for key in ("cache_hits", "cache_captures", "ssd_hits", "ssd_writes")),
          "prefix reuse or checkpoint")
    service = sample["decode_service"]
    check(service["scope"] == "completed_executor_calls" and service["calls"] == 71
          and service["tokens"] == 128 and service["duration_ns"] == job["decode_ns"], "decode ledger")
    dispatch = sample["prefill_attention_dispatch"]
    check(dispatch["exact"] and dispatch["confirmed_batches"] == 1
          and dispatch["confirmed"]["scalar_dense"] == 12, "first block dispatch")


def observe(remote, name, tokens, ids):
    log = (remote / (name+".jsonl")).read_bytes().splitlines(keepends=True)
    records = list(map(json.loads, log))
    check([r["event"] for r in records] == ["identity", "core_ready", "input"] +
          ["job", "sample"]*4 + ["kernel_dispatch", "complete"] and records[-1]["exit_code"] == 0,
          "unexpected lifecycle")
    identity = dict(suite="core", mode="mtp", build_id=build.SOURCE, users=1, context_capacity=262273,
                    rope_scaling="yarn2", warmups=1, repetitions=3, synthetic=False, prefill_chunk=2048,
                    live_session_cache=False, cache_policy="off", prefix_cache_bytes=0, ssd_quota_bytes=0)
    check(all(records[0][key] == value for key, value in identity.items()) and
          records[2]["physical_ids"] == tokens and len(tokens) == 2048, "wrong protocol")
    status = read(remote / (name+"-exit.json"))
    samples, final = status["io_samples"], status["final_io"]
    first.read_interval(samples, sum(map(len, log[:2])))
    if final:
        check(final[1] == sum(map(len, log)) and final[0] >= samples[-1][0] and
              final[2] >= samples[-1][2], "final I/O counter")
    jobs, previous = [], {}
    for rep in range(4):
        pos = 3 + rep*2
        job, sample = records[pos:pos+2]
        validate_job(job, sample, rep, ids)
        before = sum(map(len, log[:pos if rep else 2]))
        end = sum(map(len, log[:pos+1]))
        io = read_bounds(samples, final, before, end, job["total_ns"], records[1]["load_to_ready_ns"])
        current = sample["preparation"]
        check(current["available"] and current["timing_valid"] and
              current["consumed"] == current["submitted"] == current["bound"] == rep+1 and
              current["io_failures"] == current["discarded"] == current["io_outstanding"] == 0,
              "preparation accounting")
        delta = {key: current[key]-previous.get(key, 0)
                 for key in ("observed_wait_ns", "read_calls", "read_bytes", "cache_hits")}
        check(min(delta.values()) >= 0, "regressing PLE counters")
        jobs.append(dict(pp_ns=job["prefill_ns"], tg_ns=job["decode_ns"], total_ns=job["total_ns"],
                         tg_service_ns=sample["decode_service"]["duration_ns"],
                         read_bounds_bytes=io, preparation=delta))
        previous = current
    return jobs


def group(runs, reps, gate):
    def scores(arm, trial, key, tokens):
        return median(tokens*1e9/runs[arm+"-"+trial][index][key] for index in reps)
    fields = {}
    for key, tokens in (("pp", 2048), ("tg", 128)):
        series = {arm: [scores(arm, trial, key+"_ns", tokens) for trial in "abcd"] for arm in ARMS}
        pairs = [100*(b/a-1) for a,b in zip(series["control"], series["quad"], strict=True)]
        fields[key] = dict(by_process=series, pairs_pct=pairs, median_pct=median(pairs))
    pp = fields["pp"]
    fields["passes"] = (pp["median_pct"] >= gate["median_pp_gain_pct"] and
                        sum(x > 0 for x in pp["pairs_pct"]) >= gate["improving_pairs"] and
                        min(fields["tg"]["pairs_pct"]) >= -gate["max_tg_loss_pct"])
    return fields


def report(evidence):
    root, parent, source = evidence/RUN, evidence/first.RUN, evidence/build.RUN/"remote"
    remote = root/"remote"
    previous, _, prior = release(parent, first.PLAN, first.PREVIOUS)
    plan, review, record = diagnostic(root, {key:prior[key] for key in ("strong_sha256","release_sha256")})
    check(plan["historical_plan_sha256"] == HISTORY and plan["reference_plan_sha256"] == first.PLAN
          and plan["source_plan"] == sha(source/"plan.json") == build.PLAN
          and plan["model_assets"] == previous["model_assets"]
          and plan["storage"] == previous["storage"] and not plan["rehearsal"]
          and plan["label"] == RUN and plan["cpu_limit_mc"] == 100000
          and plan["runner_sha256"] == sha(root/"window.py")
          and plan["submit_sha256"] == sha(root/"submit.py")
          and review["plan_sha256"] == PLAN, "unmatched reference")
    identity = read(remote/"preflight-bench.stdout")
    asset = plan["assets"]["bench"]
    check(identity == asset["identity"] == previous["assets"]["bench"]["identity"]
          and identity["build_id"] == build.SOURCE and
          plan["tokens_sha256"] == previous["tokens_sha256"], "changed build or input")
    snap = read(remote/"admission.json")["storage"]
    first.capacity(plan["retention"], snap, stage_mib=72, scratch_mib=0)
    disk = first.storage(root, source, plan, snap, stage_mib=72, scratch_mib=0)
    steps = plan["work"]
    check(len(steps) == 9 and steps[0]["name"] == "preflight-bench", "wrong request count")
    tokens = read(remote/"tokens.json")
    ids = previous["archived_outputs"]["q4"]
    runs, telemetry = {}, {}
    path = Path(asset["path"])
    for step, control in zip(steps[1:],previous["work"][1:9],strict=True):
        name = step["name"]
        env = dict(control["env"])
        check(env.pop("LIE_BENCH_FORCE_SNAPSHOT") == "1" and env == step["env"]
              and name == control["name"], "changed arm or environment")
        check(step["argv"] == [str(path), "--suite", "core", "--model", plan["model_assets"]["qwen_q4"]["path"],
              "--tokens-file", str(path.with_name("tokens.json")), "--context", "262273", "--rope-scaling", "yarn2",
              "--prefill-chunk", "2048", "--tg", "128", "--users", "1", "--warmups", "1", "--repetitions", "3",
              "--ignore-eos", "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0", "--output",
              str(path.with_name(name+".jsonl")), "--mtp"], "unexpected command")
        log = (remote/(name+".stderr")).read_text().splitlines()
        check([line for line in log if line.startswith("LIE_QWEN_ROW_STORAGE ")] == [
              "LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 "
              "scratch_bytes=0 reader_status=0 close_status=0"], "changed backing")
        key = name.removeprefix("timing-q4-mtp-")
        jobs = observe(remote, name, tokens, ids)
        telemetry[key] = {case:first_window(path, name)
                          for case,path in (("walk", parent/"remote"), ("core", remote))}
        check([dict(pp=2048e9/j["pp_ns"], tg=128e9/j["tg_ns"]) for j in jobs] == review["runs"][key],
              "unmatched rate")
        runs[key] = jobs
    check(review["order"] == "BAABABBA" and review["exact_ids"] == 4096 and review["diagnostic_only"],
          "wrong review scope")
    gate = plan["qualification"]
    groups = {"first":group(runs, [0], gate), "repeat":group(runs, [1,2,3], gate)}
    for section, result in groups.items():
        local = review["sections"][section]
        check(result["passes"] == local["passes"] and
              all(local[k+"_pairs_percent"] == result[k]["pairs_pct"] for k in ("pp","tg")), "paired comparison")
    check(all(value["passes"] for value in groups.values()) == review["qualified"], "joint decision")
    phases = read(remote/"strong-closure.json")["phases"]
    peak = max(v["peak_cpu_mc"] for v in phases.values())
    check(peak <= plan["cpu_limit_mc"] and
          all(v.get("sampled_profiler_bytes", 0) == 0 and
              v.get("sampled_inventory_bytes", 0) <= snap["remaining_bytes"] for v in phases.values()),
          "temperature or stage budget")
    return dict(window=record, build=build.SOURCE, executable=asset["sha256"], peak_cpu_mc=peak, storage=disk,
                qualification=gate, diagnostic_only=True, passes=review["qualified"], exact_ids=4096,
                groups=groups, runs=runs, first_job_telemetry=telemetry)


def table(data):
    lines = ["| Requests | Arm | Median PP | PP range | Median TG | TG range |",
             "|---|---|---:|---:|---:|---:|"]
    for phase, result in data["groups"].items():
        for arm in ARMS:
            pp,tg = (result[k]["by_process"][arm] for k in ("pp","tg"))
            lines.append(f"| {phase} | {arm} | {median(pp):.2f} | {min(pp):.2f}–{max(pp):.2f} | "
                         f"{median(tg):.3f} | {min(tg):.3f}–{max(tg):.3f} |")
    lines += ["", "| Requests | Metric | Pair a | Pair b | Pair c | Pair d | Median |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for phase, result in data["groups"].items():
        for metric in ("pp","tg"):
            values = result[metric]["pairs_pct"]
            rates = " | ".join(f"{p:+.2f}%" for p in [*values,median(values)])
            lines.append(f"| {phase} | {metric.upper()} | {rates} |")
    lines += ["", "| Test | Trial | Time after first token (ms) | GPU busy (%) | freq1 (MHz) | Sampled reads (MiB) |",
              "|---|---|---:|---:|---:|---:|"]
    for mode in ("walk", "core"):
        for key, cases in data["first_job_telemetry"].items():
            obs = cases[mode]
            check(obs is not None, "missing post-token observation")
            lines.append(f"| {mode} | {key} | {obs['after_token_ns']/MS:.1f} | {obs['busy_pct']:.1f} | "
                         f"{obs['freq1_hz']/1e6:.1f} | {obs['read_bytes']/(1 << 20):.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    lines = table(data)
    if args.check_table:
        check(args.check_table.read_text().count(lines) == 1, "missing or repeated Q4 MTP repeat tables")
    print(lines if args.table else json.dumps(data, indent=2))
