#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile eight physical prompts and answers across direct C1, grouped C1 and C8."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from c8_http_turns_review import events
from spark_q4_slots import dispatch, prefill_intervals
from spark_q4_short import server_options
from spark_release import digest, release, require
from spark_short_cases import fixture, score, wire

DRIVER_SHA256 = "6113ee0c5f99fb32ddc40f7f542cf976a0658aceece2a6f73088bc2ee01cf78f"


def physical_ids(lines, jobs):
    """Match by full input. Concurrent HTTP requests can be admitted in any order."""
    seen, emitted = {}, defaultdict(list)
    inputs = []
    calls = []
    for line in lines:
        if line.startswith("G01_INPUT "):
            size, *tokens = map(int, line.split()[1:])
            require(size == len(tokens) and min(tokens) >= 0, "input count")
            inputs.append(tokens)
        elif line.startswith("G01_HTTP id "):
            job, token = map(int, line.split()[2:])
            require(token >= 0, "negative publication")
            emitted[job].append(token)
        elif line.startswith("G01_HTTP begin "):
            calls.append(int(line.split()[2]))
        elif line.startswith("G01_HTTP end "):
            require(line.split()[2:] == ["0"], "provider status")
            calls.append(-1)
    require(calls == [n for ids in inputs for n in (len(ids), -1)], "provider call boundaries")
    for (job, start, size), ids in zip(jobs, inputs, strict=True):
        require(len(ids) == start+size and ids[:start] == seen.get(job, []), "physical prefix")
        seen[job] = ids
    require(set(seen) == set(emitted) == set(range(1, 9)), "stream set")
    key = lambda tokens: digest(json.dumps(tokens).encode())
    identities = {job: key(ids) for job, ids in seen.items()}
    require(len(set(identities.values())) == 8, "duplicate prompt")
    by_prompt = {identities[job]: dict(input_tokens=len(ids), output_tokens=len(emitted[job]),
                                       output_sha256=key(emitted[job])) for job, ids in seen.items()}
    return identities, by_prompt


def timeline(trace, width):
    active, done = set(), set()
    cold = batch = chunk = None
    peak = 0
    grants, jobs = [], []
    batches, advances = Counter(), Counter()
    for _, _, kind, status, rows in trace:
        job, pos, size, _ = rows[0]
        require(not status and all(not row[3] for row in rows), "request failure")
        require(len(rows) == 1 or kind in (3, 4), "non-decode batch")
        if kind == 0:
            require(job not in active and job not in done, "duplicate admission")
            active.add(job)
            peak = max(peak, len(active))
            continue
        require(all(row[0] in active for row in rows), "unknown job")
        if kind == 12:
            require(cold is batch is None and not pos, "overlapping cold grant")
            cold = job
            grants.append(job)
        elif kind == 1:
            require(job == cold and chunk is None and
                    ((pos == 0 and size == 2048) or (pos == 2048 and 512 <= size < 1024)),
                    "wrong prefill turn or geometry")
            jobs.append((job, pos, size))
            chunk = (job, pos+size, size)
        elif kind == 2:
            require(chunk == (job, pos, size), "unpaired prefill")
            chunk = None
        elif kind == 13:
            require(job == cold and chunk is None and jobs[-1][0:2] == (job, 2048)
                    and pos == sum(jobs[-1][1:]), "early release")
            cold = None
        elif kind == 3:
            require(batch is cold is None and all(row[0] in grants for row in rows),
                    "unsafe decode")
            batch = [row[0] for row in rows]
            batches[len(rows)] += 1
        elif kind == 4:
            require(batch == [row[0] for row in rows] and cold is None, "unpaired decode")
            advances.update({row[0]: row[2] for row in rows})
            batch = None
        elif kind == 11:
            require(job != cold and job not in (batch or []), "early retirement")
            active.remove(job)
            done.add(job)
        else:
            require(kind not in (7, 8, 9, 10, 14), "unexpected cache activity")
    require(grants == list(range(1, 9)) and not active and peak == width
            and done == set(grants) and cold is batch is chunk is None
            and [j for j, _, _ in jobs] == [j for j in grants for _ in range(2)]
            and max(batches) == width, "incomplete cohort or interleaved turns")
    return jobs, batches, advances


def resumption(trace):
    """Check fairness in this specific cohort where every released row still has credit."""
    widths = []
    waiting = False
    for _, _, kind, _, rows in trace:
        if kind == 12:
            require(not waiting, "next cold turn started before eligible peers resumed")
        elif kind == 13:
            waiting = True
        elif kind == 3 and waiting:
            widths.append(len(rows))
            require({r[0] for r in rows} == set(range(1, len(widths)+1)), "missed eligible peer")
            waiting = False
    require(widths == list(range(1, 9)), "missing batch after cold turn")
    return widths


def trial(case, plan, files, reference):
    width = 8 if case == "c8" else 1
    def read(name):
        return json.loads(files[case+"."+name+".json"])
    opts = json.loads(files[case+"-overrides.json"])
    require(opts == ({"LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL": "0"} if case == "direct" else {}),
            "diagnostic override")
    argv = server_options(read("argv"))
    for name, value in (("--max-active", str(width)), ("--context", "16384"), ("--prefill-chunk", "2048"),
                        ("--max-output-tokens", "128"), ("--kv-cache-ram-mb", "0"),
                        ("--kv-live-session-cache", "off"), ("--thinking", "off"), ("--temperature", "0"),
                        ("--model", str(Path(plan["model_root"])/"Qwen3.8-Flash-Next-Q4.gguf"))):
        require(argv.count(name) == 1 and argv[argv.index(name)+1] == value, name)
    require("--scheduler" not in argv and "--mtp" not in argv and read("server-exit") == {"exit": 0}
            and json.loads(files[case+"-exit.json"])["exit"] == 0, "server status")
    lines = files[case+".server.log"].splitlines()
    trace = list(events(lines))
    jobs, widths, advances = timeline(trace, width)
    host = dispatch(lines, 1024 if case == "direct" else 512)
    require(host["completed_prefill_chunks"] == Counter(n for _, _, n in jobs)
            and width in host["decode_host_calls_by_rows"], "dispatch coverage")
    keys, streams = physical_ids(lines, jobs)
    require(all(streams[key]["output_tokens"] == advances[job] for job, key in keys.items()),
            "generated IDs and decode counters disagree")
    tail_ms = {keys[row["job"]]: row["elapsed_ms"] for row in prefill_intervals(lines)
               if row["position"] == 2048}
    require(tail_ms.keys() == streams.keys() and min(tail_ms.values()) > 0, "missing owner intervals")
    final = read("final")
    state = final["scheduler"]
    executor = state["executor"]
    require(final["backend"]["build_id"] == plan["commit"] and not final["backend"]["mtp"]
            and not final["cache"]["hits"] and state["max_active"] == width
            and state["policy"] == "cold-exclusive" and state["completed"] == 8
            and not any(state[k] for k in ("active", "queued", "failed", "cancelled",
                                           "output_validation_errors", "output_blocked"))
            and executor["decode_started"] == executor["decode_returned"] == sum(widths.values())
            and executor["prefill_started"] == executor["prefill_returned"] == len(jobs)
            and state["generated_tokens"] == sum(advances.values()), "executor totals or drain")
    inputs = fixture()
    by_name = {name: keys[i] for i, name in enumerate(inputs, 1)} if width == 1 else reference
    replies = read("result")
    require(inputs.keys() == replies.keys() and set(by_name.values()) == set(streams), "input set")
    outcomes = {}
    for name, prompt in inputs.items():
        key = by_name[name]
        reply = replies[name]
        body = reply["body"]
        usage = body["usage"]
        require(reply["status"] == 200 and usage["prompt_tokens"] == streams[key]["input_tokens"]
                and usage["completion_tokens"] == streams[key]["output_tokens"], "HTTP accounting")
        valid = score(name.rsplit("-", 1)[0], body)
        outcomes[name] = dict(input_sha256=key, request_sha256=digest(wire(prompt)),
                              passed=valid, finish=body["choices"][0]["finish_reason"], **streams[key])
    return dict(tasks=outcomes, batches=dict(widths), host_dispatch=host, cold_turns=8,
                resumed_widths=resumption(trace) if width == 8 else None,
                tail_ms={name: tail_ms[key] for name, key in by_name.items()},
                decode_during_cold=0, generated_tokens=state["generated_tokens"])


def review(root, prior, predecessor):
    plan, files, info = release(root)
    previous, failed, control = release(prior)
    base, _, earlier = release(predecessor)
    require(control["exit"] == 1 and "NameError: name 'compare' is not defined" in failed["direct.stderr"]
            and not json.loads(failed["direct.result.json"]) and "G01_INPUT " not in failed["direct.server.log"]
            and json.loads(failed["direct.server-exit.json"]) == {"exit": 0}
            and "c1.server.log" not in failed and "c8.server.log" not in failed, "first attempt")
    require(previous["predecessor_plan"] == earlier["plan_sha256"]
            and previous["registry_sha256"] == earlier["registry_sha256"] and not earlier["exit"]
            and plan["control_sha256"] == digest((predecessor/"proof-cost.log").read_bytes())
            and all(plan[k] == base[k] for k in ("commit", "source_sha256", "models", "boot", "gpu", "image")),
            "preceding Q4 evidence")
    require(plan["predecessor_plan"] == control["plan_sha256"]
            and plan["registry_sha256"] == control["registry_sha256"]
            and all(plan[k] == previous[k] for k in ("source_sha256", "commit", "models", "gpu", "boot",
                                                     "image", "original_lock")), "control identity")
    require(previous["command"] == plan["command"] and plan["cases"] == ["direct", "c1", "c8"]
            and plan["assets"]["drive.py"] == DRIVER_SHA256
            and previous["assets"]["spark_short_cases.py"] == plan["assets"]["spark_short_cases.py"]
            and "LIE_SPARK_Q4_GROUPED_PREFILL:BOOL=ON" in files["masked.txt"].splitlines()
            and "LIE_SPARK_QSA_MULTISLOT_PREFILL:BOOL=OFF" in files["masked.txt"].splitlines()
            and "--wrap=lie_cuda_qwen4exp_moe_enqueue" in files["link.txt"], "server build or driver")
    require(all(digest(files[k].encode()) == sha for k, sha in plan["assets"].items())
            and files["spark_short_cases.py"].encode() == Path(__file__).with_name("spark_short_cases.py").read_bytes()
            and json.loads(files["identity.json"])["build_id"] == plan["commit"], "fixture or binary")
    reference = None
    arms = {}
    for case in ("direct", "c1", "c8"):
        arm = trial(case, plan, files, reference)
        if reference is None:
            reference = {name: task["input_sha256"] for name, task in arm["tasks"].items()}
        arms[case] = arm
    matched = all(arm["tasks"] == arms["direct"]["tasks"] for arm in arms.values())
    passed = sum(task["passed"] for arm in arms.values() for task in arm["tasks"].values())
    require((passed == 24 and matched) == json.loads(files["review.json"])["matched_protocol"]
            == (info["exit"] == 0), "independent and online verdicts disagree")
    return dict(**info, arms=arms, matched=matched, accepted=passed, failed_first_attempt=control,
                control_sha256=plan["control_sha256"], driver_sha256=DRIVER_SHA256)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("predecessor", type=Path)
    args = p.parse_args()
    print(json.dumps(review(args.scope, args.prior, args.predecessor), sort_keys=True, indent=2))
