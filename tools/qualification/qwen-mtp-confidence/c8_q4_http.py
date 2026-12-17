# SPDX-License-Identifier: MIT
"""Replay cold prompt ownership and Q4 task results. Host traces do not time the GPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_task_score import grade

LABEL = "g01-q4-c8-http-20261217-r1"
BUILD = "3a881efe662b4fe5cdf0bc008d87164b7aca5485"
SWITCH = "LIE_DIAG_QWEN_Q4_C8_F32_PREFILL"
MODES = ("ar-off", "ar-on", "mtp-on", "mtp-off")
TASKS = ("exact_recall", "structured_math", "typed_tool")
NAMES = TASKS + tuple(f"peer{i}" for i in range(8))
TOKENS = (3051, 3062) + (3369,) * 9
# Stable lie_trace_kind values from include/lie/scheduler.h
ADMIT, PP_BEGIN, PP_END, TG_BEGIN, TG_END = range(5)
BLOCK, RESUME = 5, 6
RETIRED, ACQUIRE, RELEASE = 11, 12, 13


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def trace(lines, enabled):
    """Check all prompt chunks and every decode boundary, including the last suffix."""
    owner = pending = burst = None
    ids, chunks, done, released = {}, {}, set(), []
    route, admitted, triples = [], 0, 0
    peak = live = serial = batches = calls = peak_live = 0
    for line in lines:
        if not line.startswith("G01_HTTP "):
            continue
        _, action, *fields = line.split()
        if action == "begin":
            # The scheduler reports the increment. lie_sequence_prefill
            # receives the complete prefix through j->fed + add.
            require(pending and pending[0] == PP_BEGIN and not burst and
                    fields == [str(pending[3])], "unexpected provider prefill")
            burst = "open"
            continue
        if action == "end":
            require(burst == "open" and fields == ["0"], "provider prefill failed")
            burst = "returned"
            continue
        if action in ("admitted", "triple"):
            require(burst == "open" and enabled and chunks[owner] == 0,
                    "route outside first chunk")
            admitted += action == "admitted"
            triples += action == "triple"
            continue
        if action == "id":
            job, token = map(int, fields)
            require(job in released and job not in done and owner is None and token >= 0,
                    "output before release")
            ids[job].append(token)
            continue
        require(action == "trace", "broken trace")
        seq, kind, status, rows, *data = map(int, fields)
        serial += 1
        jobs = tuple(data[::4])
        require(seq == serial and status == 0 and 1 <= rows <= 8 and
                len(data) == 4*rows and len(set(jobs)) == rows and not any(data[3::4]),
                "trace gap or failed row")
        job, position, size = data[:3]
        if kind == ADMIT:
            require(rows == 1 and job not in ids, "invalid admission")
            ids[job], chunks[job] = [], 0
            live += 1
            peak_live = max(peak_live, live)
        elif kind == ACQUIRE:
            require(not owner and not pending and rows == 1 and not position and
                    job == next(k for k in ids if k not in released), "cold FIFO or overlap")
            owner = job
        elif kind == PP_BEGIN:
            require(owner == job and rows == 1 and not pending and
                    position == chunks[job]*2048 and size == (2048 if not position
                    else TOKENS[len(released)]-2048), "wrong cold chunk")
            pending = (kind, jobs, size, position+size)
        elif kind == PP_END:
            require(owner == job and pending == (PP_BEGIN, jobs, size, position) and
                    position == chunks[job]*2048 + size and burst == "returned",
                    "incomplete chunk")
            required = 12 if enabled and not chunks[job] else 0
            require(admitted == triples == required, "wrong host submission count")
            route.append(triples)
            chunks[job] += 1
            admitted = triples = 0
            pending = burst = None
        elif kind == RELEASE:
            require(owner == job and rows == 1 and not pending and chunks[job] == 2 and
                    position == TOKENS[len(released)], "early release")
            released.append(job)
            owner = None
        elif kind == TG_BEGIN:
            require(not owner and not pending and set(jobs) <= set(released)-done,
                    "decode during exclusive prefill")
            pending = (kind, jobs)
            peak = max(peak, rows)
            batches += 1
        elif kind == TG_END:
            require(not owner and pending == (TG_BEGIN, jobs), "unexpected decode end")
            pending = None
            calls += rows
        elif kind == RETIRED:
            require(rows == 1 and job in released and job not in done and ids[job],
                    "invalid retirement")
            done.add(job)
            live -= 1
        else:
            require(kind in (BLOCK, RESUME), "unexpected cache event")
    require(not live and not pending and not owner and not burst and
            len(done) == len(TOKENS) and len(route) == 2*len(TOKENS), "unfinished trace")
    return dict(records=serial, peak_live=peak_live, peak_decode=peak, batches=batches,
                row_calls=calls, exclusive_prompts=len(released), triples=sum(route),
                ids=[ids[k] for k in released])


def review(root, pin):
    require(digest(root/"plan.json") == pin, "plan hash")
    plan = read(root/"plan.json")
    require(plan["label"] == LABEL and plan["qualification"]["source"] == BUILD and
            digest(root/"serve-staggered.py") == plan["driver_sha256"] and
            digest(root/"server") == plan["assets"]["server"]["sha256"], "inputs")
    require([p["name"] for p in plan["work"]] == ["preflight-server", *MODES], "order")
    cases = {}
    for phase in plan["work"]:
        name = phase["name"]
        def load(suffix):
            return read(root/(name+suffix))
        cmd, result = load("-command.json"), load("-exit.json")
        require(result["actual_exit_code"] == 0 and result["error"] is None and
                cmd["argv"] == phase["argv"] and phase["env"].items() <= cmd["env"].items()
                and all(k in phase["env"] for k in cmd["env"] if k.startswith("LIE_")),
                name+" invocation")
        if name == "preflight-server":
            require(load(".stdout") == plan["assets"]["server"]["identity"], "masked identity")
            continue
        mode, variant = name.split("-")
        enabled = variant == "on"
        args = load(".argv.json")
        require(cmd["env"][SWITCH] == str(int(enabled)) and
                args[0] == plan["assets"]["server"]["path"] and
                args[args.index("--model")+1] == plan["model_assets"]["qwen_q4"]["path"]
                and ("--mtp" in args) == (mode == "mtp") and "--scheduler" not in args
                and load(".server-exit.json") == {"exit":0}, name+" server")
        for key, value in (("host","127.0.0.1"), ("management-host","127.0.0.1"),
                           ("context","16384"), ("prefill-chunk","2048"), ("max-active","8"),
                           ("thinking","off"), ("kv-live-session-cache","off"), ("kv-cache-ram-mb","0")):
            require(args[args.index("--"+key)+1] == value, key)
        lines = (root/(name+".server.log")).read_text().splitlines()
        storage, = [l for l in lines if l.startswith("LIE_QWEN_ROW_STORAGE ")]
        require(dict(t.split("=") for t in storage.split()[1:]) == dict(
            status="0", selected="1", reused="1", bytes="102400491520", copy_ns="0",
            verify_ns="0", scratch_bytes="0", reader_status="0", close_status="0"), "row backing")
        cell = trace(lines, enabled)
        responses = load(".result.json")
        require(set(responses) == set(NAMES), "incomplete cohort")
        outcomes = []
        calls = accepted = drafted = 0
        for index, key in enumerate(NAMES):
            task = TASKS[min(index, 2)]
            record = responses[key]
            require(sha256(json.dumps(record["input"], sort_keys=True).encode()).hexdigest()
                    == plan["reference_inputs"][task] and record["status"] == 200, key)
            output = record["output"]
            item, = output["choices"]
            usage, t = output["usage"], output["lie_timings"]
            require(usage["prompt_tokens"] == t["prefill_tokens"] == TOKENS[index] and
                    t["prefill_calls"] == 2 and t["cached_tokens"] == t["ssd_cached_tokens"] == 0
                    and t["decode_mode"] == mode and t["valid"] and
                    usage["completion_tokens"] == t["decode_tokens"] == len(cell["ids"][index])
                    and (t["mtp_drafted_tokens"] > 0) == (mode == "mtp"), key+" counts")
            outcomes.append(grade(task, item["message"], item["finish_reason"]))
            calls += t["decode_calls"]
            drafted += t["mtp_drafted_tokens"]
            accepted += t["mtp_accepted_tokens"]
        for snapshot, n in ((load(".ready.json"),0), (load(".final.json"),len(NAMES))):
            state = snapshot["scheduler"]
            require(snapshot["ready"] and snapshot["backend"]["build_id"] == BUILD and
                    snapshot["backend"]["mtp"] == (mode == "mtp") and
                    state["policy"] == "cold-exclusive" and state["max_active"] == 8 and
                    state["completed"] == n and all(state[k] == 0 for k in (
                        "active","queued","output_blocked","failed","cancelled","output_validation_errors")),
                    name+" scheduler")
        counters = state["executor"]
        require(counters["prefill_returned"] == counters["prefill_started"] == 2*len(NAMES) and
                state["generated_tokens"] == sum(map(len,cell["ids"])) and
                counters["mtp_drafted_tokens"] == drafted and counters["mtp_accepted_tokens"] == accepted
                and cell["row_calls"] == calls, name+" reconciliation")
        cell.update(answers=outcomes, drafted=drafted, accepted=accepted)
        cases[name] = cell
    return cases


def source():
    import c1_task_score
    return Path(__file__).read_text().replace(
        "from c1_task_score import grade", Path(c1_task_score.__file__).read_text(), 1)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
