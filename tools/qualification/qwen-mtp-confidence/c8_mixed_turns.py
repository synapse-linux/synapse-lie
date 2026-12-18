# SPDX-License-Identifier: MIT
"""Seed alternating members of a physical cohort. Never time the instrumented client."""
from copy import deepcopy
from inspect import getsource
from pathlib import Path

import c8_integrated as routes
import c8_ram_driver as ram
import c8_ram_review as original
from report import check
from c8_ram_review import digest, require


def mixed_loop(text):
    """Select alternating users' shorter seed prompts."""
    for old, new in ((b"seed.token_count=6144", b"seed.token_count=2048"),
                     (b"G01_RAM seed 8 6144 1", b"G01_RAM seed 4 2048 1"),
                     (b"sample_impl(core,&seed,users,false", b"sample_impl(core,&seed,users/2,false"),
                     (b"NULL,false,cohort_stride);", b"NULL,false,2*cohort_stride);")):
        check(text.count(old) == 1, "unexpected seed driver")
        text = text.replace(old, new)
    return text


def driver(source):
    """Reuse the pinned test driver, including its limit and request checks."""
    return mixed_loop(ram.driver(source))


def archived_source(generated):
    return ram.archived_source(generated, mixed_loop(ram.PRIME.encode()))


def commands(previous, probe):
    """Keep automatic RAM and actual model stop behavior for both modes."""
    result = []
    for step in deepcopy(previous["work"]):
        name = step["name"]
        argv = step["argv"]
        if name.startswith("q2-prompt-"):
            continue
        argv[0] = probe
        if name != "preflight-probe":
            check("--ignore-eos" not in argv and argv[argv.index("--kv-cache-ram-mb")+1] == "auto"
                  and argv[argv.index("--kv-live-session-cache")+1] == "off", "different policy")
            for flag in ("--tokens-file", "--output"):
                i = argv.index(flag) + 1
                check(Path(argv[i]).parent.name == previous["label"], "prior stage")
                argv[i] = str(Path(probe).with_name(Path(argv[i]).name))
            for option in (*routes.PROMPT, routes.PAIR, routes.PACKED):
                del step["env"][option]
        result.append(step)
    check(len(result) == 5, "unexpected scope")
    return result


def trace(lines, jobs):
    """Check all prompt ownership, including intervals between real provider calls."""
    seq = 0
    pending = turn = cold = returned = None
    ids, restored, turns, finished, grants, widths, gaps = [], [], [], [], [], [], []
    applied, at, decoded, calls, retired, stopped = {}, {}, {}, {}, set(), set()
    replay = False
    for line in lines:
        if line.startswith("G01_RAM replay "):
            require(len(retired) == 4 and turn is cold is pending is None and not replay,
                    "seed still live")
            replay = True
        if line.startswith("G01_CHUNK "):
            end, status, *path = map(int, line.split()[1:])
            require(not status and pending == (1, turn, end) and returned is None
                    and path == [36, 0, 46, 46], "wrong prompt dispatch")
            returned = end
        if not line.startswith("G01_HTTP "):
            continue
        require(line.startswith("G01_HTTP trace "), "broken event")
        serial, kind, status, n, *fields = map(int, line.split()[2:])
        seq += 1
        keys = tuple(fields[::4])
        require(serial == seq and not status and 1 <= n <= 8 and len(fields) == 4*n
                and len(set(keys)) == n and min(keys) > 0 and not any(fields[3::4]), "loss or failure")
        key, pos, size = fields[:3]
        if kind == 0:
            require(n == 1 and key not in ids and replay == (len(ids) >= 4), "admission")
            ids.append(key)
            decoded[key] = calls[key] = 0
            continue
        require(all(k in ids and k not in retired for k in keys), "unknown or retired job")
        require(n == 1 or kind in (3, 4), "non-decode batch")
        start = 2048 if replay and ids.index(key) % 2 == 0 else 0
        limit = 8192 if replay else 2048
        if kind in (7, 9):
            require(not pending, "overlapping state operation")
            pending = (kind, key)
        elif kind in (8, 10):
            require(pending == (kind-1, key), "state operation mismatch")
            pending = None
            if kind == 10:
                require(key not in applied and pos == size == start, "invalid restore")
                applied[key] = seq
                at[key] = pos
        elif kind == 14:
            require(key in applied and key not in restored and start == pos == size == at[key] == 2048,
                    "unconfirmed cache exemption")
            restored.append(key)
        elif kind == 12:
            require(turn is cold is pending is None and key in applied and not start
                    and key not in grants and at[key] == pos == 0, "cold arrived inside another turn")
            cold = key
            grants.append(key)
        elif kind == 13:
            require(key == cold and turn is pending is None and pos == at[key] == limit, "early release")
            cold = None
        elif kind == 1:
            require(turn in (None, key) and not pending and size == 2048 and key in applied
                    and pos == at[key] < limit, "overlapping or replayed prompt")
            require((cold is None and key in restored) if start else cold == key, "wrong exemption")
            if turn is None:
                turns.append(key)
                gaps.append(0)
            turn = key
            pending = (1, key, pos+size)
        elif kind == 2:
            require(key == turn and size == 2048 and pending == (1, key, pos)
                    and returned == pos <= limit, "unfinished prompt")
            at[key] = pos
            pending = returned = None
            if pos == limit:
                finished.append(key)
                turn = None
        elif kind == 3:
            require(cold is None and pending is None, "decode inside cold turn or provider call")
            if turn is not None:
                gaps[-1] += 1
            for k, position, credit in zip(keys, fields[1::4], fields[2::4], strict=True):
                require(k in finished and k not in stopped and credit > 0
                        and position == limit+decoded[k], "decode before ready")
            widths.append(n)
            pending = (3, keys, fields[1::4], fields[2::4])
        elif kind == 4:
            require(pending and pending[:2] == (3, keys), "decode mismatch")
            for i, k in enumerate(keys):
                advance = fields[4*i+2]
                require(0 <= advance <= pending[3][i] and fields[4*i+1] == pending[2][i]+advance,
                        "decode credit or progress")
                decoded[k] += advance
                calls[k] += 1
                if not advance:
                    stopped.add(k)
            pending = None
        elif kind == 11:
            row = jobs[ids.index(key)]
            require(key in finished and key != cold and decoded[key] == row["output_tokens"]
                    and calls[key] == row["decode_calls"] and (key not in stopped or row["finish"] == "stop"),
                    "retirement mismatch")
            retired.add(key)
        else:
            require(kind in (5, 6), "unknown trace event")
    require(replay and len(ids) == len(retired) == len(jobs) == 12 and len(set(turns)) == len(turns)
            and turns == finished and grants == ids[:4]+ids[5::2] and set(restored) == set(ids[4::2])
            and cold is turn is pending is returned is None and widths, "incomplete turns")
    return dict(records=seq, grants=grants, restored=restored, order=turns, users=ids[4:],
                widths=widths, suffix_decode_batches=sum(gaps))


def audit(log, lines, corpus, expected):
    def events(name):
        return [r for r in log if r["event"] == name]

    require(log[-1] == dict(event="complete", exit_code=0), "incomplete diagnostic")
    identity, = events("identity")
    ready, = events("core_ready")
    require(identity == expected and ready["scheduler_policy"] == identity["scheduler_policy"]
            == "cold-exclusive" and identity["cache_policy"] == "ram"
            and identity["cache_budget_mode"] == "auto" and not identity["live_session_cache"]
            and not identity["synthetic"], "cache or scheduling mode")
    seed, replay = events("sample")
    require(seed["warmup"] and not replay["warmup"] and seed["users"] == 4
            and replay["users"] == 8, "wrong cohorts")
    jobs, inputs = events("job"), events("input")
    require(len(jobs) == len(inputs) == 12, "missing rows")
    answer = []
    for i, (job, row) in enumerate(zip(jobs, inputs, strict=True)):
        user = i if i < 4 else i-4
        length = 2048 if i < 4 else 8192
        offset = user * (16384 if i < 4 else 8192)
        ids = corpus[offset:offset+length]
        require(job["user"] == row["user"] == user and row["physical_ids"] == ids
                and row["physical_ids_sha256"] == digest(ids) and len(ids) == length, "prompt drift")
        cached = 2048 if i >= 4 and user % 2 == 0 else 0
        require(job["cached_tokens"] == cached and job["prompt_tokens"] == length
                and job["prefill_tokens"] == length-cached == 2048*job["prefill_calls"]
                and not (job["live_cached_tokens"] or job["ssd_cached_tokens"] or job["checkpoint_replayed_tokens"])
                and (not cached or job["cache_restore_ns"] > 0), "cache accounting")
        limit = 1 if i < 4 else 128
        require(0 <= job["output_tokens"] == len(job["output_ids"]) <= limit and
                (job["finish"] == "stop" or
                 (job["finish"] == "length" and job["output_tokens"] == limit)), "invalid output")
        if i >= 4:
            answer.append(dict(cached=cached, computed=job["prefill_tokens"],
                               calls=job["prefill_calls"], output=digest(job["output_ids"])))
    require([line for line in lines if line.startswith("G01_RAM ")] ==
            ["G01_RAM seed 4 2048 1", "G01_RAM replay 8 8192 128"], "driver order")
    require(not any("trace-error" in line or "G01_STATE unavailable" in line for line in lines),
            "missing probe evidence")
    return dict(rows=answer, trace=trace(lines, jobs))


def reviewer():
    code = getsource(original)
    return (code[:code.index("def audit(")] + getsource(trace) + "\n\n" + getsource(audit) +
            "\n\n" + code[code.index("def review("):].replace("len(results) == 6", "len(results) == 4"))
