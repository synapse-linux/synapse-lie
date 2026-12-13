# SPDX-License-Identifier: MIT
"""Verify physical RAM continuations including deferred GDN export during C8 decode."""
import hashlib
import json
import re

from gdn_handoff import handoff
from seed_peers.serving import stream


def intervals(lines):
    """Pair successful, nonoverlapping owner calls. Admissions may occur within a call."""
    *events, footer = map(json.loads, lines)
    assert footer == dict(finished=True, mode=2, records=len(events), dropped=0, pending=0, exact=1)
    live, retired = set(), set()
    clock = 0
    calls = []
    active = owner = None
    for i, event in enumerate(events, 1):
        assert event["serial"] == i and event["clock_valid"] and event["ns"] >= clock
        clock = event["ns"]
        kind, rows = event["kind"], event["rows"]
        jobs = [r[0] for r in rows]
        assert len(set(jobs)) == len(jobs) and 1 <= len(jobs) <= 8 and event["status"] == 0
        job = jobs[0]
        if kind == "admitted":
            assert len(jobs) == 1 and job not in live | retired
            live.add(job)
            assert len(live) <= 8
        assert set(jobs) <= live
        if kind.endswith("_begin"):
            op = kind[:-6]
            assert active is None and op in ("decode", "restore", "capture", "prefill")
            assert op == "decode" or len(jobs) == 1
            if owner is not None:
                assert op != "decode" and (op != "prefill" or job == owner)
            active = (op, jobs, event)
        elif kind.endswith("_end"):
            assert active and (kind[:-4], jobs) == active[:2]
            calls.append((active[0], active[2], event))
            active = None
        elif kind == "cold_acquired":
            assert active is owner is None
            owner = job
        elif kind == "cold_released":
            assert owner == job and active is None
            owner = None
        elif kind == "retired":
            assert len(jobs) == 1 and owner != job
            live.remove(job)
            retired.add(job)
        else:
            assert kind in ("admitted", "prefill_reused", "output_blocked", "output_resumed")
    assert not live and active is owner is None and len(retired) == 16
    return events, calls


def verify_row(events, job, cached, tokens, generated):
    row = [e for e in events if job in {r[0] for r in e["rows"]}]
    kinds = [e["kind"] for e in row]
    assert kinds[0] == "admitted" and kinds[-1] == "retired"
    start = kinds.index("prefill_begin")
    end = kinds.index("prefill_end")
    assert start < end < kinds.index("decode_begin")
    assert kinds.count("prefill_begin") == kinds.count("prefill_end") == 1
    assert row[start]["rows"] == [[job, cached, tokens-cached, 0]]
    assert row[end]["rows"] == [[job, tokens, tokens-cached, 0]]
    if cached:
        assert kinds.count("restore_end") == kinds.count("prefill_reused") == 1
        assert kinds.index("restore_end") < kinds.index("prefill_reused") < start
        for key in ("restore_end", "prefill_reused"):
            assert row[kinds.index(key)]["rows"] == [[job, cached, cached, 0]]
        assert "cold_acquired" not in kinds and "cold_released" not in kinds
    else:
        assert "prefill_reused" not in kinds
        assert kinds.count("cold_acquired") == kinds.count("cold_released") == 1
        assert kinds.index("cold_acquired") < start and end < kinds.index("cold_released") < kinds.index("decode_begin")
    pos = tokens
    for e in row:
        if e["kind"] == "decode_end":
            _, new, count, status = next(r for r in e["rows"] if r[0] == job)
            assert new == pos+count and count > 0 and not status
            pos = new
    assert pos == tokens + generated


def checkpoints(calls, jobs, records, enabled):
    """Only generation exports directly following accepted eight-way calls count."""
    captured = {}
    windows = []
    banks = set()
    previous = None
    for op, begin, end in calls:
        if op == "decode":
            previous = end
        if op != "capture":
            continue
        job, pos, _, _ = begin["rows"][0]
        if job not in jobs:
            continue
        assert end["rows"] == begin["rows"] and job not in captured and pos in (96, 97)
        assert previous and len(previous["rows"]) == 8
        assert [job, pos, 2, 0] in previous["rows"]
        lo, hi = begin["ns"], end["ns"]
        assert previous["ns"] < lo < hi
        windows.append((lo, hi))
        marker = [s.split() for s in records if lo <= int(s.split()[2]) <= hi]
        if enabled:
            assert len(marker) == 1 and marker[0][3] == "flush"
            banks.add(marker[0][4])
        else:
            assert not marker
        captured[job] = pos
    assert set(captured) == jobs and len(banks) == (8 if enabled else 0)
    return captured, windows


def cache_review(root, name):
    assert __debug__
    def load(suffix):
        return json.loads((root / (name + suffix)).read_bytes())

    cached, enabled = name.startswith("cache-"), name.endswith("-pair")
    mode = "ar" if name.endswith("-ar") else "mtp"
    sample = load(".result.json")
    assert load(".server-exit.json") == {"returncode": 0}
    assert sample["witness"] and sample["policy"] == "cold-exclusive" and sample["mode"] == mode
    argv = load(".argv.json")
    assert argv[argv.index("--kv-live-session-cache")+1] == "off"
    assert argv[argv.index("--kv-cache-ram-mb")+1] == ("3072" if cached else "0")
    assert "--kv-disk-dir" not in argv and ("--mtp" in argv) == (mode == "mtp")
    lines = (root / (name + ".trace.jsonl")).read_text().splitlines()
    events, calls = intervals(lines)
    jobs = [e["rows"][0][0] for e in events if e["kind"] == "admitted"]
    assert any(op == "decode" and len(b["rows"]) == 8 for op, b, _ in calls)
    records = [s for s in (root / (name + ".server.log")).read_text().splitlines() if "G01_GDN" in s]
    if cached:
        captured, windows = checkpoints(calls, set(jobs[:8]), records, enabled)
    else:
        assert not any(op in ("capture", "restore") for op, _, _ in calls)
        captured, windows = {}, []
    stats = handoff(events, records, enabled, captures=windows, require_tail=False)
    directory = root / (name + "-witness")
    originals = []
    data, text, reused = [], [], []
    seen = set()
    assert len(sample["generated"]) == len(sample["resumed"]) == 8
    for index, reply in enumerate(sample["generated"] + sample["resumed"]):
        key = reply["id"]
        assert re.fullmatch(r"chatcmpl-[0-9-]+", key)
        meta, prompt, output = (json.loads((directory / (key+".0."+suffix+".json")).read_bytes())
                                for suffix in ("witness", "prompt", "output"))
        job = meta["job_id"]
        assert meta["request_id"] == key and meta["retired"] and meta["physical_ids_complete"]
        assert job in jobs and job not in seen and meta["live_cached_tokens"] == 0
        assert all(type(i) is int and i >= 0 for i in prompt + output)
        seen.add(job)
        count = meta["cached_tokens"]
        timing = reply["timings"]
        assert count == timing["cached_tokens"] and timing["ssd_cached_tokens"] == 0
        assert meta["prefill_tokens"] == timing["prefill_tokens"] == len(prompt)-count
        assert len(prompt) == meta["prompt_tokens"] == reply["usage"]["prompt_tokens"]
        assert len(output) == meta["output_tokens"] == reply["usage"]["completion_tokens"]
        assert len(output) == (96 if index < 8 else 16)
        verify_row(events, job, count, len(prompt), len(output))
        if index < 8:
            assert count == 0 and job in jobs[:8] and len(prompt) < 64
            assert not cached or meta["cache_capture_ns"] > 0
            originals.append((job, prompt + output))
        else:
            parent, prefix = originals[index-8]
            assert job == jobs[index] and len(prompt) > len(prefix) and prompt[:len(prefix)] == prefix
            assert count == captured.get(parent, 0) and (not cached or meta["cache_restore_ns"] > 0)
            reused.append(count)
        data.append([reply["case"], prompt, output])
        text.append(stream(reply))
    assert len({tuple(seq) for _, seq in originals}) == 8
    for tag, size in (("middle", 8), ("final", 16)):
        state = sample[tag]
        assert state["completed"] == size
        assert all(state[field] == 0 for field in ("active", "queued", "failed", "cancelled",
                                                   "output_blocked", "output_validation_errors"))
    executor = sample["final"]["executor"]
    assert executor["decode_started"] == executor["decode_returned"] == stats["decodes"]
    assert executor["prefill_started"] == executor["prefill_returned"] == 16
    return dict(physical=dict(digest=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
                              ids=sum(len(d[2]) for d in data)),
                text_sha256=hashlib.sha256(json.dumps(text).encode()).hexdigest(),
                handoff=stats, generated_captures=len(windows), reused=reused)
