# SPDX-License-Identifier: MIT
"""Verify physical RAM and SSD continuations after GDN export during C8 decode."""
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


def verify_row(events, job, cached, tokens, generated, *, disk=False):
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
        assert kinds.count("prefill_reused") == 1 and kinds.index("prefill_reused") < start
        expected = [[job, cached, cached, 0]]
        assert row[kinds.index("prefill_reused")]["rows"] == expected
        if disk:
            # SSD collection publishes reuse after async upload. Only the RAM
            # step emits restore_begin/end. The disk counters are checked below.
            assert "restore_begin" not in kinds and "restore_end" not in kinds
        else:
            assert kinds.count("restore_end") == 1
            assert kinds.index("restore_end") < kinds.index("prefill_reused")
            assert row[kinds.index("restore_end")]["rows"] == expected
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


def checkpoints(calls, jobs, records, enabled, *, terminal=None):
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
        assert end["rows"] == begin["rows"] and job not in captured
        assert previous and len(previous["rows"]) == 8
        assert [job, pos, 2, 0] in previous["rows"]
        if terminal is None:
            assert pos in (96, 97)
        else:
            assert set(terminal) == jobs and pos == terminal[job]
            assert not windows or previous["ns"] < windows[0][0]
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


def disk_counters(middle, final):
    for stats in (middle, final):
        assert stats["enabled"] and stats["quota_bytes"] == 3072 << 20
        assert stats["pending"] == stats["staging_bytes"] == stats["errors"] == 0
        assert stats["cancelled"] == stats["evictions"] == stats["skipped"] == 0
        assert 0 < stats["disk_bytes"] <= stats["quota_bytes"]
    assert middle["writes"] == middle["entries"] == 8
    assert middle["hits"] == middle["read_bytes"] == 0
    assert final["writes"] >= middle["writes"] and final["hits"] == 8
    assert final["read_bytes"] > 0 and final["read_ns"] > 0


def disk_exports(calls, jobs, records, enabled):
    """Diagnose actual SSD coverage when peers run while a capture waits.

    The frozen all-eight-wide test remains in checkpoints(). A narrower
    producing batch cannot exercise a deferred export for that row.
    """
    last = {}
    captured, windows, widths = {}, [], []
    flushed = set()
    for op, begin, end in calls:
        rows = end["rows"]
        if op == "decode":
            for job, position, count, status in rows:
                last[job] = (end["ns"], position, count, status, len(rows))
        if op != "capture" or rows[0][0] not in jobs:
            continue
        job, pos, _, _ = rows[0]
        assert begin["rows"] == rows and job not in captured and pos in (96, 97)
        assert job in last
        when, at, count, status, width = last[job]
        lo, hi = begin["ns"], end["ns"]
        assert when < lo < hi and (at, count, status) == (pos, 2, 0)
        markers = [s.split() for s in records if lo <= int(s.split()[2]) <= hi]
        if enabled and width == 8:
            assert len(markers) == 1 and markers[0][3] == "flush"
            assert markers[0][4] not in flushed
            flushed.add(markers[0][4])
        else:
            assert not markers
        captured[job] = pos
        windows.append((lo, hi))
        widths.append(width)
    assert set(captured) == jobs and (not enabled or flushed)
    return captured, windows, dict(producing_widths=widths, deferred_exports=len(flushed))


def paired_counts(calls, jobs):
    """Every accepted proposal of this repetitive fixture advances two positions."""
    counts = dict.fromkeys(jobs, 0)
    for op, _, end in calls:
        if op == "decode":
            for job, _, n, status in end["rows"]:
                assert n in (1, 2) and status == 0
                counts[job] += int(n == 2)
    return counts


def cache_review(root, name, *, diagnose_ssd=False, finish_cohort=False):
    assert __debug__
    assert not (finish_cohort and diagnose_ssd)
    def load(suffix):
        return json.loads((root / (name + suffix)).read_bytes())

    disk = name.startswith("ssd-")
    cached, enabled = disk or name.startswith("cache-"), name.endswith("-pair")
    mode = "ar" if name.endswith("-ar") else "mtp"
    sample = load(".result.json")
    assert load(".server-exit.json") == {"returncode": 0}
    assert sample["witness"] and sample["policy"] == "cold-exclusive" and sample["mode"] == mode
    argv = load(".argv.json")
    assert argv[argv.index("--kv-live-session-cache")+1] == "off"
    assert argv[argv.index("--kv-cache-ram-mb")+1] == ("3072" if cached and not disk else "0")
    assert ("--kv-disk-dir" in argv) == disk and ("--mtp" in argv) == (mode == "mtp")
    if disk:
        disk_counters(sample["middle"]["ssd"], sample["final"]["ssd"])
        if finish_cohort:
            for flag, value in (("capture-finish", "on"), ("continued-interval-tokens", "0"),
                                ("cold-max-tokens", "0"), ("min-tokens", "64")):
                key = "--kv-cache-" + flag
                assert argv.count(key) == 1 and argv[argv.index(key)+1] == value
    lines = (root / (name + ".trace.jsonl")).read_text().splitlines()
    events, calls = intervals(lines)
    jobs = [e["rows"][0][0] for e in events if e["kind"] == "admitted"]
    paired = paired_counts(calls, jobs)
    assert any(op == "decode" and len(b["rows"]) == 8 for op, b, _ in calls)
    records = [s for s in (root / (name + ".server.log")).read_text().splitlines() if "G01_GDN" in s]
    coverage = {}
    positions = (96, 93, 89, 85, 81, 77, 73, 69) if finish_cohort else None
    if diagnose_ssd:
        assert disk
        captured, windows, coverage = disk_exports(calls, set(jobs[:8]), records, enabled)
    elif cached:
        terminal = dict(zip(jobs[:8], positions)) if finish_cohort else None
        captured, windows = checkpoints(calls, set(jobs[:8]), records, enabled, terminal=terminal)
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
        assert timing["mtp_drafted_tokens"] == timing["mtp_accepted_tokens"] == paired[job]
        assert count == timing["cached_tokens"] and timing["ssd_cached_tokens"] == (count if disk else 0)
        assert meta["prefill_tokens"] == timing["prefill_tokens"] == len(prompt)-count
        assert len(prompt) == meta["prompt_tokens"] == reply["usage"]["prompt_tokens"]
        assert len(output) == meta["output_tokens"] == reply["usage"]["completion_tokens"]
        if finish_cohort:
            assert job == jobs[index]
            initial = index < 8
            assert reply["case"] == ("survivor-" if initial else "resume-") + str(index % 8)
            assert len(prompt) == (47 if initial else positions[index-8] + 27)
            assert len(output) == (positions[index]-47 if initial else 16)
        else:
            assert len(output) == (96 if index < 8 else 16)
        verify_row(events, job, count, len(prompt), len(output), disk=disk)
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
    assert executor["mtp_drafted_tokens"] == executor["mtp_accepted_tokens"] == sum(paired.values())
    assert executor["decode_started"] == executor["decode_returned"] == stats["decodes"]
    assert executor["prefill_started"] == executor["prefill_returned"] == 16
    return dict(physical=dict(digest=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
                              ids=sum(len(d[2]) for d in data)),
                text_sha256=hashlib.sha256(json.dumps(text).encode()).hexdigest(),
                handoff=stats, generated_captures=len(windows), reused=reused, **coverage)
