# SPDX-License-Identifier: MIT
"""Join GDN state transitions to a previously validated cold HTTP scheduler trace."""

import hashlib
import json
import re


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def handoff(events, log, enabled, *, offset=0, require_tail=True, captures=()):
    """Audit decode and any explicitly verified between-call export intervals."""
    starts = [e for e in events if e["kind"] == "decode_begin"]
    ends = [e for e in events if e["kind"] == "decode_end"]
    _require(starts and len(starts) == len(ends), "incomplete decode intervals")
    pending, issued = {}, {}
    seen = set()
    serial = offset
    clock = index = pairs = chained = accepted = rejected = flushes = 0
    tails = {}
    for line in log:
        if "G01_GDN" not in line:
            continue
        prefix, order, ns, op, slot, before, inflight, arg, after, next_issue, ok = line.split()
        order, ns, slot, before, inflight, arg, after, next_issue, ok = map(
            int, (order, ns, slot, before, inflight, arg, after, next_issue, ok))
        _require(prefix == "G01_GDN" and order == serial + 1 and ns >= clock and ns > 0
                 and ok == 1 and index < len(starts), "missing or failed observer event")
        serial, clock = order, ns
        start, end = starts[index], ends[index]
        width = len(start["rows"])
        export = any(lo <= ns <= hi for lo, hi in captures)
        if export:
            _require(op == "flush" and index > 0 and not issued and not seen
                     and ends[index-1]["ns"] < ns < start["ns"], "unexpected export transition")
        else:
            _require(start["ns"] <= ns <= end["ns"] and 1 <= width <= 8,
                     "event outside its decode")
        if op == "decode":
            _require((slot, before, inflight, arg, after, next_issue) == (0, 0, 0, width, 0, 0)
                     and not issued and len(seen) in (0, 8), "partial verification batch")
            pairs += bool(seen)
            seen.clear()
            index += 1
            continue
        _require(enabled and 1 <= slot <= 64 and pending.get(slot, 0) == before
                 and issued.get(slot, 0) == inflight, "unexpected pair state")
        if op == "begin":
            _require(width == 8 and slot not in seen and not inflight and arg > 0
                     and after == before and next_issue == (2 if before == 1 else 1),
                     "invalid GDN bank selection")
            seen.add(slot)
            issued[slot] = next_issue
            chained += bool(before)
        elif op == "finish":
            _require(width == 8 and inflight and arg in (1, 2) and not next_issue
                     and after == (inflight if arg == 2 else 0), "invalid accepted prefix")
            del issued[slot]
            accepted += arg == 2
            rejected += arg == 1
        elif op == "flush":
            _require(before and arg > 0 and not (inflight or after or next_issue),
                     "invalid flush")
            flushes += 1
            if not export and width < 8:
                tails[width] = tails.get(width, 0) + 1
        else:
            raise ValueError("unrecognized GDN event")
        pending[slot] = after
    _require(index == len(starts) and not issued, "truncated observer log")
    # Storage belonging to a retired session can disappear without a flush.
    # Count it separately. The observer never proves a future cache restore.
    remaining = sum(bool(v) for v in pending.values())
    _require(accepted == chained + flushes + remaining, "unaccounted accepted bank")
    _require(not enabled or (pairs and chained and (tails or not require_tail)), "handoff not exercised")
    return dict(decodes=index, pair_batches=pairs, chained=chained, keep_two=accepted,
                keep_one=rejected, flushes=flushes, narrower_flushes={str(k): v for k, v in tails.items()},
                pending_at_last_observation=remaining, records=serial-offset)


def physical_outputs(directory, replies):
    """Compare by submission order, even when peers finish in a different order."""
    jobs = set()
    streams = []
    for reply in replies:
        key = reply["id"]
        _require(re.fullmatch(r"chatcmpl-[0-9-]+", key), "unknown request ID format")
        base = directory / (key + ".0")
        meta, prompt, output = (json.loads((directory / (base.name + suffix)).read_bytes())
                                for suffix in (".witness.json", ".prompt.json", ".output.json"))
        _require(meta["request_id"] == key and meta["retired"] and meta["physical_ids_complete"]
                 and meta["cached_tokens"] == meta["live_cached_tokens"] == 0
                 and meta["job_id"] not in jobs, "unverified or duplicate reply")
        jobs.add(meta["job_id"])
        for ids, field, usage in ((prompt, "prompt_tokens", "prompt_tokens"),
                                  (output, "output_tokens", "completion_tokens")):
            _require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)
                     and 0 < len(ids) == meta[field] == reply["usage"][usage],
                     "incomplete physical IDs")
        streams.append([reply["case"], prompt, output])
    _require(len(streams) == 17 and streams[0] == streams[-1], "C1 re-entry mismatch")
    return dict(ids=sum(len(s[2]) for s in streams),
                digest=hashlib.sha256(json.dumps(streams, separators=(",", ":")).encode()).hexdigest())
