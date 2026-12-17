#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone audit of the eight-slot server. The child traces are diagnostic only."""
from hashlib import sha256
import json
from pathlib import Path
import sys

PEERS = set(range(3, 9))
RESUMED = PEERS | {10, 11}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def events(lines):
    """Keep actual scheduler clocks separate from client frame arrival clocks."""
    clock = 0
    seq = 0
    tick = None
    for line in lines:
        if not line.startswith("G01_HTTP "):
            continue
        _, kind, *data = line.split()
        if kind == "tick":
            n, now = map(int, data)
            require(tick is None and n == seq + 1 and now >= clock and now > 0, "clock or trace gap")
            tick = now
        elif kind == "trace":
            serial, code, status, size, *fields = map(int, data)
            seq += 1
            require(tick and serial == seq and 1 <= size <= 8 and len(fields) == 4*size
                    and len(set(fields[::4])) == size, "bad scheduler event")
            clock, tick = tick, None
            yield seq, clock, code, status, [tuple(fields[i:i+4]) for i in range(0, len(fields), 4)]
        else:
            require(kind in ("begin", "end", "id", "admitted", "triple"), "unknown observer record")
    require(seq and tick is None, "unfinished trace")


def schedule(lines, result, counts):
    lengths = {1: counts["seed"], 2: counts["full"], 9: counts["victim"],
               10: counts["suffix"], 11: counts["replacement"], 12: counts["follow"]}
    # Concurrent peers can arrive in any order. They have identical prompt lengths.
    peer_length, = {counts[f"peer-{i}"] for i in range(6)}
    lengths.update(dict.fromkeys(PEERS, peer_length))
    admitted, grants, released, retired, starts, ends, cached = {}, {}, {}, {}, {}, {}, {}
    positions, decode, suffix_batches = {}, [], []
    cold = owner = pending = None
    peak = 0
    for seq, clock, code, status, rows in events(lines):
        keys = [r[0] for r in rows]
        key, pos, size, _ = rows[0]
        cancelled = key == 9 and (code in (13, 11) or (code == 2 and len(ends[9]) == 1))
        require(status == (4 if cancelled else 0) and all(r[3] == status for r in rows)
                and (len(rows) == 1 or code in (3, 4)), "unexpected status or row")
        if code == 0:
            require(key == len(admitted)+1 and key <= 12, "admission order")
            admitted[key] = seq
            starts[key], ends[key], positions[key] = [], [], 0
            peak = max(peak, len(admitted)-len(retired))
            require(peak <= 8, "admitted a ninth job")
            continue
        require(all(k in admitted and k not in retired for k in keys), "inactive row")
        if code in (7, 9):
            require(pending is None, "overlapping cache operation")
            pending = code, key
        elif code in (8, 10):
            require(pending == (code-1, key), "unpaired cache operation")
            if code == 10:
                require(pos == size and not starts[key], "late restore")
                positions[key] = pos
            pending = None
        elif code == 14:
            require(positions[key] == pos == size > 0 and key not in cached and key not in grants
                    and (key == 2 and pos == lengths[key] or key == 10 and pos < lengths[key]),
                    "unvalidated exemption")
            cached[key] = size
        elif code == 12:
            require(cold is owner is pending is None and not pos and not positions[key]
                    and key not in grants and key not in cached, "overlapping cold grant")
            cold = key
            grants[key] = seq
        elif code == 1:
            require(pending is None and owner in (None, key) and 0 < size <= 2048
                    and pos == positions[key] and pos + size <= lengths[key] and key not in released
                    and (cold == key if key not in cached else cold is None), "interleaved prefill")
            owner = key
            starts[key].append([seq, clock, pos, size])
            pending = code, key, pos, size
        elif code == 2:
            require(owner == key and pending and pending[:2] == (1, key)
                    and size == (0 if status else pending[3]) and pos == pending[2]+size,
                    "invalid prefill return")
            positions[key] = pos
            ends[key].append([seq, clock, status])
            pending = None
            if key == 10 and pos == counts["suffix"]:
                owner = None
        elif code == 13:
            require(owner == cold == key and pending is None and ends[key]
                    and pos == positions[key] and (status or pos == lengths[key])
                    and ends[key][-1][2] == status, "early release")
            released[key] = [seq, clock]
            cold = owner = None
        elif code == 3:
            require(cold is pending is None and owner not in keys and 9 not in keys
                    and all((k in released or k in cached) and credit > 0 and p == positions[k] >= lengths[k]
                            for k, p, credit, _ in rows), "decode inside cold turn or before readiness")
            if owner is not None:
                require(owner == 10 and ends[owner], "bad suffix")
                suffix_batches.append(seq)
            decode.append((seq, keys))
            pending = code, rows
        elif code == 4:
            require(pending and pending[0] == 3 and [r[0] for r in pending[1]] == keys, "decode pairing")
            for (k, after, advance, _), (_, before, credit, _) in zip(rows, pending[1], strict=True):
                require(after == before+advance and 0 <= advance <= credit, "credit or position drift")
                positions[k] = after
            pending = None
        elif code == 11:
            require(key != owner and (key in released or key in cached)
                    and (status or positions[key] >= lengths[key]), "premature retirement")
            retired[key] = [seq, clock]
        else:
            require(code in (5, 6), "unknown trace event")
    require(peak == 8 and len(admitted) == len(retired) == 12 and owner is pending is cold is None
            and list(grants) == [1, *sorted(PEERS), 9, 11, 12] and set(cached) == {2, 10}
            and not starts[2] and len(starts[10]) >= 3 and len(starts[11]) >= 3, "turn or cache coverage")
    first, second = starts[9]
    require(first[0] < second[0] == result["second"] and second[1] < result["disconnect"]
            <= ends[9][-1][1] <= released[9][1] <= retired[9][1]
            and grants[9] == result["seven"] < admitted[10] == result["eight"] < second[0]
            and retired[9][0] == result["retired"] < admitted[11], "disconnect outside second chunk")
    before = [n for n, ids in decode if set(ids) == PEERS and n < grants[9]]
    resumed = [n for n, ids in decode if set(ids) >= PEERS and n > released[9][0]]
    wide = [n for n, ids in decode if set(ids) == RESUMED and n > released[11][0]]
    require(before and resumed and wide, "missing six streams, resumption or eight-wide decode")
    require(suffix_batches and all(released[9][0] < n < released[11][0] for n in suffix_batches),
            "missing exempt suffix interval")
    return dict(records=seq, grants=[[k,v] for k,v in grants.items()], releases=[[k,v] for k,v in released.items()],
                turns=[dict(job=k, chunks=starts[k], ends=ends[k], cached=cached.get(k, 0))
                       for k in admitted], suffix_batches=suffix_batches, before=before[-1],
                resume=resumed[0], wide=len(wide), first_wide=wide[0], peak=peak,
                cancelled=retired[9], disconnect=result["disconnect"])


def replies(results, counts, mode):
    require(results["six"]["active"] == 6 and results["ninth"]["status"] == 429
            and results["ninth"]["body"]["error"]["code"] == "queue_full", "saturation")
    summary = {}
    for name in sorted(set(counts)-{"victim", "ninth"}):
        record = results[name]
        times, frames = zip(*record["frames"])
        require(record["status"] == 200 and len({f["id"] for f in frames}) == 1
                and list(times) == sorted(times) and record["start"] <= times[0] <= times[-1] <= record["done"],
                "broken SSE "+name)
        usage, = [f["usage"] for f in frames if f.get("usage")]
        terminal, = [f for f in frames if any(c.get("finish_reason") for c in f["choices"])]
        text = "".join(c["delta"].get("content") or "" for f in frames for c in f["choices"])
        timing = terminal["lie_timings"]
        require(text and usage["prompt_tokens"] == counts[name] and
                usage["completion_tokens"] == timing["decode_tokens"] > 0
                and timing["decode_mode"] == mode and timing["ssd_cached_tokens"] == 0
                and timing["prefill_tokens"]+timing["cached_tokens"] == counts[name], "timing "+name)
        summary[name] = dict(output=sha256(text.encode()).hexdigest(), generated=timing["decode_tokens"],
                             prompt=counts[name], cached=timing["cached_tokens"], calls=timing["prefill_calls"],
                             accepted=timing["mtp_accepted_tokens"], drafted=timing["mtp_drafted_tokens"])
    require(summary["full"]["cached"] == counts["seed"] and summary["full"]["calls"] == 0
            and summary["seed"]["output"] == summary["full"]["output"]
            and 0 < summary["suffix"]["cached"] < counts["suffix"]
            and all(not row["cached"] for k, row in summary.items() if k not in ("full", "suffix")),
            "unexpected reuse")
    return summary


def review(root, pin):
    def read(name):
        return json.loads((root/name).read_bytes())

    def digest(name):
        return sha256((root/name).read_bytes()).hexdigest()

    p = read("plan.json")
    server = p["assets"]["server"]
    require(digest("plan.json") == pin and digest("server") == server["sha256"]
            and digest("serve-staggered.py") == p["driver_sha256"] and digest("tokens.json") == p["tokens_sha256"]
            and [s["name"] for s in p["work"]] == ["preflight-server", "ar", "mtp"], "scope")
    trials = {}
    for step in p["work"]:
        mode = step["name"]
        cmd, result = read(mode+"-command.json"), read(mode+"-exit.json")
        expected = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                        TMPDIR=str(Path(server["path"]).parent))
        expected.update(step["env"])
        require(cmd == dict(argv=step["argv"], env=expected) and result["actual_exit_code"] == 0
                and result["error"] is None, mode+" invocation")
        if mode == "preflight-server":
            require(read(mode+".stdout") == server["identity"], "masked identity")
            continue
        require(read(mode+".argv.json") == p["qualification"]["argv"][mode]
                and read(mode+".server-exit.json") == {"exit": 0}, "server command")
        responses = read(mode+".result.json")
        summary = replies(responses, p["qualification"]["counts"], mode)
        witness = schedule((root/(mode+".server.log")).read_text().splitlines(), responses,
                           p["qualification"]["counts"])
        for index, name in ((1, "full"), (9, "suffix")):
            turn = witness["turns"][index]
            require(turn["cached"] == summary[name]["cached"] and len(turn["chunks"]) == summary[name]["calls"],
                    "cache trace mismatch")
        for suffix, total, cancelled in (("ready", 0, 0), ("final", 11, 1)):
            snapshot = read(f"{mode}.{suffix}.json")
            state = snapshot["scheduler"]
            require(snapshot["ready"] and snapshot["backend"]["build_id"] == server["identity"]["build_id"]
                    and snapshot["backend"]["mtp"] == (mode == "mtp")
                    and state["policy"] == "cold-exclusive" and state["max_active"] == 8
                    and state["completed"] == total and state["cancelled"] == cancelled
                    and all(state[k] == 0 for k in ("active", "queued", "output_blocked", "failed",
                                                   "output_validation_errors")), "retirement")
        calls = state["executor"]
        require(calls["cancel_during_prefill"] == 1 and
                calls["prefill_started"] == calls["prefill_returned"] == sum(len(t["chunks"]) for t in witness["turns"])
                and state["generated_tokens"] == sum(t["generated"] for t in summary.values()),
                "executor reconciliation")
        trials[mode] = dict(schedule=witness, replies=summary, trace=digest(mode+".server.log"),
                            results=digest(mode+".result.json"))
    return dict(plan_sha256=pin, trials=trials)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
