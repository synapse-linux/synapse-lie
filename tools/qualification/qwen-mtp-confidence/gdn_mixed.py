# SPDX-License-Identifier: MIT
"""Replay mixed greedy responses and a real disconnect inside eight-way decode."""
import hashlib
import json

from gdn_handoff import handoff, physical_outputs
from seed_peers.serving import stream, trace


def disconnect_proof(events, records, victim, job, enabled):
    sent, closed = victim["sent_ns"], victim["closed_ns"]
    stamps = victim["frames"]
    assert len(stamps) == 8 and sorted(stamps) == stamps and stamps[-1] <= sent <= closed
    done = next(e for e in events if e["kind"] == "retired" and e["rows"][0][0] == job)
    assert done["status"] == 4 and done["ns"] >= sent
    wide = [e for e in events if e["kind"] == "decode_end" and len(e["rows"]) == 8
            and job in {r[0] for r in e["rows"]}]
    assert wide and wide[0]["ns"] < sent and wide[-1]["serial"] < done["serial"]
    remaining = {r[0] for r in wide[-1]["rows"]} - {job}
    narrow = next(e for e in events if e["kind"] == "decode_begin" and e["serial"] > done["serial"])
    assert {r[0] for r in narrow["rows"]} == remaining and len(remaining) == 7
    end = next(e for e in events if e["kind"] == "decode_end" and e["serial"] > narrow["serial"])
    assert all(r[2] > 0 and r[3] == 0 for r in end["rows"])
    result = dict(width_eight=len(wide), retired=done["serial"], resumed=end["serial"],
                  retire_ns=done["ns"]-sent)
    if enabled:
        # All eight banks must be pending at the client boundary. Inferring
        # one client's state from an arbitrary accepted peer is insufficient.
        markers = [line.split() for line in records]
        at_close = {}
        for r in markers:
            if int(r[2]) <= sent and r[3] != "decode":
                at_close[r[4]] = int(r[8])
        assert len(at_close) == 8 and all(at_close.values())
        applied = [r[4] for r in markers if r[3] == "flush" and narrow["ns"] <= int(r[2]) <= end["ns"]]
        assert len(applied) == len(set(applied)) == 7 and set(applied) < set(at_close)
        result.update(pending_at_disconnect=len(at_close), applied_on_return=len(applied))
    return result


def mixed_review(root, name):
    assert __debug__
    def load(suffix):
        return json.loads((root / (name + suffix)).read_bytes())

    sample = load(".result.json")
    assert load(".server-exit.json")["returncode"] == 0
    assert sample["witness"] and sample["policy"] == "cold-exclusive"
    assert sample["mode"] == ("ar" if name.endswith("-ar") else "mtp")
    enabled = name.endswith("-pair")
    lines = (root / (name + ".trace.jsonl")).read_text().splitlines()
    events = [json.loads(line) for line in lines[:-1]]
    jobs = [e["rows"][0][0] for e in events if e["kind"] == "admitted"]
    assert len(jobs) == 18
    victim = jobs[-2]
    _, _, _, releases, retired, decodes = trace(lines, decode_cancel=victim)
    assert all(releases[j]["status"] == 0 and retired[j]["status"] == 4*(j == victim) for j in jobs)
    cut = sample["cut_ns"]
    assert max(retired[j]["ns"] for j in jobs[:9]) < cut < releases[jobs[9]]["ns"]
    assert any(set(group) == set(jobs[1:9]) for _, group in decodes)
    replies = [sample["single_before"], *sample["mixed"], *sample["survivors"], sample["single_after"]]
    assert len(sample["mixed"]) == 8 and len(sample["survivors"]) == 7
    directory = root / (name + "-witness")
    outputs = [stream(r) for r in replies]
    physical = physical_outputs(directory, replies)
    mapped = [json.loads((directory / (r["id"]+".0.witness.json")).read_bytes())["job_id"] for r in replies]
    assert mapped[0] == jobs[0] and mapped[-1] == jobs[-1] and set(mapped) == set(jobs)-{victim}
    assert set(mapped[1:9]) == set(jobs[1:9]) and sample["victim"]["id"] not in {r["id"] for r in replies}
    for key, count, cancelled in (("middle", 9, 0), ("drained", 16, 1), ("final", 17, 1)):
        state = sample[key]
        assert state["completed"] == count and state["cancelled"] == cancelled
        assert all(state[field] == 0 for field in ("active", "queued", "failed", "output_blocked",
                                                   "output_validation_errors"))
    executor = sample["final"]["executor"]
    assert executor["decode_started"] == executor["decode_returned"] == len(decodes)
    assert executor["prefill_started"] == executor["prefill_returned"]
    counters = sample["middle"]["executor"]
    drafted, accepted = counters["mtp_drafted_tokens"], counters["mtp_accepted_tokens"]
    assert (drafted == accepted == 0 if sample["mode"] == "ar" else drafted > accepted > 0)
    records = [line for line in (root / (name + ".server.log")).read_text().splitlines()
               if "G01_GDN" in line]
    early = [line for line in records if int(line.split()[2]) < cut]
    later = records[len(early):]
    mixed = handoff([e for e in events if e["ns"] < cut], early, enabled, require_tail=False)
    cancel = handoff([e for e in events if e["ns"] >= cut], later, enabled, offset=len(early))
    if enabled:
        assert mixed["keep_two"] and mixed["keep_one"]
    proof = disconnect_proof(events, later, sample["victim"], victim, enabled)
    return dict(physical=physical, text_sha256=hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                mixed=mixed, cancel=cancel, disconnect=proof, completed=len(replies),
                before_disconnect_drafted=drafted, before_disconnect_accepted=accepted)
