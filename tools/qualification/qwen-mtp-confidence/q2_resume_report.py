#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the cold Q2 C8 handoff diagnostics, including the failed first review."""
import argparse
import json
from pathlib import Path

from c1_attention import closed_inventory, release
from c8_pending_head import delta_bytes, volume_delta
from halo_storage import budget, inventory
from q2_ssd_restart import digest
from q2_ssd_row_report import WINDOW as REFERENCE, PLAN as REFERENCE_PLAN
from q2_ssd_rows import witness
from q2_transition_report import decisions, load_streams
from report import check, read, sha

FIRST = "6c974f2ee888bec41e2aefe8cf119cae837106f5137bdc45a341899f54e592c4"
TAIL = "c810a6a2325e8fa82c418d7932c077c3517325b272acaf15c6647c0b1aab079b"
REJECT = "bbbd9011bbda7a0fd53a3215e1b88db8cb5d6374aca18bf943e994bd061f5f05"
WINDOW = "g01-q2-mtp-resume-c8-20261217-r"
FLAG = "LIE_DIAG_QWEN_Q2_C8_RESUME"


def storage(remote, plan):
    policy = plan["retention"]
    before = remote.parents[1] / Path(policy["source"]).parent.name / "remote"
    info = read(remote / "storage.json")
    check(sha(before / "bench") == policy["base_sha256"] and
          sha(before / "release.json") == policy["source_release"] and
          sha(before / "strong-closure.json") == policy["source_strong"] and
          info["source"] == policy["source"] and info["quota"] == 0 and
          info["method"] == "FICLONE+delta", "stage lineage")
    changed = delta_bytes(before / "bench", remote / "bench")
    used = inventory(remote)
    check(changed == info["changed_bytes"] and used <= policy["max_run_bytes"], "storage totals")
    budget(policy, info["before_bytes"])
    start = (remote.parent / "space.log").read_text().splitlines()[-1]
    end = (remote.parent / "space-settled.log").read_text()
    change = volume_delta(start, info["before_bytes"], end, policy["min_free_bytes"])
    return dict(binary_bytes_rewritten=changed, logical_bytes=used, available_at_admission=info["before_bytes"],
                free_change_bytes=change, free_after_bytes=info["before_bytes"] + change)


def handoffs(streams, order, enabled, markers):
    """Match the C controller's rewind to the previous committed group for this user."""
    events = []
    for user, history in zip(order, streams, strict=True):
        for prev, row in zip(history, history[1:]):
            if prev[2] <= 1 or row[2] != 1 or row[5] < 2:
                continue
            check(prev[10] == prev[12] == row[9] == 1 and prev[14] == row[4] and
                  row[8] == row[12] == int(enabled) and row[6] == 1 + int(enabled),
                  "wrong handoff")
            events.append(dict(group=row[0], user=user, offset=row[4]-2048, previous_base=prev[4],
                               previous_accepted=prev[13], drafted=row[12], accepted=row[13]))
    events.sort(key=lambda e: e["group"])
    expected = [[e["previous_base"], 2048+e["offset"], e["previous_base"], 1, 1, 0] for e in events]
    check(markers == (expected if enabled else []), "rewind witness")
    return events


def trial(remote, plan, step, reference, order, enabled):
    name = step["name"]
    check(step["env"][FLAG] == str(int(enabled)) and
          "--report-output-drift" in step["argv"], "wrong command")
    records = list(map(json.loads, (remote / (name+".jsonl")).read_bytes().splitlines()))
    identity = dict(plan["expected"]["identity"], output_drift_policy="report",
                    build_id=plan["assets"]["bench"]["identity"]["build_id"])
    check(records[0] == identity and records[-1] == dict(event="complete", exit_code=0) and
          identity["cache_policy"] == "off" and identity["mode"] == "mtp", "bench identity")
    sample, = [r for r in records if r["event"] == "sample"]
    jobs = [r for r in records if r["event"] == "job"]
    prompts = [r for r in records if r["event"] == "input"]
    check(sample["cache_hits"] == sample["ssd_hits"] == 0 and len(jobs) == 8, "cold load")
    for slot, (user, prompt, job) in enumerate(zip(order, prompts, jobs, strict=True)):
        original, output = reference[user]
        check(prompt["user"] == job["user"] == slot and prompt["physical_ids"] == original and
              len(original) == job["prefill_tokens"] == 2048 and job["cached_tokens"] == 0 and
              job["finish"] == "length" and job["output_ids"] == output and len(output) == 128,
              "reference mismatch")
    lines = (remote / (name+".stderr")).read_text().splitlines()
    markers = [json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith("G01_RESUME ")]
    streams = witness(lines, jobs, sample)
    peak = read(remote / (name+"-exit.json"))["peak_cpu_mc"]
    check(0 < peak <= plan["cpu_limit_mc"], "CPU temperature")
    tail = {}
    for user, stream in zip(order, streams, strict=True):
        steps = [[row[4]-2048, row[12], row[13]] for row in stream if row[2] == 1]
        if steps:
            tail[str(user)] = steps
    return dict(peak_cpu_mc=peak, rows=len(jobs), batches=sample["decode_batches"], singles_by_user=tail,
                singles=sample["decode_single_calls"], accepted=sum(j["mtp_accepted_tokens"] for j in jobs),
                drafted=sum(j["mtp_drafted_tokens"] for j in jobs),
                events=handoffs(streams, order, enabled, markers))


def reconcile(streams):
    """Compare only shared positions. An accepted draft skips the next anchor."""
    at = {}
    for name, (_, hits, users) in streams.items():
        for user, history in enumerate(users):
            for i, row in enumerate(history):
                group_tail = bool(i and history[i-1][10] and row[9] and row[5] > 1)
                point = at.setdefault((user, row[4]-2048), {})
                check(name not in point, "repeated anchor")
                point[name] = (row[5], row[12], row[13], group_tail, hits)
    skipped, differences = [], []
    for (user, offset), point in sorted(at.items()):
        missing = streams.keys() - point.keys()
        if missing:
            preceding = at.get((user, offset-1), {})
            check(all(name in preceding and preceding[name][2] == 1 for name in missing),
                  "missing anchor without an acceptance")
            skipped.append(dict(user=user, offset=offset, skipped=len(missing)))
        values = set(point.values())
        if len({(draft, accepted) for _, draft, accepted, _, _ in values}) == 1:
            continue
        check(len({accepted for _, draft, accepted, _, _ in values if draft}) == 1,
              "inconsistent acceptance at the same frontier")
        for name, (grant, draft, accepted, tail, hits) in point.items():
            check(draft == int(not tail) and grant > 1, "unexplained proposal change")
            if tail:
                peers = sorted(k for k, item in point.items() if item[:2] == (grant, 1))
                check(peers and not accepted, "missing matched grant")
                differences.append(dict(user=user, offset=offset, phase=name, hits=hits,
                                        grant=grant, peers=peers))
    return dict(frontiers=len(at), unequal_grants=sum(len({r[0] for r in p.values()}) > 1
                for p in at.values()), skipped=skipped, differences=differences)


def report(evidence):
    _, streams = load_streams(evidence)
    gaps = reconcile(streams)
    check({(x["phase"], x["user"], x["offset"]) for x in gaps["differences"]} ==
          {(x["phase"], x["user"], x["offset"]) for _, x in decisions(streams) if x},
          "unmatched transition")
    ref, _, _ = release(evidence / REFERENCE, REFERENCE_PLAN)
    path = evidence / REFERENCE / "remote" / "q2-16k-cold.jsonl"
    log = list(map(json.loads, path.read_bytes().splitlines()))
    reference = [(p["physical_ids"], j["output_ids"]) for p,j in zip(
        (r for r in log if r["event"] == "input"), (r for r in log if r["event"] == "job"), strict=True)]
    result = {}
    predecessor = None
    matched = 0
    for i, pin in enumerate((FIRST, TAIL, REJECT), 1):
        root = evidence / (WINDOW + str(i))
        remote = root / "remote"
        plan, failure, seal = closed_inventory(root, pin, predecessor)
        predecessor = seal
        if i == 1:
            check(failure == "Independent review failed" and
                  read(remote / "review-exit.json")["actual_exit_code"] == 1 and
                  "output_drift_policy" not in plan["expected"]["identity"] and
                  (remote / "review.stderr").read_text().splitlines()[-1] ==
                  "ValueError: q2-mtp-off-bench changed identity ['output_drift_policy']", "first failure")
        else:
            _, reviewed, _ = release(root, pin)
            check(reviewed == read(root / "offline-review.json") and reviewed["both_exercised"] and
                  reviewed["witness_verified"] and reviewed["exact_outputs"] and
                  not reviewed["timings_ok"] and
                  plan["expected"]["identity"]["output_drift_policy"] == "report", "tail review")
        order = plan["qualification"].get("original_users", list(range(8)))
        tokens = [token for user in order for token in reference[user][0]]
        check(sorted(order) == list(range(8)) and plan["model_assets"] == ref["model_assets"] and
              read(remote / "tokens.json") == tokens and digest(tokens) == plan["qualification"]["physical_sha256"]
              and sha(root / "proof.json") == plan["proof"] and
              sha(root / "observe-transition.c") == plan["qualification"]["resume"] ==
              sha(Path(__file__).parent / "seed_peers/observe-transition.c"), "lineage")
        _, control, candidate = plan["work"]
        check(candidate["env"] == dict(control["env"], **{FLAG: "1"}), "unexpected setting")
        arms = {key: trial(remote, plan, step, reference, order, key == "on")
                for key, step in (("off", control), ("on", candidate))}
        disk = storage(remote, plan)
        matched += sum(a["rows"] * 128 for a in arms.values())
        if i > 1:
            check(disk["binary_bytes_rewritten"] == 0, "rewritten executable")
            fields = ("user", "offset", "previous_base", "previous_accepted")
            check([[e[k] for k in fields] for e in arms["off"]["events"]] ==
                  [[e[k] for k in fields] for e in arms["on"]["events"]], "unmatched handoff")
            for arm, review in zip(arms.values(), reviewed["trials"], strict=True):
                check(any(e["previous_accepted"] == int(i == 2) for e in arm["events"]) and
                      all(arm[k] == review[k] for k in ("batches", "singles", "drafted", "accepted")),
                      "missing tail or wrong accounting")
        result[root.name] = dict(seal=seal, original_failure=failure, original_users=order,
                                 disk=disk, **arms)
    disks = [row["disk"] for row in result.values()]
    delta = disks[-1]["free_after_bytes"] - disks[0]["available_at_admission"]
    return dict(reference=REFERENCE_PLAN, original_ids_matched=matched, timing_claim=False, windows=result,
                historical_controls=gaps,
                free_change_bytes=delta, between_windows_bytes=delta-sum(s["free_change_bytes"] for s in disks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), sort_keys=True, indent=2))
