#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare already-validated Q4 streams, keeping speculative counters mode-local."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from automatic_profile import RUN, late, report
from report import check, read


def streams(evidence, mode, arm, pair):
    directory = late.horizon.RUN if arm == "fixed" else RUN
    path = evidence / directory / "remote" / f"timing-q4-{mode}-{arm}-{pair}.jsonl"
    jobs = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["event"] == "job"]
    check(len(jobs) == 10 and all(len(j["output_ids"]) == 128 for j in jobs), path.name)
    return [(job["output_ids"], [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens",
                                                   "decode_calls")]) for job in jobs]


def cross_check(traces):
    keys = {(m, a, p) for m in ("ar", "mtp") for a in ("base", "trial", "fixed") for p in "ab"}
    check(set(traces) == keys and all(len(walk) == 10 for walk in traces.values()),
          "incomplete comparison")
    rows = []
    for i in range(10):
        ids = {}
        deltas = {}
        for arm in ("fixed", "trial", "base"):
            ar = traces["ar", arm, "a"][i]
            mtp = traces["mtp", arm, "a"][i]
            check(ar == traces["ar", arm, "b"][i] and mtp == traces["mtp", arm, "b"][i],
                  "repetition drift")
            check(ar[0] == mtp[0] and ar[1] == [0, 0, 128], "mode drift")
            ids[arm] = ar[0]
            deltas[arm] = mtp[1]
        check(ids["fixed"] == ids["trial"] and deltas["fixed"] == deltas["trial"],
              "trial differs from explicit control")
        changed = [j for j, (a, b) in enumerate(zip(ids["base"], ids["fixed"], strict=True)) if a != b]
        first = changed[0] if changed else None
        rows.append(dict(frontier=(i+1)*2048, first_index=first, changed=len(changed),
                         first_ids=None if first is None else [ids[k][first] for k in ("base", "fixed")],
                         draft_accept_calls={k: deltas[k] for k in ("base", "fixed")}))
    return rows


def replay(evidence, validation):
    # Re-run both original chain-of-custody checks before joining their JSONL files.
    original = report(evidence, validation)
    check(original == read(validation / "g01-halo-q4-automatic-profile-2026-12-17.json"),
          "automatic evidence drift")
    traces = {(m, a, p): streams(evidence, m, a, p) for m in ("ar", "mtp")
              for a in ("base", "trial", "fixed") for p in "ab"}
    return dict(frontiers=cross_check(traces), streams=sum(map(len, traces.values())),
                inputs={run: sha256((evidence / run / "plan.json").read_bytes()).hexdigest()
                        for run in (RUN, late.horizon.RUN)})


if __name__ == "__main__":
    print(json.dumps(replay(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
