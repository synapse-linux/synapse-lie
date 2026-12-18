#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the two original Q4 HTTP trials and audit the separate short-shape fixture."""
import argparse
import json
import math
from pathlib import Path

from c8_http_turns_review import events
from spark_q4_slots import review_record
from spark_release import digest, release, require


def fixture(stdout):
    data = [json.loads(line) for line in stdout.splitlines()]
    require(len(data) == 12, "fixture coverage")
    records = []
    for i, n in enumerate((512, 739, 803, 1023)):
        words, times, guards = data[i*3:i*3+3]
        require(words == dict(rows=n, exact_bf16_words=n*11*3200), "BF16 coverage")
        require(guards["rows"] == n and guards["invalid_pick_suppressed"] is True
                and guards["upstream_fault_suppressed"] is True, "fault handling")
        require(times["rows"] == n, "timed shape")
        a, b = times["control_ms"], times["grouped_ms"]
        require(len(a) == len(b) == 2 and all(type(t) in (float, int) and math.isfinite(t)
                                             and t > 0 for t in a+b), "event times")
        require(all(y < x for x, y in zip(a, b)), "no matched gain in both orders")
        records.append({**words, **times, **guards})
    return records


def server_options(argv):
    """Preserve all controls except the scoped binary directory and private ports."""
    args = list(argv)
    args[0] = Path(args[0]).name
    for option in ("--port", "--management-port"):
        require(args.count(option) == 1, "private port")
        i = args.index(option)+1
        require(0 < int(args[i]) <= 65535, "port range")
        args[i] = "private"
    return args


def paired_intervals(before, after):
    def signature(row):
        return tuple(row[k] for k in ("job", "position", "rows", "status"))
    require(list(map(signature, before)) == list(map(signature, after)), "chunk protocol")
    return [dict(job=a["job"], position=a["position"], rows=a["rows"],
                 direct_ms=a["elapsed_ms"], grouped_ms=b["elapsed_ms"])
            for a, b in zip(before, after) if 512 <= a["rows"] < 1024 and not a["status"]]


def compare_outputs(before, after):
    for key in ("c1", "c8", "replies", "generated_tokens", "identical_selected_ids"):
        require(before[key] == after[key], "changed "+key)


def replacement_cost(trace):
    """Split the cold turn of job 11 into provider calls, prefix saves and other time."""
    calls = []
    captures = []
    grant = pending = None
    for _, clock, kind, status, rows in trace:
        if grant is not None:
            require(kind not in (3, 4), "decode inside cold turn")
        if rows[0][0] != 11 or kind not in (12, 1, 2, 7, 8, 13):
            continue
        require(not status and len(rows) == 1, "failed replacement")
        if kind == 12:
            require(grant is None, "duplicate grant")
            grant = clock
        elif kind in (1, 7):
            require(grant is not None and pending is None, "overlapping work")
            pending = kind, clock
        elif kind in (2, 8):
            require(pending and pending[0]+1 == kind and clock > pending[1], "unpaired work")
            (calls if kind == 2 else captures).append(clock-pending[1])
            pending = None
        else:
            require(grant is not None and pending is None and len(calls) == 5
                    and len(captures) == 2, "replacement coverage")
            duration = clock-grant
            remaining = duration-sum(calls)-sum(captures)
            require(remaining >= 0, "double counting")
            return dict(exclusive_ms=duration/1e6, provider_ms=sum(calls)/1e6,
                        capture_ms=[value/1e6 for value in captures], other_ms=remaining/1e6)
    raise ValueError("no release")


def compare(candidate, prior):
    base, old, control = release(prior)
    plan, new, result = release(candidate)
    review_record(base, old, control, 1024)
    review_record(plan, new, result, 512)
    raw = json.dumps(control, indent=2, sort_keys=True)+"\n"
    require(plan["control_sha256"] == digest(raw.encode())
            and plan["predecessor_plan"] == control["plan_sha256"]
            and plan["registry_sha256"] == control["registry_sha256"], "control identity")
    for key in ("assets", "boot", "gpu", "image", "models", "model_root", "original_lock",
                "counts", "cases", "guard_sha256", "thermal_profile", "memory_budget_mib"):
        require(plan[key] == base[key], "changed "+key)
    require(old["private-lib-hashes.txt"] == new["private-lib-hashes.txt"], "runtime libraries")
    require(set(result["binaries_sha256"]) == {"synapse-lie-server", "g01-q4-tail"}
            and json.loads(new["tail-identity.json"]) == dict(engine="spark-q4-grouped-prefill",
                                                              synthetic=True)
            and json.loads(new["short-numeric-exit.json"])["exit"] == 0, "fixture identity")
    numeric = fixture(new["short-numeric.stdout"])
    compare_outputs(control["diagnostic"], result["diagnostic"])
    pairs = {}
    for case in ("c1", "c8"):
        name = case+".argv.json"
        require(server_options(json.loads(old[name])) == server_options(json.loads(new[name])),
                "changed server settings")
        pairs[case] = paired_intervals(control["host_dispatch"][case]["prefill_intervals"],
                                       result["host_dispatch"][case]["prefill_intervals"])
    require([p["rows"] for p in pairs["c1"]] == [803, 803]
            and [p["rows"] for p in pairs["c8"]] == [739], "short prompt coverage")
    cold = {}
    for case, files, record in (("control", old, control), ("candidate", new, result)):
        cost = replacement_cost(events(files["c8.server.log"].splitlines()))
        require(cost["exclusive_ms"] == record["service"]["replacement_exclusive_ms"],
                "replacement duration")
        cold[case] = cost
    return dict(replacement=cold, control=control, candidate=result, control_sha256=plan["control_sha256"],
                synthetic_cuda_events=numeric, changed_owner_intervals=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.control), sort_keys=True, indent=2))
