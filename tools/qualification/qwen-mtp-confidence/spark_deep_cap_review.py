#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the private low-budget arm against the released three-server control."""
import argparse
import json
from pathlib import Path

from spark_deep_http_review import client_memory, review, trial
from spark_release import digest, release, require

LIMIT = 750000000


def observations(log):
    """Use only the layouts attached to prompt calls, excluding cohort sizing."""
    sizes = {}
    frontier = None
    for line in log.splitlines():
        if line.startswith("G01_HTTP begin "):
            frontier = int(line.split()[2])
        elif line.startswith("G01_HTTP end "):
            frontier = None
        elif frontier and line.startswith("G01_QSA pp "):
            n, _, _, size, _, _ = map(int, line.split()[2:])
            require(sizes.setdefault((frontier, n), size) == size, "conflicting layouts")
    return sizes


def predict(generic, guarded):
    require(generic.keys() == guarded.keys(), "different control shapes")
    expected = {}
    drops = []
    for shape, requested in guarded.items():
        retry = requested > LIMIT
        actual = generic[shape] if retry else requested
        require(actual <= LIMIT, "control does not fit after retry")
        expected[shape] = (6 if retry else 7, actual)
        if retry:
            n, chunk = shape
            drops.append(dict(frontier=n, rows=chunk, requested_bytes=requested, retry_bytes=actual))
    require([(r["frontier"], r["rows"]) for r in drops] == [(n, 2048) for n in range(133120, 147457, 2048)]
            and expected.get((149067, 1611)) == (7, 643923968), "predicted boundary or tail")
    return expected, drops


def lifetimes(log, observe_close):
    """The last live slot closes the shared runtime before the separate follow-up."""
    calls = []
    grants = []
    closed = []
    last_decode = 0
    seq = job = None
    for line in log.splitlines():
        if line.startswith("G01_HTTP trace "):
            seq, kind, _, _, key, *_ = map(int, line.split()[2:])
            if kind == 1:
                job = key
            if kind == 2:
                job = None
            if kind == 4:
                last_decode = seq
        elif line.startswith("G01_BUDGET "):
            require(job in (1, 10), "runtime started outside first or final prompt")
            calls.append(job)
            grants.append(list(map(int, line.split()[1:])))
        elif line.startswith("G01_RUNTIME "):
            require(line == "G01_RUNTIME retired" and job is None and last_decode
                    and len(calls) == len(closed)+1, "unexpected retirement")
            closed.append(last_decode)
            last_decode = 0
    require(calls == [1, 10] and grants[0] == grants[1] and len(closed) == (2 if observe_close else 0),
            "runtime lifetime count or budget")
    return grants, closed


def attempt(root, ref, old, controls, prior, observe_close):
    plan, files, info = release(root)
    require(ref["passed"] and digest((json.dumps(ref, indent=2, sort_keys=True)+"\n").encode())
            == plan["reference_hash"] and prior["plan_sha256"] == plan["predecessor_plan"]
            and prior["registry_sha256"] == plan["registry_sha256"]
            and plan["cases"] == [["guarded", "ON", 8]] and set(info["binaries_sha256"]) == {"server-ON"}
            and all(plan[k] == old[k] for k in ("models", "boot", "gpu", "image", "reserve_gib")),
            "control identity")
    identity = json.loads(files["identity-ON.json"])
    require(identity["build_id"] == plan["commit"] and identity["engine"] == "qwen4exp-cuda"
            and identity["ownership"] == "lie-owned-c17-cuda" and not identity.get("synthetic")
            and not json.loads(files["masked-build-exit.json"])["exit"]
            and "--wrap=lie_cuda_qwen4exp_runtime_create" in files["link-ON.txt"], "private build")
    for item in ("flags-ON.txt", "executor-ON.txt", "masked-ON.txt"):
        require(files[item].replace(plan["commit"], old["commit"]) == controls[item], "option drift "+item)
    drivers = ["spark_deep_http.py", "c8_http_turns.py", "spark-workspace-cap.c"]
    if observe_close:
        require("--wrap=lie_cuda_qwen4exp_runtime_close" in files["link-ON.txt"], "no close observer")
        drivers.append("spark-workspace-retire.c")
    for driver in drivers:
        key = "tools/qualification/qwen-mtp-confidence/"+driver
        require(digest(Path(__file__).with_name(driver).read_bytes()) == plan["source_files"][key]
                and (driver.endswith(".c") or plan["source_files"][key] == old["source_files"][key]),
                "source mismatch")
    budgets, closed = lifetimes(files["guarded.server.log"], observe_close)
    original, reserved, cap = budgets[0]
    require(0 < reserved and reserved+cap < original and cap == LIMIT, "cap or cohort budget")
    require(not any("G01_RUNTIME " in row and row != "G01_RUNTIME retired"
                    for row in files["guarded.server.log"].splitlines()), "unexpected runtime marker")
    expected, drops = predict(observations(controls["generic.server.log"]),
                              observations(controls["guarded.server.log"]))
    arm, replies, ids = trial(plan, files, "guarded", "ON", 8, expected)
    client_memory(plan, files, {"guarded": arm})
    require(replies == ref["reference"] and ids == ref["physical_to_selected"], "different outputs or prompts")
    frozen = dict(caps=budgets, drops=[r["frontier"] for r in drops],
                  matched_protocol=observe_close, quality=True)
    if observe_close:
        frozen["lifecycle"] = ["G01_BUDGET", "G01_RUNTIME"]*2
    require(info["exit"] == int(not observe_close) and json.loads(files["review.json"]) == frozen,
            "unexpected frozen review result")
    info["runtime_start_jobs"] = [1, 10]
    info["retirements_after_decode_event"] = closed if observe_close else None
    info.update(original_workspace_bytes=original, cohort_reserved_bytes=reserved,
                bounded_transient_bytes=cap, reference_sha256=plan["reference_hash"],
                retry_windows=drops, tail=dict(frontier=149067, rows=1611, mask=7, bytes=643923968),
                exact_streams=len(ids), exact_tokens=ref["selected_tokens"],
                both_labels_in_order=replies["archive"]["both_labels_in_order"], diagnostic=arm)
    return info


def verify(root, previous):
    ref = review(previous)
    old, controls, _ = release(previous)
    first = root.with_name("g01-spark-deep-cap-20261218-r1")
    failed = attempt(first, ref, old, controls, ref, False)
    outcome = attempt(root, ref, old, controls, failed, True)
    outcome["failed_first_review"] = failed
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.scope, args.control), sort_keys=True, indent=2))
