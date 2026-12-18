#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the Q4 HTTP inventory and replay the trace audit without loading weights."""
import argparse
import hashlib
import json
from pathlib import Path

from report import check, read, sha
from seed_peers.serving import review

PLAN = "e7df583efb231e3acd1e1fd0d4260a8eb7dd35ae0f2a7c266e1c5c376674387d"
PHASES = ["reentry-q4-" + suffix for suffix in ("ar", "mtp", "split")]


def released_assets(scope, expected_plan, phases):
    """Verify retirement and integrity even when a phase stopped the run."""
    root = scope / "remote"
    plan = read(root / "plan.json")
    closure = read(root / "strong-closure.json")
    post = read(scope / "post-release.json")
    release = read(root / "release.json")
    check(sha(root / "plan.json") == sha(scope / "plan.json") == expected_plan
          and closure["plan_sha256"] == release["plan_sha256"] == expected_plan
          and release["strong_closure_sha256"] == sha(root / "strong-closure.json") == post["strong_sha256"]
          and post["release_sha256"] == sha(root / "release.json") and post["passed"]
          and post["scans"] == [dict(owned=[], kfd=[])] * 2 and not release["future_grant"]
          and closure["registry_owned"] and closure["retirement_passed"] and closure["model_metadata_unchanged"]
          and len(closure["scans"]) == 2 and all(not row["listening_ports"] and not row["kfd"]
              and not row["owned_pids"] and not any(row["groups"].values()) for row in closure["scans"]),
          "HTTP serving release")
    for filename, digest in closure["artifact_hashes"].items():
        path = root / filename
        check(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
              and sha(path) == digest, filename)
    check([w["name"] for w in plan["work"]] == ["preflight-trace", *phases]
          and sha(root / "review.py") == plan["review_sha256"]
          and sha(root / "driver.py") == plan["assets"]["driver"]["sha256"]
          and sha(root / "server-trace") == plan["assets"]["trace"]["sha256"]
          and read(root / "preflight-trace.stdout") == plan["assets"]["trace"]["identity"], "asset identity")
    return plan, closure, post


def inventory(scope, expected_plan=PLAN, phases=PHASES):
    root = scope / "remote"
    plan, closure, post = released_assets(scope, expected_plan, phases)
    for w in plan["work"]:
        status = read(root / (w["name"] + "-exit.json"))
        cmd = read(root / (w["name"] + "-command.json"))
        check(status["actual_exit_code"] == 0 and not status["error"] and cmd["argv"] == w["argv"]
              and status["peak_cpu_mc"] <= plan["cpu_limit_mc"]
              and all(cmd["env"].get(k) == v for k, v in w["env"].items()), "execution drift")
    return dict(plan_sha256=expected_plan, strong_sha256=post["strong_sha256"], release_sha256=post["release_sha256"],
                files=len(closure["artifact_hashes"]), server_sha256=plan["assets"]["trace"]["sha256"],
                review_exit=read(root / "review-exit.json")["actual_exit_code"], failure=closure["failure"])


def tokens(root, phase, trial):
    replies = [trial["single_before"], *trial["cancelled"]["completed"],
               *trial["busy"]["completed"], trial["single_after"]]
    sizes = [24] + [80] * 6 + [24] + [96] * 6 + [48, 48, 24]
    rows = []
    for reply, count in zip(replies, sizes, strict=True):
        prefix = reply["id"] + ".0."
        check(Path(prefix).name == prefix, "invalid response ID")
        prompt, output = (read(root / (phase + "-witness") / (prefix + kind + ".json"))
                          for kind in ("prompt", "output"))
        usage = reply["usage"]
        check(len(prompt) == usage["prompt_tokens"] and len(output) == usage["completion_tokens"] == count
              and len(prompt) + count == usage["total_tokens"], "request token accounting")
        rows.append([reply["case"], prompt, output])
    check(rows[0] == rows[-1], "C1 prompt or output changed after C8")
    check(sum(sizes) == trial["final"]["generated_tokens"], "final generation accounting")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def report(scope):
    check(__debug__, "Trace assertions must be enabled")
    root = scope / "remote"
    result = inventory(scope)
    check(result["review_exit"] == 0 and result["failure"] is None, "serving review failed")
    original = read(root / "serving-review.json")
    check(original["plan_sha256"] == PLAN, "review plan")
    phases = {}
    for name in PHASES:
        trial = read(root / (name + ".result.json"))
        status = read(root / (name + "-exit.json"))
        row = review(root, name)
        check(row == original["phases"][name], "frozen review differs")
        row.update(peak_cpu_mc=status["peak_cpu_mc"], trace_sha256=sha(root / (name + ".trace.jsonl")),
                   completed_tokens=trial["final"]["generated_tokens"], tokens_sha256=tokens(root, name, trial))
        phases[name] = row
    check(len({row["tokens_sha256"] for row in phases.values()}) == 1, "AR/MTP input or output mismatch")
    result.update(phases=phases)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.scope), sort_keys=True, indent=2))
