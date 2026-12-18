#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the repaired server's bench with the first four release-allocation blocks."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

from report import check, read, sha


FIRST = "58c3c74f96a8199c34afea0923aeae0032fdbf811bd0bb7a4bf4c28ba5118a07"
WALK = "499fc9a7e39d7600fd19d275de9a044369ee351dbf4c4902d9f7602a7a7457e0"
PRIOR = "f78af418bc0be3e0776ec6bd253ba960deac4a99b7d865ee5152e6df39fa2756"
CELLS = ("q2-ar", "q2-mtp", "q4-ar", "q4-mtp")
ORDER = (("ref-a", "reference"), ("new-a", "candidate"), ("new-b", "candidate"), ("ref-b", "reference"))


def inventory(scope, expected):
    root = scope / "remote"
    plan = read(root / "plan.json")
    post = read(scope / "post-release.json")
    closure = read(root / "strong-closure.json")
    release = read(root / "release.json")
    check(expected == sha(root / "plan.json") == sha(scope / "plan.json")
          == closure["plan_sha256"] == release["plan_sha256"]
          and release["strong_closure_sha256"] == post["strong_sha256"] == sha(root / "strong-closure.json")
          and sha(root / "release.json") == post["release_sha256"]
          and post["passed"] and post["scans"] == [dict(owned=[], kfd=[])]*2
          and not closure["failure"] and closure["registry_owned"] and closure["retirement_passed"]
          and closure["model_metadata_unchanged"] and not release["future_grant"]
          and len(closure["scans"]) == 2 and all(not row["owned_pids"] and not row["kfd"]
          and not any(row["groups"].values()) for row in closure["scans"]), "unverified window")
    for name, digest in closure["artifact_hashes"].items():
        check(Path(name).name == name and not (root / name).is_symlink() and sha(root / name) == digest, name)
    for key in ("reference", "candidate"):
        asset = plan["assets"][key]
        check(sha(root / ("bench-"+key)) == asset["sha256"]
              and read(root / ("preflight-"+key+".stdout")) == asset["identity"], "masked build mismatch")
    for w in plan["work"]:
        phase = w["name"]
        cmd = read(root / (phase+"-command.json"))
        status = read(root / (phase+"-exit.json"))
        check(cmd["argv"] == w["argv"] and cmd["env"] == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C",
              LD_LIBRARY_PATH="/opt/rocm/lib", **w["env"]) and status == closure["phases"][phase]
              and not status["error"] and status["actual_exit_code"] == 0
              and status["peak_cpu_mc"] <= plan["cpu_limit_mc"], phase)
    check(closure["phases"]["review"]["actual_exit_code"] == 0
          and sha(root / "review.py") == plan["review_sha256"]
          and sha(root / "tokens.json") == plan["tokens_sha256"]
          and sha(root / "matched-comparison.json") == sha(scope / "offline-review.json"), "review drift")
    return plan, dict(plan=expected, files=len(closure["artifact_hashes"]), at=release["at"],
                      strong=post["strong_sha256"], release=post["release_sha256"])


def verify_point(point, job, index):
    prefix = index * 2048
    check(point["point"] == index and point["prompt_tokens"] == job["prompt_tokens"] == 2048 + prefix
          and point["cached_tokens"] == prefix and point["prefill_tokens"] == job["prefill_tokens"] == 2048
          and point["output_tokens"] == job["output_tokens"] == len(job["output_ids"]) == 128
          and job["finish"] == "length" and not job["warmup"] and job["prefill_calls"] == 1
          and point["restore_method"] == ("snapshot" if index else "none")
          and job["checkpoint_replayed_tokens"] == point["replayed_tokens"] == 0
          and point["prefill_scope"] == "core_sync_elapsed", "wrong incremental work")
    for name, count in (("prefill", 2048), ("decode", 128)):
        elapsed = job["checkpoint_"+name+"_ns"]
        check(elapsed == point[name+"_ns"] and elapsed > 0
              and isclose(count*1e9/elapsed, point[name+"_tps"], rel_tol=1e-8), "timer drift")


def series(root, name, revision, tokens, depth):
    records = [json.loads(s) for s in (root / (name+".jsonl")).read_bytes().splitlines()]
    identity, = [r for r in records if r["event"] == "identity"]
    expected = dict(build_id=revision, suite="corpus-walk-core", measurement_contract="core-corpus-walk-v2",
                    mode="mtp" if "-mtp-" in name else "ar", users=1, ctx_start=2048, ctx_max=depth,
                    context_capacity=262273, rope_scaling="yarn2", step_incr=2048, prefill_chunk=2048,
                    live_session_cache=False, cache_policy="off", prefix_cache_bytes=0, output_limit=128,
                    eos_policy="ignore", input_kind="physical-tokens", diagnostics_enabled=False,
                    repetitions=1, warmups=0, frontier_count=depth//2048)
    check(all(identity.get(k) == v for k, v in expected.items()) and records[-1]["event"] == "complete"
          and records[-1]["exit_code"] == 0, "workload mismatch")
    inputs, jobs, points = ([r for r in records if r["event"] == event] for event in ("input", "job", "walk_point"))
    check(len(inputs) == len(jobs) == len(points) == depth//2048, "missing frontiers")
    result = []
    for i in range(4):
        job = jobs[i]
        check(inputs[i]["physical_ids"] == tokens[:2048*(i+1)], "input mismatch")
        verify_point(points[i], job, i)
        drafted, accepted = job["mtp_drafted_tokens"], job["mtp_accepted_tokens"]
        check(0 <= accepted <= drafted and bool(drafted) == (expected["mode"] == "mtp"), "draft accounting")
        result.append(dict(pp=2048e9/job["checkpoint_prefill_ns"], tg=128e9/job["checkpoint_decode_ns"],
                           ids=job["output_ids"], drafted=drafted, accepted=accepted))
    return result


def contrast(samples):
    a, b, c, d = samples
    check(all(value > 0 for value in samples), "invalid rate")
    return dict(control=[a, d], repaired=[b, c], change_pct=100*(median((b,c))/median((a,d))-1),
                pairs_pct=[100*(b/a-1), 100*(c/d-1)], spread_pct=100*(max(a,d)/min(a,d)-1),
                separated_loss=max(b,c) < 0.97*min(a,d))


def pressure(status):
    """Whole-command host observations, never a phase attribution."""
    before, after = (status[k]["counters"] for k in ("vm_before", "vm_after"))
    delta = {key: after[key] - before[key] for key in ("pgmajfault", "pgscan_kswapd", "pswpout")}
    check(min(delta.values()) >= 0, "counter reset")
    return dict(seconds=status["seconds"], peak_cpu_mc=status["peak_cpu_mc"],
                lowest_available_bytes=status["lowest_available_memory_bytes"], system_delta=delta)


def replay(scope, archive, expected=FIRST):
    plan, receipt = inventory(scope, expected)
    old, historical = inventory(archive, WALK)
    control, candidate = [plan["assets"][k] for k in ("reference", "candidate")]
    check(plan["previous_walk"] == WALK and plan["previous_abba"] == PRIOR
          and control["sha256"] == old["assets"]["candidate"]["sha256"]
          and plan["model_assets"] == old["model_assets"] and plan["asset_input_sha256"] == old["tokens_sha256"],
          "different control or model")
    tokens = read(scope / "remote/tokens.json")
    check(len(tokens) == 8192 and tokens == read(archive / "remote/tokens.json")[:8192], "different corpus")
    phases = [cell+"-"+tag for cell in CELLS for tag, _ in ORDER]
    check([w["name"] for w in plan["work"][2:]] == phases, "unexpected run order")
    frozen = read(scope / "offline-review.json")
    results = {}
    for cell in CELLS:
        old_series = series(archive / "remote", cell+"-new-a", control["identity"]["build_id"], tokens, 262144)
        cases = [series(scope / "remote", cell+"-"+tag,
                        plan["assets"][role]["identity"]["build_id"], tokens, 8192) for tag, role in ORDER]
        rows = []
        for i, original in enumerate(old_series):
            entries = [r[i] for r in cases]
            row = dict(frontier=(i+1)*2048, prior_pp=original["pp"], prior_tg=original["tg"],
                       prior_spread_pct=plan["prior_control_spread_pct"][cell][i])
            for key in ("pp", "tg"):
                rates = contrast([v[key] for v in entries])
                observed = frozen["cases"][cell]["comparisons"][i][key]
                check(rates["control"] == observed["ref"] and rates["repaired"] == observed["unified"]
                      and rates["separated_loss"] == observed["confirmed_loss_screen"], "review disagreement")
                row[key] = rates
            row["id_differences"] = [sum(x!=y for x,y in zip(v["ids"],original["ids"],strict=True)) for v in entries]
            row["draft_accept_equal"] = all((v["drafted"],v["accepted"]) ==
                                             (original["drafted"],original["accepted"]) for v in entries)
            row["output_sha256"] = hashlib.sha256(json.dumps(original["ids"]).encode()).hexdigest()
            rows.append(row)
        results[cell] = rows
    checks = [r for rows in results.values() for r in rows]
    system = {name: pressure(read(scope / "remote" / (name+"-exit.json"))) for name in phases}
    return dict(receipt=receipt, archive=historical, cells=results, streams=len(checks)*4, commands=system,
                matched_ids_and_counts=all(not any(r["id_differences"]) and r["draft_accept_equal"] for r in checks),
                separated_losses=[[cell, r["frontier"], k] for cell in CELLS for r in results[cell]
                                  for k in ("pp", "tg") if r[k]["separated_loss"]],
                builds={role: [b["identity"]["build_id"], b["sha256"]]
                        for role,b in (("control", control), ("repaired", candidate))})


def table(data):
    for cell in CELLS:
        for row in data["cells"][cell]:
            rates = []
            for key in ("pp", "tg"):
                samples = row[key]
                rates.append(f'{median(samples["control"]):.2f} → {median(samples["repaired"]):.2f}')
                rates.append(" / ".join(f"{v:+.2f}%" for v in samples["pairs_pct"]))
            yield f'| {cell.upper()} | {row["frontier"]} | ' + " | ".join(rates) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = replay(args.scope, args.archive)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for line in table(data):
            check(lines.count(line) == 1, "stale or duplicate row " + line)
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
