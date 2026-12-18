#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile interrupted and resumed Q2 C1 SSD checks from sealed per-process output."""
import argparse
import hashlib
import json
from pathlib import Path

import c1_q2_split_state as split
from c1_attention import release, retired_inventory
from report import check, read, sha

FIRST = "g01-q2-split-restart-20261218-r1"
SECOND = "g01-q2-split-restart-20261218-r2"
PLAN = "c44f9e5af14dbf3cd889bf301b0a6e5acaba8e9560fc4b9c1c2be3fb74e3785d"
RESUMED = "48a225e169cf25bc8cddda809bab936245975e64b9b5d0f653c53c219bd21697"
ARMS = ("control", "first", "both", "late", "back")
DEPTHS = {"seed": (8192, 0), "partial": (14336, 8192), "full": (14336, 14336)}
ORDER = tuple(f"ssd-{arm}-{phase}" for arm in ARMS for phase in DEPTHS)


def reconcile(before, after):
    """Two recreated checkpoints count once. The original timeout never counts as success."""
    check(tuple(before) == ORDER[:11] and tuple(after) == ORDER[9:], "wrong restart boundary")
    for key in ORDER[9:11]:
        check(before[key] == after[key], "recreated checkpoint changed " + key)
    return {**before, **after}


def restored(phase, job, sample, drain):
    total, hit = DEPTHS[phase]
    check(job["cached_tokens"] == job["ssd_cached_tokens"] == hit
          and job["prompt_tokens"] == total and job["prefill_tokens"] == total - hit
          and job["prefill_calls"] == (total-hit)//2048
          and job["live_cached_tokens"] == job["checkpoint_replayed_tokens"] == 0
          and sample["ssd_hits"] == int(hit > 0) and sample["ssd_misses"] == int(hit == 0)
          and job["cache_restore_ns"] >= 0 and (job["cache_restore_ns"] > 0) == bool(hit),
          "incorrect restore")
    check(drain["pending"] == drain["errors"] == drain["skipped"] == 0
          and drain["writes"] == int(hit < total), "incomplete SSD drain")
    return dict(restored=hit, computed=total-hit, calls=job["prefill_calls"], writes=drain["writes"])


def trial(remote, plan, step, tokens, baseline):
    key = step["name"]
    _, arm, phase = key.split("-")
    split.check_switches("control" if arm == "back" else arm, step["env"], baseline)
    cmd = read(remote / (key+"-command.json"))
    status = read(remote / (key+"-exit.json"))
    check(cmd["argv"] == step["argv"] and cmd["env"] == dict(PATH="/usr/bin:/bin", LANG="C",
          LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib", **step["env"])
          and status["actual_exit_code"] == 0 and not status["error"]
          and 0 < status["peak_cpu_mc"] <= plan["cpu_limit_mc"], "incomplete or altered run")
    events = list(map(json.loads, (remote / (key+".jsonl")).read_bytes().splitlines()))
    check([e["event"] for e in events] == ["identity", "core_ready", "input", "job", "sample",
          "kernel_dispatch", "ssd_drained", "complete"], "missing or extra event")
    ident, _, prompt, job, sample, dispatch, drain, end = events
    n, _ = DEPTHS[phase]
    check(ident["suite"] == "core" and ident["execution"] == "shared-reactive-core"
          and ident["input_kind"] == "physical-tokens" and ident["rope_scaling"] == "yarn2"
          and ident["reasoning_mode"] == "on" and ident["eos_policy"] == "ignore"
          and ident["warmups"] == 0 and ident["repetitions"] == 1
          and ident["output_limit"] == 128 and ident["prefill_capacity"] == 2048
          and not ident["cache_capture_finish"] and ident["ssd_staging_bytes"] == 1 << 30,
          "changed SSD protocol")
    check(ident["build_id"] == split.BUILD and ident["mode"] == "mtp" and ident["users"] == 1
          and ident["context_capacity"] == 262273 and ident["prefill_chunk"] == 2048
          and ident["cache_policy"] == "ssd" and ident["checkpoint_policy"] == "ds4"
          and not ident["live_session_cache"] and ident["prefix_cache_bytes"] == 0
          and ident["ssd_quota_bytes"] == 1200 << 20 and ident["generation"]["temperature"] == 0
          and prompt["physical_ids"] == tokens[:n] and dispatch["kernel_plan"]["host_dispatch_observed"]
          and end["exit_code"] == 0, "changed workload")
    record = restored(phase, job, sample, drain)
    counts = [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
    ids = hashlib.sha256(json.dumps(job["output_ids"], separators=(",", ":")).encode()).hexdigest()
    check(len(job["output_ids"]) == sample["output_tokens"] == job["output_tokens"] == sum(counts[1:]) == 128
          and job["finish"] == "length" and counts[0] >= counts[1] > 0
          and dict(ids=ids, counts=counts) == plan["expected"]["mtp"][n//2048-1],
          "changed output or speculation")
    store = read(remote / (key+"-store.json"))
    check(0 < sum(v["bytes"] for v in store.values()) <= 1200 << 20, "invalid SSD accounting")
    return dict(**record, ids=ids, counts=counts)


def report(evidence):
    first, second = evidence / FIRST, evidence / SECOND
    p, failure, initial = retired_inventory(first, PLAN)
    q, review, final = release(second, RESUMED)
    check(all(sha(root / "window.py") == plan["runner_sha256"]
              and sha(root / "submit.py") == plan["submit_sha256"]
              for root, plan in ((first, p), (second, q))), "changed runner")
    check(failure == "Phase failed: ssd-late-full" and q["resumed_from"] == PLAN,
          "unexpected interruption")
    timeout = read(first / "remote/ssd-late-full-exit.json")
    check(timeout["actual_exit_code"] == -9 and timeout["error"] == "Phase time limit reached"
          and not any((first / "remote" / (k+"-command.json")).exists() for k in ORDER[-3:]),
          "unexpected first attempt")
    check([s["name"] for s in p["work"]] == ["preflight-bench", *ORDER]
          and json.loads(json.dumps(q["work"]).replace(SECOND, FIRST)) == p["work"][:1] + p["work"][10:],
          "restart changed job order or options")
    for key in ("source", "source_plan", "expected", "model_assets", "tokens_sha256", "prefix_sha256"):
        check(p[key] == q[key], "changed " + key)
    check(p["source_plan"] == split.PLAN and p["source"] == split.BUILD
          and sha(first / "remote/bench") == sha(second / "remote/bench"), "changed source or executable")
    tokens = read(first / "remote/tokens.json")
    check(len(tokens) == 14336 and read(first / "remote/prefix.json") == tokens[:8192]
          and sha(first / "remote/prefix.json") == sha(second / "remote/prefix.json") == p["prefix_sha256"],
          "wrong prefix")
    baseline = p["work"][1]["env"]
    before = {s["name"]: trial(first/"remote", p, s, tokens, baseline) for s in p["work"][1:12]}
    after = {s["name"]: trial(second/"remote", q, s, tokens, baseline) for s in q["work"][1:]}
    check(set(review["trials"]) == set(after), "incomplete review")
    for name, result in after.items():
        row = review["trials"][name]
        check(row["policy_ok"] and row["exact"] == [True, True]
              and all(row[k] == v for k, v in result.items()), "review mismatch")
    return dict(source=split.BUILD, bench_sha256=sha(first / "remote/bench"),
                tokens_sha256=p["tokens_sha256"], prefix_sha256=p["prefix_sha256"],
                first=initial, failure=failure, resumed=final, repeated=list(ORDER[9:11]),
                cases=reconcile(before, after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2))
