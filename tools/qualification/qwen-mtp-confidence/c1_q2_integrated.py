#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay integrated Halo Q2 C1 timing and cross-process SSD controls independently."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from c1_attention import closed_inventory
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
from c1_q2_boundary import COUNTS, CONTROL, historical, paired_timings, resources, table, walk
from c8_retained import id_hash
from q2_ssd_restart import dispatches
from report import check, read, sha

RUN = "g01-q2-boundary-integrated-20261218-r1"
PLAN = "df5f89f62fcca4e6228c384f97ce71d33c247c3355c87e103f43924cce78b891"
BASE = "758edba95e1c21e6feb37e36c0f6cc2291265980"
HIP = "7f47822b16b33e3435c290b99cddffd9e06d54961a9c889e2c41c6ba347238cc"
FLAGS = "LIE_DIAG_QWEN_Q2_MTP_12K_"
POLICIES = ("auto", "panel", "both", "hc")
RESTORED = {"seed": 0, "partial": 10240, "full": 12288}


def switches(env, arm):
    expected = {FLAGS + k: "1" for k, variant in (("HC", "hc"), ("PANEL16", "panel"))
                if arm in ("both", variant)}
    actual = {k: v for k, v in env.items() if k.startswith((FLAGS, "G01_"))}
    check(arm in (*POLICIES, "ar") and expected == actual, "wrong or unexpected override")


def state_trial(rows, tokens, ref, phase, inventory):
    """Retain a real miss or divergent output as a negative result, never as a cached speed."""
    check([x["event"] for x in rows] == ["identity", "core_ready", "input", "job", "sample",
                                         "kernel_dispatch", "ssd_drained", "complete"], "missing SSD phase")
    identity, ready, prompt, job, sample, final, drain, end = rows
    check(identity["synthetic"] is False, "fixture is not original-weight inference")
    observed = dispatches(ready["kernel_plan"], final["kernel_plan"], job["prefill_tokens"] == 0)
    expected = dict(build_id=BASE, suite="core", mode="mtp", execution="shared-reactive-core",
                    users=1, context_capacity=262273, prefill_chunk=2048, prefill_capacity=2048,
                    input_kind="physical-tokens", live_session_cache=False, prefix_cache_bytes=0,
                    cache_policy="ssd", checkpoint_policy="ds4", cache_capture_finish=False,
                    ssd_quota_bytes=1200 << 20, ssd_staging_bytes=1 << 30, output_limit=128,
                    warmups=0, repetitions=1, eos_policy="ignore", rope_scaling="yarn2",
                    reasoning_mode="on")
    check(expected.items() <= identity.items() and identity["generation"]["temperature"] == 0
          and end["exit_code"] == 0, "wrong core protocol")
    count = 10240 if phase == "seed" else 12288
    check(job["prompt_tokens"] == prompt["prompt_tokens"] == count == len(tokens)
          and prompt["physical_ids"] == tokens and prompt["physical_ids_sha256"] == id_hash(tokens),
          "changed SSD input")
    counts = [job[k] for k in COUNTS]
    check(job["finish"] == "length" and job["output_tokens"] == len(job["output_ids"])
          == sample["output_tokens"] == 128 and counts[0] > 0 and 0 <= counts[1] <= counts[0]
          and sum(counts[1:]) == 128, "invalid MTP output")
    check(job["cached_tokens"] == job["ssd_cached_tokens"] == count - job["prefill_tokens"]
          and job["live_cached_tokens"] == job["checkpoint_replayed_tokens"]
          == job["checkpoint_replay_calls"] == drain["pending"] == 0, "unaccounted state")
    used = sum(f["bytes"] for f in inventory.values())
    check(0 < used <= identity["ssd_quota_bytes"] and 0 < drain["disk_bytes"] <= used
          and 0 < drain["entries"] <= len(inventory), "SSD usage")
    reused = RESTORED[phase]
    ok = (job["cached_tokens"] == reused and job["prefill_calls"] == (count-reused)//2048
          and sample["ssd_hits"] == int(bool(reused)) and sample["ssd_misses"] == int(not reused)
          and (job["cache_restore_ns"] > 0) == bool(reused) and drain["skipped"] == drain["errors"] == 0
          and drain["writes"] == int(phase != "full"))
    exact = [job["output_ids"] == ref["output_ids"], counts == [ref[k] for k in COUNTS]]
    summary = dict(ids=sha256(json.dumps(job["output_ids"], separators=(",", ":")).encode()).hexdigest(),
                   counts=counts, exact=exact, restored=job["ssd_cached_tokens"], computed=job["prefill_tokens"],
                   calls=job["prefill_calls"], writes=drain["writes"], errors=drain["errors"],
                   skipped=drain["skipped"], evictions=drain["evictions"], policy_ok=ok)
    transfers = ((not reused or job["ssd_read_ns"] > 0) and
                 (drain["write_ns"] > 0) == (phase != "full"))
    return summary, dict(host_dispatch=observed, transfer_ok=transfers, disk_bytes=used, files=len(inventory),
                         restore_ns=job["cache_restore_ns"], read_ns=job["ssd_read_ns"])


def storage(scope, plan, record):
    """Compare final store inventory, identical local copies and checked disposal."""
    snapshots = read(scope/"remote/ssd-hc-full-store.json")
    total = sum(v["bytes"] for v in snapshots.values())
    copies = read(scope/"scratch-copies.log")
    post = read(scope/"post-release.json")
    count = read(scope/"post-count.log")
    amount = plan["scratch"]["quota_bytes"]
    admission = read(scope/"remote/admission.json")["storage"]
    check(0 < total <= amount == 1200 << 20 and admission["campaign_headroom_bytes"] >= amount
          and copies["raw_copies"] == 2 and copies["stored_files"] == record["hashes"]
          and copies["scratch_bytes"] == total and copies == read(scope/"scratch-final.log")
          and copies["inventory"] == "ssd-hc-full-store.json" and count["headroom"] >= 0
          and count["available_bytes"] >= 300 << 30
          and copies["registry_sha256"] == post["registry_sha256"] == count["registry"],
          "storage or custody changed")
    for mode in ("audit", "retire"):
        check(read(scope/f"scratch-{mode}.log") == dict(
            mode=mode, bytes=total, verified=len(snapshots), removed=len(snapshots) if mode == "retire" else 0,
            plan_sha256=record["plan_sha256"], registry_sha256=count["registry"]), "scratch disposal")
    return dict(scratch_bytes_retired=total, headroom=count["headroom"], available_bytes=count["available_bytes"])


def report(evidence):
    scope = evidence / RUN
    remote = scope / "remote"
    plan, failure, record = closed_inventory(scope, PLAN)
    # The sealed review assumed a seven-event fixture. Require this precise
    # failure before replaying the eight-event device stream independently.
    error = (remote/"review.stderr").read_text()
    check(failure == "Independent review failed" and not (remote/"review.stdout").read_bytes()
          and read(remote/"review-exit.json")["actual_exit_code"] == 1
          and 'review.py", line 81, in analyze' in error and error.rstrip().endswith("AssertionError"),
          "unexpected frozen review outcome")
    check(read(scope/"offline-review.exit") == 0 and not (scope/"offline-review.err").read_bytes(),
          "missing corrected review")
    review = read(scope/"offline-review.log")
    check(review["plan_sha256"] == PLAN, "review for different plan")
    record.update(frozen_review_exit=1, offline_review_exit=0, review_error="missing kernel_dispatch in expected events")
    check(plan["orders"] == [" ".join(CONTROL), " ".join(POLICIES)], "arm order")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "integrated build provenance")
    proof = read(scope/"bench-compact.json")
    check(sha256(device_payload(remote/"bench", proof)).hexdigest() == HIP, "device objects")
    tokens = read(remote/"tokens.json")
    check(read(remote/"prefix.json") == tokens[:10240] and sha(remote/"prefix.json") == plan["prefix_sha256"],
          "changed 10K prefix")
    history = historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan)
    samples, costs, parity, ssd = [], {}, {}, {}
    provisional = read(scope/"provisional.log")
    trials = review["trials"]
    names = [f"bench-{i:02}-{arm}" for i, arm in enumerate(CONTROL, 1)]
    names.extend(f"ssd-{arm}-{phase}" for arm in POLICIES for phase in RESTORED)
    check(set(trials) == set(names) and [w["name"] for w in plan["work"]] ==
          ["preflight-bench", *names], "missing trial")
    for step in plan["work"][1:]:
        name, argv = step["name"], step["argv"]
        env = read(remote/(name+"-command.json"))["env"]
        check(argv[0] == plan["assets"]["bench"]["path"] and argv[4] == plan["model_assets"]["qwen_q2"]["path"]
              and env == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                              **step["env"]), "changed executable, model or environment")
        path = remote/(name+".jsonl")
        if name.startswith("bench-"):
            arm = name.split("-")[-1]
            switches(env, arm)
            mode = "ar" if arm == "ar" else "mtp"
            clocks, parity[name] = walk(path, mode, tokens, history[mode], trials[name], revision=BASE)
            costs[name] = resources(remote, name)
            check(provisional[name] == dict(sha=sha(path), rates=clocks), "live and sealed measurements differ")
            samples.append(clocks)
        else:
            _, arm, phase = name.split("-")
            switches(env, arm)
            check(argv[argv.index("--kv-disk-dir")+1] == plan["scratch"]["path"], "SSD directory drift")
            n = 10240 if phase == "seed" else 12288
            rows = list(map(json.loads, path.read_bytes().splitlines()))
            identity = rows[0]
            build = plan["assets"]["bench"]["identity"]
            check(identity["mtp_model"] == argv[4] and identity["provider"] == build["engine"] and
                  all(identity[k] == build[k] for k in ("build_id", "source_pin", "ownership")),
                  "SSD model or source mismatch")
            summary, extra = state_trial(rows, tokens[:n], history["mtp"][n//2048-1], phase,
                                         read(remote/(name+"-store.json")))
            check(summary == trials[name], "independent SSD reviewer disagreement")
            parity[name] = [summary["exact"]]
            status = read(remote/(name+"-exit.json"))
            ready_ns = rows[1]["load_to_ready_ns"]
            check(0 < ready_ns <= status["seconds"] * 1e9, "SSD startup")
            ssd[name] = dict(**summary, **extra, load_to_ready_ns=ready_ns, seconds=status["seconds"],
                             process_read_bytes=status["final_io"][2], peak_cpu_mc=status["peak_cpu_mc"])
    timings = paired_timings(samples)
    checks = dict(ids=all(row[0] for group in parity.values() for row in group),
                  counts=all(row[1] for group in parity.values() for row in group),
                  policy=all(row["policy_ok"] and row["transfer_ok"] for row in ssd.values()),
                  pp=all(t["pp"]["passed"] for t in timings[-2:]),
                  tg=all(t["tg"]["passed"] for t in timings[-2:]))
    return dict(schema=plan["schema"], source=BASE, window=record, inputs=id_hash(tokens),
                storage=storage(scope, plan, record),
                images=47, hip_sha256=HIP, binary=proof["sha256"], timings=timings, ssd=ssd,
                resources=costs, matches=parity, checks=checks, diagnostic_pass=all(checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "integrated table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
