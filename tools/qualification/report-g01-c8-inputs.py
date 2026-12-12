#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the closed Halo G01 Q2 crossover or single-switch comparisons offline."""
import argparse
import hashlib
import json
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(records, event):
    selected = sorted((r for r in records if r["event"] == event), key=lambda r: r["user"])
    check([r["user"] for r in selected] == list(range(8)), f"incomplete {event} cohort")
    return selected


def sample(path, prompts, reference, build, mode):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    identity = records[0]
    required = dict(event="identity", suite="core", mode=mode, users=8, build_id=build,
                    prefill_chunk=2048, prefill_capacity=2048, context_capacity=16384,
                    cohort_prompt_tokens=8192, cohort_stride_tokens=8192, cache_policy="off",
                    rope_scaling="native", live_session_cache=False, diagnostics_enabled=True,
                    warmups=0, repetitions=1, output_limit=128, synthetic=False)
    for key, value in required.items():
        check(identity.get(key) == value, f"{path.name} changed {key}")
    check(identity["generation"]["temperature"] == 0, "expected greedy generation")
    check(records[-1]["event"] == "complete" and records[-1]["exit_code"] == 0, "incomplete run")
    inputs = rows(records, "input")
    jobs = rows(records, "job")
    check([r["physical_ids"] for r in inputs] == prompts, "different ordered physical prompts")
    check(all(r["cached_tokens"] == 0 and r["prefill_tokens"] == 8192 for r in jobs), "reuse")
    ids = [r["output_ids"] for r in jobs]
    check(ids == reference and all(len(seq) == 128 for seq in ids), "output divergence")
    offered = sum(j["mtp_drafted_tokens"] for j in jobs)
    accepted = sum(j["mtp_accepted_tokens"] for j in jobs)
    check(0 <= accepted <= offered and bool(offered) == (mode == 'mtp'), "speculation counts")
    point, = [r for r in records if r["event"] == "sample"]
    diag = point["diagnostics"]
    calls = point["decode_batches"] + point["decode_single_calls"]
    check(point["output_tokens"] == 1024 and diag["valid"]
          and min(calls, diag["decode_ns"], diag["prefill_ns"]) > 0, "invalid phase totals")
    # In these TG128 runs every call advances one token plus any accepted draft.
    # A scheduler dispatch can cover several users. Count its rows only once.
    per_user = [dict(calls=j["decode_calls"], accepted=j["mtp_accepted_tokens"],
                     offered=j["mtp_drafted_tokens"]) for j in jobs]
    check(all(0 <= u["accepted"] <= u["offered"] <= u["calls"]
              and u["calls"] + u["accepted"] == 128 for u in per_user), "per-user token balance")
    check(sum(u["calls"] for u in per_user) == point["decode_batch_rows"] + point["decode_single_calls"],
          "batched and singleton row balance")
    return dict(log_sha256=sha(path), calls=calls, accepted=accepted, offered=offered,
                per_user=per_user, batch_rows=point["decode_batch_rows"],
                single_calls=point["decode_single_calls"],
                decode_ns=diag["decode_ns"], prefill_ns=diag["prefill_ns"],
                unique_ids=[len(set(seq)) for seq in ids],
                period_two_users=[i for i, seq in enumerate(ids) if seq[2:] == seq[:-2]],
                exact_output_ids=1024)


def abba(root, plan, ref, prompts, build, knob):
    """Check that the only timed MTP difference is the selected diagnostic."""
    expected = ["preflight-candidate", "preflight-witness", "mtp-dec11-witness",
                "ar-dec11-control", "mtp-dec11-off1", "mtp-dec11-on1",
                "mtp-dec11-on2", "mtp-dec11-off2"]
    check([w["name"] for w in plan["work"]] == expected, "ABBA order")
    check(ref["sha256"] == "0cb902c7178f13639479c1a1e1e070eee5cab3825badd83290044ca93e99d6d3",
          "expected the December 11 physical IDs")
    witness = plan["assets"]["witness"]
    check(sha(root / Path(witness["path"]).name) == witness["sha256"]
          == plan["build_proof"]["witness_sha256"], "witness binary")
    reviewed = read(root / "matched-comparison.json")
    check(reviewed["plan_sha256"] == sha(root / "plan.json"), "review plan")
    counts, results = {}, {}
    control = None
    for phase in plan["work"]:
        name = phase["name"]
        status = read(root / (name + "-exit.json"))
        check(status["actual_exit_code"] == 0 and status["error"] is None, name)
        if name.startswith("preflight-"):
            continue
        mode, _, role = name.split("-")
        cmd = read(root / (name + "-command.json"))
        env = cmd["env"].copy()
        argv = cmd["argv"].copy()
        asset = witness if role == "witness" else plan["assets"]["candidate"]
        check(argv == phase["argv"] and argv[0] == asset["path"]
              and all(env.get(k) == v for k, v in phase["env"].items()), "command")
        log = root / (name + ".jsonl")
        row = sample(log, prompts, ref["output"], build, mode)
        check(all(row[k] == reviewed["results"][name][k]
                  for k in ("offered", "accepted", "calls", "decode_ns", "prefill_ns")),
              "review totals")
        check((row["calls"], row["offered"], row["accepted"])
              == ((135, 0, 0) if mode == "ar" else (99, 686, 330)), "changed draft path")
        markers = [line for line in (root / (name + ".stderr")).read_text().splitlines()
                   if line.startswith(("G01_FIRST_VIEW ", "G01_HC_UP ", "G01_Q8_OUTPUT ", "G01_FIXED_DOWN "))]
        check(bool(markers) == (role == "witness"), "diagnostic separation")
        if mode == "ar":
            check(env.get(knob, "0") == "0", "AR selector")
        if mode == "mtp":
            check(env.pop(knob) == str(int(not role.startswith("off"))), "selector")
            check(all(env.get("LIE_DIAG_QWEN_BATCH_" + other, "0") == "0"
                      for other in ("HC_UP", "FIRST_VIEW", "Q8_OUTPUT", "FIXED_DOWN")
                      if not knob.endswith(other)), "confounded selector")
        if role == "witness":
            for marker in markers:
                counts[marker] = counts.get(marker, 0) + 1
            continue
        if mode == "mtp":
            out = argv.index("--output") + 1
            check(Path(argv[out]).name == log.name, "output path")
            argv[out] = "<per-arm output>"
            if control is None:
                control = argv, env
            check(control == (argv, env), "unmatched MTP runtime")
        results[role] = dict(log_sha256=row["log_sha256"], calls=row["calls"],
                             accepted=row["accepted"], offered=row["offered"],
                             decode_ns=row["decode_ns"], prefill_ns=row["prefill_ns"],
                             exact_output_ids=1024, mode=mode,
                             pp=round(65536e9 / row["prefill_ns"], 5),
                             tg=round(1024e9 / row["decode_ns"], 5))
    check(all(line.endswith("success=1") for line in counts), "witness failure")
    if knob.endswith("FIRST_VIEW"):
        check(counts == {"G01_FIRST_VIEW take layers=36 old=0 new=1 success=1": 179,
                         "G01_FIRST_VIEW take layers=36 old=1 new=0 success=1": 175},
              "view coverage")
    elif knob.endswith("FIXED_DOWN"):
        # The independent target witness has 76 double slices and 11 single
        # full slices (width 8 through 15). Each traverses all 48 layers.
        check(counts == {"G01_FIXED_DOWN slots=80 k=768 m=2560 stride=32 success=1": 48*(76*2+11)},
              "fixed down coverage")
        proof = plan["build_proof"]
        check(proof["hip_fatbin_sha256"] != proof["parent_image"], "missing diagnostic kernel")
        previous = root.parent.with_name("g01-unified-q2-down-layout-20261212-r1")
        layout = read(previous / "remote/plan.json")
        check(proof["layout_plan"] == sha(previous / "remote/plan.json")
              and plan["predecessor_release_sha256"] == sha(previous / "remote/release.json")
              and proof["recipe_sha256"] == layout["inputs"]["probe.hip"] == sha(previous / "probe.hip")
              and sha(previous / "build.sha256") == layout["inputs"]["build.sha256"]
              and proof["probe_object"] == sha(previous / "probe.o")
              and any(line.split()[0] == proof["probe_object"] and Path(line.split()[-1]).name == "probe.o"
                      for line in (previous / "build.sha256").read_text().splitlines()),
              "unexpected synthetic layout or device object")
    else:
        windows = {9: 1, 10: 2, 11: 1, 12: 3, 14: 2, 15: 1, 16: 76}
        if knob.endswith("HC_UP"):
            check(counts == {f"G01_HC_UP rows={w} f16=1 eligible=1 groups={w//8} tail={w%8} success=1":
                             97 * n for w, n in windows.items()}, "HC coverage")
        else:
            check(knob == "LIE_DIAG_QWEN_BATCH_Q8_OUTPUT", "unknown selector")
            check(counts == {f"G01_Q8_OUTPUT rows={w} shape=6144,2560 stride=192 grid=160 "
                             f"threads=256 ragged={int(w != 16)} success=1":
                             48 * n for w, n in windows.items()}, "Q8 output coverage")
    return dict(selector=knob, input_sha256=ref["sha256"], witness_markers=counts,
                witness_timing_excluded=True, results=results,
                both_pairs_lower_decode_ns=all(results["on"+n]["decode_ns"] <
                                               results["off"+n]["decode_ns"] for n in "12"))


def report(scope, experiment=None):
    root = scope / "remote"
    post = read(scope / "post-release.json")
    release = read(root / "release.json")
    closure = read(root / "strong-closure.json")
    plan = read(root / "plan.json")
    check(post["passed"] and post["scans"] == [dict(owned=[], kfd=[])] * 2
          and post["release_sha256"] == sha(root / "release.json"), "release")
    check(release["strong_closure_sha256"] == sha(root / "strong-closure.json")
          and release["plan_sha256"] == closure["plan_sha256"] == sha(root / "plan.json")
          and not closure["failure"] and closure["model_metadata_unchanged"]
          and closure["retirement_passed"] and closure["registry_owned"], "closure")
    for filename, digest in closure["artifact_hashes"].items():
        check(Path(filename).name == filename and sha(root / filename) == digest, filename)
    check(read(root / "review-exit.json")["actual_exit_code"] == 0
          and sha(scope / "offline-matched-comparison.json") == sha(root / "matched-comparison.json"),
          "independent replay")
    proof = plan["build_proof"]
    binary = plan["assets"]["candidate"]
    build = binary["identity"]["build_id"]
    check(proof["cohort_sha256"] == binary["sha256"] == sha(root / "synapse-lie-bench"),
          "cohort executable")
    if experiment:
        check(list(plan["references"]) == ["dec11"], "unexpected reference")
    cases = {}
    for key, ref in plan["references"].items():
        path = root / ref["file"]
        check(sha(path) == ref["sha256"], "reference input")
        ids = read(path)
        check(len(ids) == 65536, "physical input length")
        prompts = [ids[i:i+8192] for i in range(0, len(ids), 8192)]
        check(len(set(map(tuple, prompts))) == 8, "expected distinct prompts")
        if experiment:
            knob = "LIE_DIAG_QWEN_BATCH_" + experiment
            diagnostic = {}
            if experiment == "FIXED_DOWN":
                diagnostic = {k: proof[k] for k in ("layout_plan", "wrapper_sha256", "probe_object",
                                                     "parent_sha256", "parent_image")}
            return dict(scope=scope.name, base_build=build, bench_sha256=binary["sha256"],
                        users=8, prompt_tokens_per_user=8192, chunk=2048, tg_per_user=128,
                        timer="Shared core diagnostics, total tokens divided by aggregate phase time",
                        frontend_sha256=proof["source_sha256"],
                        strong_sha256=release["strong_closure_sha256"],
                        recipe_sha256=proof.get("recipe_sha256"),
                        relink_diff_sha256=proof.get("source_diff_sha256"),
                        hip_image_sha256=proof["hip_fatbin_sha256"],
                        verified_files=len(closure["artifact_hashes"]),
                        plan_sha256=release["plan_sha256"], release_sha256=post["release_sha256"],
                        **diagnostic, **abba(root, plan, ref, prompts, build, knob))
        cases[key] = dict(input_sha256=ref["sha256"], historical_log_sha256=ref["log_sha256"],
                          ar=[], mtp=[])
        for arm in plan["work"][1:]:
            mode, corpus, _ = arm["name"].split("-")
            if corpus != key:
                continue
            log = root / (arm["name"] + ".jsonl")
            cases[key][mode].append(sample(log, prompts, ref["output"], build, mode))
    order = [w["name"] for w in plan["work"][1:]]
    check(order == ["ar-dec11-a", "mtp-dec04-a", "mtp-dec11-a", "mtp-dec11-b", "mtp-dec04-b",
                    "ar-dec04-a"], "unexpected crossover order")
    check(cases["dec04"]["input_sha256"] != cases["dec11"]["input_sha256"], "duplicate input")
    return dict(source=build, frontend_sha256=proof["source_sha256"], bench_sha256=binary["sha256"],
                hip_image_sha256=proof["hip_fatbin_sha256"], plan_sha256=release["plan_sha256"],
                release_sha256=post["release_sha256"], verified_files=len(closure["artifact_hashes"]),
                scope=scope.name, model="Qwen3.8 Flash Next Antirez Q2", users=8,
                prompt_tokens_per_user=8192, chunk=2048, tg_per_user=128, order=order,
                timer="Shared core diagnostics, total tokens divided by aggregate phase time",
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--abba", choices=("FIRST_VIEW", "HC_UP", "Q8_OUTPUT", "FIXED_DOWN"))
    args = parser.parse_args()
    print(json.dumps(report(args.scope, args.abba), indent=2, sort_keys=True))
