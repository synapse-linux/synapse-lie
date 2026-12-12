#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the closed Halo G01 Q2 crossover, single-switch, order and draft comparisons offline."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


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


def sample(path, prompts, reference, build, mode, *, depth=8192):
    check(depth in (2048, 8192) and len(prompts) == 8
          and all(len(prompt) == depth for prompt in prompts), "physical cohort depth")
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    identity = records[0]
    required = dict(event="identity", suite="core", mode=mode, users=8, build_id=build,
                    prefill_chunk=2048, prefill_capacity=2048, context_capacity=16384,
                    cohort_prompt_tokens=depth, cohort_stride_tokens=depth, cache_policy="off",
                    rope_scaling="native", live_session_cache=False, diagnostics_enabled=True,
                    warmups=0, repetitions=1, output_limit=128, synthetic=False)
    for key, value in required.items():
        check(identity.get(key) == value, f"{path.name} changed {key}")
    check(identity["generation"]["temperature"] == 0, "expected greedy generation")
    check(records[-1]["event"] == "complete" and records[-1]["exit_code"] == 0, "incomplete run")
    inputs = rows(records, "input")
    jobs = rows(records, "job")
    check([r["physical_ids"] for r in inputs] == prompts, "different ordered physical prompts")
    check(all(r["cached_tokens"] == 0 and r["prefill_tokens"] == depth for r in jobs), "reuse")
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


def hwmon(status):
    """Use process-relative intervals only. There are no GPU timestamps here."""
    samples = status["hwmon"]
    times = [r["s"] for r in samples]
    check(len(times) >= 60 and 0 <= times[0] < 2 and 0 < status["seconds"] - times[-1] < 3
          and all(0.9 <= b-a < 3 for a, b in zip(times, times[1:])), "sensor sampling")
    check(all(0 < r["cpu_mc"] <= 100000 and r["edge_mc"] > 0 and
              r["sclk_hz"] > 0 and r["ppt_uw"] > 0 for r in samples), "sensor range")
    summary = {}
    for key, start, end in (("middle", 25, 55), ("late", 70, 78)):
        selected = [r for r in samples if start <= r["s"] < end]
        check(len(selected) >= (end-start)*0.75, "sensor interval")
        summary[key] = dict(samples=len(selected), start_s=start, end_s_exclusive=end,
                            **{k: median(r[k] for r in selected)
                               for k in ("sclk_hz", "ppt_uw", "cpu_mc", "edge_mc")})
    return dict(seconds=status["seconds"], peak_cpu_mc=status["peak_cpu_mc"], medians=summary)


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
                   if line.startswith(("G01_FIRST_VIEW ", "G01_HC_UP ", "G01_Q8_OUTPUT ", "G01_FIXED_DOWN ",
                                       "G01_SHORT_IQ2 "))]
        check(bool(markers) == (role == "witness"), "diagnostic separation")
        if mode == "ar":
            check(env.get(knob, "0") == "0", "AR selector")
        if mode == "mtp":
            check(env.pop(knob) == str(int(not role.startswith("off"))), "selector")
            check(all(env.get("LIE_DIAG_QWEN_BATCH_" + other, "0") == "0"
                      for other in ("HC_UP", "FIRST_VIEW", "Q8_OUTPUT", "FIXED_DOWN", "SHORT_IQ2")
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
    success = "status=0" if knob.endswith("SHORT_IQ2") else "success=1"
    check(all(line.endswith(success) for line in counts), "witness failure")
    windows = {9: 1, 10: 2, 11: 1, 12: 3, 14: 2, 15: 1, 16: 76}
    if knob.endswith("FIRST_VIEW"):
        check(counts == {"G01_FIRST_VIEW take layers=36 old=0 new=1 success=1": 179,
                         "G01_FIRST_VIEW take layers=36 old=1 new=0 success=1": 175},
              "view coverage")
    elif knob.endswith(("FIXED_DOWN", "SHORT_IQ2")):
        if knob.endswith("SHORT_IQ2"):
            check(counts == {f"G01_SHORT_IQ2 width={w} status=0": 48*n for w, n in windows.items()},
                  "IQ2 width coverage")
            previous = root.parent.with_name("g01-unified-iq2-gate-short-20261212-r1")
        else:
            # 76 double slices and 11 single full slices, traversing all 48 layers.
            check(counts == {"G01_FIXED_DOWN slots=80 k=768 m=2560 stride=32 success=1": 48*(76*2+11)},
                  "fixed down coverage")
            previous = root.parent.with_name("g01-unified-q2-down-layout-20261212-r1")
        proof = plan["build_proof"]
        check(proof["hip_fatbin_sha256"] != proof["parent_image"], "missing diagnostic kernel")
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
            if experiment in ("FIXED_DOWN", "SHORT_IQ2"):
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


def cost_budget(study):
    """Fixed-work arithmetic for the observed one-proposal C8 contract."""
    check(study["users"] == 8 and study["tg_per_user"] == 128, "C8 TG128 only")
    result = {}
    for key, case in study["cases"].items():
        ar, = case["ar"]
        first, second = case["mtp"]
        check(first["calls"] == second["calls"] and first["per_user"] == second["per_user"],
              "different MTP paths")
        rows = first["per_user"]
        longest = max(row["calls"] for row in rows)
        calls = first["calls"]
        check(64 <= longest <= calls and len(rows) == 8, "one draft per user advance")
        # Work with integer nanoseconds until presentation. One AR control,
        # two MTP timings. Use the mean time, not the mean of two rates.
        total = first["decode_ns"] + second["decode_ns"]
        twice_ar = 2 * ar["decode_ns"]
        result[key] = dict(
            control_sha256=ar["log_sha256"], mtp_sha256=[r["log_sha256"] for r in case["mtp"]],
            user_calls=[row["calls"] for row in rows],
            longest_user_calls=longest, scheduler_calls=calls,
            mean_ms_per_call=round(total / (2e6 * calls), 6),
            break_even_ms_per_call=round(ar["decode_ns"] / (1e6 * calls), 6),
            max_calls_at_measured_mean_to_match_ar=twice_ar * calls // total,
            max_mean_ms_at_150_tg_with_observed_calls=round(1024e3 / (150 * calls), 6))
    return dict(plan_sha256=study["plan_sha256"], cases=result,
                scope="C8, TG128, at most one draft per user advance. Conditional arithmetic only.",
                min_calls_all_accepted=64, max_mean_ms_at_150_tg_all_accepted=round(1024e3 / (150*64), 6))


def verified_release(scope, digest, review_exit):
    root = scope / "remote"
    post = read(scope / "post-release.json")
    release = read(root / "release.json")
    closure = read(root / "strong-closure.json")
    plan = read(root / "plan.json")
    check(sha(root / "plan.json") == release["plan_sha256"] == closure["plan_sha256"] == digest
          and post["passed"] and post["scans"] == [dict(owned=[], kfd=[])] * 2
          and not release["future_grant"] and post["release_sha256"] == sha(root / "release.json")
          and post["strong_sha256"] == release["strong_closure_sha256"] == sha(root / "strong-closure.json")
          and closure["model_metadata_unchanged"] and closure["retirement_passed"]
          and closure["registry_owned"], "failure release")
    for filename, h in closure["artifact_hashes"].items():
        check(Path(filename).name == filename and sha(root / filename) == h, filename)
    check(closure["failure"] == ("Independent review failed" if review_exit else None)
          and read(root / "review-exit.json")["actual_exit_code"] == review_exit
          and (root / "matched-comparison.json").exists() == (review_exit == 0), "unexpected closure")
    return plan, post, closure


def draft_events(lines, reference, stats, status):
    """Check each logical position against the reference and the actual per-user ledger."""
    check(len({seq[0] for seq in reference}) == 8, "ambiguous initial anchor")
    by_anchor = {seq[0]: user for user, seq in enumerate(reference)}
    mapped, batches, trace = {}, [], []
    positions = [0] * 8
    counters = [dict(calls=0, offered=0, accepted=0) for _ in reference]
    last_time = 0
    gpu, host, frontiers = 0, 0, []
    for line in lines:
        check("G01_INVALID" not in line, "trace error marker")
        if not line.startswith("G01_DRAFT "):
            continue
        fields = list(map(int, line.split()[1:]))
        (group, size, index, offset, slot, base, width, kept, anchor, proposal, prediction,
         picks, rollback, spec, greedy, sampled, replay, stop, committed, rc, begin, end, t) = fields
        check(0 <= slot < 8 and 0 <= index < size <= 8 and 1 <= kept <= width <= 2,
              "invalid row or width")
        check(sampled == replay == stop == rc == 0 and committed == 1, "unexpected continuation")
        check(t > last_time and (0 < begin < end <= t if size > 1 else begin == end == 0),
              "invalid target or commit times")
        last_time = t
        if slot not in mapped:
            check(anchor in by_anchor and by_anchor[anchor] not in mapped.values(), "stream identity")
            mapped[slot] = by_anchor[anchor]
        user = mapped[slot]
        pos = positions[user]
        ids = reference[user]
        check(base == 8192 + pos and pos + width <= 128 and anchor == ids[pos], "anchor or position")
        check(spec == rollback == width - 1, "unexpected rollback calls")
        if spec:
            check(0 <= proposal < 248320 and kept == 1 + (proposal == ids[pos+1]), "proposal decision")
            check(greedy == int(size == 1), "unexpected verification route")
            if greedy:
                check(greedy == picks == 1 and prediction == ids[pos+1], "GPU verification")
                gpu += 1
            else:
                # The deterministic verifier returns a decision, not a sampled token ID.
                check(picks == 0 and prediction == -1, "host verification")
                host += 1
        else:
            check(greedy == picks == 0 and proposal == prediction == -1, "plain advance")
        if index == 0:
            check(group == len(batches) + 1, "non-contiguous groups")
            batches.append([])
            frontiers.append((size, begin, end, t))
        check(group == len(batches) and batches and (size, begin, end) == frontiers[-1][:3],
              "batch identity")
        peers = batches[-1]
        check(index == len(peers) and user not in [u for u, _ in peers]
              and offset == sum(w for _, w in peers), "batch layout")
        peers.append((user, width))
        counters[user]["calls"] += 1
        counters[user]["offered"] += width - 1
        counters[user]["accepted"] += kept - 1
        positions[user] += kept
        trace.append((group, user, base, width, kept, anchor, proposal, greedy))
    check(positions == [128] * 8 and counters == stats["per_user"], "incomplete user traces")
    check(len(batches) == stats["calls"] and sum(len(g) == 1 for g in batches) == stats["single_calls"]
          and all(len(g) == f[0] for g, f in zip(batches, frontiers, strict=True)), "incomplete groups")
    start = status["started_monotonic_ns"]
    full = [(b, e) for n, b, e, _ in frontiers if n == 8]
    check(full and start < frontiers[0][3] and last_time <= start + (status["seconds"]+.001)*1e9,
          "unaligned clock")
    # Count only readings inside an observed full-cohort target bracket.
    # This is a host dispatch interval, not a device kernel measurement.
    points = [p for p in status["hwmon"] if any(
        b <= start + p["s"]*1e9 <= e for b, e in full)]
    check(points and max(p["cpu_mc"] for p in status["hwmon"]) <= 100000, "sensor window")
    stats.update(trace_sha256=hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
                 advances=len(trace), target_positions=sum(t[3] for t in trace),
                 host_drafts=host, gpu_drafts=gpu, rejected=host+gpu-stats["accepted"],
                 replayed_corrections=0, full_groups=len(full), samples_in_target=len(points),
                 median_ppt_w=median(p["ppt_uw"] for p in points)/1e6,
                 median_sclk_mhz=median(p["sclk_hz"] for p in points)/1e6)
    return trace


def draft_trace(scope, repaired):
    """Audit the original and the single-object compact-tail diagnostic separately."""
    root = scope / "remote"
    digest = "0ec2548ebeab6580a5be6697cb60a284b0e126a41d754d1ae19a56cd1503b715"
    if repaired:
        digest = "b82c492c765c609d966f4ebaef45d78d48dbac4f34d7a57e7449f1e242ce8ec3"
        parent = scope.with_name("g01-unified-q2-c8-draft-trace-20261212-r1") / "remote"
    else:
        parent = scope.with_name("g01-unified-q2-c8-order-20261212-r1") / "remote"
    review_exit = 0 if repaired else 1
    plan, post, closure = verified_release(scope, digest, review_exit)
    if repaired:
        check(plan["build_proof"]["inject_recipe"] ==
              "4a75f689988966b6ae2d48818de189ada7cf8ea7c7d06e57e8899b5c060dc267",
              "unexpected compaction edit")
    else:
        check("spec==greedy==picks==rollback==1" in (root / "review.stderr").read_text(),
              "expected GPU-only assertion")
    prior = read(parent / "plan.json")
    proof = plan["build_proof"]
    bench = plan["assets"]["candidate"]
    check(plan["predecessor_release_sha256"] == sha(parent / "release.json")
          and all(prior[k] == plan[k] for k in ("references", "model_assets", "benchmark",
                                                "tokens_sha256", "boot_id"))
          and proof["parent_sha256"] == prior["assets"]["candidate"]["sha256"]
          and proof["hip_fatbin_sha256"] == prior["build_proof"]["hip_fatbin_sha256"]
          and proof["cohort_sha256"] == bench["sha256"] == sha(root / "synapse-lie-bench"),
          "unexpected parent or executable")
    check(sha(root / "tokens.json") == plan["tokens_sha256"], "prompt file")
    tokens = read(root / "tokens.json")
    prompts = [tokens[i:i+8192] for i in range(0, len(tokens), 8192)]
    reference = plan["references"]["dec11"]["output"]
    results, differences = {}, {}
    first = None
    for phase in plan["work"]:
        name = phase["name"]
        old, = [w for w in prior["work"] if w["name"] == name]
        status = read(root / (name+"-exit.json"))
        command = read(root / (name+"-command.json"))
        check(status["actual_exit_code"] == 0 and status["error"] is None and
              [a.replace(prior["label"], plan["label"]) for a in old["argv"]] == phase["argv"]
              == command["argv"] and old["env"] == phase["env"]
              and all(command["env"].get(k) == v for k, v in phase["env"].items()), "execution scope")
        if name.startswith("preflight"):
            continue
        stats = sample(root / (name+".jsonl"), prompts, reference, bench["identity"]["build_id"], "mtp")
        trace = draft_events((root / (name+".stderr")).read_text().splitlines(), reference, stats, status)
        if first is None:
            first = trace
        if first != trace:
            i = next(i for i, pair in enumerate(zip(first, trace)) if pair[0] != pair[1])
            group = first[i][0]
            prev = [r[4] for r in first if r[0] == group-1]
            def layout(events):
                return [(u, pos, width, anchor) for g, u, pos, width, _, anchor, _, _ in events if g == group]
            differences[name] = dict(event=i, first=first[i], current=trace[i],
                                     same_group_layout=layout(first) == layout(trace),
                                     prior_group_kept=prev)
        del stats["prefill_ns"], stats["decode_ns"]
        results[name] = stats
    check(len(results) == 4, "incomplete campaign")
    if repaired:
        check(not differences and len({r["trace_sha256"] for r in results.values()}) == 1,
              "different repaired trajectories")
        frozen = read(root / "matched-comparison.json")
        check(frozen["plan_sha256"] == digest and frozen["results"].keys() == results.keys(),
              "wrong trace review")
        for key, stats in results.items():
            first_pass = frozen["results"][key]
            check(first_pass["exact"] and all(stats[k] == first_pass[k] for k in
                  ("calls", "advances", "target_positions", "accepted", "offered")), "review disagreement")
    else:
        check(any(d["same_group_layout"] and d["first"][3:5] != d["current"][3:5]
                  and d["first"][6] != d["current"][6] for d in differences.values()),
              "original draft variance missing")
    return dict(plan_sha256=digest, release_sha256=post["release_sha256"],
                strong_sha256=post["strong_sha256"], verified_files=len(closure["artifact_hashes"]),
                bench_sha256=bench["sha256"], hip_image_sha256=proof["hip_fatbin_sha256"],
                review_exit=review_exit, scope="Diagnostic only. Host verification decisions checked against "
                "the next reference token. No host prediction ID or throughput inferred.",
                event_fields=["group", "user", "base", "width", "kept", "anchor", "draft", "gpu_greedy"],
                first_difference_vs_run_1=differences, runs=results)


def full_inject(scope):
    """Match the unwrapped clean build to the original Q2 and Q4 C8 frontends."""
    digest = "846744d09f747b2e19e7327fe0dd86f57db9536a80be465e31caeaa7e125d74f"
    plan, post, closure = verified_release(scope, digest, 0)
    root = scope / "remote"
    metadata = plan["build_proof"]
    bench = plan["assets"]["candidate"]
    build = "37cad5b94e1632ab085c6c655e3da88d80841f97"
    check(bench["identity"]["build_id"] == build and metadata["identity"] == bench["identity"]
          and sha(root / "synapse-lie-bench") == bench["sha256"] == metadata["cohort_sha256"]
          and metadata["inject_recipe"] == "4a75f689988966b6ae2d48818de189ada7cf8ea7c7d06e57e8899b5c060dc267"
          and plan["predecessor_release_sha256"] ==
          "2c7fc55a1a57ca6a7734e4e090aacd0e0d630f431727d950a994218dc3fd1b37", "build or predecessor")
    checked = read(root / "matched-comparison.json")
    check(checked["plan_sha256"] == digest, "review digest")
    check(sha(root / "tokens.json") == plan["tokens_sha256"], "corpus")
    ids = read(root / "tokens.json")
    prompts = [ids[i:i+8192] for i in range(0, 8*8192, 8192)]
    historical = {
        "q4": "daecffb20baa81376b08b44e36ec91a07baa6b8905ace1860ff95e035085b252",
        "q2": "5eff0b91c7ffd40822a6dcb39b8ccc2500427ec7971355989c25ef2642502ee6",
    }
    roles = ("ar-a", "mtp-a", "mtp-b", "ar-b")
    names = [f"{m}-{r}" for m in historical for r in roles]
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", *names]
          and set(checked["results"]) == set(names), "order")
    results, rates = {}, {}
    for model, prior_digest in historical.items():
        prior = (scope.resolve().parents[2] / "g01-halo-serving/evidence" /
                 f"g01-halo-{model}-combined-c8-8k-20261211-r1/remote")
        archive = read(prior / "plan.json")
        seal = read(prior / "strong-closure.json")
        check(sha(prior / "plan.json") == prior_digest == seal["plan_sha256"]
              and sha(prior / "strong-closure.json") == read(prior / "release.json")["strong_closure_sha256"]
              and archive["model_assets"] == plan["model_assets"]
              and archive["build_proof"]["source_sha256"] == metadata["source_sha256"]
              and archive["tokens_sha256"] == plan["tokens_sha256"], "reference integrity")
        ref = plan["references"][model]
        for role in roles:
            name = model + "-" + role
            mode = role.split("-")[0]
            cmd = read(root / (name+"-command.json"))
            old = read(prior / (name+"-command.json"))
            check(cmd["env"] == old["env"] and
                  [arg.replace(archive["label"], plan["label"]) for arg in old["argv"]] == cmd["argv"],
                  "changed command or environment")
            path = name + ".jsonl"
            check(sha(prior / path) == seal["artifact_hashes"][path] == ref["log_sha256"][path],
                  "historical output")
            sample(prior / path, prompts, ref["output"], archive["build_identity"]["build_id"], mode)
            current = sample(root / path, prompts, ref["output"], build, mode)
            status = read(root / (name+"-exit.json"))
            check(status["actual_exit_code"] == 0 and status["error"] is None
                  and 0 < status["peak_cpu_mc"] <= 100000, "invalid run")
            log = (root / (name+".stderr")).read_text()
            storage, = [line for line in log.splitlines() if line.startswith("LIE_QWEN_ROW_STORAGE ")]
            fields = dict(pair.split("=") for pair in storage.split()[1:])
            check(fields["selected"] == fields["reused"] == str(int(model == "q4"))
                  and fields["bytes"] == ("102400491520" if model == "q4" else "0")
                  and fields["copy_ns"] == fields["verify_ns"] == "0" and "G01_DRAFT" not in log,
                  "row backing or instrumentation")
            receipt = checked["results"][name]
            check(receipt["exact"] and all(current[k] == receipt[k] for k in
                  ("calls", "offered", "accepted", "prefill_ns", "decode_ns")), "review mismatch")
            current["peak_cpu_mc"] = status["peak_cpu_mc"]
            current["elapsed_s"] = status["seconds"]
            results[name] = current
        rates[model] = {}
        for mode in ("ar", "mtp"):
            pair = [results[f"{model}-{mode}-{i}"] for i in ("a", "b")]
            check(pair[0]["per_user"] == pair[1]["per_user"], "per-user drift")
            rates[model][mode] = {}
            for metric, key, tokens in (("pp", "prefill_ns", 65536), ("tg", "decode_ns", 1024)):
                times = [r[key] for r in pair]
                rates[model][mode][metric] = dict(trials=[tokens*1e9/t for t in times],
                                                  pooled=tokens*2e9/sum(times))
        for metric in ("pp", "tg"):
            ar = rates[model]["ar"][metric]["pooled"]
            mtp = rates[model]["mtp"][metric]["pooled"]
            rates[model][metric + "_mtp_vs_ar_pct"] = 100 * (mtp / ar - 1)
    return dict(plan_sha256=digest, release_sha256=post["release_sha256"],
                strong_sha256=post["strong_sha256"], verified_files=len(closure["artifact_hashes"]),
                build_id=build, historical_plans=historical, bench_sha256=bench["sha256"],
                source_sha256=metadata["source_sha256"], hip_image_sha256=metadata["hip_fatbin_sha256"],
                tokens_sha256=plan["tokens_sha256"], rates=rates, runs=results)


def failed_order_control(scope):
    """Postmortem of one rejected control. Keep the successful-run reviewer strict."""
    root = scope / "remote"
    digest = "5983e6d0158f2fc40180d63a39e3cace549c780ade255bfea0a13037cde42ce0"
    plan, post, closure = verified_release(scope, digest, 1)
    check("==expected" in (root / "review.stderr").read_text(), "expected rejected counts")
    previous = scope.with_name("g01-unified-iq2-gate-short-c8-20261212-r1") / "remote"
    prior = read(previous / "plan.json")
    check(plan["predecessor_release_sha256"] == sha(previous / "release.json")
          and all(prior[k] == plan[k] for k in ("build_proof", "references", "model_assets",
                                               "benchmark", "tokens_sha256", "boot_id")),
          "changed control conditions")
    for asset in plan["assets"].values():
        check(sha(root / Path(asset["path"]).name) == asset["sha256"], "control binary")
    ref = plan["references"]["dec11"]
    tokens = root / ref["file"]
    check(sha(tokens) == ref["sha256"] == plan["tokens_sha256"], "physical input")
    ids = read(tokens)
    prompts = [ids[i:i+8192] for i in range(0, len(ids), 8192)]
    build = plan["assets"]["candidate"]["identity"]["build_id"]
    knob = "LIE_DIAG_QWEN_BATCH_SHORT_IQ2"
    results = {}
    witness = {}
    control = None
    for old, phase in zip(prior["work"], plan["work"], strict=True):
        name = phase["name"]
        argv = [a.replace(prior["label"], plan["label"]).replace(old["name"], name) for a in old["argv"]]
        env = old["env"].copy()
        if "-on" in old["name"]:
            env[knob] = "0"
        check(argv == phase["argv"] and env == phase["env"], "changed control command")
        status = read(root / (name + "-exit.json"))
        check(status["actual_exit_code"] == 0 and status["error"] is None, name)
        if name.startswith("preflight-"):
            continue
        mode, _, role = name.split("-")
        cmd = read(root / (name + "-command.json"))
        check(cmd["argv"] == argv and all(cmd["env"].get(k) == v for k, v in env.items()), name)
        log = root / (name + ".jsonl")
        row = sample(log, prompts, ref["output"], build, mode)
        events = [line for line in (root / (name + ".stderr")).read_text().splitlines()
                  if line.startswith("G01_SHORT_IQ2 ")]
        if role == "witness":
            for marker in events:
                witness[marker] = witness.get(marker, 0) + 1
            check((row["calls"], row["accepted"], row["offered"]) == (99, 330, 686), "witness")
            continue
        check(not events and cmd["env"].get(knob, "0") == "0", "unmodified control")
        if mode == "mtp":
            out = argv.index("--output") + 1
            check(Path(argv[out]).name == log.name, "control output")
            argv[out] = "<per-arm output>"
            if control is None:
                control = argv, cmd["env"]
            check(control == (argv, cmd["env"]), "changed timed invocation")
        results[role] = dict(row, mode=mode, hwmon=hwmon(status),
                             pp=round(65536e9/row["prefill_ns"], 5), tg=round(1024e9/row["decode_ns"], 5))
    check(list(results) == ["control", "off1", "off2", "off3", "off4"], "control order")
    reference = results["off2"]["per_user"]
    mismatches = []
    for role, result in results.items():
        counts = result["calls"], result["offered"], result["accepted"]
        if role == "control":
            check(counts == (135, 0, 0), "AR counts")
            continue
        if counts != (99, 686, 330):
            mismatches.append(role)
        check(result["single_calls"] == 7 and result["calls"] == 99, "scheduler calls")
        for i, user in enumerate(result["per_user"]):
            expected = (dict(calls=79, offered=78, accepted=49)
                        if (role, i) == ("off1", 6) else reference[i])
            check(user == expected, "different user drift")
    check(mismatches == ["off1"] and reference[6] == dict(calls=78, offered=77, accepted=50)
          and results["off1"]["offered"] == 687 and results["off1"]["accepted"] == 329,
          "expected rejection signature")
    data = dict(scope=scope.name, plan_sha256=digest, strong_sha256=post["strong_sha256"],
                release_sha256=post["release_sha256"], verified_files=len(closure["artifact_hashes"]),
                qualified=False, diagnostic_only=True, review_exit=1, rejected_arms=mismatches,
                selector=knob, timed_mtp_selector="0", witness_markers=witness, witness_timing_excluded=True,
                bench_sha256=plan["assets"]["candidate"]["sha256"], input_sha256=ref["sha256"],
                base_build=build, results=results)
    trends = {}
    for name, experiment in (("rollback-view", "FIRST_VIEW"), ("target-hc", "HC_UP"),
                             ("target-q8", "Q8_OUTPUT"), ("q2-down-fixed", "FIXED_DOWN"),
                             ("iq2-gate-short", "SHORT_IQ2"), (None, "ALL_OFF")):
        prior = (report(scope.with_name(f"g01-unified-{name}-c8-20261212-r1"), experiment)
                 if name else data)
        check(prior["input_sha256"] == data["input_sha256"], "control prompts")
        if experiment == "SHORT_IQ2":
            check(data["bench_sha256"] == prior["bench_sha256"]
                  and witness == prior["witness_markers"], "order binary and witness")
        rows = prior["results"]
        roles = ["off1", "on1", "on2", "off2"] if name else [f"off{i}" for i in range(1, 5)]
        trend = dict(plan_sha256=prior["plan_sha256"], order=roles)
        for key in ("prefill_ns", "decode_ns"):
            a, b, c, d = (rows[r][key] for r in roles)
            trend[key] = dict(last_rate_change_pct=round(100*(a/d-1), 5),
                              middle_vs_outer_time_pct=round(100*((b+c)/(a+d)-1), 5))
        trends[experiment] = trend
    data["control_trends"] = trends
    return data


def vector_decisions(lines, reference, stats, status, review):
    """Match each trained decision to the exact group observed by the diagnostic."""
    prefix = "LIE_DIAG_QWEN_BATCH_RUNTIME_SEED users="
    seeds = [int(x[len(prefix):]) for x in lines if x.startswith(prefix)]
    check(seeds == review["seed_sizes"] and all(2 <= n <= 8 for n in seeds), "runtime seed")
    # One scheduler batch can seed n independent singleton target calls.
    traced = dict(stats, calls=stats["calls"] + sum(seeds) - len(seeds),
                  single_calls=stats["single_calls"] + sum(seeds))
    draft_events(lines, reference, traced, status)
    group, observed, full = [], [], {0: [], 1: []}
    for line in lines:
        if line.startswith("G01_DRAFT "):
            row = list(map(int, line.split()[1:]))
            if row[2] == 0:
                group = []
            group.append(row)
        if not line.startswith("LIE_QWEN_MTP_BATCH_COST "):
            continue
        entry = dict(pair.split("=") for pair in line.split()[1:])
        n, k = int(entry["sessions"]), int(entry["drafts"])
        check(k in full and 2 <= n <= 8 and len(group) == n
              and all(r[1] == n and r[6] == 1+k for r in group)
              and int(entry["context"]) == max(r[5] for r in group)
              and int(entry["rows"]) == n*(1+k), "observed width or context")
        gid = group[0][0]
        check(not observed or gid > observed[-1][0], "duplicate observation")
        observed.append([gid, n, k])
        ms = float(entry["ms"])
        target_ms = (group[0][-2] - group[0][-3]) / 1e6
        check(0 < target_ms <= ms < 10000, "target outside observation")
        if n == 8:
            full[k].append((target_ms, ms, sum(r[7] for r in group)))
    switches = {(a[2], b[2]) for a, b in zip(observed, observed[1:])
                if b[0] == a[0]+1 and a[1] == b[1] == 8}
    check({(0, 1), (1, 0)} <= switches and observed == review["widths"]
          and review["timing_invalid"], "missing or inconsistent adaptation")
    widths = {}
    for k, cases in full.items():
        widths[str(k)] = dict(groups=len(cases), kept=sum(row[2] for row in cases),
                              observations_all_sizes=sum(row[2] == k for row in observed),
                              median_outside_target_ms=round(median(r[1]-r[0] for r in cases), 4),
                              median_target_bracket_ms=round(median(r[0] for r in cases), 4),
                              median_observation_ms=round(median(r[1] for r in cases), 4))
    return dict(full_groups_by_drafts=widths, serialized_seed_sizes=seeds,
                decisions_sha256=traced["trace_sha256"], host_drafts=traced["host_drafts"],
                gpu_drafts=traced["gpu_drafts"], correction_replays=traced["replayed_corrections"])


def cpu_peak(status):
    """The live guard and the periodic observer issue separate hwmon reads."""
    guard = status["peak_cpu_mc"]
    values = [p["cpu_mc"] for p in status["hwmon"]]
    check(values and 0 < guard <= 100000 and all(0 < v <= 100000 for v in values),
          "missing or out-of-range CPU temperature")
    return max(guard, max(values))


def vector_pooled(results, cohort, kv_timing=False, filter_timing=False):
    """Summarize paired phase totals, keeping the two execution orders visible."""
    rates = {}
    check(not (kv_timing and filter_timing), "ambiguous candidate")
    arms = ["ar", "fixed", "priced"]
    if kv_timing or filter_timing:
        arms.append("filtered" if filter_timing else "compact")
    for arm in arms:
        prefix = f"ar-{cohort}-" if arm == "ar" else f"mtp-{cohort}-{arm}"
        pair = [results[prefix+order] for order in "ab"]
        if arm in ("fixed", "filtered"):
            check(pair[0]["per_user"] == pair[1]["per_user"], "fixed proposal drift")
        row = dict(pp=65536*2e9/sum(r["prefill_ns"] for r in pair),
                   tg=1024*2e9/sum(r["decode_ns"] for r in pair))
        row["calls"] = sum(r["calls"] for r in pair)
        row["ms_per_call"] = sum(r["decode_ns"] for r in pair)/1e6/row["calls"]
        row["accepted"] = sum(r["accepted"] for r in pair)
        row["offered"] = sum(r["offered"] for r in pair)
        row["positions"] = sum(r["target_positions"] for r in pair)
        row["tg_spread_pct"] = 100*(max(r["tg"] for r in pair)/min(r["tg"] for r in pair)-1)
        if arm != "ar":
            row["parity_ms_per_call"] = 2048e3/rates["ar"]["tg"]/row["calls"]
            for metric in ("pp", "tg"):
                row[metric+"_vs_ar_pct"] = 100*(row[metric]/rates["ar"][metric]-1)
        if kv_timing or filter_timing:
            row["pp_spread_pct"] = 100*(max(r["pp"] for r in pair)/min(r["pp"] for r in pair)-1)
        if arm in ("priced", "compact", "filtered"):
            for control in rates:
                row["tg_vs_"+control+"_pct"] = 100*(row["tg"]/rates[control]["tg"]-1)
                prefix = f"ar-{cohort}-" if control == "ar" else f"mtp-{cohort}-{control}"
                row["tg_vs_"+control+"_orders_pct"] = [
                    100*(r["tg"]/results[prefix+order]["tg"]-1)
                    for order, r in zip("ab", pair, strict=True)]
        if arm in ("compact", "filtered"):
            # Compare prefill to the same draft policy without this intervention.
            parent = "fixed" if filter_timing else "priced"
            delta = 100*(row["pp"]/rates[parent]["pp"]-1)
            row["pp_vs_"+parent+"_pct"] = delta
            row["pp_within_spread"] = delta >= -rates[parent]["pp_spread_pct"]
            if filter_timing:
                check(0 < row["offered"] < rates[parent]["offered"], "no draft reduction")
            row["tg_beats_spread"] = {
                key: min(row["tg_vs_"+key+"_orders_pct"]) > value["tg_spread_pct"]
                for key, value in rates.items()}
            row["passes_timing"] = row["pp_within_spread"] and all(row["tg_beats_spread"].values())
        rates[arm] = row
    return rates


def compact_groups(lines, review):
    """Match compact catch-up to the following verification group, including width transitions."""
    seen, pending = {}, None
    for line in lines:
        if line.startswith("LIE_QWEN_MTP_KV_ONLY "):
            check(pending is None, "two KV updates before one group")
            pending = dict(part.split("=") for part in line.split()[1:])
            pending = {key: int(value) for key, value in pending.items()}
            check(pending["packed"] == 13312 and pending["kv"] == 1024
                  and pending["selected"] == 1, "wrong KV projection or fallback")
        elif line.startswith("G01_DRAFT "):
            gid, n, i, _, _, _, width = map(int, line.split()[1:8])
            if not i:
                if pending is not None:
                    check(pending["users"] == n and n <= pending["rows"] <= 8*n
                          and n > 1 and width == 1, "KV maintenance without matching anchors")
                    check(str(gid) not in seen, "duplicate KV group")
                    seen[str(gid)] = pending
                    pending = None
            check(str(gid) not in seen or width == 1, "missing residual on proposing row")
    zero = {str(gid) for gid, _, k in review["widths"] if not k}
    check(pending is None and zero and zero == set(seen)
          and seen == review["compact_groups"], "KV groups disagree with cost or review")
    resumed = sum(str(gid-1) in seen and k == 1 for gid, _, k in review["widths"])
    check(resumed > 0, "missing re-entry into full prediction")
    return dict(compact_groups=len(seen), compact_rows=sum(v["rows"] for v in seen.values()),
                resumed_groups=resumed)


def common_proposals(lines, previous, reference):
    """Only compare drafts that were actually offered for the same prefix."""
    def offers(trace):
        proposals, slots = {}, {}
        anchors = {seq[0]: i for i, seq in enumerate(reference)}
        for line in trace:
            if not line.startswith("G01_DRAFT "):
                continue
            row = list(map(int, line.split()[1:]))
            slot, base, width, kept, anchor, token = row[4:10]
            if slot not in slots:
                slots[slot] = anchors[anchor]
            if width == 2:
                key = (slots[slot], base)
                check(key not in proposals, "duplicate draft position")
                proposals[key] = (token, kept)
        return proposals
    candidate, control = offers(lines), offers(previous)
    overlap = set(candidate) & set(control)
    check(overlap, "no common draft positions")
    return dict(common_offers=len(overlap), candidate_only=len(candidate)-len(overlap),
                control_only=len(control)-len(overlap),
                changed_drafts=sum(candidate[k][0] != control[k][0] for k in overlap),
                changed_decisions=sum(candidate[k][1] != control[k][1] for k in overlap))


def vector_report(scope, diagnostic, kv_control=None, kv_timing=False, filter_timing=False):
    """Check independent timing and diagnostic scopes, including the clean KV build."""
    extended = kv_timing or filter_timing
    if filter_timing:
        check(not diagnostic and not kv_timing and kv_control is None, "ambiguous filter scope")
        digest = "e24f26ad4cd17605f7e427524c8933fb13517e7d8e7ec82c5c9030262e4c272d"
        previous = "005353a50b7132500c95378ac9801ccdab20ab5000e3fd6e78a3da799da358de"
    elif kv_timing:
        check(not diagnostic and kv_control is None, "ambiguous vector scope")
        digest = "64264c0c739b3792630e83e80c0133fd6b737f20ef546cc986d12a412380b3b7"
        previous = "1658340ff870863e3a2ba1fe5725cc3b99570ae648642a0fec506923fbb34a4b"
    elif kv_control is not None:
        check(diagnostic, "KV-only selection needs a traced build")
        digest = "f9e7c13fddc67986150868a94ecedd854d166247483dd5815bbdd7dc8bd11ed6"
        previous = "d68a119a81624034a9639f8679776dae015fc2740758a2e66da544703d0b8506"
        baseline = vector_report(kv_control, True)
        original = kv_control / "remote"
        baseline_plan = read(original / "plan.json")
    elif diagnostic:
        digest = "6689a28428f75c42f642b107dedec3d6b9795b9e5a122cba819308a1e8f1d333"
        previous = "bb9015312981e9a428ecb16db14e1d4b4d9736c93c44f3f1a4a0afc1de7f5efb"
    else:
        digest = "77520262987210c2d67ccaa641798b8bfa7fcf5cc42e0978b85aac9e939feb5e"
        previous = "f43ccc9b6dcaffdb62f117af2de34ff8a7386e46ca2c4eaf74e88572a5e37555"
    plan, post, closure = verified_release(scope, digest, 0)
    root = scope / "remote"
    bench, proof = plan["assets"]["candidate"], plan["build_proof"]
    build = bench["identity"]["build_id"]
    image = "62db2ce9191f287fca9f3e5a2547430088af3a7a2508be1c4521ccb57b05b62b"
    if filter_timing:
        image = "9eec22bfe9d4a0ce6c397d9c3285d370b3e6670375326466a6b774fd0867bbfc"
        check(build == "77b40bd854b4d06f537202d7c15c8c7d3b6f5641"
              and proof["filter_recipe"] == "12793e2c4e0ff60f2bcd626255877314f57a9a449fcdd4eed76af38d2cc6bfc5"
              and proof["kv_recipe"] == "18a00f9cd25370325eb808a6f667c1fc592cccdd5a9b24f74446578a5a7f4716"
              and bench["sha256"] == "25a1043803e89b2aae39169c44c61767ebb2618e4d38cb43d98553bd8a71477a"
              and proof["parent_sha256"] == "44f71cd8a70dabb28dbdb9db5e559ebbd9a79e69a89e61f823479e26f1206c51",
              "wrong untraced filter build")
    elif kv_timing or kv_control is not None:
        image = "83e4fddb56128f10b1e6f7bbc928f3a84003fdf455ecb1405276571ac11cf7b5"
        check(build == "25eb42d456ea6aa12d52d6057011d003ac527682"
              and proof["kv_recipe"] == "18a00f9cd25370325eb808a6f667c1fc592cccdd5a9b24f74446578a5a7f4716",
              "wrong KV build")
        if kv_timing:
            check(bench["sha256"] == "02f259d17b21b11a8005e7ce399f76c0ec989bd7222347e5292a8bfa9693aaed"
                  and proof["parent_sha256"] == "408bd4be0ae732d1317e01b7cacbe91607a7804837753cd0b610b5724608e233",
                  "wrong untraced KV cohort or parent")
        else:
            check(proof["trace_sha256"] == baseline_plan["build_proof"]["trace_sha256"]
                  and proof["source_sha256"] == baseline_plan["build_proof"]["source_sha256"]
                  and plan["references"] == baseline_plan["references"], "different KV trace control")
    else:
        check(build == "37cad5b94e1632ab085c6c655e3da88d80841f97", "vector parent")
    check(proof["identity"] == bench["identity"] and proof["passed"] and not proof["gpu_run"]
          and sha(root/"synapse-lie-bench") == bench["sha256"] == proof["cohort_sha256"]
          and ("trace_sha256" in proof) == diagnostic
          and proof["hip_fatbin_sha256"] == image and (extended or proof["parent_image"] == image)
          and proof["cost_recipe"] == "c7b5a42a040549ec5e7a6e968270263b5922bbdd3f15a6b99ea32664c8b51e43"
          and plan["predecessor_release_sha256"] == previous, "relink or predecessor")
    review = read(root / "matched-comparison.json")
    check(review["plan_sha256"] == digest, "review plan")
    names = [p["name"] for p in plan["work"][1:]]
    check(set(review["results"]) == set(names) and len(set(names)) == len(names)
          and len(names) == (2 if diagnostic else 16 if extended else 12),
          "unexpected trials")
    if not diagnostic:
        half = len(names)//2
        check([n[:-1] for n in names[:half]] == [n[:-1] for n in reversed(names[half:])]
              and all(n.endswith("a") for n in names[:half])
              and all(n.endswith("b") for n in names[half:]), "unpaired order")
    results, controls, physical = {}, {}, {}
    for phase in plan["work"][1:]:
        name = phase["name"]
        left, middle, suffix = name.split("-")
        model, mode, cohort = (left, middle, left) if diagnostic else ("q2", left, middle)
        priced = diagnostic or suffix.startswith(("priced", "compact"))
        command = read(root / (name+"-command.json"))
        args, env = command["argv"], command["env"]
        ref = plan["references"][cohort]
        check(args == phase["argv"] and all(env.get(k) == v for k, v in phase["env"].items())
              and args[0] == bench["path"] and ("--mtp" in args) == (mode == "mtp")
              and args[args.index("--model")+1] == plan["model_assets"]["qwen_"+model]["path"]
              and Path(args[args.index("--tokens-file")+1]).name == ref["file"]
              and env["LIE_QWEN_MTP_DS4_DEPTH"] == "2"
              and env["LIE_DIAG_QWEN_BATCH_WITNESS"] == str(int(diagnostic))
              and env["LIE_DIAG_QWEN_BATCH_COST_AWARE"] == str(int(priced))
              and env["LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT"] == "0", "runtime settings")
        switches = {"LIE_DIAG_QWEN_BATCH_COST_AWARE"}
        if extended:
            check(env["LIE_DIAG_QWEN_BATCH_KV_ONLY"] == str(int(suffix.startswith("compact"))),
                  "wrong KV-only switch")
            switches.add("LIE_DIAG_QWEN_BATCH_KV_ONLY")
        if filter_timing:
            check(env["LIE_DIAG_QWEN_BATCH_FILTER"] == str(int(suffix.startswith("filtered"))) and
                  env["LIE_DIAG_QWEN_BATCH_TWO_DRAFTS"] == "0", "wrong filter settings")
            switches.add("LIE_DIAG_QWEN_BATCH_FILTER")
        normalized = ([a for a in args if a not in ("--mtp", args[args.index("--output")+1])],
                      {k: v for k, v in env.items() if k not in switches})
        check(normalized == controls.setdefault(cohort, normalized), "different control parameters")
        corpus = root / ref["file"]
        check(sha(corpus) == ref["sha256"], "input hash")
        ids = read(corpus)
        prompts = [ids[i:i+8192] for i in range(0, 65536, 8192)]
        physical[cohort] = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
        stats = sample(root / (name+".jsonl"), prompts, ref["output"], build, mode)
        status = read(root / (name+"-exit.json"))
        check(status["actual_exit_code"] == 0 and status["error"] is None, "command failed")
        peak = cpu_peak(status)
        recorded = review["results"][name]
        check(recorded["exact"] and recorded["period_two"] == stats["period_two_users"]
              and all(recorded[k] == stats[k] for k in
              ("calls", "offered", "accepted", "prefill_ns", "decode_ns")), "review totals")
        stats.update(advances=1024-stats["accepted"], rejected=stats["offered"]-stats["accepted"],
                     peak_cpu_mc=peak)
        if extended:
            stats.update(guard_peak_cpu_mc=status["peak_cpu_mc"],
                         telemetry_peak_cpu_mc=max(p["cpu_mc"] for p in status["hwmon"]))
        stats["target_positions"] = stats["advances"]+stats["offered"]
        log = (root / (name+".stderr")).read_text()
        storage, = [l for l in log.splitlines() if l.startswith("LIE_QWEN_ROW_STORAGE ")]
        backing = dict(pair.split("=") for pair in storage.split()[1:])
        check(backing["selected"] == backing["reused"] == str(int(model == "q4"))
              and int(backing["bytes"]) == (102400491520 if model == "q4" else 0)
              and backing["copy_ns"] == backing["verify_ns"] == "0", "backing changed")
        if diagnostic:
            stats.update(vector_decisions(log.splitlines(), ref["output"], stats, status, recorded))
            if kv_control is not None:
                check(env["LIE_DIAG_QWEN_BATCH_KV_ONLY"] == "1", "KV-only route disabled")
                before = (original / (name+".stderr")).read_text().splitlines()
                stats.update(compact_groups(log.splitlines(), recorded))
                stats.update(common_proposals(log.splitlines(), before, ref["output"]))
                check(stats["decisions_sha256"] == baseline["runs"][name]["decisions_sha256"]
                      and stats["common_offers"] == stats["offered"]
                      and not any(stats[x] for x in ("control_only", "candidate_only", "changed_drafts",
                                                     "changed_decisions")), "different draft trajectory")
            check(all(stats[k] == recorded[k] for k in ("advances", "target_positions")), "trace counts")
            for key in ("prefill_ns", "decode_ns"):
                del stats[key]
        else:
            check(not any(marker in log for marker in ("G01_DRAFT", "G01_INVALID", "G01_SHORT_IQ2",
                                                      "LIE_QWEN_MTP_BATCH_COST", "LIE_QWEN_MTP_KV_ONLY",
                                                      "LIE_QWEN_MTP_FILTER ", "_BATCH_WITNESS ")),
                  "instrumented timing")
            check(not priced or 0 < stats["offered"] < stats["advances"]-8, "no skipped drafts")
            stats.update(pp=65536e9/stats["prefill_ns"], tg=1024e9/stats["decode_ns"],
                         ms_per_call=stats["decode_ns"]/1e6/stats["calls"])
        results[name] = stats
    return dict(scope=scope.name, diagnostic_only=diagnostic, promoted=False,
                plan_sha256=digest, strong_sha256=post["strong_sha256"],
                release_sha256=post["release_sha256"], verified_files=len(closure["artifact_hashes"]),
                bench_sha256=bench["sha256"], parent_sha256=proof["parent_sha256"],
                parent_build_id=build, hip_image_sha256=proof["hip_fatbin_sha256"],
                **(dict(source=build, filter_recipe=proof["filter_recipe"], predecessor_sha256=previous)
                   if filter_timing else
                   dict(source=build, kv_recipe=proof["kv_recipe"], predecessor_sha256=previous)
                   if kv_timing else
                   dict(source=build, kv_recipe=proof["kv_recipe"], control_sha256=baseline["plan_sha256"])
                   if kv_control is not None else
                   dict(source="394d78ea50671cd3f645e6b1130ba5829d9047bb", object_sha256=proof["new_object"])),
                physical_prompt_matrix_sha256=physical,
                order=names, runs=results, exact_ids=sum(r["exact_output_ids"] for r in results.values()),
                pooled={} if diagnostic else {
                    c: vector_pooled(results, c, kv_timing, filter_timing) for c in ("dec04", "dec11")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--kv-cost", action="store_true", help="Check both mirrored Q2 KV-only timing cohorts")
    group.add_argument("--filter-cost", action="store_true", help="Check mirrored Q2 greedy filter timing")
    group.add_argument("--vector-kv", type=Path, metavar="CONTROL", help="Check KV-only groups against a prior trace")
    group.add_argument("--vector-trace", action="store_true", help="Replay adaptive Q2 and Q4 draft events")
    group.add_argument("--vector-cost", action="store_true", help="Replay mirrored Q2 C8 comparisons")
    group.add_argument("--order-control", action="store_true", help="Audit rejected all-off timing and prior controls")
    group.add_argument("--compact-inject", action="store_true", help="Audit fixed compact-tail storage")
    group.add_argument("--full-inject", action="store_true", help="Replay original Q2/Q4 on the clean build")
    group.add_argument("--draft-trace", action="store_true", help="Audit per-user draft decisions")
    group.add_argument("--budget", action="store_true", help="Derive the crossover cost per call")
    group.add_argument("--abba", choices=("FIRST_VIEW", "HC_UP", "Q8_OUTPUT", "FIXED_DOWN", "SHORT_IQ2"))
    args = parser.parse_args()
    data = (vector_report(args.scope, False, filter_timing=True) if args.filter_cost else
            vector_report(args.scope, False, kv_timing=True) if args.kv_cost else
            vector_report(args.scope, True, args.vector_kv) if args.vector_kv else
            vector_report(args.scope, args.vector_trace) if args.vector_trace or args.vector_cost else
            full_inject(args.scope) if args.full_inject else
            draft_trace(args.scope, args.compact_inject) if args.draft_trace or args.compact_inject else
            failed_order_control(args.scope) if args.order_control else report(args.scope, args.abba))
    print(json.dumps(cost_budget(data) if args.budget else data, indent=2, sort_keys=True))
