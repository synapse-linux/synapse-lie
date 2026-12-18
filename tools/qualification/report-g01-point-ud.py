#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the released Point UD run with the historical multi-user subset."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
import tempfile

REFERENCE = Path(__file__).resolve().parents[2] / "docs/benchmarks/2026-10-02/strix-point/rocm10-distrobox-multi/input/lie"
PLAN = "bc87522508ff7ae61c347b68c403bee51190a03880064333d3e729eb5e40b0bf"
RELEASE = "0ce1cbe5365ee29bbecdb561cf04ae452ca855f22f0e0fe59854285fc42b664c"
WMMA_PLAN = "99aada5962b773279e183cbdc65e65c6ea71606d92e8382d94484032652dc188"
WMMA_RELEASE = "ddaebdeff6d4feed116a9b126d8fde0a9e356813bac5bd356511e500f2053fe1"
TRIPLE_PLAN = "3ca4f40ba3dedf8f435e3a01da2a347280eef24e95a1f0e48789ef968754ab5a"
TRIPLE_RELEASE = "92631df057940c2389c560fbebd1c1f84e383bb9b5838119bf14f7676534b27c"
INTEGRATED_PLAN = "21b25ca59b12d6692fbf10e170676776543dace01f78417f09cb1d185659c4b8"
INTEGRATED_RELEASE = "ae0e85d7190b9014b08f391f39acd9d58a122ada7703743d13952db84a872ec5"
COUNT_PLAN = "5dee90c9eb032dd8417c161687342bf6dbf8b73f04c38241183e0950211084b1"
COUNT_RELEASE = "e8ea93631035f30298d3ae7304dc1026978e3fac13e3cb28a0ab66660b983c78"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def difference(left, right):
    check(len(left) == len(right) == 128, "TG128 required")
    return next((dict(index=i, left=a, right=b) for i, (a, b) in
                 enumerate(zip(left, right)) if a != b), None)


def measure(events, users, expected):
    def group(event):
        return [v for v in events if v["event"] == event and v["users"] == users]

    prompt, = group("input")
    load, = group("model_loaded")
    check(prompt["context_capacity"] == load["context_capacity"] == 4096 and
          prompt["physical_ids"] == expected and len(expected) == 2048 and
          prompt["depth"] == 0, "input differs")
    samples = group("sample")
    check(len(samples) == 4, "incomplete repetitions")
    witness = samples[0]
    for i, s in enumerate(samples):
        check(s["warmup"] == (i == 0) and s["rep"] == i and s["depth"] == s["cache_tokens"] == 0
              and s["prefill_tokens_per_user"] == 2048 and s["output_tokens"] == users * 128
              and s["finite_frontiers"] and s["identical_input_peers_verified"]
              and s["prefill_ns"] > 0 and s["decode_ns"] > 0, "invalid sample")
        check(all(s[k] == witness[k] for k in ("output_ids", "prefill_logits_sha256",
              "decode_logits_sha256", "decode_batches", "decode_single_calls", "decode_batch_rows")),
              "unstable repeated sample")
    result = {k: witness[k] for k in ("prefill_logits_sha256", "decode_logits_sha256",
              "decode_batches", "decode_single_calls", "decode_batch_rows")}
    for phase, tokens in (("prefill", 2048), ("decode", 128)):
        times = [s[phase + "_ns"] for s in samples]
        rates = [tokens * users * 1e9 / ns for ns in times[1:]]
        result[phase] = dict(ns_including_warmup=times, rates=rates, median=median(rates))
    return result, witness["output_ids"]


def released_plan(scope, plan_sha, release_sha):
    remote = scope / "remote"
    post = read(scope / "post-check.log")
    release = read(remote / "release.json")
    strong = read(remote / "strong.json")
    check(sha(remote / "release.json") == post["release"] == release_sha and
          sha(remote / "strong.json") == release["strong"] and not release["future_grant"]
          and strong["passed"] and strong["container_retired"] and strong["unchanged"]
          and strong["kfd_scans"] == [[], []], "closure")
    check(len(post["scans"]) == 2 and post["scans"][0] < post["scans"][1] and
          all(post[k] for k in ("owned_gone", "original_lock_reacquired", "unchanged",
                                 "kfd_empty")), "external check")
    for name, digest in strong["files"].items():
        check(Path(name).name == name and sha(remote / name) == digest, name)
    plan = read(remote / "manifest.json")
    old = read(REFERENCE / "manifest.json")
    check(sha(remote / "manifest.json") == plan_sha and plan["historical_sha256"] ==
          sha(REFERENCE / "result.json") and plan["image"] == old["image"] and
          plan["model_plan"] == old["model_plan"], "input provenance")
    check(sha(remote / "runner.py") == plan["runner_sha256"] and
          strong["label"] == release["label"] == plan["label"], "runner provenance")
    return plan, release


def verified_events(root, plan, historical=False):
    result = read(root / "result.json")
    check(result["exit_code"] == result["child_exit_code"] == 0 and
          result["models_before"] == result["models_after"] == plan["model_stat"]
          and result["model_attempted"] and not result["cleanup_failures"], "model run")
    events = rows(root / "measurements.jsonl")
    identity = events[0]
    check(events[-1]["event"] == "complete" and events[-1]["exit_code"] == 0 and
          not identity["synthetic"] and identity["suite"] == "multi" and identity["mode"] == "ar"
          and identity["execution"] == "LIE-reactive-ready-batch" and
          identity["prefill_chunk"] == identity["pp_target"] == 2048 and
          identity["output_limit"] == 128, "benchmark identity")
    telemetry = rows(root / "telemetry.jsonl")
    active = [s for s in telemetry if s["kernel_kfd"]]
    check(active and any(s["gpu"]["gpu_busy_percent"] > 0 for s in active), "no GPU evidence")
    if not historical:
        check(identity["build_id"] == plan["source_commit"] and
              result["bench_command"] == plan["command"] and
              {p for s in active for p in s["kernel_kfd"]} == {result["container_host_pid"]},
              "Point build, command or owner")
    return events, telemetry, len(active)


def report(scope, *, plan_sha=PLAN, release_sha=RELEASE):
    remote = scope / "remote"
    plan, release = released_plan(scope, plan_sha, release_sha)
    expected = next(x for x in rows(REFERENCE / "measurements.jsonl") if x["event"] == "input")
    data, ids = {}, {}
    for label, root in (("historical", REFERENCE), ("current", remote)):
        events, telemetry, active_count = verified_events(root, plan, historical=root == REFERENCE)
        data[label] = dict(measurements_sha256=sha(root / "measurements.jsonl"),
                           source=read(root / "manifest.json")["source_commit"],
                           transport=read(root / "manifest.json")["transport"],
                           peak_sensor_c=max(t["value_c"] for s in telemetry for t in s["temperatures"]),
                           peak_device_gtt_bytes=max(s["gpu"]["mem_info_gtt_used"] for s in telemetry),
                           kfd_samples=active_count)
        ids[label] = {}
        for case, width in (("C1", 1), ("C8", 8)):
            data[label][case], ids[label][case] = measure(events, width, expected["physical_ids"])
        data[label]["first_C1_C8_difference"] = difference(ids[label]["C1"], ids[label]["C8"])
    for case in ("C1", "C8"):
        data[case] = dict(first_difference=difference(ids["historical"][case], ids["current"][case]),
                          delta_pct={k: 100 * (data["current"][case][k]["median"] /
                                     data["historical"][case][k]["median"] - 1)
                                     for k in ("prefill", "decode")})
    return dict(plan_sha256=plan_sha, release_sha256=release_sha, strong_sha256=release["strong"],
                image=plan["image"], model_revision=plan["model_plan"]["revision"],
                input_sha256=expected["physical_ids_sha256"], benchmark_sha256=
                plan["artifacts"]["runtime/bin/synapse-lie-bench"], results=data)


def device_comparison(control, diagnostic, info, triple):
    with tempfile.TemporaryDirectory() as work:
        if triple:
            from hip_codeobjects import extract_codeobjects
            left, right = [
                sorted(map(sha, extract_codeobjects(scope / "bench", Path(work) / scope.name)))
                for scope in (control, diagnostic)]
            check(len(left) == 32 and sorted(left + [info["additional_object"]]) == right,
                  "expected exactly one additional shared F32 object")
        else:
            for scope in (control, diagnostic):
                payload = Path(work) / "device.bin"
                subprocess.run(["objcopy", "-O", "binary", "--only-section=.hip_fatbin",
                                scope / "bench", payload], check=True)
                check(sha(payload) == info["fatbin_sha256"], "HIP objects differ")


def check_f32_results(control, trial, width, reference, selected):
    def outputs(scope):
        return [r["output_ids"] for r in rows(scope / "remote/measurements.jsonl")
                if r["event"] == "sample" and r["users"] == width]

    ids = outputs(control)
    check(len(ids) == 4 and all(len(row) == 128 for row in ids) and ids == outputs(trial)
          and all(reference[k] == selected[k] for k in ("prefill_logits_sha256", "decode_logits_sha256")),
          f"F32 output drift at C{width}")
    return sha256(json.dumps(ids[0], separators=(",", ":")).encode("ascii")).hexdigest()


def attention_comparison(control, diagnostic):
    base = report(control)
    triple = sha(diagnostic / "remote/manifest.json") == TRIPLE_PLAN
    plan, release = (TRIPLE_PLAN, TRIPLE_RELEASE) if triple else (WMMA_PLAN, WMMA_RELEASE)
    trial = report(diagnostic, plan_sha=plan, release_sha=release)
    normal, experiment = [read(p / "remote/manifest.json") for p in (control, diagnostic)]
    for key in ("source_commit", "command", "transport", "image", "model_stat",
                "model_plan", "build_info", "runner_sha256", "thermal_ceiling_c"):
        check(normal[key] == experiment[key], f"diagnostic changed {key}")
    info = experiment["diagnostic"]
    check(info["control_sha256"] == base["benchmark_sha256"] and
          trial["benchmark_sha256"] != base["benchmark_sha256"], "control provenance")
    sources = [("point-pp.hip" if triple else "point-pp.c", "source_sha256"),
               ("link.py", "link_sha256")]
    if triple:
        sources.append(("hip.py", "compile_sha256"))
    for path, key in sources:
        check(sha(diagnostic / path) == info[key], "link input drift")
    for scope, result in ((control, base), (diagnostic, trial)):
        check(sha(scope / "bench") == result["benchmark_sha256"], "different client")
    device_comparison(control, diagnostic, info, triple)
    stderr = (diagnostic / "remote/stderr.log").read_text().splitlines()
    markers = [line for line in stderr if line.startswith("G01_POINT_")]
    expected = "G01_POINT_F32 triples=432" if triple else "G01_POINT_WMMA dense=432 sparse=0"
    check(markers == [expected], "diagnostic coverage")
    trial["diagnostic"] = dict(**info, host_counts=markers[0], control_release=RELEASE)
    return compare_widths(control, diagnostic, base, trial, exact=triple)


def compare_widths(control, diagnostic, base, trial, *, exact):
    for name in ("C1", "C8"):
        c = base["results"]["current"][name]
        t = trial["results"]["current"][name]
        h = trial["results"]["historical"][name]
        check(all(c[key] == t[key] for key in
                  ("decode_batches", "decode_single_calls", "decode_batch_rows")), "batch drift")
        if exact:
            trial["results"][name].update(
                output_ids_compact_json_sha256=check_f32_results(control, diagnostic, int(name[1:]), c, t),
                control_ids_and_frontier_hashes_equal=True)
        trial["results"][name].update(
            vs_control_pct={phase: 100 * (t[phase]["median"] / c[phase]["median"] - 1)
                            for phase in ("prefill", "decode")},
            vs_october_logits_equal={phase: t[phase + "_logits_sha256"] == h[phase + "_logits_sha256"]
                                     for phase in ("prefill", "decode")})
    return trial


def point_images(probe, production):
    """Rebuilds can change ELF metadata. Compare every text and constant section."""
    from hip_codeobjects import extract_codeobjects
    reader = Path(__file__).with_name("qwen-mtp-confidence") / "seed_peers/images.py"
    sections = runpy.run_path(str(reader))["sections"]

    def fingerprint(binary, out):
        modules = extract_codeobjects(binary, out)
        return sorted(tuple((name, sha256(data).hexdigest())
                            for name, (_, data) in sorted(sections(module).items()))
                      for module in modules)

    with tempfile.TemporaryDirectory() as work:
        previous = fingerprint(probe / "bench", Path(work) / "probe")
        current = fingerprint(production / "bench", Path(work) / "native")
    check(len(current) == 33 and current == previous, "Point device section mismatch")
    return sha256(json.dumps(current, separators=(",", ":")).encode("ascii")).hexdigest()


def integrated_comparison(control, probe, production):
    # First qualify the earlier portable kernel against the unchanged scalar control.
    check(sha(probe / "remote/manifest.json") == TRIPLE_PLAN, "expected F32 probe")
    diagnostic = attention_comparison(control, probe)
    trial = report(production, plan_sha=INTEGRATED_PLAN, release_sha=INTEGRATED_RELEASE)
    before, after = [read(scope / "remote/manifest.json") for scope in (control, production)]
    for key in ("command", "transport", "image", "model_stat", "model_plan",
                "runner_sha256", "thermal_ceiling_c"):
        check(before[key] == after[key], f"production changed {key}")
    check("diagnostic" not in after and sha(production / "bench") == trial["benchmark_sha256"],
          "expected native client")
    check(dict(before["build_info"], build_id=after["source_commit"]) == after["build_info"],
          "unexpected build configuration")
    trial["integrated"] = dict(control_release=RELEASE, probe_release=diagnostic["release_sha256"],
                               module_count=33, text_rodata_sha256=point_images(probe, production))
    return compare_widths(control, production, report(control), trial, exact=True)


def count_groups(lines):
    seen = [line for line in lines if line.startswith(("G01_POINT_HOST ", "point="))]
    expected = [f"G01_POINT_HOST group={i}" for i in range(1, 10)]
    expected.insert(1, "point=0 depth=0 users=1 warmup=0 output=128 completed")
    expected.extend(["point=1 depth=0 users=8 warmup=0 output=128 completed",
                     "G01_POINT_HOST total=108"])
    check(seen == expected, "Point host calls out of order or incomplete")
    return {"C1": 12, "C8": 96}


def diagnostic(production, witness, plan_sha, release_sha, wrapper):
    plan, release = released_plan(witness, plan_sha, release_sha)
    remote = witness / "remote"
    events, _, active = verified_events(remote, plan)
    native = read(production / "remote/manifest.json")
    expected = native["command"].copy()
    expected[expected.index("--warmups") + 1] = "0"
    expected[expected.index("--repetitions") + 1] = "1"
    check(plan["command"] == expected, "unexpected count command")
    for key in ("source_commit", "transport", "image", "model_stat", "model_plan",
                "build_info", "thermal_ceiling_c"):
        check(plan[key] == native[key], f"counter changed {key}")
    info = plan["diagnostic"]
    check(sha(witness / "bench") == plan["artifacts"]["runtime/bin/synapse-lie-bench"]
          and sha(production / "bench") == info["control_sha256"]
          and sha(witness / "count.c") == info["source_sha256"] ==
          sha(Path(__file__).with_name(wrapper))
          and sha(witness / "link.py") == info["link_sha256"], "count link inputs")
    with tempfile.TemporaryDirectory() as work:
        payload = Path(work) / "device.bin"
        hashes = set()
        for scope in (production, witness):
            subprocess.run(["objcopy", "-O", "binary", "--only-section=.hip_fatbin",
                            scope / "bench", payload], check=True)
            check(payload.stat().st_size > 0, "missing device payload")
            hashes.add(sha(payload))
        check(len(hashes) == 1, "count link changed HIP image")
    samples = [v for v in events if v["event"] == "sample"]
    check([s["users"] for s in samples] == [1, 8], "unexpected count widths")
    original = rows(production / "remote/measurements.jsonl")
    for s in samples:
        width = s["users"]
        prompt, = [v for v in events if v["event"] == "input" and v["users"] == width]
        ref = next(v for v in original if v["event"] == "input" and v["users"] == width)
        check(prompt["physical_ids"] == ref["physical_ids"] and prompt["context_capacity"] == 4096,
              "count input mismatch")
        base = next(v for v in original if v["event"] == "sample" and v["users"] == width)
        check(not s["warmup"] and all(s[k] == base[k] for k in (
              "depth", "cache_tokens", "prefill_tokens_per_user", "output_tokens", "output_ids",
              "finite_frontiers", "identical_input_peers_verified", "prefill_logits_sha256",
              "decode_logits_sha256", "decode_batches", "decode_single_calls", "decode_batch_rows")),
              f"C{width} count run drift")
    return dict(plan_sha256=plan_sha, release_sha256=release_sha, strong_sha256=release["strong"],
                kfd_samples=active, timing_included=False,
                client_sha256=sha(witness / "bench"), hip_fatbin_sha256=hashes.pop(),
                measurements_sha256=sha(remote / "measurements.jsonl"), **info)


def dispatch_check(production, witness):
    summary = diagnostic(production, witness, COUNT_PLAN, COUNT_RELEASE, "point-f32-count.c")
    lines = (witness / "remote/stderr.log").read_text().splitlines()
    summary["successful_host_submissions"] = count_groups(lines)
    return summary


def compare_frontiers(lines, samples):
    """Match the two histories through the first different choice, inclusive."""
    import math
    import re
    from struct import pack, unpack

    def f32(value):
        return unpack("=f", pack("=f", float(value)))[0]

    records = [s for s in lines if s.startswith(("POINT_", "point="))]
    check(len(records) == 110 and [s["users"] for s in samples] == [1, 8], "frontier count")
    ids = [sample["output_ids"] for sample in samples]
    check(all(len(seq) == 128 for seq in ids) and ids[0][:52] == ids[1][:52]
          and ids[0][52] != ids[1][52], "different token boundary")
    vocab = None
    pairs = []
    for arm, sample in enumerate(samples):
        width = sample["users"]
        for i in range(53):
            fields = records[arm * 55 + i].split()
            check(len(fields) == 13 and fields[:3] == ["POINT_AR", str(width), str(i)], "record order")
            n, digest = int(fields[3]), fields[4]
            if vocab is None:
                vocab = n
            check(n == vocab and 1 < n <= 524288 and re.fullmatch(r"[a-f0-9]{64}", digest),
                  "frontier identity")
            token, top, runner = map(int, (fields[5], fields[6], fields[8]))
            a, b = map(f32, (fields[7], fields[9]))
            changed, peak, rms = int(fields[10]), float(fields[11]), float(fields[12])
            check(token == sample["output_ids"][i] == top and 0 <= top < n and
                  0 <= runner < n and runner != top and a >= b and
                  all(map(math.isfinite, (a, b, peak, rms))), "frontier ranking")
            check(0 <= changed <= n and 0 <= rms <= peak and
                  ((changed == 0 and rms == peak == 0) or
                   (changed > 0 and 0 < peak <= rms * math.sqrt(n) * (1 + 1e-10)
                    and rms <= peak * math.sqrt(changed / n) * (1 + 1e-10))), "score delta")
            check(i or digest == sample["prefill_logits_sha256"], "prefill hash")
            side = dict(sha256=digest, top_id=top, top_logit=a, second_id=runner,
                        second_logit=b, margin=a-b)
            if arm == 0:
                check(changed == 0, "C1 self comparison")
                pairs.append(dict(index=i, C1=side))
            else:
                first = pairs[i]["C1"]
                check((bool(changed) == (digest != first["sha256"])) and
                      (i or not changed), "delta or starting state mismatch")
                if digest == first["sha256"]:
                    check(first == side, "equal hashes but different top two")
                for k in ("top_logit", "second_logit"):
                    check(abs(first[k] - side[k]) <= peak * (1 + 1e-10), "impossible rank change")
                pairs[i].update(C8=side, changed=changed, peak_abs=peak, rms=rms)
        check(records[arm*55+53] == f"POINT_DONE {width} 128 {arm*128} {arm*128}" and
              records[arm*55+54] == f"point={arm} depth=0 users={width} warmup=0 output=128 completed",
              "dispatch or completion")
    first = next((p["index"] for p in pairs if p["changed"]), None)
    check(first is not None, "no numerical divergence")
    return dict(first_logit_change=first, first_id_change=52, vocab=vocab,
                single_calls=128, completed_eight_row_calls=128, frontiers=pairs)


def frontier_report(production, witness, plan_sha, release_sha, prior_release):
    result = diagnostic(production, witness, plan_sha, release_sha, "point-ar-frontiers.c")
    meta = read(witness / "remote/manifest.json")
    check(meta["prior_release_sha256"] == prior_release and
          result["retirement_sha256"] == sha(Path(__file__).with_name("point_retirement.py")) and
          result["lifecycle_sha256"] == sha(witness / "lifecycle.py"), "Point supervisor")
    samples = [v for v in rows(witness / "remote/measurements.jsonl") if v["event"] == "sample"]
    lines = (witness / "remote/stderr.log").read_text().splitlines()
    result.update(compare_frontiers(lines, samples))
    result["control_release_sha256"] = INTEGRATED_RELEASE
    result["source_commit"] = meta["source_commit"]
    result["stderr_sha256"] = sha(witness / "remote/stderr.log")
    return result


def ar_review(production, witness):
    released_plan(production, INTEGRATED_PLAN, INTEGRATED_RELEASE)
    return frontier_report(production, witness,
        "068932ae9b2d0625e1af6ae3588ecdb2490d8cc3289310ed5bdb479a91ca7142",
        "23eb62477fd42cbfd883a5e26d4918940aed2d18b630c976bbbdecd4632e7f59",
        "ea6f7383748d850ea4884cdea16d7138a2588c14b556e51fe2e87f9b01770135")


def compare_states(lines, prompt, scores):
    """Compare only semantically identical components of the first row."""
    import math
    import re
    import struct

    roles = {1: "tokens", 2: "logits", 3: "K", 4: "V", 5: "conv", 6: "recurrent",
             7: "PLE", 8: "ngram", 9: "index", 10: "block_keys", 11: "header",
             12: "scalar", 65537: "positions"}
    fixed = {(1, 0), (2, 0), (7, 0), (8, 0), (11, 0), (12, 0), (12, 1), (65537, 0)}
    trunk = {(role, layer) for layer in range(48)
             for role in ((5, 6) if (layer + 1) % 4 else (3, 4, 9, 10))}
    blocks = [line.split() for line in lines if line.startswith("UD_")]
    points = [2048, 2049, 2079, 2080]
    check(len(blocks) == 2 * len(points) * (1 + len(fixed | trunk)), "section inventory")
    records, offset = {}, 0
    for width in ("C1", "C8"):
        for pos in points:
            key = [width[1:], str(pos)]
            meta = blocks[offset]
            offset += 1
            check(len(meta) == 5 and meta[:3] == ["UD_STATE", *key] and
                  int(meta[3]) == len(fixed | trunk), "layout descriptor")
            data, amount = {}, 0
            for index in range(int(meta[3])):
                fields = blocks[offset]
                offset += 1
                check(len(fields) == 14 and fields[:4] == ["UD_BLOCK", *key, str(index)]
                      and re.fullmatch(r"[a-f0-9]{64}", fields[-1]), "section order or hash")
                role, layer, dtype, rank, *shape, size = map(int, fields[4:-1])
                check(0 < rank <= 4 and 0 < dtype <= 4 and min(shape[:rank]) > 0
                      and not any(shape[rank:]) and math.prod(shape[:rank]) * (1, 4, 2, 4)[dtype-1] == size
                      and (role, layer) not in data, "invalid section dimensions")
                data[role, layer] = (dtype, shape[:rank], fields[-1])
                amount += size
            check(amount == int(meta[4]) and set(data) == fixed | trunk, "typed payload")
            prefix = scores["frontiers"][:pos-2048]
            tokens = prompt + [record[width]["top_id"] for record in prefix]
            expected = sha256(struct.pack(f"<{pos}i", *tokens)).hexdigest()
            check(data[1, 0] == (2, [pos], expected) and data[2, 0] ==
                  (4, [scores["vocab"]], scores["frontiers"][pos-2048][width]["sha256"]),
                  "state is not the measured frontier")
            records[width, pos] = data
    result = []
    for pos in points:
        a, b = records["C1", pos], records["C8", pos]
        check(all(a[key][:2] == b[key][:2] for key in a), "state shapes differ")
        changes = sorted((key for key in a if a[key] != b[key]), key=lambda k: (k[1], k[0]))
        result.append(dict(position=pos, sections=len(a), changed=len(changes),
                           differences=[dict(role=roles[k], layer=i) for k, i in changes]))
    return result


def matched_observation(production, witness, baseline, plan, release, parent, kind):
    result = frontier_report(production, witness, plan, release, parent)
    remote = witness / "remote"
    lines = (remote / "stderr.log").read_text().splitlines()
    markers = "".join(line + "\n" for line in lines if line.startswith("POINT_"))
    check(result["logits_sha256"] == sha256(markers.encode()).hexdigest() and
          result["frontiers"] == baseline["frontiers"] and
          result["hip_fatbin_sha256"] == baseline["hip_fatbin_sha256"] and
          result[kind+"_sha256"] == sha(witness / (kind+".c")) ==
          sha(Path(__file__).with_name("point-ar-" + kind + ".c")), "probe changed ordinary observations")
    result.pop("frontiers")
    return result, lines


def state_review(production, witness, capture):
    result = ar_review(production, witness)
    state, lines = matched_observation(production, capture, result,
        "915f21af851f93a97d24d66d44bd4463c0b0f486685ffbbb0e445ad845cbaff3",
        "9f13b6306240857d64d0929af493401f7ceadbf3e30b03d210ee2b92a357a53a",
        result["release_sha256"], "state")
    events = rows(production / "remote/measurements.jsonl")
    prompts = [e["physical_ids"] for e in events if e["event"] == "input"]
    check(len(prompts) == 2 and prompts[0] == prompts[1] and len(prompts[0]) == 2048,
          "Point inputs differ across widths")
    state["positions"] = compare_states(lines, prompts[0], result)
    result["state"] = state
    return result


def compare_stages(lines):
    """Check all step-31 row-zero observations in execution order."""
    import re
    # Each layer has two residual sub-blocks. Only the second routes experts.
    prefix = [("norm", 40960), ("mix", 10240)]
    routed = [("router", 2052), ("ids", 40), ("weights", 40),
              ("experts", 102400), ("shared", 10240)]
    combine = [("res", 40960), ("block", 10240), ("combined", 40960)]
    layout = []
    for sub in range(8):
        layout.extend((sub, *s) for s in prefix)
        if sub % 2:
            layout.extend((sub // 2, *s) for s in routed)
        layout.extend((sub, *s) for s in combine)
    records = [s.split() for s in lines if s.startswith("UD_")]
    stride = len(layout) + 1
    check(len(records) == stride * 2, "stage count")
    pairs = []
    for arm, width in enumerate(("1", "8")):
        for i, (index, label, size) in enumerate(layout):
            fields = records[arm*stride+i]
            check(len(fields) == 6 and
                  fields[:5] == ["UD_STAGE", width, str(index), label, str(size)] and
                  re.fullmatch("[a-f0-9]{64}", fields[5]), "stage binding or order")
            if not arm:
                pairs.append(dict(index=index, part=label, bytes=size, C1=fields[5]))
            else:
                pairs[i]["C8"] = fields[5]
        end = records[(arm+1)*stride-1]
        check(len(end) == 7 and end[:6] == ["UD_BOUND", width, "96", "97", "48", "48"]
              and (int(end[6]) > 0 if not arm else end[6] == "0"), "eager probe scope")
    changed = [p for p in pairs if p["C1"] != p["C8"]]
    check(changed, "no differing stage")
    return dict(step=31, row=0, compared=len(pairs), different=len(changed),
                first_change=[changed[0]["index"], changed[0]["part"]], observations=pairs)


def stage_review(production, witness, capture, stages):
    result = state_review(production, witness, capture)
    stage, lines = matched_observation(production, stages, result,
        "dcc7d0d4c079dc5678ee95056d3cbe0f6fc82f8c5737053c7e42dd3c9ab0747d",
        "8068caf171ed4b219c21d9a1fd9c28fc054aa62e45a9f0be28af1a4420ca10fa",
        result["state"]["release_sha256"], "stages")
    stage.update(compare_stages(lines))
    result["stages"] = stage
    return result


def compare_vector(lines, stage):
    """Match both projections to the observed layer-two expert output."""
    import math
    import re
    labels = {"gate_q8": 2880, "gate": 25600, "down_q8": 11520, "down": 102400}
    core, parts, records = [], [], []
    for line in lines:
        fields = line.split()
        if line.startswith("PROJECTION "):
            records.append(fields)
        elif line.startswith("UD_STAGE ") and len(fields) == 6 and fields[3] in labels:
            parts.append(fields)
        else:
            core.append(line)
    check(compare_stages(core)["observations"] == stage["observations"] and
          len(parts) == 8 and len(records) == 4, "vector probe changed stage outputs")
    result = {}
    experts, = [v for v in stage["observations"] if v["part"] == "experts" and v["index"] == 2]
    for i, width in enumerate((1, 8)):
        key = f"C{width}"
        for j, (label, size) in enumerate(labels.items()):
            fields = parts[4*i+j]
            check(fields[:5] == ["UD_STAGE", str(width), "2", label, str(size)] and
                  re.fullmatch("[a-f0-9]{64}", fields[5]), "packed row layout")
            result.setdefault(label, {})[key] = fields[5]
        check(result["down"][key] == experts[key], "down output mismatch")
        for j, (name, shape, blocks, count) in enumerate((
                ("gate", [13, 2560, 640, width, 10, 80], 80, 6400),
                ("down", [8, 640, 2560, width*10, 1, 32], 200, 25600))):
            fields = records[2*i+j]
            check(len(fields) == 12 and fields[:3] == ["PROJECTION", str(width), name]
                  and list(map(int, fields[3:9])) == shape, "projection shape")
            packed, changed = map(int, fields[9:11])
            peak = float(fields[11])
            check(0 <= packed <= blocks and 0 <= changed <= count and math.isfinite(peak)
                  and peak >= 0 and bool(changed) == bool(peak)
                  and (i or not (packed or changed)), "projection deltas")
            if i:
                check(bool(changed) == (result[name]["C1"] != result[name]["C8"])
                      and bool(packed) == (result[name+"_q8"]["C1"] != result[name+"_q8"]["C8"]),
                      "hashes and deltas disagree")
                result[name].update(gguf_type=shape[0], k=shape[1], m=shape[2], changed=changed,
                                    elements=count, peak_abs=peak, active_blocks=blocks,
                                    changed_blocks=packed)
    return result


def vector_review(production, witness, capture, stages, vectors):
    result = stage_review(production, witness, capture, stages)
    vector, lines = matched_observation(production, vectors, result,
        "902eada166724ac7c0f3621d985d3d666e685bcd34aad3ebac8d9f23d442a549",
        "2ea0913a66d7bc241d107ae293555b868228c10df7810fb1d65b1b4092d27f5f",
        result["stages"]["release_sha256"], "vector")
    check(vector["stages_sha256"] == result["stages"]["stages_sha256"] ==
          sha(vectors / "point-ar-stages.c"), "wrong stage observer")
    vector["projections"] = compare_vector(lines, result["stages"])
    result["vector"] = vector
    return result


def carry_scores(lines, samples):
    """Score one full history pair and locate any remaining change."""
    import math
    import re
    check([s["users"] for s in samples] == [1, 8], "width order")
    rows = [s.split() for s in lines if s.startswith("POINT_")]
    check(len(rows) == 258, "score count")
    pairs = []
    for arm, sample in enumerate(samples):
        width = sample["users"]
        for i in range(128):
            row = rows[129*arm+i]
            check(len(row) == 13 and row[:4] == ["POINT_AR", str(width), str(i), "248320"]
                  and re.fullmatch("[a-f0-9]{64}", row[4]) and
                  row[5] == row[6] == str(sample["output_ids"][i])
                  and 0 <= int(row[6]) < 248320 and 0 <= int(row[8]) < 248320 and row[8] != row[6]
                  and all(math.isfinite(float(row[k])) for k in (7, 9, 11, 12))
                  and float(row[7]) >= float(row[9]) and
                  (i or row[4] == sample["prefill_logits_sha256"]), "score binding")
            changed, peak, rms = int(row[10]), float(row[11]), float(row[12])
            check(0 <= changed <= 248320 and 0 <= rms <= peak and
                  bool(changed) == bool(peak) == bool(rms), "score delta")
            if not arm:
                check(not changed, "C1 self difference")
                pairs.append(dict(index=i, C1=row[4], token1=int(row[5])))
            else:
                check(bool(changed) == (row[4] != pairs[i]["C1"]) and
                      (changed or row[4:10] == rows[i][4:10]), "cross-width score mismatch")
                pairs[i].update(C8=row[4], token8=int(row[5]), changed=changed)
        check(rows[129*arm+128] == ["POINT_DONE", str(width), "128", str(128*arm), str(128*arm)],
              "forward count")
    return dict(first_logit_difference=next((x["index"] for x in pairs if x["changed"]), None),
                first_id_difference=next((x["index"] for x in pairs if x["token1"] != x["token8"]), None),
                exact_score_pairs=sum(x["changed"] == 0 for x in pairs),
                matched_token_pairs=sum(x["token1"] == x["token8"] for x in pairs),
                scores_sha256=sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest())


def carry_review(production, candidate):
    sys.path.insert(0, str(Path(__file__).with_name("qwen-mtp-confidence")))
    from point_vector_images import compare
    released_plan(production, INTEGRATED_PLAN, INTEGRATED_RELEASE)
    plan, release = released_plan(candidate, "70aabba90d9ee4c10441edf467a268c9de6028d62b39d31b1e0ada1e35f5ff85",
                                  "1f3fb2ca2da452efc101b33ceb558a147a75f327c63ff16e30960c71861a568b")
    native = read(production / "remote/manifest.json")
    remote = candidate / "remote"
    events, _, active = verified_events(remote, plan)
    expected = native["command"].copy()
    expected[expected.index("--warmups")+1] = "0"
    expected[expected.index("--repetitions")+1] = "1"
    check(plan["command"] == expected and
          plan["prior_release_sha256"] == "2ea0913a66d7bc241d107ae293555b868228c10df7810fb1d65b1b4092d27f5f"
          and all(plan[k] == native[k] for k in ("source_commit", "transport", "image",
               "model_stat", "model_plan", "build_info", "thermal_ceiling_c")), "candidate provenance")
    diag = plan["diagnostic"]
    check(sha(candidate / "bench") == plan["artifacts"]["runtime/bin/synapse-lie-bench"]
          and sha(production / "bench") == diag["control_sha256"]
          and sha(candidate / "count.c") == diag["source_sha256"]
          and sha(candidate / "ordered.diff") == diag["diff_sha256"]
          and sha(candidate / "ordered/moe_vector.hip.o") == diag["object_sha256"]
          and sha(candidate / "link.py") == diag["link_sha256"]
          and sha(candidate / "ordered/audit.json") == diag["audit_sha256"], "link provenance")
    audit = compare(production / "bench", candidate / "bench")
    check(read(candidate / "ordered/audit.json") == json.loads(json.dumps(audit)), "GPU audit")
    samples = [v for v in events if v["event"] == "sample"]
    base = rows(production / "remote/measurements.jsonl")
    controls = [s for s in base if s["event"] == "sample" and s["users"] == 1]
    check(controls and len(samples) == 2, "sample count")
    for s in samples:
        width = s["users"]
        prompt, = [v for v in events if v["event"] == "input" and v["users"] == width]
        check(prompt["physical_ids"] == next(v["physical_ids"] for v in base if v["event"] == "input")
              and prompt["context_capacity"] == 4096 and not s["warmup"]
              and s["output_tokens"] == 128 * width and len(s["output_ids"]) == 128
              and s["finite_frontiers"] and s["identical_input_peers_verified"]
              and s["prefill_logits_sha256"] == controls[0]["prefill_logits_sha256"], "input or PP drift")
    check(all(samples[0][k] == c[k] for c in controls for k in ("output_ids", "decode_logits_sha256")),
          "C1 changed")
    result = carry_scores((remote / "stderr.log").read_text().splitlines(), samples)
    saved = read(remote / "result.json")
    check(all(result[k] == saved[k] for k in ("first_logit_difference", "first_id_difference")),
          "different local and remote verdicts")
    return dict(**result, control_release_sha256=INTEGRATED_RELEASE,
                control_build=plan["source_commit"], plan_sha256=sha(remote / "manifest.json"),
                release_sha256=sha(remote / "release.json"), strong_sha256=release["strong"],
                measurements_sha256=sha(remote / "measurements.jsonl"), stderr_sha256=sha(remote / "stderr.log"),
                client_sha256=sha(candidate / "bench"), dispatch=audit, kfd_samples=active, timing_included=False,
                final_logits_equal=samples[0]["decode_logits_sha256"] == samples[1]["decode_logits_sha256"],
                prefill_logits_sha256=samples[0]["prefill_logits_sha256"], **diag)


def native_carry_review(production, candidate, repeat):
    witness = carry_review(production, candidate)
    from point_vector_images import compare
    result = report(repeat,
                    plan_sha="42155a7157a47cf7afabef04dc04d8ff3d911d59c9d570d326beff8995f44c9e",
                    release_sha="8aa34ec0407228a9d3b45faf1f57854b21e9facc09d739605eafba524f5143ad")
    root = repeat / "remote"
    plan = read(root / "manifest.json")
    native = read(production / "remote/manifest.json")
    check(plan["prior_release_sha256"] == witness["release_sha256"]
          and all(plan[k] == native[k] for k in ("source_commit", "command", "transport", "image",
               "model_stat", "model_plan", "build_info", "thermal_ceiling_c")), "native repeat protocol")
    check(sha(repeat / "bench") == result["benchmark_sha256"] == sha(candidate / "ordered/bench")
          and compare(production / "bench", repeat / "bench") == witness["dispatch"]
          and sha(repeat / "ordered.diff") == witness["diff_sha256"]
          and all(witness[k] == plan["diagnostic"][k] for k in
                  ("object_sha256", "audit_sha256", "link_sha256", "control_sha256", "diff_sha256")),
          "native link or dispatch mismatch")
    control = rows(production / "remote/measurements.jsonl")
    prompt = next(s["physical_ids"] for s in control if s["event"] == "input")
    c1, ids = measure(control, 1, prompt)
    check(witness["exact_score_pairs"] == witness["matched_token_pairs"] == 128
          and witness["final_logits_equal"], "diagnostic has residual differences")
    for width in (1, 8):
        current, tokens = measure(rows(root / "measurements.jsonl"), width, prompt)
        old, _ = measure(control, width, prompt)
        check(tokens == ids and all(current[k] == c1[k] for k in
              ("prefill_logits_sha256", "decode_logits_sha256")), "paired results differ")
        check((current["decode_single_calls"], current["decode_batches"], current["decode_batch_rows"]) ==
              ((128, 0, 0) if width == 1 else (0, 128, 1024)), "changed decode width")
        result["results"][f"C{width}"]["vs_december_pct"] = {
            k: 100 * (current[k]["median"] / old[k]["median"] - 1) for k in ("prefill", "decode")}
    result["diagnostic"] = witness
    result["scope"] = plan["diagnostic"]["change"]
    result["all_samples_match_control_C1"] = True
    return result



DENSE_PLAN = "0ab84b63c2f79e792df6fa03801aef47f49944853d04ba98ccd366c6d6c79b90"
DENSE_RELEASE = "deb6fe0e4eac733b83cabb03a4040cbc005a5accfe8aaad1fe6ce4abf0b54a91"


def dense_images(control, candidate, audit):
    """Compare every original entry including relocated descriptor fields."""
    from serving_images import signature, extract
    with tempfile.TemporaryDirectory() as work:
        paths = [extract(root / "bench", Path(work) / label)
                 for label, root in (("ordered", control), ("dense", candidate))]
        left, right = [list(map(sha, files)) for files in paths]
        check(len(left) == len(right) == 33 and left == audit["control_images"]
              and right == audit["images"], "Point image inventory")
        changed = [i for i in range(len(left)) if left[i] != right[i]]
        check(len(changed) == 1 and changed == audit["changed"], "unrelated module changed")
        before, after = [dict(signature(files[changed[0]])) for files in paths]
        old, new = audit["prior"], audit["added"]
        check("AttentionScalarHeadTripleE" in old and "AttentionPointDenseFullTilesE" in new
              and old in before and new not in before and new in after
              and list(after.pop(new)) == audit["entry"] and list(before[old]) == audit["ref"]
              and before == after and len(before) == audit["other_entries_matched"],
              "unexpected Point device changes")
    return dict(unchanged_objects=len(left)-1, changed_object_index=changed[0],
                unchanged_entries_in_object=len(before), prior=audit["ref"], added=audit["entry"])


def dense_pair(control, candidate, prompt, width):
    old, ids = measure(control, width, prompt)
    new, current = measure(candidate, width, prompt)
    check(len(ids) == 128 and ids == current and all(old[key] == new[key] for key in
          ("prefill_logits_sha256", "decode_logits_sha256")), "dense boundary drift")
    calls = (128, 0, 0) if width == 1 else (0, 128, 1024)
    for result in (old, new):
        check((result["decode_single_calls"], result["decode_batches"],
               result["decode_batch_rows"]) == calls, "dense decode width")
    comparison = {}
    for key in ("prefill", "decode"):
        a, b = old[key], new[key]
        comparison[key] = dict(control=a, change_pct=100*(b["median"]/a["median"]-1),
                               ranges_overlap=max(min(r["rates"]) for r in (a, b)) <=
                                              min(max(r["rates"]) for r in (a, b)))
    return comparison


def dense_review(production, observed, control, candidate):
    ordered = native_carry_review(production, observed, control)
    result = report(candidate, plan_sha=DENSE_PLAN, release_sha=DENSE_RELEASE)
    base, trial = [read(root / "remote/manifest.json") for root in (control, candidate)]
    info = trial["diagnostic"]
    check(trial["prior_release_sha256"] == ordered["release_sha256"]
          and all(trial[k] == base[k] for k in ("source_commit", "command", "transport", "image",
               "model_stat", "model_plan", "build_info", "thermal_ceiling_c")), "dense protocol")
    audit = read(candidate / "audit.json")
    check(sha(candidate / "bench") == audit["client"] == result["benchmark_sha256"]
          and ordered["benchmark_sha256"] == audit["control"] == info["control_sha256"]
          and sha(observed / "ordered/moe_vector.hip.o") == info["carry_object_sha256"],
          "dense client provenance")
    for path, digest in info["inputs"].items():
        check(Path(path).name == path and sha(candidate/path) == digest, "dense input drift")
    result["device"] = dense_images(control, candidate, audit)
    original, recent = [rows(root / "remote/measurements.jsonl") for root in (control, candidate)]
    prompt = next(s["physical_ids"] for s in original if s["event"] == "input")
    for width in (1, 8):
        result["results"][f"C{width}"]["vs_ordered"] = dense_pair(original, recent, prompt, width)
    result.update(control_release_sha256=ordered["release_sha256"], scope=info["change"],
                  inputs=info["inputs"], matching_ids_and_boundaries=True)
    return result


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--dense":
        print(json.dumps(dense_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 5 and sys.argv[1] == "--ar-repeat":
        print(json.dumps(native_carry_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--ar-carry":
        print(json.dumps(carry_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 7 and sys.argv[1] == "--ar-vector":
        print(json.dumps(vector_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 6 and sys.argv[1] == "--ar-stages":
        print(json.dumps(stage_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 5 and sys.argv[1] == "--ar-state":
        print(json.dumps(state_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) == 4 and sys.argv[1] == "--ar-frontiers":
        print(json.dumps(ar_review(*map(Path, sys.argv[2:])), indent=2, sort_keys=True))
        sys.exit(0)
    if len(sys.argv) not in (2, 3, 4, 5):
        sys.exit("Usage: report-g01-point-ud.py CONTROL [ATTENTION_DIAGNOSTIC [NATIVE [COUNT]]]")
    scopes = list(map(Path, sys.argv[1:]))
    if len(scopes) >= 3:
        result = integrated_comparison(*scopes[:3])
        if len(scopes) == 4:
            result["dispatch"] = dispatch_check(*scopes[2:])
    else:
        result = report(*scopes) if len(scopes) == 1 else attention_comparison(*scopes)
    print(json.dumps(result, indent=2, sort_keys=True))
