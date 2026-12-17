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


def dispatch_check(production, witness):
    plan, release = released_plan(witness, COUNT_PLAN, COUNT_RELEASE)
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
          sha(Path(__file__).with_name("point-f32-count.c"))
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
    groups = count_groups((remote / "stderr.log").read_text().splitlines())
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
    return dict(plan_sha256=COUNT_PLAN, release_sha256=COUNT_RELEASE, strong_sha256=release["strong"],
                successful_host_submissions=groups, kfd_samples=active, timing_included=False,
                client_sha256=sha(witness / "bench"), hip_fatbin_sha256=hashes.pop(),
                measurements_sha256=sha(remote / "measurements.jsonl"), **info)


if __name__ == "__main__":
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
