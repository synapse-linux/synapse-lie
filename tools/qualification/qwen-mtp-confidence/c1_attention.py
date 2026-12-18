#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the native 2K C1 MTP prefill comparison and the two numerical screens."""
import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

from report import check, read, sha

# The first two controls are from different orders and use different aggregations.
ORIGINAL = "bc3a9a7ac716a19253cbcda7a0d81c23e95cf5514346e081b7da1babb9b6b99a"
SHARED = "2514764106b4f96153df3439bca9dc277b546e537ee0528405169d29d4c0428f"
TIMED = "bb9a7125b6b69f40ca292c95260df4ea7dc3aa8714fcb30996b211edc92a312d"
PROFILE = "26e0e57672accd1756c5659467ebf236af24eeefa70d7a8dcb85f9e4b9f5ba63"
WAVE = "f74d1065bc7216babcccfbd629a51be0202a0bf3386674613648a9d9863ac27d"
SOFTMAX = "4c753a4ba0f6bf69bc7b7351f1f753404713d6f25f67664e76fd90e5be5bed2e"
MODEL = "86d83ca16064f1a2ffe5deccd12a33250c60fe88da974d903d6df968effdbd12"
CONTROL = "AttentionScalarHeadQuadScorePrefetch"
CANDIDATE = "AttentionScalarHeadQuadSoftmaxDpp"
SWITCH = "LIE_DIAG_F32_SOFTMAX_DPP"


def retired_inventory(root, digest, predecessor=None, *, retained_assets=None):
    """Verify custody through external release, including a failed window."""
    remote = root / "remote"
    plan = read(remote / "plan.json")
    post = read(root / "post-release.json")
    strong = read(remote / "strong-closure.json")
    receipt = read(remote / "release.json")
    check(sha(remote / "plan.json") == sha(root / "plan.json") == digest
          == receipt["plan_sha256"] == strong["plan_sha256"], "wrong input plan")
    check(post["passed"] and post["scans"] == [dict(owned=[], kfd=[])] * 2
          and not receipt["future_grant"]
          and strong["registry_owned"] and strong["retirement_passed"]
          and strong["model_metadata_unchanged"]
          and post["strong_sha256"] == receipt["strong_closure_sha256"] == sha(remote / "strong-closure.json")
          and post["release_sha256"] == sha(remote / "release.json"), "invalid retirement")
    if predecessor:
        for key in ("strong_sha256", "release_sha256"):
            check(plan["predecessor_" + key] == predecessor[key], "unexpected predecessor")
    files = strong["artifact_hashes"]
    for name, value in files.items():
        check(Path(name).name == name and sha(remote / name) == value, name)
    check(files["tokens.json"] == plan["tokens_sha256"]
          and files["review.py"] == plan["review_sha256"], "changed corpus or reviewer")
    if retained_assets is None:
        for item in plan["assets"].values():
            check(files[Path(item["path"]).name] == item["sha256"], "changed binary")
    else:
        check(plan["assets"].keys() == retained_assets.keys(), "unexpected retained asset set")
        for name, local in retained_assets.items():
            asset = plan["assets"][name]
            check(local.stat().st_size == asset["stat"]["bytes"] and sha(local) == asset["sha256"],
                  "retained binary does not match local proof")
    record = dict(plan_sha256=digest, hashes=len(files), strong_sha256=post["strong_sha256"],
                  release_sha256=post["release_sha256"], released=receipt["at"])
    return plan, strong["failure"], record


def closed_inventory(root, digest, predecessor=None, *, retained_assets=None):
    """Require every planned command to succeed before accepting review results."""
    plan, failure, record = retired_inventory(root, digest, predecessor, retained_assets=retained_assets)
    remote = root / "remote"
    for step in plan["work"]:
        name = step["name"]
        cmd = read(remote / (name + "-command.json"))
        status = read(remote / (name + "-exit.json"))
        check(status["actual_exit_code"] == 0 and not status["error"] and cmd["argv"] == step["argv"]
              and all(cmd["env"].get(k) == v for k, v in step["env"].items()), name)
    return plan, failure, record


def release(root, digest, predecessor=None, *, retained_assets=None):
    """Only a successful independent review can qualify the run."""
    plan, failure, record = closed_inventory(root, digest, predecessor, retained_assets=retained_assets)
    check(failure is None, "invalid retirement")
    remote = root / "remote"
    review = read(remote / "review.stdout")
    check(read(remote / "review-exit.json")["actual_exit_code"] == 0
          and review["plan_sha256"] == digest, "review did not complete")
    return plan, review, record


def fixture(rows):
    check(len(rows) == 5 and rows[1] == dict(negative_control="one_bit_corruption", detected=True),
          "missing negative control")
    for i, index in enumerate((0, 2, 3)):
        check(rows[index] == dict(pattern=i, rows=2048, words=12582912, differences=0),
              "numerical mismatch or timing before qualification")
    ms = rows[-1]["abba_ms"]
    check(len(ms) == 16 and all(isfinite(x) and x > 0 for x in ms), "incomplete event times")
    pairs = [(ms[i], ms[i ^ 1]) for i in range(16) if i % 4 in (0, 3)]
    deltas = [100 * (y/x-1) for x, y in pairs]
    wins = sum(d < 0 for d in deltas)
    return dict(control_ms=median(x for x, _ in pairs), candidate_ms=median(y for _, y in pairs),
                paired_latency_pct=median(deltas), improving_pairs=wins, exact_words=3*12582912,
                passed=wins >= 6 and median(deltas) <= -1)


def workload(remote, name, tokens, count, mode="mtp", *, release_geometry=False,
             yarn2_capacity=None):
    rows = [json.loads(line) for line in (remote / (name + ".jsonl")).read_text().splitlines()]

    def event(tag):
        row, = (r for r in rows if r["event"] == tag)
        return row

    expected = dict(suite="corpus-walk-core", users=1, mode=mode, ctx_start=2048,
                    ctx_max=2048, prefill_chunk=2048, context_capacity=4096, rope_scaling="native",
                    output_limit=count, cache_policy="off", warmups=0, repetitions=1)
    if release_geometry or yarn2_capacity is not None:
        check(yarn2_capacity is None or
              (not release_geometry and yarn2_capacity in (4096, 262273)), "conflicting geometry")
        expected.update(context_capacity=262273 if release_geometry else yarn2_capacity,
                        rope_scaling="yarn2",
                        temporary_checkpoint_policy="snapshot-auto", input_kind="physical-tokens",
                        step_incr=2048, frontier_count=1)
    identity = event("identity")
    check(all(identity.get(k) == v for k, v in expected.items()), "geometry")
    check(len(tokens) == 2048 and event("input")["physical_ids"] == tokens, "physical input")
    job, point = event("job"), event("walk_point")
    check(job["prefill_calls"] == 1 and job["cached_tokens"] == point["replayed_tokens"] == 0
          and job["prefill_tokens"] == 2048 and len(job["output_ids"]) == count
          and job["output_tokens"] == count and event("complete")["exit_code"] == 0, name)
    check(identity.get("measurement_contract") == "core-corpus-walk-v2"
          and identity["eos_policy"] == "ignore" and not identity["live_session_cache"]
          and identity["prefix_cache_bytes"] == 0 and point["restore_method"] == "none",
          "incompatible timing contract")
    for phase in ("prefill_ns", "decode_ns"):
        check(job["checkpoint_" + phase] == point[phase] > 0, "timer disagreement")
    job["load_to_ready_ns"] = event("core_ready")["load_to_ready_ns"]
    return job


def leaf(path, symbol, excluded, *, costs=None, grid_x=1536):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    # rocprofv3 may flush a copy record before earlier dispatches in the same stream.
    # Require the independent dispatch sequence to agree with the device clock.
    rows.sort(key=lambda r: int(r["Start_Timestamp"]))
    start, = (i for i, r in enumerate(rows)
              if "::EmbedKernel(" in r["Kernel_Name"] and int(r["Grid_Size_X"]) == 2048 * 256)
    end = next(i for i, r in enumerate(rows) if i > start and "::EmbedKernel(" in r["Kernel_Name"]
               and int(r["Grid_Size_X"]) == 256)
    region = rows[start:end+1]
    check(len({(r["Agent_Id"], r["Queue_Id"], r["Stream_Id"]) for r in region}) == 1,
          "multi-stream trace requires explicit ordering")
    check(all(int(a["Dispatch_Id"]) < int(b["Dispatch_Id"]) for a, b in zip(region, region[1:])),
          "device clock and dispatch order disagree")
    excluded_symbols = (excluded,) if isinstance(excluded, str) else excluded
    spans, geometry = [], []
    for r in rows[start:end]:
        # A valid AR leaf can have the other mode's name as a prefix.
        check(not any("::" + bad + "(" in r["Kernel_Name"] for bad in excluded_symbols),
              "other arm executed")
        begin, stop = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        shape = tuple(int(r[key + "_" + axis]) for key in ("Grid_Size", "Workgroup_Size")
                      for axis in "XYZ")
        check(begin < stop <= int(rows[end]["Start_Timestamp"]), "invalid dispatch timing")
        if costs is not None:
            name = r["Kernel_Name"].replace("(anonymous namespace)::", "")
            name = name.split("(", 1)[0].split("<", 1)[0].rsplit("::", 1)[-1].split()[-1]
            row = costs.setdefault(name, {"calls": 0, "ns": 0})
            row["calls"] += 1
            row["ns"] += stop - begin
        if "::" + symbol + "(" in r["Kernel_Name"]:
            check(shape == (grid_x, 2048, 1, 256, 1, 1), "unexpected attention shape")
            spans.append(stop-begin)
            geometry.append(("attention", shape))
        else:
            geometry.append((r["Kernel_Name"], shape))
    check(len(spans) == 12, "wrong attention count")
    return sum(spans), geometry


def matched(control, candidate, reference, gate, mode="mtp"):
    check(mode in ("ar", "mtp"), "unknown decode mode")
    check(len(control) == len(candidate) == 4 and len(reference) == 128, "incomplete pairs")
    keys = ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")
    for a, b in zip(control, candidate, strict=True):
        check(a["output_ids"] == b["output_ids"] == reference, "output drift")
        check(all(a[k] == b[k] for k in keys), "speculation drift")
        if mode == "ar":
            check([a[k] for k in keys] == [0, 0, len(reference)], "unexpected speculation in AR")
        else:
            check(a["mtp_drafted_tokens"] > 0
                  and 0 <= a["mtp_accepted_tokens"] <= a["mtp_drafted_tokens"], "speculation drift")
        for job in (a, b):
            for phase in ("checkpoint_prefill_ns", "checkpoint_decode_ns"):
                check(isfinite(job[phase]) and job[phase] > 0, "invalid phase time")
    result = {}
    for short, phase, size in (("pp", "prefill", 2048), ("tg", "decode", 128)):
        key = "checkpoint_" + phase + "_ns"
        x, y = [[size*1e9/job[key] for job in group] for group in (control, candidate)]
        pairs = [100*(r/l-1) for l, r in zip(x, y, strict=True)]
        result[short] = dict(control=x, candidate=y, paired_pct=pairs, median_pct=median(pairs))
    result["timing_pass"] = (result["pp"]["median_pct"] >= gate["median_pp_gain_pct"]
                             and sum(x > 0 for x in result["pp"]["paired_pct"]) >= gate["improving_pairs"]
                             and min(result["tg"]["paired_pct"]) >= -gate["max_tg_loss_pct"])
    return result


def screen(scope, plan, reviewed):
    build = scope.with_name(scope.name.replace("-20261212-", "-build-20261212-"))
    prefix = scope.name.split("-c1-")[1].split("-2026")[0]
    for key, name in (("selected_isa_sha256", "selected-isa.json"),
                      ("fixture_source_sha256", f"attention-{prefix}-fixture.hip"),
                      ("instrumented_body_sha256", f"attention-{prefix}-body.inc"),
                      ("attribution_sha256", "attribution.json")):
        check(sha(build / name) == plan[key], name)
    if "reduction_source_sha256" in plan:
        check(sha(build / "dpp-reduce.hpp") == plan["reduction_source_sha256"], "reduction")
    isa = read(build / "selected-isa.json")
    check(isa["fixture_sha256"] == plan["assets"]["fixture"]["sha256"], "fixture")
    lines = (scope / "remote/compare-fixture.stdout").read_text().splitlines()
    result = fixture([json.loads(line) for line in lines])
    check(result["passed"] == reviewed["gate"]["passed"]
          and result["exact_words"] == reviewed["exact_finite_words"]
          and result["paired_latency_pct"] == median(reviewed["paired_latency_pct"])
          and reviewed["negative_control_detected"], "fixture review mismatch")
    result["isa"] = {name: dict(vgprs=v["metadata"]["vgpr_count"],
                                ds_bpermute=v["instruction_counts"].get("ds_bpermute_b32"))
                     for name, v in isa["arms"].items()}
    return result


def history(roots, plans, reviews, model, tokens):
    baseline, ref_env, result = None, None, {}
    for key, arm in (("original", "mtp-historical"), ("shared", "mtp"),
                     ("repeat", "historical"), ("repeat", "integrated")):
        names = [f"timing-{model}-{arm}-{s}" for s in "ab"]
        jobs = [workload(roots[key] / "remote", name, tokens, 128) for name in names]
        env = [step["env"] for step in plans[key]["work"] if step["name"] in names]
        ref_env = ref_env or env[0]
        check(env == [ref_env, ref_env], "unmatched environment")
        ids = jobs[0]["output_ids"]
        baseline = baseline or ids
        check(jobs[1]["output_ids"] == ids, "unstable output")
        if arm == "integrated":
            check(ids == plans["model"]["archived_outputs"][model], "incorrect output oracle")
        pp = [j["checkpoint_prefill_ns"] for j in jobs]
        label = arm if key == "repeat" else key
        result[label] = dict(pp=[2048e9/n for n in pp], pooled_pp=4096e9/sum(pp),
                             median_pp=median(2048e9/n for n in pp),
                             changed_ids=sum(x != y for x, y in zip(ids, baseline, strict=True)))
    for arm, symbol in (("historical", "WmmaCausalAttentionKernel"), ("integrated", CONTROL)):
        path = roots["profile"] / "remote" / f"trace-{model}-{arm}_kernel_trace.csv"
        proof = reviews["profile"]["workloads"][model]["arms"][arm]
        check(sha(path) == proof["trace_sha256"] and proof["symbols"][symbol]["calls"] == 12,
              "unverified historical trace")
        result[arm]["profile_attention_ns"] = proof["symbols"][symbol]["sum_ns"]
    return result, ref_env


def compare(root, model, tokens, plan, reviewed, env):
    remote = root / "remote"
    reference = plan["archived_outputs"][model]
    gate = plan["qualification"]
    jobs, durations, shapes = {}, {}, {}
    flags = {**env, "LIE_DIAG_F32_DENSE_DPP": "1", "LIE_DIAG_F32_DENSE_DPP_QUAD": "1",
             "LIE_DIAG_F32_DENSE_FULL_TILES": "1", "LIE_DIAG_F32_SCORE_PREFETCH": "1"}
    for i, (arm, kernel, other) in enumerate((("control", CONTROL, CANDIDATE),
                                              ("candidate", CANDIDATE, CONTROL))):
        names = [f"timing-{model}-{arm}-{s}" for s in "abcd"]
        trace = f"trace-{model}-{arm}"
        steps = [s for s in plan["work"] if s["name"] in names + [trace]]
        check(len(steps) == 5 and all(s["env"] == {**flags, SWITCH: str(i)} for s in steps),
              "unexpected switch")
        jobs[arm] = [workload(remote, name, tokens, 128) for name in names]
        check(workload(remote, trace, tokens, 1)["output_ids"] == reference[:1], "profile output")
        csv_path = remote / (trace + "_kernel_trace.csv")
        durations[arm], shapes[arm] = leaf(csv_path, kernel, other)
        proof = reviewed["arms"][arm]
        check(sha(csv_path) == proof["device"]["trace_sha256"]
              and durations[arm] == proof["device_attention_ns"], "wrong kernel trace")
    check(shapes["control"] == shapes["candidate"], "other dispatches changed")
    result = matched(jobs["control"], jobs["candidate"], reference, gate)
    gain = 100 * (1 - durations["candidate"]/durations["control"])
    passed = result["timing_pass"] and gain >= gate["device_gain_pct"]
    check(passed == reviewed["passes"] and reviewed["exact_ids_and_mtp"]
          and gain == reviewed["device_gain_percent"]
          and all(result[phase]["paired_pct"] == reviewed[phase + "_pairs_percent"]
                  for phase in ("pp", "tg")), "sealed review disagreement")
    loads = {arm: [j["load_to_ready_ns"] for j in runs] for arm, runs in jobs.items()}
    return dict(**result, attention_ns=durations, device_gain_pct=gain, passed=passed,
                load_to_ready_ns=loads,
                other_dispatches=len(shapes["control"])-12, matched_output_ids=8 * len(reference),
                speculation=reviewed["arms"]["control"]["speculation"])


def comparison_roots(scope):
    evidence = scope.parent
    worktrees = scope.parents[2]
    halo = worktrees / "g01-halo-serving/evidence"
    return dict(
        original=worktrees / "q4-deepseek41-integration/evidence/halo-qwen-first2k-historic-recheck-20261205-r1",
        shared=halo / "g01-halo-dense-dpp-head-sharing-ar-model2k-20261211-r1",
        repeat=halo / "g01-halo-mtp-current-historic-matched2k-20261212-r1",
        profile=halo / "g01-halo-mtp-current-historic-trace2k-20261212-r1",
        wave=evidence / "g01-unified-c1-full-wave-20261212-r1",
        softmax=evidence / "g01-unified-c1-softmax-20261212-r1", model=scope)


def archived_report(archives):
    """Recreate only this comparison in disposable storage. Never execute archive members."""
    digests = dict(
        original="971a98fe9812420e5ec68a3df1920e7f93ab20093cc2bff8100fe9e751ce5e11",
        shared="c83dc30111a3e1b6e0d38c7cff5e48c09d49e485b34a69aeacf68b28fbecf7ca",
        repeat="15f38d4c29dcf3bea17d244bac0c28d46c291e230f149c4ffd43fdce22997603",
        profile="c579a4dc9dd9386e2f60f0c50ad865010d930f0327a313793f9616d30eb3b4ef",
        wave="7139eafa62dd8406a652cb82a1b4aa31b14e5ebf536dcf08baee2628f325530b",
        wave_build="06a6c92c230f38cfaa57c365e323ca937c600c9f5cef21e9f8d3c218f1f8affb",
        softmax="c0574a329ede6db4c2d000cf968001cd42cfa85e8bba27ef297c8aee8340417d",
        softmax_build="e7a478015133f696203b5e35326b610ea903ba71e381a407d4d08e59d4efc33d",
        model="d9f5fa69cbd2bff99c365532f49f2141815856cf5a5bccfaee9faf68444663ea")
    with tempfile.TemporaryDirectory(prefix="lie-c1-") as tmp:
        # Nine pinned bundles, 1,399,429,594 logical bytes including hard links.
        check(shutil.disk_usage(tmp).free >= 2 << 30, "insufficient temporary space")
        scope = Path(tmp)/"unified/evidence/g01-unified-c1-softmax-model2k-20261212-r1"
        paths = comparison_roots(scope)
        for key in ("wave", "softmax"):
            paths[key+"_build"] = paths[key].with_name(paths[key].name.replace("-20261212-", "-build-20261212-"))
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with (archives/(path.name+".tar.zst")).open("rb") as stream:
                data = stream.read(32 << 20)
                check(not stream.read(1) and hashlib.sha256(data).hexdigest() == digests[key],
                      "archive digest mismatch "+key)
            subprocess.run(["tar", "--zstd", "--no-same-owner", "--no-same-permissions",
                            "-xf", "-", "-C", str(path.parent)], input=data, check=True)
        return report(scope)


def report(scope):
    roots = comparison_roots(scope)
    digests = dict(original=ORIGINAL, shared=SHARED, repeat=TIMED, profile=PROFILE,
                   wave=WAVE, softmax=SOFTMAX, model=MODEL)
    previous = dict(profile="repeat", softmax="wave", model="softmax")
    plans, reviews, records = {}, {}, {}
    for key, path in roots.items():
        prior = records[previous[key]] if key in previous else None
        plans[key], reviews[key], records[key] = release(path, digests[key], prior)
        records[key]["window"] = path.name
        records[key]["binaries"] = {k: v["sha256"] for k, v in plans[key]["assets"].items()}
    p = plans["model"]
    check(all(cell["model_assets"] == p["model_assets"] and cell["tokens_sha256"] == p["tokens_sha256"]
              for cell in plans.values()), "model or input mismatch")
    check(records["original"]["binaries"]["historical"] == records["repeat"]["binaries"]["historical"]
          and records["repeat"]["binaries"] == records["profile"]["binaries"], "binary mismatch")
    build = read(scope / "build-receipt.json")
    isa = read(scope / "selected-isa.json")
    check(sha(scope / "build-receipt.json") == p["build_source_manifest_sha256"]
          and sha(scope / "selected-isa.json") == p["isa_receipt_sha256"]
          and p["fixture_plan_sha256"] == SOFTMAX
          and build["fixture_body_sha256"] == plans["softmax"]["instrumented_body_sha256"]
          == p["kernel_diff_sha256"] and build["overlay"]["dpp-reduce.hpp"]
          == plans["softmax"]["reduction_source_sha256"]
          and isa["bench_sha256"] == build["bench_sha256"] == records["model"]["binaries"]["bench"]
          and build["parent_sha256"] == records["repeat"]["binaries"]["integrated"]
          and isa["control_matches_parent"] and isa["other_kernels_match_parent"]
          and isa["unchanged_original_functions"] == isa["original_function_count"] == 29
          and isa["unchanged_linked_code_objects"] == 45, "unverified overlay")
    for name, digest in build["overlay"].items():
        check(Path(name).name == name and sha(scope / "source" / name) == digest, "overlay drift")
    screens = {k: screen(roots[k], plans[k], reviews[k]) for k in ("wave", "softmax")}
    check(screens["softmax"]["passed"], "model step lacks a numerical screen")
    tokens = read(scope / "remote/tokens.json")
    archive, models = {}, {}
    for model in ("q2", "q4"):
        archive[model], env = history(roots, plans, reviews, model, tokens)
        models[model] = compare(scope, model, tokens, p, reviews["model"]["workloads"][model], env)
    passed = all(cell["passed"] for cell in models.values())
    check(passed == reviews["model"]["qualified"], "joint decision")
    return dict(scope="gfx1151 native 4096 C1 MTP single PP2048, TG128, cache off, TG1 traces separate",
                source=build["base_commit"], tokens_sha256=p["tokens_sha256"], windows=records,
                history=archive, screens=screens, gate=p["qualification"], models=models, passed=passed)


def table(data):
    for name, row in data["models"].items():
        times = row["attention_ns"]
        yield (f'| {name.upper()} | {times["control"]/1e6:.2f} → {times["candidate"]/1e6:.2f} | '
               f'{row["device_gain_pct"]:+.2f}% | {row["pp"]["median_pct"]:+.3f}% | '
               f'{row["tg"]["median_pct"]:+.3f}% | {min(row["tg"]["paired_pct"]):+.3f}% | '
               f'{"Pass" if row["passed"] else "Fail"} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("scope", nargs="?", type=Path)
    source.add_argument("--archives", type=Path, help="directory with the nine pinned tar.zst files")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = archived_report(args.archives) if args.archives else report(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
