#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4_K C8 gate experiments, with separate synthetic and model gates."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

from plain_q4 import SOURCE, paired_rates
from q4_profile import ROUTE_PLAN, descriptor, routes
from report import check, read, sha, verification

PAIR = "ca1b7a9138505725ab1fca2fce55cfed892a54a90cdaaeba091a3f9e4d98dd33"
ONE = "07b43bda12cd66ee1bece63a7470c09262c7078c3a8499bb2266babbae322eb7"
MODEL = "fccee8ac122e69d1e2a40c36e2cafc0652dd8ba420fdaa8233084e7a38589405"


def sealed(scope, digest, predecessor):
    plan, post, seal = verification["verified_release"](scope, digest, 0)
    root = scope / "remote"
    matched = read(root / "matched-comparison.json")
    check(sha(scope / "plan.json") == matched["plan_sha256"] == digest
          and plan["review_sha256"] == sha(root / "review.py")
          and plan["predecessor_release_sha256"] == predecessor["release_sha256"]
          and plan["predecessor_strong_sha256"] == predecessor["strong_sha256"], "chain")
    exe = plan["assets"]["candidate"]
    check(sha(root / Path(exe["path"]).name) == exe["sha256"]
          and read(root / "preflight-candidate.stdout") == exe["identity"], "masked identity")
    for w in plan["work"]:
        status, cmd = [read(root / (w["name"] + "-" + suffix + ".json"))
                       for suffix in ("exit", "command")]
        check(status["actual_exit_code"] == 0 and not status["error"] and cmd["argv"] == w["argv"]
              and all(cmd["env"].get(k) == v for k, v in w["env"].items()), "execution drift")
    receipt = dict(plan_sha256=digest, binary_sha256=exe["sha256"],
                   release_sha256=post["release_sha256"], strong_sha256=post["strong_sha256"],
                   verified_files=len(seal["artifact_hashes"]))
    return plan, receipt, matched


def captured_routes(header, source):
    """Check all descriptor fields against physical expert IDs, including append order."""
    batches = json.loads(header[header.index("{"):header.rindex("}")+1].translate(
        str.maketrans("{}", "[]")))
    check(len(batches) == 53 and [b[0] for b in batches[:3]] == [160, 80, 20], "fixture inventory")
    indices = [(i*68//48)*48+i for i in range(48)]
    hist = Counter()
    for i, (count, groups) in zip(indices, batches[5:], strict=True):
        line = source[i]
        width, occupancy = descriptor(line)
        check(width == 16 and count == len(groups) == occupancy.total(), "descriptor count")
        fields = line.split()
        ids = list(map(int, fields[3:163]))
        used = Counter()
        for (expert, anchor, positions, masks), tag in zip(groups, fields[163:], strict=True):
            check(len(positions) == len(masks) and tag == f"{anchor}:{len(positions)}"
                  and expert == ids[anchor] and positions == sorted(set(positions)), "append order")
            for pos, mask in zip(positions, masks, strict=True):
                check(0 <= pos < 16 and 0 < mask < 1024, "invalid position or mask")
                for slot in range(10):
                    index = pos*10 + slot
                    check(bool(mask & (1 << slot)) == (ids[index] == expert), "expert mask")
                    if ids[index] == expert:
                        used[index] += 1
        check(used == Counter(range(160)), "incomplete route")
        hist.update(occupancy)
    return indices, dict(sorted(hist.items()))


def recorded_trials(lines, case):
    trials = []
    for i, line in enumerate(lines):
        tag, label, order, a, b = line.split()
        check((tag, label, order) == ("timing", case, str(i)), "trial order")
        values = [float(a), float(b)]
        check(all(isfinite(x) and x > 0 for x in values), "invalid time")
        trials.append(values)
    check(len(trials) == 16, "missing trial")
    deltas = [100 * (b/a - 1) for a, b in trials]
    orders = [median(deltas[i::2]) for i in (0, 1)]
    a, b = zip(*trials)
    return dict(ms=trials, control_ms=median(a), candidate_ms=median(b),
                wins=sum(d < 0 for d in deltas), paired_pct=median(deltas), order_pct=orders,
                paired_mad_pct=median(abs(d-median(deltas)) for d in deltas),
                lower_in_both_orders=max(orders) < 0)


def resources(scope, digest):
    hashes = {Path(path).name: h for h, path in (line.split("  ", 1) for line in
              (scope / "build.sha256").read_text().splitlines())}
    check(hashes["probe.s"] == sha(scope / "probe.s") and
          hashes["fixture"] == sha(scope / "remote/fixture"), "compiler artifact")
    isa = (scope / "probe.s").read_text()
    kernels = re.findall(r"\.amdhsa_kernel (\S+)\n(.*?)\.end_amdhsa_kernel", isa, re.S)
    symbols = {"mul_mat_vec_moe_batchILb0": "shared", "mul_mat_vec_moe_batchILb1": "singleton"}
    if digest == PAIR:
        symbols.update(split_sharedILb1="pair", split_sharedILb0="larger")
    else:
        symbols.update(one_pass="one")
    check(len(kernels) == len(symbols), "ISA inventory")
    regs = {}
    for symbol, data in kernels:
        label, = [v for k, v in symbols.items() if k in symbol]
        check(".amdhsa_wavefront_size32 0" in data and ".amdhsa_private_segment_fixed_size 0" in data,
              "wave size or scratch changed")
        regs[label] = int(re.search(r"\.amdhsa_next_free_vgpr (\d+)", data)[1])
    check(set(regs) == set(symbols.values()) and
          re.findall(r"\.vgpr_spill_count: (\d+)", isa) == ["0"] * len(regs), "register spills")
    return regs


def synthetic(scope, digest, previous, source):
    plan, receipt, matched = sealed(scope, digest, previous)
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", "numeric", "timed"]
          and matched["synthetic"] and plan["derived_from_routes"] == sha(source)
          and all(sha(scope / name) == h for name, h in plan["inputs"].items()), "fixture inputs")
    indices, hist = captured_routes((scope / "observed.hpp").read_text(),
                                    [s for s in source.read_text().splitlines()
                                     if s.startswith("G01_Q4_GROUPS 16 ")])
    check(indices == read(scope / "sample-indices.json")
          and {str(k): v for k, v in hist.items()} == read(scope / "counts.json"), "sampling")
    root = scope / "remote"
    required = [f"exact {i} 102400 2" for i in range(53)]
    timed = (root / "timed.stdout").read_text().splitlines()
    check(required == (root / "numeric.stdout").read_text().splitlines() == timed[:53]
          and matched["numeric_outputs_per_arm"] == 53*102400
          and matched["negative_checks_per_run"] == 106, "exact checks")
    timings = dict(pairs=recorded_trials(timed[53:69], "pairs"),
                   captured=recorded_trials(timed[69:], "captured"))
    check(timings == matched["results"], "synthetic gate")
    return dict(**receipt, occupancy=hist, timings=timings, input_sha256=plan["inputs"]["observed.hpp"],
                code_object_bundle_sha256=plan["inputs"]["bundle.bin"],
                probe_sha256=plan["inputs"]["probe.hpp"], vgpr=resources(scope, digest),
                exact_words_per_arm=len(required)*102400, negative_checks_per_run=2*len(required),
                peak_cpu_mc=max(verification["cpu_peak"](read(root / (k+"-exit.json")))
                                for k in ("numeric", "timed")))


def fixtures(parent):
    scope = parent / "g01-unified-q4-routes-20261212-r1"
    _, post, _ = verification["verified_release"](scope, ROUTE_PLAN, 1)
    source = scope / "remote/q4-mtp-a.stderr"
    routes(source.read_text())
    pair = synthetic(parent / "g01-unified-q4-gate-bins-20261212-r1", PAIR, post, source)
    one = synthetic(parent / "g01-unified-q4-gate-one-20261212-r1", ONE, pair, source)
    check(one["input_sha256"] == pair["input_sha256"], "different descriptor layouts")
    return dict(split_pairs=pair, one_pass=one)


def selected(lines, expected):
    witnesses = [line for line in lines if line.startswith("G01_GATE ")]
    check(witnesses == [f"G01_GATE width=16 k=2560 m=640 used=10 stride=80 single_pass={expected}"],
          "full-width host selection")
    check(not any(line.startswith(("G01_Q4_GROUPS ", "LIE_QWEN_MTP_BATCH_WITNESS ",
                                   "LIE_QWEN_MTP_BATCH_COST ", "G01_INVALID")) for line in lines),
          "unexpected instrumentation")
    backing, = [line for line in lines if line.startswith("LIE_QWEN_ROW_STORAGE ")]
    values = dict(item.split("=") for item in backing.split()[1:])
    check(values["selected"] == values["reused"] == "1"
          and values["bytes"] == "102400491520" and values["copy_ns"] == values["verify_ns"] == "0",
          "storage drift")


def original(scope, one):
    check(one["timings"]["captured"]["lower_in_both_orders"], "synthetic gate failed")
    plan, receipt, matched = sealed(scope, MODEL, one)
    root = scope / "remote"
    inputs = scope.with_name("g01-unified-q4-gate-one-build-20261212-r1")
    proof = plan["build_proof"]
    reference = read(scope.with_name("g01-unified-q4-routes-20261212-r1") / "remote/plan.json")
    check(proof == read(inputs / "masked-build-proof.json") and proof["passed"]
          and proof["identity"]["build_id"] == SOURCE and proof["binary_sha256"] == receipt["binary_sha256"]
          and all(sha(inputs / name) == digest for name, digest in proof["inputs"].items())
          and proof["inputs"]["probe.hpp"] == one["probe_sha256"]
          and reference["build_proof"]["baseline_sha256"] == proof["baseline_sha256"],
          "different numerical source or frontend")
    check(plan["references"]["q4"] == reference["references"]["q4"]
          and plan["model_assets"] == reference["model_assets"]
          and sha(root / "tokens.json") == plan["tokens_sha256"] == reference["tokens_sha256"],
          "changed inputs")
    ids = read(root / "tokens.json")
    prompts = [ids[i:i+8192] for i in range(0, 65536, 8192)]
    trials, controls = {}, []
    names = ["q4-mtp-" + c for c in "abcd"]
    check([w["name"] for w in plan["work"]] == ["preflight-candidate", *names], "work inventory")
    for w, flag in zip(plan["work"][1:], "0110", strict=True):
        name = w["name"]
        cmd = read(root / (name+"-command.json"))
        args, env = cmd["argv"], cmd["env"]
        check("--mtp" in args and args[0] == plan["assets"]["candidate"]["path"]
              and args[args.index("--model")+1] == plan["model_assets"]["qwen_q4"]["path"]
              and env.pop("G01_GATE_SINGLE_PASS") == flag
              and all(env["LIE_DIAG_QWEN_BATCH_" + k] == "0" for k in
                      ("COST_AWARE", "WITNESS", "Q4_PLAIN", "KV_ONLY", "FILTER", "TWO_DRAFTS")),
              "policy mismatch")
        args[args.index("--output")+1] = "out"
        controls.append((args, env))
        selected((root / (name+".stderr")).read_text().splitlines(), flag)
        row = verification["sample"](root / (name+".jsonl"), prompts, plan["references"]["q4"]["output"],
                                     SOURCE, "mtp")
        status = read(root / (name+"-exit.json"))
        row.update(pp=65536e9/row["prefill_ns"], tg=1024e9/row["decode_ns"],
                   peak_cpu_mc=verification["cpu_peak"](status))
        check((row["calls"], row["offered"], row["accepted"]) == (94, 667, 344)
              and all(row[k] == matched["results"][name][k] for k in
                      ("pp", "tg", "prefill_ns", "decode_ns", "calls", "offered", "accepted")),
              "counters or timing drift")
        trials[name] = row
    check(all(pair == controls[0] for pair in controls), "more than one switch")
    gates = paired_rates(trials)
    for k in ("pp", "tg"):
        a, b, c, d = (trials[n][k] for n in names)
        gates[k].update(control=2/(1/a+1/d), candidate=2/(1/b+1/c))
        for field in ("control", "candidate", "passed"):
            check(gates[k][field] == matched["summary"][k][field], "summary drift")
    check(gates["follow_up"] == matched["follow_up"], "follow-up decision")
    return dict(**receipt, source=SOURCE, hip_image_sha256=proof["hip_fatbin_sha256"],
                trials=trials, gates=gates, output_ids=sum(t["exact_output_ids"] for t in trials.values()),
                promoted=False)


def report(scope):
    evidence = fixtures(scope.parent)
    evidence["original"] = original(scope, evidence["one_pass"])
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(report(parser.parse_args().scope), indent=2, sort_keys=True))
