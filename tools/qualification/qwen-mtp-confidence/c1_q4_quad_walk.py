#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 AR first-block default and the unchanged MTP control through 8K."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import c1_long_quad as quad
import c1_q4_quad_auto as auto
import c1_q4_quad_quality as qa
import c1_release as ref
import c1_ssm_auto as q2
import c1_ssm_walk as walk
import c1_ssm_walk_trace as trace
from c1_attention import release
from c1_ssm import geometry, name as symbol
from report import check, read, sha

PLAN = "62c932b70f72be5208dca174eb9f3ac87e365f81852366ec48f169a3448aa0f3"
RUN = "g01-q4-quad-walk8k-20261216-r1"
ARCHIVE = "g01-unified-halo-walk8k-20261212-r1"
ORDERS = {"ar": "ABBABAAB", "mtp": "BAABABBA"}
ARMS = ("control", "current")
GATE = dict(median_pp_gain_pct=0.1, improving_pairs=3, max_tg_loss_pct=2.0,
            median_later_loss_pct=1.0, max_later_loss_pct=3.0)


def asset(mode, arm):
    """Only the MTP control uses the previous executable."""
    check(mode in ORDERS and arm in ARMS, "unknown Q4 arm")
    return "prior" if (mode, arm) == ("mtp", "control") else "bench"


def protocol(mode, arm, base):
    check(quad.SWITCH not in base, "forced historical environment")
    return {**base, quad.SWITCH: "0"} if asset(mode, arm) == "bench" and arm == "control" else dict(base)


def verify_work(plan, old, direct):
    steps = plan["work"]
    keys = [f"timing-q4-{mode}-{ARMS[c == 'B']}-{'abcd'[i//2]}"
            for mode, order in ORDERS.items() for i, c in enumerate(order)]
    keys.extend(f"trace-q4-{mode}-{arm}" for mode in ORDERS for arm in ARMS)
    check(plan["orders"] == ORDERS and [s["name"] for s in steps] ==
          ["preflight-bench", "preflight-prior", *keys], "incomplete Q4 walk order")
    for step in steps[:2]:
        path = plan["assets"][step["name"].split("-")[1]]["path"]
        check(step == dict(direct["work"][0], name=step["name"], argv=[path, "--build-info"]),
              "masked executable mismatch")
    for step in steps[2:]:
        key = step["name"]
        kind, _, mode, arm, *_ = key.split("-")
        base, = [s for s in old["work"] if s["name"] == f"q4-{mode}-ref-a"]
        env = protocol(mode, arm, base["env"])
        exe = Path(plan["assets"][asset(mode, arm)]["path"])
        argv = [arg.replace(ARCHIVE, RUN).replace(base["name"], key) for arg in base["argv"]]
        argv[0] = str(exe)
        if kind == "trace":
            argv[argv.index("--gen-tokens")+1] = "1"
            argv = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "--output-format", "csv",
                    "--output-file", key, "--output-directory", str(exe.parent), "--", *argv]
        check(step == dict(name=key, argv=argv, env=env, timeout_s=160), "unmatched work "+key)


def verify_reference(evidence, plan, tokens):
    original = evidence/ARCHIVE
    old, _ = ref.inventory(original, ref.PRIOR)
    check(plan["reference_plan_sha256"] == ref.PRIOR and len(tokens) == 8192
          and plan["tokens_sha256"] == old["tokens_sha256"]
          and plan["model_assets"] == old["model_assets"], "Q4 input changed")
    for mode in ORDERS:
        for tag, build in ref.ORDER:
            key = f"q4-{mode}-{tag}"
            rev = old["assets"][build]["identity"]["build_id"]
            ref.series(original/"remote", key, rev, tokens, 8192)
            walk.jobs(original/"remote"/(key+".jsonl"), True, plan["archived_outputs"],
                      plan["expected_counts"]["q4-"+mode])
    return old


def summary(pairs, mode, index):
    """Use the frozen Q2 limits. Require a gain only at the changed AR frontier."""
    check(mode in ORDERS and index in range(4), "unknown Q4 walk point")
    labels = [dict(zip(walk.ARMS, row, strict=True)) for row in pairs]
    stats = walk.rates(labels, GATE, mode == "ar" and index == 0)
    for key in ("pp", "tg"):
        rates = stats[key]
        for tag, arm in zip(walk.ARMS, ARMS, strict=True):
            rates[arm] = rates.pop(tag)
            rates[arm+"_median"] = median(rates[arm])
    return stats


def clocks(remote, key, build, tokens, outputs, counts, reviewed):
    path = remote/(key+".jsonl")
    positions = ref.series(remote, key, build, tokens, 8192)
    checkpoints = walk.jobs(path, True, outputs, counts)
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    jobs, samples = ([r for r in rows if r["event"] == kind] for kind in ("job", "sample"))
    previous = 0
    for i, (job, sample, point, snapshot, sealed) in enumerate(
            zip(jobs, samples, positions, checkpoints, reviewed, strict=True)):
        check(sealed == dict(pp=point["pp"], tg=point["tg"], counts=snapshot["counts"]),
              "sealed clocks differ "+key)
        check((snapshot["capture_ns"] > 0) == (i < 3) and (snapshot["restore_ns"] > 0) == (i > 0),
              "unexpected snapshot boundary "+key)
        obs = sample["preparation"]
        end = obs["observed_wait_ns"]
        check(obs["timing_valid"] and obs["available"] and end > previous and obs["submitted"] ==
              obs["bound"] == obs["consumed"] == i+1 and not any(obs[k] for k in
              ("discarded", "io_failures", "tickets", "io_outstanding")), "unfinished preparation "+key)
        snapshot.update(**quad.decode_accounting(job, sample["decode_service"]),
                        pp_ns=job["checkpoint_prefill_ns"], tg_ns=job["checkpoint_decode_ns"],
                        reader_observation_ns=end-previous)
        previous = end
    return positions, checkpoints


def attention(rows, mode, arm, index, witness):
    """Normalize exactly the changed attention grids and keep every other launch."""
    names = [symbol(r) for r in rows]
    four = sum(k.startswith("AttentionScalarHeadQuadScatter") for k in names)
    three = sum(k.startswith("AttentionScalarHeadTriple") for k in names)
    check(witness == dict(quad=four, triple=three, launches=len(rows)), "device witness mismatch")
    if index:
        check(four == 0, "quad leaked into later block")
        return trace.signature(rows)
    changed = (mode, arm) == ("ar", "current")
    leaf = quad.LEAVES[mode][1] if changed else quad.TRIPLE[mode]
    check((four, three) == ((12, 0) if changed else (0, 12)) and names.count(leaf) == 12,
          "unexpected first-block route "+leaf)
    if mode == "mtp":
        return trace.signature(rows)
    dispatches = [("attention" if s == leaf else r["Kernel_Name"], geometry(r))
                  for s, r in zip(names, rows, strict=True)]
    normalized = quad.geometry(dispatches, 1536 if changed else 2048)
    return sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()


def read_trace(path):
    with path.open(newline="") as stream:
        return sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))


def profile(evidence, mode, arm, plan, witness):
    remote = evidence/RUN/"remote"
    key = f"trace-q4-{mode}-{arm}"
    path = remote/(key+"_kernel_trace.csv")
    check(witness["sha256"] == sha(path), "wrong trace "+key)
    walk.jobs(remote/(key+".jsonl"), False, plan["archived_outputs"], plan["expected_counts"]["q4-"+mode])
    rows = read_trace(path)
    profiles = []
    for i, ((region, span), sealed) in enumerate(zip(trace.blocks(rows, 4), witness["blocks"], strict=True)):
        normalized = attention(region, mode, arm, i, sealed)
        costs = trace.costs(region, span)
        heads = {k: v for k, v in costs["by_symbol"].items() if k.startswith("AttentionScalarHead")}
        check(sum(stage["calls"] for stage in heads.values()) == 12, "missing attention launches")
        profiles.append(dict(**costs, attention_ns=sum(s["ns"] for s in heads.values()),
                             signature=trace.signature(region),
                             normalized=normalized, launches=len(region)))
    if mode == "ar":
        variant = "quad" if arm == "current" else "control"
        initial = evidence/auto.RUN/"remote"/f"trace-q4-ar-{variant}_kernel_trace.csv"
        (block, _), = trace.blocks(read_trace(initial), 1)
        check(profiles[0]["signature"] == trace.signature(block), "AR first block differs from standalone")
    return dict(blocks=profiles, trace_sha256=witness["sha256"])


def curves(pairs, mode, sealed):
    """Report each increment and the whole 8K PP service time separately."""
    check(len(pairs) == 4 and len(sealed) == 4, "incomplete comparison")
    result = []
    for i, witness in enumerate(sealed):
        point = summary([[row[arm][i] for arm in ARMS] for row in pairs], mode, i)
        check(witness == dict(pp=point["pp"]["paired_pct"], tg=point["tg"]["paired_pct"],
                              passed=point["timing_pass"]), "independent gate mismatch")
        result.append(dict(point, frontier=2048*(i+1)))
    rates = {arm: [4/sum(1/p["pp"] for p in row[arm]) for row in pairs] for arm in ARMS}
    rates["paired_pct"] = [100*(y/x-1) for x, y in zip(*(rates[a] for a in ARMS), strict=True)]
    return dict(frontiers=result, whole_pp=rates, timing_pass=all(p["timing_pass"] for p in result))


def comparison(evidence, plan, tokens, mode, sealed):
    remote = evidence/RUN/"remote"
    pairs = []
    runs = {}
    profiles = {}
    for letter in "abcd":
        pair = {}
        for arm in ARMS:
            key = f"timing-q4-{mode}-{arm}-{letter}"
            build = plan["assets"][asset(mode, arm)]["identity"]["build_id"]
            pair[arm], points = clocks(remote, key, build, tokens, plan["archived_outputs"],
                                       plan["expected_counts"]["q4-"+mode], sealed["runs"][key])
            runs[key] = dict(points=points, **ref.pressure(read(remote/(key+"-exit.json"))))
        pairs.append(pair)
    for arm in ARMS:
        key = f"trace-q4-{mode}-{arm}"
        profiles[arm] = profile(evidence, mode, arm, plan, sealed["traces"][key])
    matched = []
    for i, (a, b) in enumerate(zip(*(profiles[k]["blocks"] for k in ARMS), strict=True)):
        check(a["normalized"] == b["normalized"], "unmatched dispatch "+mode+" "+str(i))
        matched.append(a["signature"] == b["signature"])
    check(matched == [mode == "mtp", True, True, True], "unexpected Q4 prefill selection")
    return dict(**curves(pairs, mode, sealed["timing"][mode]), order=ORDERS[mode],
                profiles=profiles, same_launches=matched, runs=runs)


def release_rows(old, counts):
    """Single observations for context only. Never feed these to the paired tests."""
    path = q2.RELEASE.with_name("qualification.json")
    check(sha(q2.RELEASE) == q2.RELEASE_SHA and
          sha(path) == "6cde7be196225c21c2a5b848b3ac89c93ccc24ab61a4db34a704a3d9f34ee18b",
          "published Q4 evidence changed")
    source = read(path)["models"]["q4"]
    with q2.RELEASE.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == "q4" and int(r["prompt_tokens"]) <= 8192]
    result = {}
    for mode in ORDERS:
        metadata = old["reference_logs"]["q4-walk-"+mode]
        check(old["asset_input_sha256"] == metadata["input_sha256"] == source["physical_input_sha256"]
              and metadata["alpha_sha256"] == source["build_sha256"], "mismatched published source")
        cells = []
        for i, row in enumerate(r for r in rows if r["mode"] == mode):
            check(int(row["prompt_tokens"]) == 2048*(i+1) and float(row["replay_ms"]) == 0
                  and row["restore_method"] == ("snapshot" if i else "none")
                  and [int(row[k]) for k in ("draft_offered", "draft_accepted")] ==
                  counts["q4-"+mode][i][:2], "wrong release point")
            cells.append({label: [float(row[prefix+k+"_tps"]) for k in ("prefill", "decode")]
                          for label, prefix in (("historical", "historical_"), ("published", ""))})
        check(len(cells) == 4, "incomplete historical measurements")
        result[mode] = cells
    return dict(binary=source["build_sha256"], input_sha256=source["physical_input_sha256"],
                csv_sha256=q2.RELEASE_SHA, observations=result)


def comparison_table(data):
    for mode, series in data["modes"].items():
        old = data["release"]["observations"][mode]
        for point, historic in zip(series["frontiers"], old, strict=True):
            for i, key in enumerate(("pp", "tg")):
                stats = point[key]
                values = stats["current"]
                yield (f'| Q4 {mode.upper()} {point["frontier"]//1024}K {key.upper()} | '
                       f'{historic["historical"][i]:,.2f} | {historic["published"][i]:,.2f} | '
                       f'{stats["current_median"]:,.2f} | {min(values):,.2f}–{max(values):,.2f} |')


def trace_table(data):
    for mode, series in data["modes"].items():
        left, right = (series["profiles"][arm]["blocks"] for arm in ARMS)
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            values = [f"Q4 trace {mode.upper()} {2*(i+1)}K"]
            for key in ("launches", "attention_ns", "device_ns", "gaps_ns"):
                values.append(" → ".join(str(s[key]) if key == "launches" else f'{s[key]/1e6:.2f}'
                                         for s in (a, b)))
            values.append("same" if series["same_launches"][i] else "12 grids")
            yield "| " + " | ".join(values) + " |"


def worst_table(data):
    """Report each direction of loss without choosing an outlier cutoff."""
    for mode, series in data["modes"].items():
        for i, p in enumerate(series["frontiers"]):
            cells = [f"Q4 worst {mode.upper()} {p['frontier']//1024}K"]
            for key in ("pp", "tg"):
                deltas = p[key]["paired_pct"]
                letter = "abcd"[deltas.index(min(deltas))]
                a, b = [series["runs"][f"timing-q4-{mode}-{arm}-{letter}"]["points"][i]
                        for arm in ARMS]
                cells.append(letter)
                for field in (("pp_ns", "reader_observation_ns") if key == "pp"
                              else ("tg_ns", "executor_ns", "outside_calls_ns")):
                    cells.append(f'{(b[field]-a[field])/1e6:+.3f}')
            yield "| " + " | ".join(cells) + " |"


def report(evidence):
    previous = qa.automatic_report(evidence)
    check(previous["qualified"], "unqualified first block")
    root = evidence/RUN
    remote = root/"remote"
    plan, sealed, window = release(root, PLAN, previous["window"])
    direct = read(evidence/auto.RUN/"plan.json")
    forced = read(evidence/auto.direct.RUN/"plan.json")
    check(plan["label"] == RUN and not plan["rehearsal"] and plan["source_plan"] == auto.PLAN
          and plan["reference_forced_plan"] == auto.direct.PLAN and plan["gate_source"] == q2.PLAN
          and plan["qualification"] == GATE and plan["model_assets"] == direct["model_assets"]
          and plan["isa_receipt_sha256"] == direct["isa_receipt_sha256"]
          and sha(root/"window.py") == plan["runner_sha256"] and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "invalid walk sources")
    revisions = {}
    for key, prior in (("bench", direct), ("prior", forced)):
        item = prior["assets"]["bench"]
        check(plan["assets"][key] == dict(item, path=str(Path(item["path"]).parent.with_name(RUN)/key))
              and read(remote/("preflight-"+key+".stdout")) == item["identity"], "masked preflight "+key)
        revisions[key] = dict(build=item["identity"]["build_id"], binary=item["sha256"])
    tokens = read(remote/"tokens.json")
    old = verify_reference(evidence, plan, tokens)
    verify_work(plan, old, direct)
    check(sealed["exact"] and sealed["route"], "mismatched route, IDs or draft counts")
    modes = {mode: comparison(evidence, plan, tokens, mode, sealed) for mode in ORDERS}
    check(all(r["timing_pass"] for r in modes.values()) == sealed["timings_ok"], "changed decision")
    peak = max(r["peak_cpu_mc"] for r in read(remote/"strong-closure.json")["phases"].values())
    return dict(window=window, revisions=revisions, gate=GATE, peak_cpu_mc=peak,
                release=release_rows(old, plan["expected_counts"]),
                tokens_sha256=plan["tokens_sha256"], counts=plan["expected_counts"],
                output_ids_checked=len(sealed["runs"])*4*128, modes=modes, passed=sealed["timings_ok"])


def table(data):
    for mode, series in data["modes"].items():
        for point in series["frontiers"]:
            values = [mode.upper()+" "+str(point["frontier"]//1024)+"K"]
            for key in ("pp", "tg"):
                stats = point[key]
                values.extend(f'{stats[arm+"_median"]:,.2f}' for arm in ARMS)
                values.extend(f"{d:+.3f}%" for d in (stats["median_pct"], min(stats["paired_pct"])))
            values.append("pass" if point["timing_pass"] else "hold")
            yield "| " + " | ".join(values) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in [*table(data), *comparison_table(data), *trace_table(data), *worst_table(data)]:
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print("\n".join(table(data)) if args.table else json.dumps(data, indent=2))
