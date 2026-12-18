#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 first-block combination and its three later frontier controls."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_release as ref
import c1_ssm_attention as timing
import c1_ssm_frontier as panel
import c1_ssm_quality as quality
import c1_ssm_walk_trace as trace
from c1_attention import release
from report import check, read, sha

PLAN = "6ca996225ca5a084713ae84a6ed700b48728d46b252094049354ae042c6de491"
ORDERS = {"q2-ar": "ABBABAAB", "q2-mtp": "BAABABBA"}
ARMS = ("base", "joint")


def verify_work(plan, prior):
    controls = {w["name"]: w for w in prior["work"]}
    work = plan["work"]
    names = [f"timing-{label}-{ARMS[c == 'B']}-{'abcd'[i//2]}"
             for label, sequence in ORDERS.items() for i, c in enumerate(sequence)]
    names.extend(f"trace-{label}-{arm}" for label in ORDERS for arm in ARMS)
    check(plan["orders"] == ORDERS and [s["name"] for s in work] == ["preflight-bench", *names],
          "walk order")
    for step in work[1:]:
        key = step["name"]
        kind, _, mode, arm, *_ = key.split("-")
        stem = f"{kind}-q2-{mode}-control" + ("-a" if kind == "timing" else "")
        parent = controls[stem]
        env = parent["env"].copy()
        check(env.pop(panel.SWITCH) == "1" and timing.attention.SWITCH not in env, "unexpected parent")
        if arm == "joint":
            env.update({panel.SWITCH: "1", timing.attention.SWITCH: "1"})
        argv = [arg.replace(prior["label"], plan["label"]).replace(stem, key) for arg in parent["argv"]]
        argv[argv.index("--ctx-max")+1] = "8192"
        check(step == dict(parent, argv=argv, env=env, name=key), "unmatched work "+key)


def rates(pairs, gate, first):
    check(len(pairs) == 4, "incomplete pairs")
    record = {}
    for key in ("pp", "tg"):
        a, b = [[pair[arm][key] for pair in pairs] for arm in ARMS]
        delta = [100*(y/x-1) for x, y in zip(a, b, strict=True)]
        record[key] = dict(base=a, joint=b, paired_pct=delta, median_pct=median(delta))
    pp = record["pp"]
    wins = sum(d > 0 for d in pp["paired_pct"])
    if first:
        good = pp["median_pct"] >= gate["median_pp_gain_pct"] and wins >= gate["improving_pairs"]
    else:
        good = (pp["median_pct"] >= -gate["median_later_loss_pct"]
                and min(pp["paired_pct"]) >= -gate["max_later_loss_pct"])
    return dict(**record, pp_wins=wins, timing_pass=good and
                min(record["tg"]["paired_pct"]) >= -gate["max_tg_loss_pct"])


def jobs(path, timing_job, outputs, counts):
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["event"] == "job"]
    check(len(rows) == len(outputs) == len(counts) == 4, "job count")
    result = []
    for r, ids, expected in zip(rows, outputs, counts, strict=True):
        actual = [r[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
        check(r["output_ids"] == (ids if timing_job else ids[:1]) and
              (actual == expected if timing_job else actual[2] == 1), "output or draft drift "+path.name)
        result.append(dict(capture_ns=r["checkpoint_capture_ns"], restore_ns=r["checkpoint_restore_ns"],
                           counts=actual))
    return result


def compare(evidence, remote, plan, tokens, label, sealed, *, automatic=False):
    mode = label.split("-")[1]
    measured, checkpoints, profiles = {}, {}, {}
    for arm, source, tag in (("base", "frontier-first2k", "control"), ("joint", "attention", "quad")):
        revision = plan["assets"][arm]["identity"]["build_id"] if automatic else panel.SOURCE
        measured[arm] = []
        prefix = f"timing-{label}-{arm}-"
        for letter in "abcd":
            key = prefix+letter
            points = ref.series(remote, key, revision, tokens, 8192)
            checkpoints[key] = jobs(remote/(key+".jsonl"), True, plan["archived_outputs"],
                                    plan["expected_counts"][label])
            for point, saved, verified in zip(points, checkpoints[key], sealed["runs"][key], strict=True):
                check(verified == dict(pp=point["pp"], tg=point["tg"], counts=saved["counts"]),
                      "independent timing mismatch")
            measured[arm].append(points)
        key = f"trace-{label}-{arm}"
        jobs(remote/(key+".jsonl"), False, plan["archived_outputs"], plan["expected_counts"][label])
        original = evidence/f"g01-unified-ssm-{source}-20261213-r1"/"remote"
        profiles[arm] = trace.profile(remote/(key+"_kernel_trace.csv"), label, arm, sealed["traces"][key],
                                      original/f"trace-{label}-{tag}_kernel_trace.csv",
                                      counts_templates=automatic)
    frontier = []
    for i, witness in enumerate(sealed["timing"][mode]):
        pairs = [{arm: measured[arm][j][i] for arm in ARMS} for j in range(4)]
        point = rates(pairs, plan["qualification"], i == 0)
        check(witness == dict(pp=point["pp"]["paired_pct"], tg=point["tg"]["paired_pct"],
                              passed=point["timing_pass"]), "reviewed gate differs")
        diff = trace.contrast(profiles["base"][i], profiles["joint"][i])
        frontier.append(dict(**point, **diff, frontier=2048*(i+1), counts=plan["expected_counts"][label][i],
                             selection_pass=diff["same_launches"] == (i > 0)))
    check(len(frontier) == 4, "incomplete review")
    return dict(frontiers=frontier, order=ORDERS[label], traces=profiles, checkpoints=checkpoints,
                passed=all(p["timing_pass"] and p["selection_pass"] for p in frontier))


def report(evidence):
    root = evidence/"g01-unified-ssm-walk8k-20261213-r1"
    remote = root/"remote"
    previous = quality.report(evidence)
    plan, sealed, window = release(root, PLAN, previous["window"])
    saved = evidence/"g01-unified-halo-walk8k-20261212-r1"
    old, archive = ref.inventory(saved, ref.PRIOR)
    prior = read(evidence/"g01-unified-ssm-attention-20261213-r1"/"plan.json")
    binary = plan["assets"]["bench"]
    check(previous["passed"] and plan["source_plan"] == timing.PLAN and plan["parent_plan"] == quality.PLAN
          and plan["reference_plan_sha256"] == ref.PRIOR and plan["tokens_sha256"] == old["tokens_sha256"]
          and plan["model_assets"] == prior["model_assets"] == old["model_assets"]
          and plan["page_probes"] == prior["page_probes"] and plan["probe_sha256"] == prior["probe_sha256"]
          and sha(root/"window.py") == plan["runner_sha256"]
          and binary["sha256"] == prior["assets"]["bench"]["sha256"]
          and read(remote/"preflight-bench.stdout") == prior["assets"]["bench"]["identity"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "changed walk inputs")
    verify_work(plan, prior)
    tokens = read(remote/"tokens.json")
    check(len(tokens) == 8192 and sealed["exact"], "mismatched corpus or outputs")
    for label in ORDERS:
        for tag in "ab":
            key = f"{label}-new-{tag}"
            ref.series(saved/"remote", key, old["assets"]["candidate"]["identity"]["build_id"], tokens, 8192)
            jobs(saved/"remote"/(key+".jsonl"), True, plan["archived_outputs"], plan["expected_counts"][label])
    return dict(window=window, previous=previous["window"], archive=archive, binary=binary["sha256"],
                build=panel.SOURCE, **evaluate(evidence, remote, plan, tokens, sealed))


def evaluate(evidence, remote, plan, tokens, sealed, *, automatic=False):
    closed = read(remote/"strong-closure.json")
    check(len(closed["scans"]) == 2 and all(not (s["owned_pids"] or s["kfd"] or any(s["groups"].values()))
          for s in closed["scans"]) and set(closed["phases"]) == {w["name"] for w in plan["work"]} | {"review"},
          "incomplete retirement")
    observed = {}
    cursor = peak = 0
    for key in [s["name"] for s in plan["work"]] + ["review"]:
        status = read(remote/(key+"-exit.json"))
        check(status == closed["phases"][key], "phase drift")
        peak = max(peak, status["peak_cpu_mc"])
        if key.startswith(("timing-", "trace-")):
            observed[key], cursor = timing.observe(status, cursor)
    results = {label: compare(evidence, remote, plan, tokens, label, sealed, automatic=automatic)
               for label in ORDERS}
    check(peak <= plan["cpu_limit_mc"] == 100000 and sealed["timings_ok"] ==
          all(p["timing_pass"] for cell in results.values() for p in cell["frontiers"]), "joint verdict")
    return dict(tokens_sha256=plan["tokens_sha256"], gate=plan["qualification"],
                peak_cpu_mc=peak, observations=observed, results=results,
                passed=all(cell["passed"] for cell in results.values()))


def table(data, prefix="Panel"):
    for label, item in data["results"].items():
        for i, point in enumerate(item["frontiers"]):
            cells = [prefix+" walk "+label.upper(), str(point["frontier"])]
            for phase in ("pp", "tg"):
                r = point[phase]
                cells.extend([f"{median(r['base']):.2f} → {median(r['joint']):.2f}",
                              f"{r['median_pct']:+.3f}%", f"{min(r['paired_pct']):+.3f}%"])
            cells.extend(["/".join(map(str, point["counts"])), "Pass" if point["timing_pass"] else "Fail"])
            yield "| " + " | ".join(cells) + " |"
            a, b = (item["traces"][arm][i] for arm in ARMS)
            routes = [prefix+" trace "+label.upper(), str(point["frontier"])]
            routes += [f"{a[k]} → {b[k]}" for k in ("quad", "panel", "launches")]
            routes += [f"{a[k]/1e6:.2f} → {b[k]/1e6:.2f}" for k in ("device_ns", "gaps_ns")]
            routes += [f"{point['span_delta_ns']/1e6:+.2f}", "Pass" if point["selection_pass"] else "Fail"]
            yield "| " + " | ".join(routes) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--stages", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    if args.stages:
        with args.stages.open("x", newline="") as stream:
            trace.write_stages(data, stream)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
