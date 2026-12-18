#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay both mirrored Q2 attention comparisons with the same packed SSM path."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_grouped as pages
import c1_long_quad as attention
import c1_ssm_frontier as panel
from c1_attention import leaf, matched, release
from c1_integrated import read_arm
from c1_release import pressure
from c1_ssm import profile
from report import check, read, sha

PLAN = "85e32023927ba3fda0c71971a5d158f410eed9ffa0e349cdd38e0511c823241f"
ORDERS = {"q2-ar": ["ABBABAAB", "BAABABBA"], "q2-mtp": ["BAABABBA", "ABBABAAB"]}
SAMPLES = "abcdefgh"


def names():
    for index, labels in enumerate((list(ORDERS), list(reversed(ORDERS)))):
        for label in labels:
            for pos, letter in enumerate(ORDERS[label][index]):
                arm = attention.ARMS[letter == "B"]
                yield f"timing-{label}-{arm}-{SAMPLES[4*index+pos//2]}"
    for label in ORDERS:
        for arm in attention.ARMS:
            yield f"trace-{label}-{arm}"


def verify_work(plan, prior):
    """Match every command to the archived panel invocation of the same kind."""
    steps = plan["work"]
    check(plan["orders"] == ORDERS and [s["name"] for s in steps] == ["preflight-bench", *names()],
          "wrong crossover sequence")
    old = {s["name"]: s for s in prior["work"]}
    for step in steps:
        name = step["name"]
        source = name
        if name != "preflight-bench":
            kind, model, mode, arm, *_ = name.split("-")
            source = f"{kind}-{model}-{mode}-panel" + ("-a" if kind == "timing" else "")
        parent = old[source]
        env = parent["env"].copy()
        if source != name:
            check(env.get(panel.SWITCH) == "1" and attention.SWITCH not in env, "wrong control")
            if arm == "quad":
                env[attention.SWITCH] = "1"
        argv = [arg.replace(prior["label"], plan["label"]).replace(source, name)
                for arg in parent["argv"]]
        check(step == dict(parent, name=name, argv=argv, env=env), "changed invocation " + name)


def observe(status, cursor):
    snapshot, cursor = pages.snapshots(status["page_probes"], cursor, models=("q2",))
    check(snapshot["sample_read_bytes"] == [[0], [0]], "probe performed reads")
    return dict(pages=snapshot, **pressure(status)), cursor


def groups(jobs, reference, gate, mode):
    """A pooled median cannot rescue a failed order."""
    a, b = [jobs[key] for key in attention.ARMS]
    check(len(a) == len(b) == len(SAMPLES), "incomplete crossover")
    return [matched(a[i:i+4], b[i:i+4], reference, gate, mode) for i in (0, 4)]


def distance(blocks, target=1700):
    """Pool equal-sized orders for reporting only. Keep the sign of any surplus."""
    rates = {phase: [rate for b in blocks for rate in b[phase]["candidate"]]
             for phase in ("pp", "tg")}
    check(len(blocks) == 2 and all(len(b[k]["candidate"]) == 4 for b in blocks for k in rates),
          "unbalanced orders")
    summary = {}
    for phase, values in rates.items():
        mid = median(values)
        summary[phase] = dict(median=mid, low=min(values), high=max(values),
                              mad=median(abs(x-mid) for x in values))
    pp = summary["pp"]["median"]
    return dict(**summary, pp_target=target, pp_delta=target-pp,
                required_change_pct=100*(target/pp-1),
                block_excess_ms=2048e3*(1/pp-1/target))


def comparison(root, plan, tokens, label, sealed, observations):
    mode = label.split("-")[1]
    traces, grids, suffix, jobs, times = {}, {}, {}, {}, {}
    for arm, width in zip(attention.ARMS, (2048, 1536), strict=True):
        name = f"trace-{label}-{arm}"
        env, = (w["env"] for w in plan["work"] if w["name"] == name)
        jobs[arm], path = read_arm(root, label, tokens, plan, panel.SOURCE, arm, SAMPLES,
                                   env, counts=plan["expected_counts"], release_geometry=True)
        for tag, job in zip(SAMPLES, jobs[arm], strict=True):
            key = f"timing-{label}-{arm}-{tag}"
            with (root/(key+".jsonl")).open() as stream:
                service, = (r["decode_service"] for r in map(json.loads, stream) if r["event"] == "sample")
            observations[key].update(attention.decode_accounting(job, service))
        symbol = attention.TRIPLE[mode] if arm == "control" else attention.LEAVES[mode][1]
        exclude = (attention.SYMBOLS | set(attention.TRIPLE.values())) - {symbol}
        costs = {}
        times[arm], dispatch = leaf(path, symbol, exclude, costs=costs, grid_x=width)
        grids[arm] = attention.geometry(dispatch, width)
        suffix[arm] = attention.decode_trace(path)
        trace = traces[arm] = profile(path, label, True)
        check(sum(c["calls"] for c in costs.values()) == trace["prefill_dispatches"]
              and sum(c["ns"] for c in costs.values()) + trace["ns"]["gaps"] == trace["ns"]["span"]
              and costs[symbol] == dict(calls=12, ns=times[arm]), "unattributed dispatch")
        trace["by_symbol"] = costs
        witness = sealed["arms"][arm]
        check(trace["trace_sha256"] == witness["trace_sha256"] and witness["kernel"] == symbol
              and trace["ns"]["deferred"]["sum"] == witness["chain_ns"]
              and times[arm] == witness["device_attention_ns"], "trace disagreement")
    check(grids["control"] == grids["quad"] and suffix["control"] == suffix["quad"]
          and suffix["control"], "unmatched dispatch")
    gate = plan["qualification"]
    blocks = groups(jobs, plan["archived_outputs"]["q2"], gate, mode)
    gain = 100 * (1 - times["quad"]/times["control"])
    passed = all(row["timing_pass"] for row in blocks) and gain >= gate["device_gain_pct"]
    check(sealed["passes"] == passed and sealed["device_gain_percent"] == gain
          and sealed["exact_ids_and_mtp"], "gate disagreement")
    for phase in ("pp", "tg"):
        for field, arm in (("control", "control"), ("candidate", "quad"), ("paired_pct", None)):
            rates = [x for block in blocks for x in block[phase][field]]
            expected = sealed["arms"][arm][phase] if arm else sealed[phase+"_pairs_percent"]
            check(rates == expected, "rate disagreement")
    return dict(groups=blocks, orders=ORDERS[label], device_gain_pct=gain, attention_ns=times,
                candidate=distance(blocks),
                matched_tg1_launches=len(suffix["control"]), prefill_dispatches=len(grids["quad"]),
                traces=traces, counts=plan["expected_counts"][label], passed=passed)


def report(evidence):
    source = evidence/"g01-unified-ssm-frontier-first2k-20261213-r1"
    scope = evidence/"g01-unified-ssm-attention-20261213-r1"
    clock = evidence/"g01-unified-quad-clock-20261213-r1"/"plan.json"
    remote = scope/"remote"
    previous = panel.report(evidence)
    prior = read(source/"plan.json")
    plan, sealed, window = release(scope, PLAN, previous["window"])
    binary = plan["assets"]["bench"]
    check(previous["passed"] and sha(source/"plan.json") == plan["reference_plan_sha256"] == panel.PLAN
          and plan["source_plan"] == attention.PLAN and plan["label"] == scope.name
          and binary["sha256"] == previous["binary"] and read(remote/"preflight-bench.stdout")
          == binary["identity"] == prior["assets"]["bench"]["identity"]
          and sha(scope/"offline-review.json") == sha(remote/"review.stdout"), "scope drift")
    for key in ("tokens_sha256", "archived_outputs", "model_assets", "qualification",
                "expected_counts", "isa_receipt_sha256", "cpu_limit_mc", "boot_id"):
        check(plan[key] == prior[key], "changed reference " + key)
    check(sha(clock) == pages.PLAN and plan["page_probes"] == {"q2": read(clock)["page_probes"]["q2"]}
          and plan["probe_sha256"] == sha(Path(__file__).with_name("c1_residency.py"))
          and sha(scope/"window.py") == plan["runner_sha256"]
          and Path(__file__).with_name("c1_residency.py").read_text() in (scope/"window.py").read_text(),
          "probe drift")
    verify_work(plan, prior)
    observations = {}
    peak = cursor = 0
    for step in plan["work"]:
        name = step["name"]
        state = read(remote/(name+"-exit.json"))
        peak = max(peak, state["peak_cpu_mc"])
        if name != "preflight-bench":
            observations[name], cursor = observe(state, cursor)
    tokens = read(remote/"tokens.json")
    results = {label: comparison(remote, plan, tokens, label, sealed["workloads"][label], observations)
               for label in ORDERS}
    passed = all(cell["passed"] for cell in results.values())
    check(peak <= plan["cpu_limit_mc"] and passed == sealed["qualified"], "joint decision")
    return dict(window=window, build=panel.SOURCE, binary=binary["sha256"], peak_cpu_mc=peak,
                previous=previous["window"], tokens_sha256=plan["tokens_sha256"], gate=plan["qualification"],
                results=results, observations=observations, passed=passed)


def table(data):
    for label, item in data["results"].items():
        d = item["candidate"]
        row = ["Panel budget "+label.upper()]
        for phase in ("pp", "tg"):
            r = d[phase]
            row.extend([f"{r['median']:.2f}", f"{r['mad']:.2f}", f"{r['low']:.2f}–{r['high']:.2f}"])
        row.extend([f"{d['pp_delta']:+.2f}", f"{d['required_change_pct']:+.2f}%",
                    f"{d['block_excess_ms']:+.2f}"])
        yield "| " + " | ".join(row) + " |"
        for i, block in enumerate(item["groups"]):
            cells = ["Panel attention "+label.upper(), item["orders"][i], f"{item['device_gain_pct']:+.3f}%"]
            for phase in ("pp", "tg"):
                r = block[phase]
                cells.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                              f"{r['median_pct']:+.3f}%"])
            cells.extend([f"{sum(x>0 for x in block['pp']['paired_pct'])}/4",
                          f"{min(block['tg']['paired_pct']):+.3f}%", "Pass" if block["timing_pass"] else "Fail"])
            yield "| " + " | ".join(cells) + " |"
            for j, tag in enumerate(SAMPLES[i*4:i*4+4]):
                pair = ["Panel pair "+label.upper(), tag, item["orders"][i][2*j:2*j+2]]
                points = [data["observations"][f"timing-{label}-{arm}-{tag}"] for arm in attention.ARMS]
                for kind in ("prompt", "decode"):
                    pair.append(" / ".join(str(p["pages"]["resident"][0]["q2"][kind]) for p in points))
                for phase in ("pp", "tg"):
                    r = block[phase]
                    pair.extend([f"{r['control'][j]:.2f} → {r['candidate'][j]:.2f}",
                                 f"{r['paired_pct'][j]:+.3f}%"])
                yield "| " + " | ".join(pair) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
