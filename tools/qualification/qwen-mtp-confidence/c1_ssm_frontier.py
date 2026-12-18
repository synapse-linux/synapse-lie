#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 SSM panel at the first frontier of the release allocation."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_long_quad as attention
import c1_ple_paced as paced
import c1_ssm_model as native
from c1_attention import leaf, matched, release
from c1_integrated import read_arm, verify_order
from c1_release import pressure
from c1_ssm import profile
from report import check, read, sha

PLAN = "7c0b492a2365e805d8192995056a9890df0fa6b65cd7b812b1cbdb8545f6b5a8"
SOURCE = "059984a8a478776a15636e942ff8277bd8944eba"
SWITCH = "LIE_DIAG_QWEN_Q2_SSM_LONG_PANEL"
ARMS = ("control", "panel")


def references(short, large):
    """Keep the original output contract attached to each allocation."""
    check(short["model_assets"] == large["model_assets"] and
          short["tokens_sha256"] == large["tokens_sha256"], "unmatched weights or prompt")
    left, right = [p["archived_outputs"]["q2"] for p in (short, large)]
    check(len(left) == len(right) == 128, "reference length")
    prefix = next((i for i, (x, y) in enumerate(zip(left, right, strict=True))
                   if x != y), len(left))
    return dict(common_output_prefix=prefix, short_plan=native.PLAN, release_plan=attention.PLAN,
                short_counts=short["expected_counts"]["q2-mtp"],
                release_counts=large["expected_counts"]["q2-mtp"])


def paired_work(work):
    """Compare every panel invocation with its own control, including TG1."""
    jobs = {step["name"]: step for step in work}
    check(len(jobs) == len(work), "duplicate step")
    for label in native.ORDERS:
        verify_order(label, work, native.ORDERS, arms=ARMS)
        for sample in ("a", "b", "c", "d", None):
            prefix = ("timing-" if sample else "trace-") + label + "-"
            suffix = "-" + sample if sample else ""
            a, b = [prefix + arm + suffix for arm in ARMS]
            check(a in jobs and b in jobs, "missing pair")
            control = jobs[a]
            env = control["env"]
            check(all(k not in env for k in (attention.SWITCH, SWITCH, native.SWITCH)),
                  "contaminated control")
            expected = dict(control, name=b, env={**env, SWITCH: "1"},
                            argv=[arg.replace(a, b) for arg in control["argv"]])
            check(jobs[b] == expected, "different invocation " + b)


def comparison(root, plan, ref, tokens, label, sealed):
    mode = label.split("-")[1]
    control, = (r for r in ref["work"] if r["name"] == f"timing-{label}-control-a")
    check(all(k not in control["env"] for k in (attention.SWITCH, SWITCH, native.SWITCH)),
          "contaminated control")
    symbol = attention.TRIPLE[mode]
    exclude = (attention.SYMBOLS | set(attention.TRIPLE.values())) - {symbol}
    jobs, traces, launches, suffix, observations = {}, {}, {}, {}, {}
    for arm in ARMS:
        env = control["env"].copy()
        if arm == "panel":
            env[SWITCH] = "1"
        jobs[arm], path = read_arm(root, label, tokens, plan, SOURCE, arm, "abcd", env,
                                   counts=ref["expected_counts"], release_geometry=True)
        _, launches[arm] = leaf(path, symbol, exclude, grid_x=2048)
        suffix[arm] = attention.decode_trace(path)
        witness = sealed["arms"][arm]
        record = traces[arm] = profile(path, label, arm == "panel")
        check(record["trace_sha256"] == witness["trace_sha256"] and witness["kernel"] == symbol
              and record["ns"]["deferred"]["sum"] == witness["device_chain_ns"], "trace review")
        observations[arm] = []
        for sample, job in zip("abcd", jobs[arm], strict=True):
            name = f"timing-{label}-{arm}-{sample}"
            with (root / (name+".jsonl")).open() as stream:
                service, = (r["decode_service"] for r in map(json.loads, stream) if r["event"] == "sample")
            observations[arm].append(dict(**pressure(read(root / (name+"-exit.json"))),
                                          **attention.decode_accounting(job, service)))
    native.check_routes(launches["control"], launches["panel"])
    check(suffix["control"] == suffix["panel"] and suffix["control"], "different TG1 dispatch")
    gate = plan["qualification"]
    result = matched(jobs["control"], jobs["panel"], ref["archived_outputs"]["q2"], gate, mode)
    a, b = [traces[arm]["ns"]["deferred"]["sum"] for arm in ARMS]
    gain = 100 * (1 - b/a)
    passed = result["timing_pass"] and gain >= gate["device_gain_pct"]
    check(sealed["passes"] == passed and sealed["device_gain_percent"] == gain
          and sealed["exact_ids_and_mtp"], "gate disagreement")
    for phase in ("pp", "tg"):
        r = result[phase]
        check(r["paired_pct"] == sealed[phase+"_pairs_percent"] and
              r["control"] == sealed["arms"]["control"][phase] and
              r["candidate"] == sealed["arms"]["panel"][phase], "rate disagreement")
    return dict(**result, device_gain_pct=gain, passed=passed, traces=traces,
                order=native.ORDERS[label], counts=ref["expected_counts"][label],
                matched_tg1_launches=len(suffix["control"]), observations=observations)


def report(evidence):
    base = evidence / "g01-unified-long-quad-first2k-20261213-r1"
    before = evidence / "g01-unified-ple-paced-20261213-r1"
    scope = evidence / "g01-unified-ssm-frontier-first2k-20261213-r1"
    build = evidence / "g01-unified-ssm-frontier-build-20261213-r1"
    remote = scope/"remote"
    ref, _, reference = release(base, attention.PLAN)
    short, _, _ = release(evidence/"g01-unified-ssm-q2-native-20261213-r2", native.PLAN)
    _, _, previous = release(before, paced.PLAN)
    plan, sealed, window = release(scope, PLAN, previous)
    proof = read(build/"proof.json")
    binary = plan["assets"]["bench"]
    check(sha(build/"proof.json") == plan["isa_receipt_sha256"]
          and proof["build"] == SOURCE == binary["identity"]["build_id"]
          and proof["prior"] == ref["assets"]["bench"]["sha256"]
          and proof["binaries"]["bench"]["sha256"] == binary["sha256"]
          and proof["audit"]["identical_allocated"][".text"] == 47
          and read(remote/"preflight-bench.stdout") == binary["identity"], "wrong build")
    check(plan["source_plan"] == attention.PLAN and plan["reference_plan_sha256"] == paced.PLAN
          and plan["model_assets"] == ref["model_assets"] and len(plan["work"]) == 21
          and plan["tokens_sha256"] == ref["tokens_sha256"]
          and plan["archived_outputs"] == {"q2": ref["archived_outputs"]["q2"]}
          and plan["qualification"] == ref["qualification"]
          and sha(scope/"offline-review.json") == sha(remote/"review.stdout"), "scope drift")
    paired_work(plan["work"])
    tokens = read(remote/"tokens.json")
    results = {label: comparison(remote, plan, ref, tokens, label, sealed["workloads"][label])
               for label in native.ORDERS}
    peak = max(read(remote/(s["name"]+"-exit.json"))["peak_cpu_mc"] for s in plan["work"])
    passed = all(cell["passed"] for cell in results.values())
    check(peak <= plan["cpu_limit_mc"] and passed == sealed["qualified"], "joint decision")
    return dict(window=window, build=SOURCE, binary=binary["sha256"], peak_cpu_mc=peak,
                reference=reference, previous=previous, tokens_sha256=plan["tokens_sha256"],
                gate=plan["qualification"], results=results, passed=passed,
                reference_comparison=references(short, ref))


def table(data):
    for label, item in data["results"].items():
        times = [item["traces"][arm]["ns"]["deferred"]["sum"]/1e6 for arm in ARMS]
        cells = ["SSM 262273 "+label.upper(), f"{times[0]:.2f} → {times[1]:.2f}",
                 f"{item['device_gain_pct']:+.3f}%"]
        for phase in ("pp", "tg"):
            r = item[phase]
            cells.extend([f"{median(r['control']):.2f} → {median(r['candidate']):.2f}",
                          f"{r['median_pct']:+.3f}%"])
        cells.extend([f"{sum(x>0 for x in item['pp']['paired_pct'])}/4",
                      f"{min(item['tg']['paired_pct']):+.3f}%", "Pass" if item["passed"] else "Fail"])
        yield "| " + " | ".join(cells) + " |"
        for i, tag in enumerate("abcd"):
            pair = ["SSM pair "+label.upper(), tag, item["order"][2*i:2*i+2]]
            for phase in ("pp", "tg"):
                r = item[phase]
                pair.extend([f"{r['control'][i]:.2f} → {r['candidate'][i]:.2f}",
                             f"{r['paired_pct'][i]:+.3f}%"])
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
