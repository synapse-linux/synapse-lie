#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 HC to SSM direct panel experiment without using profiler time as PP."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median

from c1_attention import closed_inventory, leaf, matched, release
from c1_integrated import ARMS, COUNTS, read_arm, verify_order
from c1_scatter import LEAVES, PLAN as REFERENCE, SYMBOLS
from c1_ssm import ALPHA, DENSE, FIXED, VECTOR, name, profile
from report import check, read, sha

PLAN = "87f96053c5e8bf54bebfc14958d10e607110917725a2bdd88ebea07775e16eed"
REJECTED = "311cf41aa5c4457f10cc3873af641df7af71aebf1889356b998cce58d5109736"
SOURCE = "afe9b36ac188fcb2b4737c69da581f52567dbede"
MISWIRED = "bca3a7ecf500559e19e776e4f026ad608effc585"
FIXTURE = "d12b08e39e17b15a19b2c261553478e802db13cc4c283ffbfb24669ea93bbb04"
ORDERS = {"q2-ar": "ABBABAAB", "q2-mtp": "ABBABAAB"}
SWITCH = "LIE_DIAG_QWEN_Q2_SSM_PANEL"
MIX = ("HcMixDeferredPanelKernel", "HcMixDeferredSsmPanelKernel")
CHANGES = (MIX, (FIXED, VECTOR), (DENSE, ALPHA))


def check_routes(left, right):
    """Compare every launch after the adjacency and template checks in profile()."""
    check(len(left) == len(right), "launch count")
    changes = Counter()
    for (a, shape), (b, other) in zip(left, right, strict=True):
        check(shape == other, "launch shape")
        if a != b:
            changes[name({"Kernel_Name": a}), name({"Kernel_Name": b})] += 1
    check(changes == {pair: 34 for pair in CHANGES}, "unexpected dispatch changes")


def synthetic(rows):
    exact = dict(panel=5242880, untouched_f32=5242880, qkv=33554432, qkv_written=16515072,
                 convolved=20971520, alpha=196608, guard=128, one_bit_detected=True)
    check(len(rows) == 57 and rows[0] == exact, "incomplete numerical fixture")
    for i, row in enumerate(rows[1:]):
        check(row["index"] == i and row["packed"] == int(i % 4 in (1, 2)), "fixture order")
        check(0 < row["mixer_ms"] < row["chain_ms"] and isfinite(row["chain_ms"]), "fixture timer")
    pairs = [rows[i:i+2] if i % 4 == 1 else rows[i:i+2][::-1] for i in range(9, 57, 2)]

    def measure(key):
        def ms(row):
            return row[key] if key else row["chain_ms"] - row["mixer_ms"]
        a, b = zip(*[(ms(x), ms(y)) for x, y in pairs], strict=True)
        pct = [100 * (y/x-1) for x, y in zip(a, b, strict=True)]
        return dict(control_ms=median(a), candidate_ms=median(b), median_pct=median(pct),
                    paired_latency_pct=pct, wins=sum(d < 0 for d in pct),
                    ab_pct=median(pct[::2]), ba_pct=median(pct[1::2]))

    chain = measure("chain_ms")
    check(chain["median_pct"] <= -1 and chain["wins"] >= 18
          and max(chain["ab_pct"], chain["ba_pct"]) < 0, "fixture did not qualify")
    return dict(exact=exact, chain=chain, mixer=measure("mixer_ms"), readers=measure(None))


def compare(remote, label, plan, sealed):
    mode = label.split("-")[1]
    verify_order(label, plan["work"], ORDERS)
    symbol = LEAVES[mode][1]
    tokens = read(remote / "tokens.json")
    jobs, traces, geometry = {}, {}, {}
    for arm in ARMS:
        env = {} if arm == "default" else {SWITCH: "0"}
        jobs[arm], path = read_arm(remote, label, tokens, plan, SOURCE, arm, "abcd", env)
        _, geometry[arm] = leaf(path, symbol, SYMBOLS - {symbol})
        record = traces[arm] = profile(path, label, arm == "default")
        original = sealed["arms"][arm]
        check(record["trace_sha256"] == original["trace_sha256"] and symbol == original["kernel"]
              and original["device_chain_ns"] == record["ns"]["deferred"]["sum"], "trace review")
    check_routes(geometry["control"], geometry["default"])
    gate = plan["qualification"]
    result = matched(jobs["control"], jobs["default"], plan["archived_outputs"]["q2"], gate, mode)
    a, b = (traces[arm]["ns"]["deferred"]["sum"] for arm in ARMS)
    gain = 100 * (1 - b/a)
    passed = result["timing_pass"] and gain >= gate["device_gain_pct"]
    check(passed == sealed["passes"] and sealed["exact_ids_and_mtp"]
          and gain == sealed["device_gain_percent"], "decision mismatch")
    for metric in ("pp", "tg"):
        rates = result[metric]
        check(rates["paired_pct"] == sealed[metric + "_pairs_percent"]
              and rates["control"] == sealed["arms"]["control"][metric]
              and rates["candidate"] == sealed["arms"]["default"][metric], "unmatched rates")
    return dict(**result, traces=traces, passed=passed, device_gain_pct=gain,
                order=ORDERS[label], counts=COUNTS[label], matched_timed_ids=8*128)


def verify_build(root, plan, fixture, original, source, revision):
    folder = root.with_name("g01-unified-ssm-q2-build-20261213-r1")
    build = root.with_name(f"g01-unified-ssm-q2-native-build-20261213-{revision}")
    proof = read(build / "integrated-isa.json")
    binary = plan["assets"]["bench"]
    image = proof["programs"]["synapse-lie-bench"]
    check(sha(build / "integrated-isa.json") == plan["isa_receipt_sha256"]
          and proof["commit"] == binary["identity"]["build_id"] == source
          and proof["source_diff_sha256"] == sha(build / "changes.diff") == plan["kernel_diff_sha256"]
          and proof["plan_source_sha256"] == plan["build_source_manifest_sha256"]
          and all(image[k] == binary[k] for k in ("identity", "bytes", "sha256")), "wrong binary")
    check(sha(folder / "selected-isa.json") == fixture["selected_isa_sha256"] == proof["fixture_isa"]
          and sha(folder / "fixture-hashes.json") == fixture["source_hashes_sha256"]
          and sha(folder / "attribution.json") == fixture["attribution_sha256"]
          and sha(Path(__file__).with_name("c1_ssm_fixture.cpp")) == fixture["fixture_source_sha256"],
          "wrong synthetic inputs")
    control = read(folder / "selected-isa.json")
    check(control["bench_sha256"] == original["assets"]["bench"]["sha256"]
          and control["fixture_sha256"] == fixture["assets"]["fixture"]["sha256"], "fixture images")
    functions = proof["functions_sha256"]
    check(functions == {k: v["code"] for k, v in control["fixture"].items()}
          and len(functions) == proof["matched_fixture_functions"] == 8
          and len(control["control"]) == 7
          and all(functions.get(k) == v["code"] for k, v in control["control"].items()),
          "device code mismatch")
    added, = functions.keys() - control["control"].keys()
    check(MIX[1] in added, "unexpected addition")
    return dict(source=source, binary_sha256=binary["sha256"], isa_sha256=plan["isa_receipt_sha256"],
                control_functions=7, matched_functions=8, added=MIX[1])


def rejection(root, predecessor):
    """R1 ran the control twice. Never interpret its PP variation as a treatment."""
    plan, failure, window = closed_inventory(root, REJECTED, predecessor)
    remote = root / "remote"
    check(failure == "Independent review failed"
          and read(remote / "review-exit.json")["actual_exit_code"] == 1
          and sha(remote / "review.stderr") == "b03ad86bb748f892a0eef577955f5300c754a7b079b65a308930039dbe1c57bd"
          and window["strong_sha256"] == "92e15782271be3d8d686f43460f43632516fe4b1274c697db852caf655983ef5",
          "unexpected R1 failure")
    traces = {}
    for label in ORDERS:
        verify_order(label, plan["work"], ORDERS)
        launches = []
        for arm in ARMS:
            env = {} if arm == "default" else {SWITCH: "0"}
            _, path = read_arm(remote, label, read(remote / "tokens.json"), plan, MISWIRED, arm, "abcd", env)
            profile(path, label, False)
            symbol = LEAVES[label.split("-")[1]][1]
            _, geometry = leaf(path, symbol, SYMBOLS - {symbol})
            launches.append(geometry)
            traces[f"{label}-{arm}"] = sha(path)
        check(launches[0] == launches[1], "R1 dispatch differs")
    return plan, dict(window=window, error=failure, traces=traces, fixed_groups_per_trace=36,
                      selected_deferred_panels=0, review_exit=1)


def report(root):
    base = root.with_name("g01-unified-c1-scatter-native-20261212-r1")
    fixture = root.with_name("g01-unified-ssm-q2-fixture-20261213-r1")
    original, _, predecessor = release(base, REFERENCE)
    probe, verified, event = release(fixture, FIXTURE, predecessor)
    fixture_rows = (fixture / "remote/compare-fixture.stdout").read_text().splitlines()
    result = synthetic([json.loads(r) for r in fixture_rows])
    check(verified["gate"]["passed"] and all(verified[k] == v for k, v in result.items()), "fixture review")
    rejected = root.with_name("g01-unified-ssm-q2-native-20261213-r1")
    previous, negative = rejection(rejected, event)
    negative["build"] = verify_build(rejected, previous, probe, original, MISWIRED, "r1")
    plan, sealed, window = release(root, PLAN, negative["window"])
    expected = json.loads(json.dumps(previous["work"]).replace(rejected.name, root.name))
    check(plan["rejected_plan_sha256"] == REJECTED and plan["work"] == expected
          and plan["review_sha256"] == previous["review_sha256"]
          and plan["expected_counts"] == previous["expected_counts"]
          and plan["qualification"] == previous["qualification"], "second run differs")
    before, after = [root.with_name(f"g01-unified-ssm-q2-native-build-20261213-r{i}") for i in (1, 2)]
    host = read(after / "host-relink.json")
    check(sha(after / "host-relink.json") == plan["build_source_manifest_sha256"]
          and host["commit"] == SOURCE and host["previous"] == MISWIRED
          and host["commands_sha256"] == sha(after / "host-commands.json")
          and host["parent_receipt"] == previous["build_source_manifest_sha256"]
          and read(before / "integrated-isa.json")["images"] == read(after / "integrated-isa.json")["images"],
          "changed GPU code or host provenance")
    check(plan["reference_plan_sha256"] == REFERENCE and plan["fixture_plan_sha256"] == FIXTURE
          and all(plan[k] == original[k] for k in ("archived_outputs", "model_assets",
                                                    "tokens_sha256", "qualification")), "comparison drift")
    build = verify_build(root, plan, probe, original, SOURCE, "r2")
    check(len(plan["work"]) == 21 and plan["work"][0]["name"] == "preflight-bench"
          and plan["expected_counts"] == {k: COUNTS[k] for k in ORDERS}, "scope")
    cases = {k: compare(root / "remote", k, plan, sealed["workloads"][k]) for k in ORDERS}
    check(sealed["qualified"] == all(c["passed"] for c in cases.values()), "unmatched overall decision")
    return dict(build=build, reference=predecessor, synthetic=dict(**result, window=event),
                window=window, rejected=negative, cases=cases, qualification=plan["qualification"],
                tokens_sha256=plan["tokens_sha256"], output_ids=plan["archived_outputs"]["q2"])


def rows(data):
    for key, cell in data["cases"].items():
        pp, tg = cell["pp"], cell["tg"]
        a, b = [cell["traces"][k]["ns"]["deferred"]["sum"]/1e6 for k in ARMS]
        passed = "pass" if cell["passed"] else "hold"
        yield (f"| {key} | {median(pp['control']):.2f} | {median(pp['candidate']):.2f} | "
               f"{pp['median_pct']:+.3f}% | {sum(v>0 for v in pp['paired_pct'])}/4 | "
               f"{median(tg['control']):.3f} | {median(tg['candidate']):.3f} | "
               f"{min(tg['paired_pct']):+.3f}% | {a:.3f} | {b:.3f} | {passed} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
