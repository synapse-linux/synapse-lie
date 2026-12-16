#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Same-binary comparison of split and Panel16 GDN on native Q2 at C1."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import c1_ssm_auto as timing
import c1_ssm_auto_quality as prior
import c1_ssm_model as reference
from c1_attention import matched, release
from c1_gdn_costs import PANEL, SPLIT, measure
from c1_integrated import COUNTS, read_arm, verify_order
from c1_scatter import LEAVES
from c1_ssm import chains, geometry, name
from c1_ssm_walk_trace import blocks, signature
from report import check, read, sha

PLAN = "119b240bc69f87f6bea2988dc733db6cf7058d837f33120b566f9ee4af44527c"
SCOPE = "g01-unified-gdn-q2-native-20261216-r1"
CONTROL = "g01-unified-ssm-q2-native-20261213-r2"
SWITCH = "LIE_DIAG_QWEN_GDN_SSM_PANEL16"
ARMS = ("control", "panel")
PROJECTION = (4096, 10, 1, 256, 1, 1)
SHAPES = {
    "control": [(512, 2048, 1, 32, 1, 1), (98304, 1, 1, 256, 1, 1),
                (512, 48, 1, 256, 1, 1), (3145728, 1, 1, 256, 1, 1), PROJECTION],
    "panel": [(12288, 1, 1, 256, 1, 1), PROJECTION],
}


def surroundings(rows, arm):
    """Match the order and geometry of every launch outside the 36 replacements."""
    chain = PANEL if arm == "panel" else SPLIT
    result, replacements = [], []
    i = 0
    while i < len(rows):
        if name(rows[i]) != chain[0]:
            result.append((rows[i]["Kernel_Name"], geometry(rows[i])))
            i += 1
            continue
        run = rows[i:i+len(chain)]
        check(list(map(name, run)) == chain and list(map(geometry, run)) == SHAPES[arm],
              "GDN order or geometry")
        replacements.append(signature(run))
        result.append(("GDN plus projection", len(replacements)))
        i += len(chain)
    check(len(replacements) == 36 and len(set(replacements)) == 1, "GDN layer drift")
    return sha256(json.dumps(result, separators=(",", ":")).encode()).hexdigest()


def profile(path, label, arm):
    with path.open(newline="") as stream:
        raw = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    (rows, span), = blocks(raw, 1)
    chains(rows, label, True)
    scatter = LEAVES[label.split("-")[1]][1]
    check([name(r) for r in rows if name(r).startswith("AttentionScalarHead")] == [scatter]*12,
          "attention changed")
    result = measure(rows, arm == "panel")
    return dict(**result, span_ns=span, prefill_dispatches=len(rows), trace_sha256=sha(path),
                signature=signature(rows), surrounding_signature=surroundings(rows, arm))


def arm_env(arm, automatic=False):
    check(arm in ARMS, "unknown GDN arm")
    if automatic:
        return {SWITCH: "0"} if arm == "control" else {}
    return {} if arm == "control" else {SWITCH: "1"}


def compare(remote, plan, sealed, tokens, label, *, source=timing.SOURCE, automatic=False):
    verify_order(label, plan["work"], reference.ORDERS, arms=ARMS)
    jobs, traces = {}, {}
    for arm in ARMS:
        env = arm_env(arm, automatic)
        jobs[arm], path = read_arm(remote, label, tokens, plan, source, arm, "abcd", env)
        info = traces[arm] = profile(path, label, arm)
        reviewed = sealed["arms"][arm]
        check(info["device_ns"] == reviewed["device_chain_ns"]
              and all(info[k] == reviewed[k] for k in ("trace_sha256", "prefill_dispatches")),
              "reviewed device interval")
    a, b = [traces[k] for k in ARMS]
    check(a["surrounding_signature"] == b["surrounding_signature"]
          and a["prefill_dispatches"] - b["prefill_dispatches"] == 108, "other launches changed")
    gate = plan["qualification"]
    result = matched(jobs["control"], jobs["panel"], plan["archived_outputs"]["q2"],
                     gate, label.split("-")[1])
    for key in ("pp", "tg"):
        value = result[key]
        check(value["control"] == sealed["arms"]["control"][key]
              and value["candidate"] == sealed["arms"]["panel"][key]
              and value["paired_pct"] == sealed[key+"_pairs_percent"], "reviewed rate mismatch")
    gain = 100 * (1 - b["device_ns"]/a["device_ns"])
    passes = result["timing_pass"] and gain >= gate["device_gain_pct"]
    check(gain == sealed["device_gain_percent"] and passes == sealed["passes"]
          and sealed["exact_ids_and_mtp"], "reviewed decision mismatch")
    return dict(**result, traces=traces, device_gain_pct=gain, passed=passes,
                matched_ids=8*128, counts=COUNTS[label], order=reference.ORDERS[label])


def report(evidence):
    root, old = evidence/SCOPE, evidence/CONTROL
    prev = prior.report(evidence)
    base = reference.report(old)
    plan, sealed, window = release(root, PLAN, prev["window"])
    remote = root/"remote"
    original = read(old/"plan.json")
    check(plan["parent_plan"] == prior.PLAN and prev["matched"] and prev["passed"]
          and plan["reference_plan_sha256"] == reference.PLAN and plan["label"] == SCOPE
          and not plan["rehearsal"] and len(plan["work"]) == 21
          and sha(root/"window.py") == plan["runner_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout"), "wrong window")
    for k in ("archived_outputs", "expected_counts", "model_assets", "qualification", "tokens_sha256",
              "token_count", "cpu_limit_mc", "time_limit_s"):
        check(plan[k] == original[k], "native control drift " + k)
    check(plan["archived_outputs"]["q2"] == base["output_ids"], "archived generation")
    build = evidence/timing.BUILD/"proof.json"
    proof = read(build)
    bench = proof["binaries"]["bench"]
    check(sha(build) == plan["isa_receipt_sha256"] and proof["build"] == timing.SOURCE
          and all(bench[k] == plan["assets"]["bench"][k] for k in ("identity", "bytes", "sha256"))
          and read(remote/"preflight-bench.stdout") == bench["identity"], "unexpected build")
    strong = read(remote/"strong-closure.json")
    peak = max(p["peak_cpu_mc"] for p in strong["phases"].values())
    check(peak <= plan["cpu_limit_mc"] == 100000, "thermal limit")
    tokens = read(remote/"tokens.json")
    cases = {k: compare(remote, plan, sealed["workloads"][k], tokens, k) for k in reference.ORDERS}
    check(all(c["passed"] for c in cases.values()) == sealed["qualified"], "joint decision")
    return dict(cases=cases, gate=plan["qualification"], passed=sealed["qualified"],
                window=window, peak_cpu_mc=peak, source=timing.SOURCE, binary=bench["sha256"],
                tokens_sha256=plan["tokens_sha256"], output_ids=base["output_ids"])


def table(data):
    for label, item in data["cases"].items():
        mode = label.split("-")[1].upper()
        for phase in ("pp", "tg"):
            r = item[phase]
            fields = ["Native GDN " + mode, phase.upper(), f"{median(r['control']):.2f}",
                      f"{median(r['candidate']):.2f}", f"{r['median_pct']:+.3f}%"]
            fields.extend(f"{d:+.3f}%" for d in r["paired_pct"])
            yield "| " + " | ".join(fields) + " |"
        a, b = [item["traces"][k] for k in ARMS]
        yield (f"| Native trace {mode} | {a['calls']} → {b['calls']} | {a['device_ns']/1e6:.2f} → "
               f"{b['device_ns']/1e6:.2f} | {item['device_gain_pct']:.2f}% | "
               f"{a['prefill_dispatches']} → {b['prefill_dispatches']} | "
               + ("Pass" if item["passed"] else "Fail") + " |")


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
