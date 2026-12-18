#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile Q2 verifier work per emitted token within each of two sealed C8 traces."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import phase_cost
from q4_gate import sealed
from report import check, read, sha

PROFILE = "422d8f1ecc65ccf58d9871b1af78496dc81264c1b86ee35e3bd515d7b9af70fe"
PREVIOUS = dict(release_sha256="5cd1628f1493240e192b0c5581c7f6169e28cf39ffc9a45b4deb735e060ccbba",
                strong_sha256="67f66ba80153bac70a6415f5f564aa9d0ac3095ed96667d22139cd122483155b")
STAGES = {
    "Q8 projection": "mul_mat_vec_q8 mul_mat_q8_decode_batch",
    "Q8 packing": "quantize_q8_1",
    "IQ2 gate/up": "group_moe_slots group_moe_batch mul_mat_vec_moe_grouped Iq2CrossSliceGate",
    "Q2 down": "Q2DownRowsKernel",
    "GDN recurrence": "GdnKernel",
    "GDN boundary": "GdnPrepKernel GdnEpilogueKernel SsmConv4Kernel",
    "Small GEMM": "SmallGemmKernel",
    "HC": "HcMixEpilogueKernel HcCombineKernel HcPairDownKernel",
    "Attention": "AttentionKernel AttentionMergeKernel PrepareAttentionKernel RopeKernel",
    "Index and cache": "SelectMarkKernel SelectScoreKernel PoolBlocksKernel StoreRowsKernel",
    "Routing": "RouterTopKKernel MoeEpilogueKernel",
    "Embedding and PLE": "EmbedKernel PleInjectKernel PleGateKernel PleConvKernel HistoryShiftKernel RollingSnapshotKernel",
    "Activation and norm": "SigmoidMulKernel SiluScaleKernel RmsNormKernel",
    "Buffer kernels": "CopyKernel __amd_rocclr_copyBuffer __amd_rocclr_fillBufferAligned",
}
FAMILY = {k: group for group, names in STAGES.items() for k in names.split()}


def totals(event):
    """Require serial device intervals before using sums as part of elapsed time."""
    launches = event["submitted_kernels"]
    busy = sum(v["sum_ns"] for v in launches.values())
    check(all(v["calls"] > 0 and v["sum_ns"] > 0 for v in launches.values())
          and not event["submitted_kernels_outside_range"]
          and not event["timed_kernels_without_same_range_submission"]
          and busy == event["gpu_kernel_union_ns"] == event["submitted_kernel_union_ns"]
          and busy <= event["gpu_active_union_ns"] <= event["wall_ns"], "unmatched device time")
    return launches


def split(cycles, positions, events):
    """The provider wrapper skips four full batches before resuming the profiler."""
    check(len(cycles) == len(events) == 16 and positions in (8, 16), "profile sample")
    costs, calls = Counter(), Counter()
    rejects = []
    for row, event in zip(cycles, events, strict=True):
        target, complete, decode = [row["lie.c8." + key] for key in ("target", "complete", "decode")]
        totals(decode)
        check(event["users"] == event["completed"] == 8 and event["target_rows"] == positions
              and not event["replayed"], "different batch")
        counts = Counter()
        for symbol, record in totals(target).items():
            leaf = symbol.replace("(anonymous namespace)", "anon").split("<")[0].split("(")[0].split("::")[-1]
            check(leaf in FAMILY, "unknown kernel " + leaf)
            counts[leaf] += record["calls"]
            costs[FAMILY[leaf]] += record["sum_ns"]
            calls[FAMILY[leaf]] += record["calls"]
        check(counts["Q2DownRowsKernel"] == 48 * (positions // 8) and counts["GdnKernel"] == 36,
              "target partition drift")
        restored = Counter()
        for name, record in totals(complete).items():
            if "::RestoreGdnStateKernel(" in name:
                restored["layers"] += record["calls"]
            else:
                check(name == "__amd_rocclr_copyBuffer", "unexpected completion kernel")
                restored["copies"] += record["calls"]
        n = event["rejected"]
        check(0 <= n <= positions - 8 and event["accepted"] + n == positions - 8
              and restored["layers"] == n * 36 and restored["copies"] == n * 37
              and complete["hip_sync_calls"] == 8 + n, "rejection mismatch")
        rejects.append(n)
        costs["Target copy outside kernels"] += target["gpu_active_union_ns"] - target["gpu_kernel_union_ns"]
        costs["Target gaps"] += target["wall_ns"] - target["gpu_active_union_ns"]
        costs["Completion kernels"] += complete["gpu_kernel_union_ns"]
        costs["Completion balance"] += complete["wall_ns"] - complete["gpu_kernel_union_ns"]
        rest = decode["wall_ns"] - target["wall_ns"] - complete["wall_ns"]
        check(rest >= 0, "overlapping phases")
        costs["Draft and remaining work"] += rest
    wall = sum(x["lie.c8.decode"]["wall_ns"] for x in cycles)
    check(wall == sum(costs.values()), "unaccounted time")
    return dict(calls=16, emitted=positions*16-sum(rejects), rejected=rejects,
                positions=positions*16, wall_ns=wall, costs_ns=dict(costs), target_launches=dict(calls))


def ledger(events):
    """Only price an eight-user target against batched eight-user AR."""
    for x in events:
        check(0 <= x["accepted"] <= x["offered"] <= 8 and x["rejected"] >= 0
              and x["users"] == x["completed"] == 8 and x["target_calls"] == 1 and
              x["target_rows"] == 8+x["offered"] == 8+x["accepted"]+x["rejected"]
              and x["kept"] == x["accepted"] and not x["replayed"], "invalid group")
        check(x["select"]+x["restore"]+x["keep"] <= x["complete"]
              and x["heads"]+x["body_ns"] <= x["rounds"]
              and x["complete"]+x["catchup_ns"]+x["rounds"]+x["target_ns"] <= x["elapsed"],
              "invalid nested timer")
    return phase_cost.partition(events)


def report(base):
    scope = base / "g01-unified-halo-c8-mtp-phase-20261212-r1"
    host = base / "g01-unified-c8-phase-split-20261212-r1"
    plan, receipt, comparison = sealed(scope, PROFILE, PREVIOUS)
    profile = read(scope/"remote/profile-attribution.json")
    counts = phase_cost.report(host, widths=True)
    reference = read(host/"plan.json")
    check(profile["diagnostic"] and not profile["throughput_valid"] and profile["plan_sha256"] == PROFILE
          and plan["tokens_sha256"] == reference["tokens_sha256"] == sha(scope/"remote/tokens.json")
          and plan["model_assets"]["qwen_q2"] == reference["model_assets"]["qwen_q2"]
          and plan["reference_ids"] == reference["references"]["q2"]["output"]
          and comparison["identical_archived_outputs"], "different profile inputs")
    all_groups, sampled = {}, {}
    for mode, width in (("ar", 8), ("mtp", 16)):
        arm = mode+"-auto"
        path = scope/("remote/"+arm+".stderr")
        witness = re.findall(r"LIE_QWEN_"+mode.upper()+r"_BATCH_WITNESS sessions=8 target_rows=(\d+)", path.read_text())
        name = "q2-"+mode+"-a"
        events = phase_cost.parse((host/("remote/"+name+".stderr")).read_text().splitlines())
        full = [x for x in events if x["users"] == 8]
        check(ledger(full) == counts["batches"][name]["8"]
              and list(map(int, witness)) == [x["target_rows"] for x in full], "batch sequence")
        calls = full[4:20]
        sampled[mode] = split(profile["profile"][arm]["cycles"], width, calls)
        check(sampled[mode]["emitted"] == ledger(calls)["emitted"], "different emitted counts")
        all_groups[mode] = {str(n): ledger([x for x in full if x["target_rows"] == n])
                            for n in sorted(set(int(x) for x in witness))}
    ar = all_groups["ar"]["8"]
    for group in all_groups["mtp"].values():
        group["delta_per_emitted"] = phase_cost.per_token(ar, group)
        # Exact numerator relative to AR elapsed time per token. No subtraction of nested restores.
        group["gap_ns_per_call"] = (group["elapsed_ns"]-ar["elapsed_ns"]*group["emitted"]/ar["emitted"])/group["calls"]
    return dict(diagnostic=True, throughput_valid=False, profile=receipt,
                profile_source=plan["assets"]["candidate"]["identity"]["build_id"],
                host={k: v for k,v in counts.items() if k not in ("batches", "per_emitted_token")},
                tokens_sha256=plan["tokens_sha256"], device_sample=sampled, host_by_positions=all_groups)


def rows(data):
    a, b = [data["device_sample"][mode] for mode in ("ar", "mtp")]
    for stage in (*STAGES, "Target copy outside kernels", "Target gaps", "Completion kernels",
                  "Completion balance", "Draft and remaining work", "All decode"):
        def cost(arm):
            return (arm["wall_ns"] if stage == "All decode" else arm["costs_ns"][stage])
        av, bv = [cost(arm)/arm["emitted"]/1e6 for arm in (a, b)]
        yield (f"| {stage} | {cost(a)/16e6:.3f} | {cost(b)/16e6:.3f} | "
               f"{av:.3f} | {bv:.3f} | {bv-av:+.3f} |")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.base)
    if args.check_table:
        text = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(text.count(row) == 1, "wrong or missing row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
