#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Price a split Q2 draft projection and isolate wide target HC work in the same profiles."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import c8_decode_work as work
from analyze import check, FULL, PREFIX, SUBSET
from c8_dispatch import chain

TABLE = SUBSET - PREFIX
Q8_ROW_BYTES = 2560 // 32 * 34
VECTOR = "mul_mat_vec_q8"
PACK = "quantize_q8_1"
GATHER = "GatherDraftLogitsKernel"
MASK = "MaskDraftLogitsKernel"
ARGMAX = "ArgmaxPartialKernel"


def identity(row, width, grid):
    symbol = f"void lie::qwen_hip::vector::{VECTOR}<{width}, false, 1, false, false, false, 1, false>("
    check(row["Kernel_Name"].startswith(symbol) and int(row["Grid_Size_X"]) == grid
          and int(row["Workgroup_Size_X"]) == 32 and int(row["Scratch_Size"]) == 0
          and all(int(row[k]) == 1 for k in ("Grid_Size_Y", "Grid_Size_Z",
                                             "Workgroup_Size_Y", "Workgroup_Size_Z")),
          "unexpected Q8 head specialization")


def check_symbols(rows, expected, wide=None):
    pending = dict(expected)
    hc = dict(wide or {})
    check(pending.keys().isdisjoint(hc), "overlapping draft and target")
    for row in rows:
        key = int(row["Dispatch_Id"])
        if key in expected:
            check(key in pending, "duplicate projection")
            identity(row, *pending.pop(key))
        if wide and key in wide:
            check(key in hc, "duplicate HC projection")
            columns, grouped, grid_y = hc.pop(key)
            suffix = f"SmallGemmKernel<(lie::qwen_hip::small::WeightType)1, {columns}u, {grouped}>("
            check(suffix in row["Kernel_Name"] and int(row["Grid_Size_X"]) == 10240*32
                  and int(row["Grid_Size_Y"]) == grid_y and int(row["Workgroup_Size_X"]) == 128
                  and int(row["Scratch_Size"]) == 0
                  and all(int(row[k]) == 1 for k in ("Grid_Size_Z", "Workgroup_Size_Y",
                                                     "Workgroup_Size_Z")), "wrong HC projection")
    check(not pending and not hc, "missing projection")


def wide_target(block, width, expected, ns):
    """Only complete groups of eight can reach the packed HC up path."""
    groups, tail = divmod(width, 8)
    indices = [i for i, row in enumerate(block)
               if row[1] == "SmallGemmKernel" and row[2] == 10240*32]
    stride = 2 if tail else 1
    check(8 < width <= 16 and len(indices) == 97*stride, "incomplete wide HC")
    for i in indices[::stride]:
        path = ["SiluScaleKernel"] + ["SmallGemmKernel"]*stride + ["HcMixEpilogueKernel"]
        rows = block[i-1:i+stride+1]
        check([r[1] for r in rows] == path and len({r[5] for r in rows}) == 1,
              "unexpected HC stream or producer")
        expected[block[i][0]] = (8, "true", groups)
        if tail:
            check(block[i+1][2] == 10240*32, "wrong HC tail")
            expected[block[i+1][0]] = (tail, "false", 1)
        # Keep the identities but exclude the entire producer-to-consumer
        # interval from timing if even one adjacent timestamp overlaps.
        conflict = sum(max(0, a[4]+a[3]-b[4]) for a, b in zip(rows, rows[1:]))
        if conflict:
            ns["hc_excluded_overlap"].append(conflict)
            continue
        times = chain(block, i-1, path)
        ns["hc_two_groups" if groups == 2 else "hc_one_group"].append(times[1])
        if tail:
            ns["hc_generic_tail"].append(times[2])


def head(block, part, expected, ns):
    """Match only the draft head. The target also launches full vocabulary projections."""
    width, small = part["decisions"], part["gathered"]
    subset = part["head"] == "subset"
    grids = [PREFIX*32, TABLE*32] if subset else [FULL*32]
    picks = [i for i, row in enumerate(block) if row[1] == VECTOR and row[2] in grids]
    check([block[i][2] for i in picks] == grids, "wrong vocabulary shape")
    for i in picks:
        key = block[i][0]
        check(key not in expected, "repeated dispatch")
        expected[key] = (width, block[i][2])
    if subset:
        check(width == 1 and not small, "no scalar table reference")
        _, _, pack, table, mask, _ = chain(block, picks[0]-1, [PACK, VECTOR, PACK, VECTOR, MASK, ARGMAX])
        check(block[picks[1]+1][2] == TABLE, "invalid mask extent")
        ns["scalar_table_pack"].append(pack)
        ns["scalar_table_projection"].append(table)
        ns["scalar_table_mask"].append(mask)
        return
    _, projection, *rest = chain(block, picks[0]-1, [PACK, VECTOR] + [GATHER]*small + [ARGMAX])
    check(0 <= small < width <= 8 and
          all(block[picks[0]+1+j][2] == TABLE for j in range(small)), "invalid gather")
    ns["mixed" if small else "full_only"].append(projection)
    ns["gather"].extend(rest[:-1])
    ns[f"width_{width}"].append(projection)


def costs(mixed, ns):
    """Logical payload and an optimistic timing scenario, without a bandwidth assumption."""
    groups = sum(mixed.values())
    users = sum(width*n for (width, _), n in mixed.items())
    small = sum(s*n for (_, s), n in mixed.items())
    check(groups == len(ns["mixed"]) > 0 and small == len(ns["gather"]) > 0
          and all(0 < s < width <= 8 for width, s in mixed), "unmatched mixed rows")
    observed = sum(ns["mixed"]) + sum(ns["gather"])
    # The current Q8 kernel shares a weight row across all columns. Prefix
    # and suffix partition the same rows, even with one full user left.
    table = small * (median(ns["scalar_table_projection"]) + median(ns["scalar_table_mask"]))
    # Sensitivity only. Assume constant cost per vocabulary row at each
    # observed width. Apply medians to both sides of the comparison.
    by_width = {w: median(ns[f"width_{w}"]) for w in range(1, 9) if ns.get(f"width_{w}")}
    check(all(w in by_width and w-s in by_width for w, s in mixed), "missing width control")
    saving = sum(count * (by_width[w] - by_width[w-s]) for (w, s), count in mixed.items())
    saving = round(saving * (FULL - PREFIX) / FULL)
    needed = table - sum(ns["gather"])
    return dict(groups=groups, users=users, small_users=small,
                histogram={f"{n}/{s}": count for (n, s), count in sorted(mixed.items())},
                logical_bytes=dict(shared_weight_rows=groups * FULL * Q8_ROW_BYTES,
                                   extra_prefix_if_repeated=groups * PREFIX * Q8_ROW_BYTES,
                                   extra_table_weights=small * TABLE * Q8_ROW_BYTES,
                                   avoided_logit_writes=small * (FULL - SUBSET) * 4,
                                   staged_small_prefix_read_write=small * PREFIX * 8),
                scenario_ns=dict(current_projection_and_gather=observed,
                                 table_and_mask_at_scalar_medians=table,
                                 remaining_for_prefix_and_suffix=observed-table,
                                 required_projection_saving=needed,
                                 width_scaled_suffix_saving=saving,
                                 split_minus_current_at_medians=needed-saving,
                                 additional_pack_if_not_reused=small * median(ns["scalar_table_pack"])))


def inspect(path, rows, result):
    expected, ns, mixed = {}, defaultdict(list), Counter()
    wide = {}
    starts = [i for i, r in enumerate(rows) if r[1] == "EmbedKernel"] + [len(rows)]
    for start, end in zip(starts, starts[1:]):
        if rows[start][2] == 2048*256:
            continue
        block = rows[start:end]
        if not any(r[1] == work.DRAFT for r in block):
            width = rows[start][2] // 256
            if width > 8:
                wide_target(block, width, wide, ns)
            continue
        part = work.segment(block)
        head(block, part, expected, ns)
        if part["head"] == "mixed":
            mixed[part["decisions"], part["gathered"]] += 1
    with path.open(newline="") as stream:
        check_symbols(csv.DictReader(stream), expected, wide)
    check(len(ns["hc_two_groups"]) + len(ns["hc_one_group"])
          + len(ns.get("hc_excluded_overlap", [])) == 86*97
          and len(ns["hc_one_group"]) == len(ns["hc_generic_tail"])
          and len(wide) == (76+2*10)*97, "unreconciled HC targets")
    check(sum(ns["mixed"]) + sum(ns["full_only"]) == result["ns"]["Draft full head"]
          and len(ns["scalar_table_projection"]) == result["heads"]["subset"] == 3
          and len(ns["mixed"]) == result["heads"]["mixed"] == 90
          and len(ns["full_only"]) == result["heads"]["full"] == 5
          and len(ns["gather"]) == result["counts"]["gathered"] == 460, "unreconciled head")
    model = costs(mixed, ns)
    check(model["logical_bytes"]["avoided_logit_writes"] == result["excess_logits"]*4,
          "logit count mismatch")
    excluded = ns.pop("hc_excluded_overlap", [])
    return dict(**model, hc_excluded_chains=len(excluded), hc_overlap_ns=sum(excluded),
                kernels_ns={k: dict(n=len(v), total=sum(v), median=median(v))
                                     for k, v in ns.items()})


def differences(ar, mtp):
    delta = {k: mtp["ns"].get(k, 0) - ar["ns"].get(k, 0)
             for k in set(ar["ns"]) | set(mtp["ns"])}
    for trial in (ar, mtp):
        check(sum(trial["ns"].values()) == trial["counts"]["kernel_ns"], "kernel sum mismatch")
    return delta


def report(evidence):
    heads = {}

    def inspect_trace(key, path, rows, result):
        if key != "AR":
            heads[key] = inspect(path, rows, result)

    ledger = work.report(evidence, inspect_trace)
    for key in ("Off", "Both"):
        check(heads[key]["histogram"] == heads["MTP"]["histogram"], "mixed population changed")
    results = ledger["results"]
    check(results["MTP"]["build"] == results["AR"]["build"], "unmatched build")
    return dict(profiling_only=True, corpus=ledger["corpus"], q8_row_bytes=Q8_ROW_BYTES,
                traces={k: v["trace_sha256"] for k, v in results.items()}, heads=heads,
                mtp_minus_ar_kernel_ns=differences(results["AR"], results["MTP"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), indent=2, sort_keys=True))
