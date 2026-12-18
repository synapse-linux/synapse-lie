#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Separate dispatch dimensions from timings in the six retained PP2048 traces."""
import json
from pathlib import Path
import sys

import c1_expert_costs as costs
from c1_ssm import name, duration, geometry
from c1_ssm_walk_trace import signature
from report import check

# Order within one layer. The two Q4 down specializations share a base name.
SLOTS = {
    "q2": (("gate_up128", 1280), ("gate_up64", 2560), ("pack", 655360), ("down48", 5120)),
    "q4": (("gate_up_mixed", 2560), ("down128", 5120), ("down64", 5120)),
}


def shapes(rows, model, total_ns):
    """The parent checks every chain against the adjacent setup calls."""
    chain = costs.UP[model] + costs.PACK[model] + costs.DOWN[model]
    work = [r for r in rows if name(r) in chain]
    check(tuple(map(name, work)) == chain * 48, "incomplete expert groups")
    slots = {}
    grids = {}
    for i, (key, width) in enumerate(SLOTS[model]):
        group = work[i::len(chain)]
        y = []
        resources = set()
        for row in group:
            x, count, *rest = geometry(row)
            check(x == width and count > 0 and rest == [1, 256, 1, 1], "unexpected grid")
            check(key != "pack" or count == 1, "wrong pack rows")
            resources.add((row["Kernel_Name"], int(row["LDS_Block_Size"]),
                           int(row["VGPR_Count"]), int(row["Scratch_Size"])))
            y.append(count)
        check(len(resources) == 1, "variant changed between layers")
        symbol, lds, vgpr, scratch = resources.pop()
        if model == "q4" and key.startswith("down"):
            check(f"WeightType)39, {key[4:]}, true, 32>" in symbol, "wrong Q4 down width")
        grids[key] = y
        slots[key] = dict(x=width, y_sum=sum(y), y_min=min(y), y_max=max(y),
                          workgroups=width//256 * sum(y), lds=lds, vgpr=vgpr, scratch=scratch,
                          ns=sum(map(duration, group)))
    if model == "q4":
        check(all(a == b+c for a, b, c in zip(grids["gate_up_mixed"], grids["down128"],
                                               grids["down64"], strict=True)), "mixed tile mismatch")
    check(sum(v["ns"] for v in slots.values()) == total_ns, "expert time mismatch")
    return dict(order_sha256=signature(work), slots=slots)


def compare(cases, mode):
    a, b = [cases[f"{m}-{mode}"] for m in ("q2", "q4")]
    delta = {key: a["ns"][key] - b["ns"][key] for key in ("gate_up", "packing", "down")}
    check(sum(delta.values()) == a["expert_ns"] - b["expert_ns"], "wrong Q2-Q4 direction")
    return dict(component_delta_ns=delta, expert_delta_ns=sum(delta.values()),
                remaining_delta_ns=a["span_ns"] - b["span_ns"] - sum(delta.values()))


def report(evidence):
    source = costs.report(evidence, shapes=shapes)
    reference, results = {}, {}
    for family, data in source["series"].items():
        cases = {}
        for arm, case in data["cases"].items():
            model = arm.split("-")[0]
            record = case["launches"]
            layout = {key: {k: v for k, v in slot.items() if k != "ns"}
                      for key, slot in record["slots"].items()}
            route = dict(order_sha256=record["order_sha256"], layout=layout)
            check(reference.setdefault(model, route) == route, "routed launch or resource drift")
            cases[arm] = dict(trace_sha256=case["sha256"],
                              ns={k: v["ns"] for k, v in record["slots"].items()})
        results[family] = dict(source=data["source"], window=data["window"], cases=cases)
    return dict(tokens_sha256=source["tokens_sha256"], layouts=reference, series=results,
                q2_minus_q4={mode: compare(source["series"]["scatter"]["cases"], mode)
                             for mode in ("ar", "mtp")})


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
