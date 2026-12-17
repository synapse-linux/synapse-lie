#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Disjoint device costs for the first 2K, independent of all throughput samples."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile

import c1_ar_native
import c1_gdn_auto
import c1_scatter
from c1_attention import release
from c1_ssm import name
from c1_ssm_walk_trace import blocks, costs
from report import check, read, sha
from serving_images import inventory

SETUP = ("RoutedPadBoundsKernel", "RoutedScatterKernel")
UP = {"q2": ("RoutedIq2FeatureWideKernel", "RoutedIq2FixedBoundsKernel"),
      "q4": ("RoutedPairDsHalfWaveKernel",)}
PACK = {"q2": ("PackQ2ScaledWaveRowsKernel",), "q4": ()}
DOWN = {"q2": ("RoutedQ2HalfStorageKernel",), "q4": ("RoutedDownPadAliasKernel",) * 2}
SCATTER = {"ar": "AttentionScalarHeadQuadScatterAr", "mtp": "AttentionScalarHeadQuadScatter"}


def account(names, stats, model, mode):
    """Pin 48 complete chains. Account separately for setup and the other families."""
    chain = SETUP + UP[model] + PACK[model] + DOWN[model]
    starts = [i for i, leaf in enumerate(names) if leaf == SETUP[0]]
    check(len(starts) == 48 and all(tuple(names[i:i+len(chain)]) == chain for i in starts),
          "missing or reordered expert chain")
    leaves = stats["by_symbol"]
    routed = {k: v["calls"] for k, v in leaves.items() if k.startswith(("Routed", "PackQ2"))}
    check(routed == Counter(chain * 48), "unexpected expert dispatch")
    check([k for k in names if k.startswith("AttentionScalarHeadQuad")] == [SCATTER[mode]] * 12,
          "unexpected first-block attention")
    hc = tuple(k for k in leaves if k.startswith(("Hc", "Q4DimensionOwner")))
    expected = ("Q4DimensionOwnerNextInject" if model == "q4" else
                "HcMoeHalfResidualResume" if mode == "ar" else "HcMoeHalfIssueFenceKernel")
    check(sum(leaves[k]["calls"] for k in hc) == 290 and leaves.get(expected, {}).get("calls") == 46,
          "unexpected hyperconnection path")
    groups = dict(setup=SETUP, gate_up=UP[model], packing=PACK[model], down=DOWN[model],
                  attention=(SCATTER[mode],), hyperconnection=hc)
    assigned = set()
    ns = {}
    for key, group in groups.items():
        check(assigned.isdisjoint(group), "overlapping groups")
        # A Q4 down symbol occurs twice in the chain. Its total already includes both.
        ns[key] = sum(leaves[k]["ns"] for k in set(group) if k in leaves)
        assigned.update(group)
    ns["other"] = sum(row["ns"] for k, row in leaves.items() if k not in assigned)
    ns["gaps"] = stats["gaps_ns"]
    check(sum(ns.values()) == stats["span_ns"] and min(ns.values()) >= 0, "time accounting")
    return dict(ns=ns, span_ns=stats["span_ns"], chain=list(chain),
                expert_ns=sum(ns[k] for k in ("gate_up", "packing", "down")),
                calls=len(names), symbols={k: v for k, v in leaves.items() if k in assigned})


def trace(root, plan, model, mode, arm, *, shapes=None):
    key = f"trace-{model}-{mode}-{arm}"
    events = list(map(json.loads, (root / (key+".jsonl")).read_bytes().splitlines()))
    identity = events[0]
    required = dict(suite="corpus-walk-core", users=1, mode=mode, output_limit=1,
                    context_capacity=4096, rope_scaling="native", prefill_chunk=2048,
                    cache_policy="off", repetitions=1, warmups=0, synthetic=False,
                    build_id=plan["assets"]["bench"]["identity"]["build_id"])
    check(all(identity[k] == v for k, v in required.items()) and events[-1]["exit_code"] == 0,
          "wrong trace context")
    tokens = read(root / "tokens.json")
    job, = [e for e in events if e["event"] == "job"]
    check(len(tokens) == 2048 and [r["physical_ids"] for r in events if r["event"] == "input"] == [tokens]
          and job["prefill_tokens"] == 2048 and job["cached_tokens"] == 0
          and job["output_ids"] == plan["archived_outputs"][model][:1], "trace drift")
    step, = [s for s in plan["work"] if s["name"] == key]
    check(not step["env"], "nondefault trace")
    path = root / (key + "_kernel_trace.csv")
    with path.open(newline="") as stream:
        raw = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    (rows, span), = blocks(raw, 1)
    result = account([name(r) for r in rows], costs(rows, span), model, mode)
    if shapes:
        result["launches"] = shapes(rows, model, result["expert_ns"])
    return dict(result, sha256=sha(path))


def report(evidence, *, shapes=None):
    native = evidence / "g01-ar-key-native-20261217-r1"
    original, _, current = release(native, c1_ar_native.PLAN)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        _, target = inventory(native/"remote/bench", Path(tmp)/"native")
        check(any("PackQ2ScaledWaveRowsKernel" in k for k in target)
              and not any("PackQ2ScaledWaveMaxKernel" in k for k in target),
              "unexpected native wave-max configuration")
        for label, scope, digest, models, arm in (
                ("scatter", "g01-unified-c1-scatter-native-20261212-r1", c1_scatter.PLAN,
                 ("q2", "q4"), "default"),
                ("gdn", c1_gdn_auto.SCOPE, c1_gdn_auto.PLAN, ("q2",), "panel")):
            root = evidence / scope
            plan, _, record = release(root, digest)
            check(all(plan[k] == original[k] for k in ("model_assets", "tokens_sha256")),
                  "different weights or input")
            remote = root / "remote"
            _, image = inventory(remote/"bench", Path(tmp)/label)
            common = image.keys() & target.keys()
            check(all(image[k] == target[k] for k in common), "shared kernel bytes changed")
            experts = {k for k in image if "Routed" in k or "PackQ2Scaled" in k}
            check(len(experts) == 67 and experts <= common, "different routed kernel inventory")
            cases = {f"{m}-{v}": trace(remote, plan, m, v, arm, shapes=shapes)
                     for m in models for v in ("ar", "mtp")}
            results[label] = dict(window=record, source=plan["assets"]["bench"]["identity"]["build_id"],
                                  matching_names=len(common), reference_names=len(image),
                                  matching_routed_and_pack=len(experts), cases=cases)
    return dict(native=current, native_names=len(target), tokens_sha256=original["tokens_sha256"],
                series=results)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
