#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the released AR/MTP phase comparison on one shared Halo build."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from c1_ar_native import common_dense, validated_jobs
from c1_attention import release
from c1_hc_start import read_frontier
from c8_serial_compare import state_delta
from report import check, read, sha

PLAN = "4447df92fe7c06d03e1aca308037ede548305c461f52d137d464734033c13b35"
BUILD = "9bc2180344123fa5627826de7489669671972280"
RUN = "g01-qwen-prompt-only-device-20261218-r1"
ORDERS = {"q2": ("ar", "mtp", "mtp", "ar"), "q4": ("mtp", "ar", "ar", "mtp")}


def ledger(plan, mode, count):
    """Preserve full entry identity, comparing dispatch counts per prompt."""
    core = common_dense(plan, mode == "mtp", jobs=count)
    check(all(e["dispatch_count"] % count == 0 for e in core), "incomplete prompt work")
    drafts = [e for e in plan["entries"] if e["phase"] == "decode" and e["name"] == "mtp.hidden"]
    check(len(drafts) == int(mode == "mtp") and
          all(e["dispatch_count"] > 0 and int(e["observed_route_mask"], 16) for e in drafts),
          "missing or unexpected decode predictor")
    return [dict(e, dispatch_count=e["dispatch_count"] // count) for e in core]


def probe(lines, mode):
    """A positive decode observation is necessary to disambiguate a disconnected probe."""
    keys = [x for x in lines if x.startswith("G01_KEY ")]
    check(keys == ["G01_KEY prefetch 1 1"] * 12, "wrong attention key route")
    boundaries = [i for i, x in enumerate(lines) if x.startswith("G01_HC ")]
    check(len(boundaries) == 1, "ambiguous prompt end")
    end, = boundaries
    panels, drafts = [], []
    for i, line in enumerate(lines):
        if line.startswith("G01_DRAFT "):
            _, active, rows, width = line.split()
            check(i > end and active == "0" and min(int(rows), int(width)) > 0,
                  "predictor inside prefill")
            drafts.append([active, rows, width])
        if line.startswith("G01_PANEL "):
            _, fn, split, ok = line.split()
            check(i < end and ok == "1" and split in ("0", "1"), "failed or late panel")
            panels.append([fn, split, ok])
    check(bool(drafts) == (mode == "mtp"), "missing or unexpected draft calls")
    return dict(panels=panels, keys=keys, drafts=drafts)


def frontier(lines, model, mode, expected):
    value = read_frontier(lines, 128 if mode == "ar" else 135)
    calls = value.pop("calls")
    check(calls == ([0, 46, 46] if model == "q2" else [0, 0, 0]), "HC route")
    check(value == expected, "archived state or logits changed")
    return state_parts(lines, value["logits"])


def state_parts(lines, logits):
    """Match typed state by role across decoders with different predictor sections."""
    parts = {}
    for row in lines:
        if row.startswith("G01_PART "):
            _, _, role, layer, *shape, digest = row.split()
            key = int(role), int(layer)
            check(key not in parts, "duplicate state")
            parts[key] = (tuple(map(int, shape)), digest)
    check(parts[2, 0][1] == logits, "logits differ from saved frontier")
    return parts


def report(evidence):
    root = evidence / RUN
    remote = root / "remote"
    plan, review, record = release(root, PLAN)
    check(sha(root / "proof.json") == plan["build_receipt_sha256"]
          and sha(root / "probe.c") == read(root / "proof.json")["sha256"]["probe"]
          and sha(root / "window.py") == plan["runner_sha256"], "changed build or probe")
    check(read(root / "proof.json")["source"] == BUILD, "source")
    tokens = read(remote / "tokens.json")
    result = dict(window=record, build=BUILD)
    order = [w["name"] for w in plan["work"]]
    check(order == ["preflight-bench"] +
          [f"probe-{m}-{s}-auto-p" for m in ORDERS for s in ("ar", "mtp")] +
          [f"timing-{m}-{s}-auto-{i}" for m in ORDERS
           for i, s in enumerate(ORDERS[m], 1)], "process order")
    for model in ORDERS:
        tables, states, routes = [], {}, {}
        series = {"ar": [], "mtp": []}
        for name in order[1:]:
            kind, target, mode, _, _ = name.split("-")
            if target != model:
                continue
            capture = kind == "probe"
            key = f"{model}-{mode}"
            lines = (remote / (name + ".stderr")).read_text().splitlines()
            events = list(map(json.loads, (remote / (name + ".jsonl")).read_bytes().splitlines()))
            check(events[0]["build_id"] == BUILD and events[0]["rope_scaling"] == "native", "build or RoPE")
            jobs = validated_jobs(events, mode, tokens, plan["archived_outputs"][model],
                                  plan["expected_counts"][key], warmups=int(not capture), repetitions=1)
            check(all(j["prefill_scope"] == "prepared_phase_elapsed" for j in jobs), "timer")
            counters, = [e["kernel_plan"] for e in events if e["event"] == "kernel_dispatch"]
            tables.append(ledger(counters, mode, len(jobs)))
            if capture:
                routes[mode] = probe(lines, mode)
                check(routes[mode] == review["routes"][key], "probe disagreement")
                states[mode] = frontier(lines, model, mode, plan["expected_frontiers"][key])
                continue
            check(not any(x.startswith("G01_") for x in lines), "timed probe")
            pairs = [[j["prefill_ns"], j["decode_ns"]] for j in jobs]
            check(pairs == review["runs"][name]["ns"] and min(map(min, pairs)) > 0, "time mismatch")
            pp, tg = pairs[1]
            series[mode].append(dict(pp=2048e9/pp, tg=128e9/tg))
        check(all(t == tables[0] for t in tables), "dense prefill routes changed")
        check(routes["ar"]["panels"] == routes["mtp"]["panels"], "different panel paths")
        common = state_delta(states["ar"], states["mtp"], prompt_tokens=2048)
        result[model] = dict(common=common, panels=dict(Counter(r[0] for r in routes["ar"]["panels"])),
                             decode_hidden={m: len(r["drafts"]) for m, r in routes.items()},
                             samples=series, medians={m: {k: median(r[k] for r in series[m])
                                                        for k in ("pp", "tg")} for m in series})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
