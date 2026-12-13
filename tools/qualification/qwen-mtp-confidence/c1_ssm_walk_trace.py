# SPDX-License-Identifier: MIT
"""Device witnesses for the four Q2 prefill blocks. No throughput estimates."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil

import c1_long_quad as attention
import c1_ssm as ssm
from report import check, sha


def blocks(rows, count):
    """The first decode embedding closes each measured prefill region."""
    markers = [(i, ssm.geometry(r)[0]) for i, r in enumerate(rows) if ssm.name(r) == "EmbedKernel"]
    check([width for _, width in markers] == [2048*256, 256]*count, "missing or extra embedding")
    for (begin, _), (end, _) in zip(markers[::2], markers[1::2], strict=True):
        region = rows[begin:end+1]
        check(len({(r["Agent_Id"], r["Queue_Id"], r["Stream_Id"]) for r in region}) == 1
              and all(int(a["Dispatch_Id"]) < int(b["Dispatch_Id"]) and ssm.duration(a) > 0
                      and int(a["End_Timestamp"]) <= int(b["Start_Timestamp"])
                      for a, b in zip(region, region[1:])), "ambiguous prefill interval")
        yield region[:-1], int(rows[end]["Start_Timestamp"]) - int(rows[begin]["Start_Timestamp"])


def signature(rows):
    launches = [(r["Kernel_Name"], ssm.geometry(r)) for r in rows]
    return sha256(json.dumps(launches, separators=(",", ":")).encode()).hexdigest()


def costs(rows, span):
    grouped = defaultdict(list)
    for r in rows:
        grouped[ssm.name(r)].append(ssm.duration(r))
    stages = {}
    for family, times in grouped.items():
        check(min(times) > 0, "invalid device duration")
        stages[family] = dict(calls=len(times), ns=sum(times), p95_ns=sorted(times)[ceil(.95*len(times))-1])
    busy = sum(x["ns"] for x in stages.values())
    check(0 < busy <= span and sum(x["calls"] for x in stages.values()) == len(rows), "time conservation")
    return dict(device_ns=busy, span_ns=span, gaps_ns=span-busy, by_symbol=stages)


def verify_route(rows, label, joint, index):
    names = [ssm.name(r) for r in rows]
    scatter = sum(s.startswith("AttentionScalarHeadQuadScatter") for s in names)
    vector = names.count(ssm.VECTOR)
    packed = joint and index == 0
    check((scatter, vector, names.count("HcMixDeferredSsmPanelKernel")) ==
          ((12, 34, 34) if packed else (0, 0, 0)), "first-block choices")
    if index == 0:
        mode = label.split("-")[1]
        target = attention.LEAVES[mode][1] if joint else attention.TRIPLE[mode]
        width = 1536 if joint else 2048
        check(names.count(target) == 12 and
              all(ssm.geometry(r) == (width, 2048, 1, 256, 1, 1)
                  for r in rows if ssm.name(r) == target), "wrong initial attention")
        ssm.chains(rows, label, packed)
    return dict(quad=scatter, panel=vector, launches=len(rows))


def reconcile(rows, route, witness, *, counts_templates=False):
    # The sealed review counted only "Kernel(" and missed "Kernel<...>(".
    # Reproduce that exact field and account for every missing dispatch.
    prefix = "::" + ssm.VECTOR
    literal = sum(prefix + "(" in r["Kernel_Name"] for r in rows)
    templated = sum(prefix + "<" in r["Kernel_Name"] for r in rows)
    expected = route if counts_templates else dict(route, panel=literal)
    check(expected == witness and literal + templated == route["panel"],
          "independent trace disagreement")
    return dict(literal=literal, templated=templated)


def profile(path, label, arm, witness, initial, *, counts_templates=False):
    check(sha(path) == witness["sha256"], "wrong trace")
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    records = []
    for i, (region, span) in enumerate(blocks(rows, 4)):
        route = verify_route(region, label, arm == "joint", i)
        counts = reconcile(region, route, witness["blocks"][i], counts_templates=counts_templates)
        records.append(dict(**route, **costs(region, span), signature=signature(region),
                            panel_symbols=counts))
    with initial.open(newline="") as stream:
        first = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    (ref, _), = blocks(first, 1)
    check(signature(ref) == records[0]["signature"], "initial launch sequence differs from standalone")
    return records


def contrast(a, b):
    """Use the profiled single stream alone to account for every nanosecond."""
    changed = {}
    for key in sorted(set(a["by_symbol"]) | set(b["by_symbol"])):
        change = b["by_symbol"].get(key, {}).get("ns", 0) - a["by_symbol"].get(key, {}).get("ns", 0)
        changed[key] = change
    gaps = b["gaps_ns"]-a["gaps_ns"]
    span = b["span_ns"]-a["span_ns"]
    check(sum(changed.values()) + gaps == span, "unreconciled span")
    return dict(span_delta_ns=span, gap_delta_ns=gaps, symbol_delta_ns=changed,
                same_launches=a["signature"] == b["signature"])


def stage_rows(data):
    for label, item in data["results"].items():
        for arm, profiles in item["traces"].items():
            for i, r in enumerate(profiles):
                for name, stage in sorted(r["by_symbol"].items()):
                    n = stage["calls"]
                    yield [label, arm, 2048*(i+1), name, n, n/2048, stage["ns"],
                           stage["ns"]/n, stage["p95_ns"], 100*stage["ns"]/r["span_ns"],
                           100*r["device_ns"]/r["span_ns"], r["gaps_ns"]]


def write_stages(data, stream):
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(["mode", "arm", "frontier", "family", "calls", "calls_per_token", "device_ns",
                "mean_ns", "p95_ns", "share_of_span_pct", "block_busy_pct", "block_gaps_ns"])
    w.writerows(stage_rows(data))
