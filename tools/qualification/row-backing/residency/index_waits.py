#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile both full-capacity layouts with their instrumented original-file reads."""
from argparse import ArgumentParser
import json
from pathlib import Path

import replay as survey
import c1_index_walk as source
import c1_index_storage as storage
from c1_attention import release
from report import check, read, sha

RUN = "g01-q4-index-storage-observe-20261216-r1"
PLAN = "8a2ec12f0dfb53611f9abdb847e96b5bf479ec1969812048399e87b7d40e171e"
BUILDS = {"prior": survey.BUILD, "bench": "g01-q4-index-storage-observe-build-20261216-r1"}
ARMS = {"control": "prior", "current": "bench"}


def protocol(plan, parent):
    orders = {m: order[:4] for m, order in source.previous.ORDERS.items()}
    for key in ("archived_outputs", "expected_counts", "tokens_sha256", "isa_receipt_sha256",
                "model_assets", "expected_session_bytes", "cpu_limit_mc", "time_limit_s",
                "minimum_available_memory_bytes", "leases", "lease_policy"):
        check(plan[key] == parent[key], "changed "+key)
    check(plan["qualification"] == survey.GATE and plan["orders"] == orders and
          plan["label"] == RUN and plan["source_plan"] == source.PLAN and
          not plan["rehearsal"] and not plan["future_grant"], "diagnostic scope")
    steps = [s for s in parent["work"] if not s["name"].endswith(("-c", "-d"))]
    expected = json.loads(json.dumps(steps).replace(source.RUN, RUN))
    check(plan["work"] == expected and len(steps) == 10, "unmatched command or order")
    return [s["name"] for s in steps[2:]]


def builds(evidence, plan, parent, images):
    builds = {}
    root = evidence/RUN
    for asset, path in BUILDS.items():
        folder = evidence/path
        proof = read(folder/"proof.json")
        actual = plan["assets"][asset]
        original = parent["assets"][asset]
        check(sha(folder/"proof.json") == plan["build_receipt_sha256"][asset] and
              sha(root/"remote"/asset) == proof["observed"] == actual["sha256"] and
              actual["identity"] == proof["identity"] == original["identity"] ==
              read(root/"remote"/f"preflight-{asset}.stdout") and
              proof["production"] == original["sha256"] and
              all(sha(survey.HERE/k) == value for k, value in proof["clocks"].items()),
              "changed observer "+asset)
        builds[asset] = proof
    for key in ("trial_sha256", "inputs", "wrappers", "clocks"):
        check(builds["prior"][key] == builds["bench"][key], "mismatched observers")
    check(source.compare_images(root/"remote/prior", root/"remote/bench") == images,
          "different GPU comparison")
    return {k: {field: b[field] for field in ("observed", "production", "image")}
            for k, b in builds.items()}


def contrasts(runs):
    """Match by repetition for the layout effect, by layout for repeat noise."""
    result = {}
    for mode in ("ar", "mtp"):
        pairs = [(s, f"control-{s}", f"current-{s}") for s in "ab"]
        pairs.extend((arm, f"{arm}-a", f"{arm}-b") for arm in ARMS)
        for tag, left, right in pairs:
            xs, ys = (runs[f"{mode}-{key}"] for key in (left, right))
            check(len(xs) == len(ys) == 4, "incomplete pair")
            result[f"{mode} {tag}"] = [survey.compare(x, y) for x, y in zip(xs, ys, strict=True)]
    return result


def report(evidence):
    original = source.report(evidence)
    root = evidence/RUN
    remote = root/"remote"
    plan, sealed, window = release(root, PLAN, original["window"])
    parent = read(evidence/source.RUN/"plan.json")
    keys = protocol(plan, parent)
    check(sha(root/"window.py") == plan["runner_sha256"] and
          sha(root/"submit.py") == plan["submit_sha256"] and
          sha(root/"offline-review.json") == sha(remote/"review.stdout") and
          sealed["exact"] and set(keys) == set(sealed["runs"]) == set(sealed["reservations"]),
          "incomplete or changed diagnostic")
    binaries = builds(evidence, plan, parent, original["images"])
    tokens = read(remote/"tokens.json")
    runs, pressure = {}, {}
    for key in keys:
        _, _, mode, arm, _ = key.split("-")
        name = key.removeprefix("timing-q4-")
        lines = (remote/(key+".stderr")).read_text().splitlines()
        check(source.bindings(lines) == original["modes"][mode]["bindings"], "different backing or panel")
        check(storage.admitted(lines, mode, arm == "current") == sealed["reservations"][key] ==
              original["reservations"][mode][arm], "wrong physical layout")
        runs[name] = survey.instrumented(remote, key, plan, tokens, sealed["runs"][key], ARMS[arm])
        pressure[name] = source.previous.ref.pressure(read(remote/(key+"-exit.json")))
    for rows in zip(*runs.values(), strict=True):
        check(len({(p["pp"]["pages"], p["pp"]["signature"]) for p in rows}) == 1, "different pages")
    peak = max(r["peak_cpu_mc"] for r in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "thermal limit")
    return dict(window=window, original_plan=source.PLAN, gate=survey.GATE, builds=binaries,
                tokens_sha256=plan["tokens_sha256"], output_ids_checked=len(runs)*4*128,
                peak_cpu_mc=peak, command_pressure=pressure, runs=runs, pairs=contrasts(runs))


def table(data):
    for line in survey.deltas(data):
        yield line.replace("| ", "| Index ", 1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print("\n".join(table(data)) if args.table else json.dumps(data, indent=2))
