#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterbalanced Q2 MTP controls for the staggered HTTP drift screen."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import release
from report import check, read, sha
import serving_metrics as http
import serving_images

RUN = "g01-q2-mtp-staggered-pairs-20261216-r1"
PLAN = "8581477a4f036aa756add46056d965f860518c69c3c50f383ba3bf5fcc25e38c"
ORDERS = {"cold-exclusive": "ABBA", "fair": "BAAB"}
ARMS = {"A": "prior", "B": "server"}
TG = "aggregate_decode_tps"


def protocol(evidence, plan, parent, historical):
    root = evidence/RUN
    remote = root/"remote"
    base = evidence/http.RUN/"remote"
    check(plan["label"] == RUN and plan["parent_plan"] == http.PLAN and plan["orders"] == ORDERS
          and not plan["rehearsal"] and not plan["future_grant"], "wrong pair plan")
    check(sha(root/"window.py") == plan["runner_sha256"] and
          sha(root/"offline-review.json") == sha(remote/"review.stdout") and
          (remote/"review.py").read_text() ==
          (base/"review.py").read_text().replace("len(results) == 12", "len(results) == 8"),
          "review or keeper drift")
    for key in ("model_assets", "tokens_sha256", "leases", "lease_policy", "cpu_limit_mc", "ports"):
        check(plan[key] == historical[key] == parent[key], "protocol change "+key)
    check(sha(remote/"serve-staggered.py") == sha(base/"serve-staggered.py") ==
          historical["assets"]["driver"]["sha256"], "HTTP driver drift")
    work = plan["work"]
    check(len(work) == 10, "expected two preflights and eight starts")
    for i, (arm, key) in enumerate(ARMS.items()):
        asset = plan["assets"][key]
        retained = (historical if arm == "A" else parent)["assets"]["server"]
        check(retained == dict(asset, path=retained["path"]) and
              plan["sealed_servers"][Path(asset["path"]).name] == retained["path"] and
              work[i] == dict(parent["work"][0], name="preflight-"+key,
                              argv=[asset["path"], "--build-info"]) and
              read(remote/f"preflight-{key}.stdout") == retained["identity"], "unexpected build "+arm)
    index = 2
    for policy, order in ORDERS.items():
        name = "metric-q2-mtp-"+policy
        source, = [s for s in parent["work"] if s["name"] == name]
        server_argv = read(base/f"{name}.argv.json")
        for i, arm in enumerate(order):
            step = work[index]
            run = f"metric-{arm}{i}-mtp-{policy}"
            server = plan["assets"][ARMS[arm]]["path"]
            argv = json.loads(json.dumps(source["argv"]).replace(http.RUN, RUN))
            argv[2] = server
            argv[-1] = str(Path(argv[-1]).with_name(run))
            check(step == dict(source, name=run, argv=argv) and
                  read(remote/f"{run}.argv.json") == [server, *server_argv[1:]], "server or driver drift")
            index += 1


def direction(changes):
    sides = {m["relation"] for m in changes}
    return "above" if sides == {"above"} else "below" if sides == {"below"} else "unresolved"


def paired(starts, order):
    """Match adjacent starts. Each row has three post-warmup observations."""
    check(len(starts) == len(order) == 4 and order in ORDERS.values(), "incomplete pair")
    result = []
    for i in (0, 2):
        ab = {arm: starts[j] for j, arm in enumerate(order[i:i+2], i)}
        result.append(http.compare(ab["A"], ab["B"]))
    signs = {key: direction([row[key] for row in result]) for key in result[0]}
    return dict(pairs=result, direction=signs, order=order,
                median_pair_change_pct={key:median(row[key]["delta_pct"] for row in result)
                                        for key in result[0]})


def split_prefill(rows, duration):
    """Only these retained server calls have disjoint prepared time intervals."""
    check([r["case"] for r in rows] == http.CLIENTS and all(
        r["timings"]["prefill_scope"] == "prepared_phase_elapsed" for r in rows), "request ordering")
    values = [round(r["timings"]["prefill_ms"] * 1e6) for r in rows]
    check(min(values) > 0 and sum(values) == duration, "prepared clock overlap or gap")
    return values


def preparation(trial):
    """Reconcile the reader without counting overlapped preparation as a separate phase."""
    initial, final = [trial[t]["preparation"] for t in ("initial", "final")]
    keys = ("submitted", "bound", "consumed", "discarded", "io_failures", "prepared_bytes",
            "consumed_bytes", "discarded_bytes", "read_calls", "read_bytes", "cache_hits", "observed_wait_ns")
    for snap in (initial, final):
        check(snap["io_outstanding"] == snap["tickets"] == 0, "unfinished preparation")
        # A newly started server has no reader sample before its first warmup.
        if snap is initial and not snap["available"]:
            check(trial["warmup"] and trial["repetition"] == 0 and not snap["timing_valid"]
                  and all(snap[k] == 0 for k in keys), "invalid reader baseline")
            continue
        check(snap["available"] and snap["timing_valid"] and
              "overlaps_compute" in snap["wait_scope"], "invalid preparation timer")
    delta = {key: final[key]-initial[key] for key in keys}
    check(delta["submitted"] == delta["bound"] == delta["consumed"] == 14 and
          delta["prepared_bytes"] == delta["consumed_bytes"] == 42127360 and
          delta["discarded"] == delta["discarded_bytes"] == delta["io_failures"] == 0 and
          delta["read_bytes"] == 320 * delta["read_calls"] > 0 and
          delta["observed_wait_ns"] > 0 and delta["cache_hits"] >= 0, "preparation accounting")
    return delta


def report(evidence):
    control = http.report(evidence)
    check(not control["changed_visible"], "unmatched reference answers")
    parent = read(evidence/http.RUN/"plan.json")
    archive = evidence/http.controls.ARCHIVE/http.controls.METRICS
    old = read(archive/"plan.json")
    plan, review, window = release(evidence/RUN, PLAN, control["window"])
    protocol(evidence, plan, parent, old)
    folder = evidence/RUN/"remote"
    strong = read(folder/"strong-closure.json")
    scans = strong["scans"]
    check(len(scans) == 2 and all(not any(s["groups"].values()) and not s["kfd"] and
          not s["owned_pids"] and not s["listening_ports"] for s in scans), "retirement scans")
    check(review["measurements_per_arm"] == 3 and review["warmups_per_arm"] == 1
          and len(review["results"]) == 8, "wrong sample count")
    result = {}
    total = 0
    for policy, order in ORDERS.items():
        starts = []
        reference = read(archive/f"metric-q2-mtp-{policy}.result.json")["trials"]
        for step in plan["work"][2:]:
            if step["argv"][-2] != policy:
                continue
            cell = http.cell(folder, step, review["results"][step["name"]], strong)
            for trial, raw in zip(reference, cell["raw"], strict=True):
                expected = [http.client(r, "mtp") for r in trial["completed"]]
                check(raw["visible_sha256"] == expected, "visible answer changed")
                total += len(expected)
                counts = raw["counts"]
                check(counts["mtp_accepted_tokens"] == 334 and counts["decode_batches"] == 51 and
                      counts["decode_batch_rows"] == 335 and counts["decode_single_calls"] == 3,
                      "changed target work")
            trial_data = read(folder/(step["name"]+".result.json"))["trials"]
            cell["preparation"] = [preparation(t) for t in trial_data]
            cell["prepared"] = [split_prefill(t["completed"], s["prefill"]["duration_ns"])
                                for t, s in zip(trial_data, cell["samples"], strict=True)]
            starts.append(cell)
        result[policy] = dict(**paired(starts, order), starts=[
            dict(**http.summarize(s), request_prefill_ns=s["prepared"], preparation=s["preparation"])
            for s in starts])
    check(total == 256, "missing client streams")
    images = serving_images.inspect(folder/"server-dec10", folder/"server-normal")
    return dict(window=window, before=control["before"], now=control["now"], images=images,
                parent_plan=http.PLAN, driver_sha256=control["driver_sha256"],
                observed=total, refusals=total//8, warmup_index=0, pp_tokens=4114, tg_tokens=672,
                client_order=http.CLIENTS,
                results=result)


def rows(data):
    for policy in ORDERS:
        for i, pair in enumerate(data["results"][policy]["pairs"]):
            fields = [policy, ORDERS[policy][2*i:2*i+2]]
            for key in http.RATES:
                m = pair[key]
                fields.append(f"{m['before']:.2f} / {m['now']:.2f}")
                if key == TG:
                    fields.extend([f"{m['delta_pct']:+.3f}%", m["relation"]])
            yield fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    lines = ["| " + " | ".join(row) + " |" for row in rows(data)]
    if args.check_table:
        document = args.check_table.read_text().splitlines()
        for line in lines:
            check(document.count(line) == 1, "stale or duplicate pair "+line)
    print("\n".join(lines) if args.table else json.dumps(data, sort_keys=True, allow_nan=False, indent=1))
