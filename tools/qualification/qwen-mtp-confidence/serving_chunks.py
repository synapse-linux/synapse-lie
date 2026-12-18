#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Partition prepared time for two successive cold prompts without timing the observer."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import release
from report import check, read, sha
import serving_metrics as http
import serving_pairs as pairs

RUN = "g01-q2-mtp-staggered-chunks-20261216-r1"
PLAN = "3aaa0e0cc5b77029e336f93c751ddb73dfb305d408948e68c20e1e1f6f05f999"
SIZES = (512, 512, 512, 380)


def partition(samples, expected):
    """Sampled counters identify completed calls. The pass criterion uses server time only."""
    check(len(samples) == 9 and len(expected) == 2, "missing snapshot")
    result = []
    for i, (start, end) in enumerate(zip(samples, samples[1:])):
        size = SIZES[i % 4]
        check(end["time"] > start["time"] and end["context"] == i % 4 * 512 and
              end["tokens"] == size and end["cached"] == 0, "chunk order")
        row = {}
        for key in ("pp", "executor"):
            a, b = start[key], end[key]
            scope = "prepared_phase_union" if key == "pp" else "completed_executor_calls"
            check(a["scope"] == b["scope"] == scope and a["valid"] and b["valid"] and
                  a["failed_calls"] == b["failed_calls"] == 0 and b["calls"] == a["calls"] + 1 and
                  b["tokens"] == a["tokens"] + size and b["duration_ns"] > a["duration_ns"],
                  "inconsistent "+key+" counter")
            row[key] = b["duration_ns"] - a["duration_ns"]
        # lie_throughput_record_many opens the next interval on the first
        # completion *after* the previous interval reached one second.
        a, b = start["pp"], end["pp"]
        for field, part in (("chunk_ns", row["pp"]), ("chunk_calls", 1), ("chunk_tokens", size)):
            carry = a[field] if a["chunk_ns"] < 10**9 else 0
            check(b[field] == carry + part, "wrong rate window rollover")
        check(row["pp"] >= row["executor"], "executor outside preparation")
        row["other"] = row["pp"] - row["executor"]
        result.append(row)
    for i in (0, 4):
        check(sum(c["pp"] for c in result[i:i+4]) == expected[i//4], "prompt sum mismatch")
        check(len({s["job"] for s in samples[i+1:i+5]}) == 1, "interleaved prompts")
        # A decode is permitted just after the fourth chunk. The snapshot after
        # that chunk can be on either side of the resume, so use interior calls.
        interior = samples[i+1:i+4]
        check(len({s["tg"]["calls"] for s in interior}) == 1, "decode inside cold span")
    check(samples[1]["job"] < samples[5]["job"], "reversed cold prompts")
    left, right = samples[3]["tg"], samples[5]["tg"]
    check(right["calls"] == left["calls"] + 1 and right["duration_ns"] > left["duration_ns"]
          and right["tokens"] - left["tokens"] == 14,
          "decode did not resume once")
    return dict(prepared_ns=expected, chunks=result, resume_ns=right["duration_ns"]-left["duration_ns"],
                resume_tokens=right["tokens"]-left["tokens"])


def last_window(trial, request_ns):
    """The short rate window in the original sample can represent more than one call."""
    pp = trial["final"]["throughput"]["prefill"]
    calls = pp["chunk_calls"]
    check(pp["valid"] and pp["scope"] == "prepared_phase_union" and
          calls in (1, 2)
          and pp["chunk_tokens"] == sum(SIZES[-calls:])
          and 0 < pp["chunk_ns"] < request_ns, "ambiguous last window")
    return calls, pp["chunk_ns"]


def report(evidence):
    parent = pairs.report(evidence)
    base = evidence/pairs.RUN
    orig = read(base/"plan.json")
    root = evidence/RUN
    plan, review, window = release(root, PLAN, parent["window"])
    path = root/"remote"
    strong = read(path/"strong-closure.json")
    check(plan["parent_plan"] == pairs.PLAN and plan["orders"] == {"cold-exclusive": "ABBA"} and
          len(plan["work"]) == 6 and len(review["results"]) == 4 and
          sha(root/"window.py") == plan["runner_sha256"] and
          sha(root/"offline-review.json") == sha(path/"review.stdout"), "diagnostic scope")
    for key in ("model_assets", "sealed_servers", "tokens_sha256", "leases", "lease_policy", "cpu_limit_mc"):
        check(plan[key] == orig[key], "changed workload "+key)
    for k in ("prior", "server"):
        check(plan["assets"][k]["sha256"] == orig["assets"][k]["sha256"], "changed server")
    check(len(strong["scans"]) == 2 and all(not any(s["groups"].values()) and not s["kfd"] and
          not s["owned_pids"] and not s["listening_ports"] for s in strong["scans"]), "unfinished retirement")
    results = []
    for step, prior in zip(plan["work"], orig["work"][:6], strict=True):
        check(step == json.loads(json.dumps(prior).replace(pairs.RUN, RUN)), "different workload")
        name = step["name"]
        if name.startswith("preflight-"):
            continue
        def argv(folder):
            return read(folder/(name+".argv.json"))
        check(argv(path) == [s.replace(pairs.RUN, RUN) for s in argv(base/"remote")]+["--diagnostics"],
              "server flag drift")
        cell = http.cell(path, step, review["results"][name], strong)
        source = read(base/"remote"/(name+".result.json"))["trials"]
        trials = read(path/(name+".result.json"))["trials"]
        rows = []
        for raw, trial, old in zip(cell["raw"], trials, source, strict=True):
            check(raw["visible_sha256"] == [http.client(r, "mtp") for r in old["completed"]] and
                  raw["counts"]["mtp_accepted_tokens"] == 334, "changed workload output")
            pairs.preparation(trial)
            costs = [round(r["timings"]["prefill_ms"]*1e6) for r in trial["completed"][6:]]
            split = partition(trial["samples"], costs)
            n, elapsed = last_window(trial, costs[1])
            check(elapsed == sum(c["pp"] for c in split["chunks"][-n:]), "tail mismatch")
            prior_b = round(old["completed"][7]["timings"]["prefill_ms"]*1e6)
            count, window_ns = last_window(old, prior_b)
            check(old["warmup"] or count == 1, "original late tail is not isolated")
            rows.append(dict(**split, old_prompt_ns=prior_b, old_window_calls=count, old_window_ns=window_ns))
        results.append(dict(name=name, peak_cpu_mc=cell["peak_cpu_mc"], trials=rows))
    return dict(window=window, parent_plan=pairs.PLAN, order="ABBA", observed=128,
                excess_refused=16, sizes=SIZES, warmup_index=0, starts=results)


def rows(report):
    for i, label in enumerate(("cold-A", "cold-B")):
        for j, size in enumerate(SIZES):
            index = 4*i+j
            fields = [label, str(j+1), str(size)]
            for a, b in ((0, 1), (3, 2)):
                for key in ("pp", "executor", "other"):
                    x, y = [[s["chunks"][index][key] for s in report["starts"][k]["trials"][1:]]
                            for k in (a, b)]
                    disjoint = max(x) < min(y) or max(y) < min(x)
                    units = 1e3 if key == "other" else 1e6
                    fields.append(f"{(median(y)-median(x))/units:+.3f}" + ("†" if disjoint else ""))
            yield "| " + " | ".join(fields) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        check(all(lines.count(line) == 1 for line in rows(data)), "stale per-call diagnostics")
    print("\n".join(rows(data)) if args.table else json.dumps(data, sort_keys=True, indent=2))
