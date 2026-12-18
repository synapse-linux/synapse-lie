#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the private AR prefill leaf crossover. Keep slow launches in order."""
import json
from pathlib import Path
from statistics import median
import sys

from c1_attention import closed_inventory
from report import check, read, sha

PLAN = "e6454c9b38e9670635d8f2cf29e93b18b596b0af771d8589918c88edb35483ee"
WITNESS = {"base": "12 0 0", "trial": "0 12 0", "native": "0 0 12"}
ORDER = ("base-a", "trial-a", "trial-b", "base-b", "native-b", "native-c",
         "trial-c", "base-c", "base-d", "trial-d")


def screen(base, trial):
    """Apply the prespecified gates to adjacent pairs, never to sorted rates."""
    check(len(base) == len(trial) == 4, "incomplete crossover")
    delta = {phase: [100 * (y[phase] / x[phase] - 1) for x, y in zip(base, trial)]
             for phase in ("pp", "tg")}
    halves = [median(delta["pp"][i:i+2]) for i in (0, 2)]
    wins = sum(d > 0 for d in delta["pp"])
    passed = (min(halves) > 0 and wins >= 3 and median(delta["tg"]) >= -0.5
              and min(delta["tg"]) >= -1)
    return dict(paired_pct=delta, pp_half_medians_pct=halves, pp_wins=wins,
                tg_median_pct=median(delta["tg"]), passed=passed)


def early_reads(samples, ready_size, duration_ns):
    """Bound process reads after observed readiness, before PP could have ended.

    The first poll before readiness gives an early bound on PP start. The
    status reader samples /proc/io before file size, so start counting at
    the poll *after* observing core_ready. This excludes the crossover poll.
    """
    check(all(a[7] <= b[6] and a[1] <= b[1] and a[2] <= b[2]
              for a, b in zip(samples, samples[1:])), "non-monotonic telemetry")
    i = next((i for i, row in enumerate(samples) if row[1] >= ready_size), 0)
    check(i > 0, "missing readiness boundary")
    safe = [s for s in samples[i+1:] if s[7] < samples[i-1][6] + duration_ns]
    if len(safe) < 2:
        return None
    return safe[-1][2] - safe[0][2]


def sample(remote, key, arm, result, tokens):
    lines = (remote / (key + ".jsonl")).read_bytes().splitlines(keepends=True)
    records = [json.loads(s) for s in lines]
    check([r["event"] for r in records] == ["identity", "core_ready", "input", "job",
          "sample", "walk_point", "kernel_dispatch", "complete"], key)
    job, point = records[3], records[5]
    check(not records[0]["synthetic"] and records[2]["physical_ids"] == tokens
          and records[-1]["exit_code"] == 0 and job["finish"] == "length"
          and job["prefill_calls"] == 1 and len(job["output_ids"]) == 128
          and job["output_ids"] == result["output_ids"]
          and job["live_cached_tokens"] == job["ssd_cached_tokens"] == point["replayed_tokens"] == 0, key)
    for phase in ("prefill_ns", "decode_ns"):
        check(0 < point[phase] == job["checkpoint_" + phase] == result[phase], phase)
    counts = [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
    check(counts == result["counts"] and (counts[0] > 0 if arm == "native"
          else counts == [0, 0, 128]), "unexpected predictor behavior")
    marks = [s for s in (remote / (key + ".stderr")).read_text().splitlines()
             if s.startswith("G01_SCATTER")]
    check(marks == ["G01_SCATTER " + WITNESS[arm]] and result["witness"] == WITNESS[arm], key)
    telemetry = read(remote / (key + "-exit.json"))["io_samples"]
    return dict(pp=2048e9 / point["prefill_ns"], tg=128e9 / point["decode_ns"],
                prefill_ns=point["prefill_ns"], decode_ns=point["decode_ns"],
                early_read_bytes=early_reads(telemetry, len(lines[0]+lines[1]), point["prefill_ns"]))


def report(root):
    plan, error, record = closed_inventory(root, PLAN)
    remote = root / "remote"
    check(error is None and read(remote / "review-exit.json")["actual_exit_code"] == 0,
          "failed review")
    proof = read(root / "proof.json")
    check(proof["wrapper"] == sha(Path(__file__).with_suffix(".c"))
          and proof["binary_sha256"] == plan["assets"]["bench"]["sha256"], "wrapper or binary")
    review = read(remote / "review.stdout")["runs"]
    tokens = read(remote / "tokens.json")
    check(len(tokens) == 2048 and len(review) == 20, "wrong sample count")
    models, order = {}, ["preflight-bench"]
    for model in ("q4", "q2"):
        groups = {arm: [] for arm in WITNESS}
        outputs, counts = [], {}
        for label in ORDER:
            arm, pair = label.split("-")
            mode = "mtp" if arm == "native" else "ar"
            name = f"timing-{model}-{mode}-{label}"
            order.append(name)
            row = review[name]
            outputs.append(row["output_ids"])
            check(counts.setdefault(mode, row["counts"]) == row["counts"], "counter drift")
            groups[arm].append(dict(pair=pair, **sample(remote, name, arm, row, tokens)))
        check(all(ids == outputs[0] for ids in outputs), "within-model token divergence")
        models[model] = dict(samples=groups, counts=counts,
            historical_ids=outputs[0] == plan["archived_outputs"][model],
            historical_counts=all(c == plan["expected_counts"][model+"-"+m] for m, c in counts.items()),
            medians={arm: {k: median(r[k] for r in rows) for k in ("pp", "tg")}
                     for arm, rows in groups.items()},
            screen=screen(groups["base"], groups["trial"]))
    check([s["name"] for s in plan["work"]] == order, "execution order")
    return dict(window=record, relink=proof, input_sha256=plan["tokens_sha256"], models=models,
                criterion=plan["qualification"]["criterion"], host_calls=WITNESS, order=ORDER)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
