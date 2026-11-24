# SPDX-License-Identifier: MIT
"""Compare supported detector periods on all original requests, including retries."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, ROOT, SUFFIX, read, require, sha


def cohort(exposure, detector, periods):
    folder = EVIDENCE / exposure["scope"]
    stage = folder / folder.name
    closure = stage / "strong-closure.json"
    require(sha(closure) == exposure["strong_sha256"], "original collection")
    inventory = read(closure)["artifact_hashes"]

    def checked(path):
        require(sha(path) == inventory[str(path.relative_to(stage))], path.name)
        return read(path)

    plan = checked(stage / "plan.json")
    q = stage / "q2"
    tasks = {}
    max_burst = {}
    for job in plan["evaluation"]["jobs"]:
        task = job["task"]
        snapshots = [checked(q / f"{task}-{side}.json") for side in ("before", "after")]
        lo, hi = (s["completions"]["last"]["job_id"] for s in snapshots)
        width = snapshots[0]["backend"]["max_decode_output_tokens"]
        require(width > 0 and all(s["backend"]["mtp"] and s["backend"]["max_decode_output_tokens"] == width
                                  for s in snapshots), "recorded speculative decode geometry")
        max_burst[task] = width
        for number in range(lo + 1, hi + 1):
            require(number not in tasks, "overlapping task intervals")
            tasks[number] = task

    records = []
    stream = bytearray()
    for path in sorted((q / "request-witness").glob("*.0.witness.json")):
        w = checked(path)
        job = w["job_id"]
        if job not in tasks:
            continue
        output = path.with_name(path.name.replace("witness.json", "output.json"))
        ids = checked(output)
        require(w["physical_ids_complete"] and w["retired"] and len(ids) == w["output_tokens"],
                "physical request")
        stream.extend(struct.pack("=II", len(ids), w["reasoning_tokens"]))
        stream.extend(struct.pack(f"={len(ids)}i", *ids))
        records.append((job, w["finish"], w["reasoning_tokens"], len(ids), w["output_token_limit"], output))
    require(len(records) == len(tasks) == exposure["requests"] and
            {record[0] for record in records} == set(tasks), "original request coverage")
    episodes = {}
    for period in periods:
        episodes[period] = []
        lines = subprocess.check_output([detector, str(period)], input=stream, timeout=180).splitlines()
        for line in lines:
            row, start, alert, cycle, reason = map(int, line.split())
            job, finish, reasoning, generated, limit, output = records[row]
            ids = checked(output)
            require(0 <= start < alert <= len(ids) and 0 < cycle <= period and
                    alert-start >= max(128, 4*cycle) and
                    ids[start:alert-cycle] == ids[start+cycle:alert], "original exact token cycle")
            latest = alert + max_burst[tasks[job]] - 1
            stable = (bool(reason) and latest < reasoning and latest + len(SUFFIX) < limit and
                      all(ids[i] == ids[i-cycle] for i in range(alert, latest)))
            episodes[period].append(dict(task=tasks[job], job=job, start=start, alert=alert,
                                         period=cycle, reasoning=bool(reason), original_finish=finish,
                                         original_reasoning_tokens=reasoning, original_generated=generated,
                                         reasoning_cycle_persists_through_next_max_burst=stable,
                                         remaining_at_latest_boundary=limit-latest if stable else None))
    baseline = periods[0]
    result = dict(scope=folder.name, strong_sha256=sha(closure), requests=len(records),
                observed_max_burst_sizes=sorted(set(max_burst.values())),
                physical_tokens=sum(v[3] for v in records))
    result[f"episodes_at_{baseline}"] = episodes[baseline]
    for base, candidate in zip(periods, periods[1:]):
        prior, wider = episodes[base], episodes[candidate]
        result[f"episodes_at_{candidate}"] = len(wider)
        result[f"added_at_{candidate}"] = [r for r in wider if r not in prior]
        result[f"lost_at_{candidate}"] = [r for r in prior if r not in wider]
    if len(periods) > 2:
        cutoffs = {r["job"]: r["first_forced_offset"] for r in exposure["affected"]}
        result["length_exhausted_requests"] = len(cutoffs)
        result["exhausted_requests_with_eligible_earlier_cycle"] = {
            str(p): sorted({r["job"] for r in episodes[p] if r["job"] in cutoffs and
                            r["reasoning_cycle_persists_through_next_max_burst"] and
                            r["alert"] + max_burst[tasks[r["job"]]] - 1 < cutoffs[r["job"]]})
            for p in periods}
    return result


def audit(periods):
    require(len(periods) >= 2 and periods == sorted(set(periods)) and
            0 < periods[0] < periods[-1] <= 2048, "increasing detector periods")
    reference = REPORTS / "mini-answer-reserve-exposure-2026-11-21.json"
    sources = [ROOT / "tools/qualification/mini-loop-period.c", ROOT / "src/token_loop.c"]
    with TemporaryDirectory() as tmp:
        detector = Path(tmp) / "detect"
        subprocess.run(["cc", "-std=c17", "-Wall", "-Wextra", "-Werror", "-O2", "-I" + str(ROOT/"include"),
                        *sources, "-o", detector], check=True)
        # A distinct 300-token cycle lies between the two configured limits.
        ids = list(range(300)) * 4
        stream = struct.pack("=II", len(ids), len(ids)) + struct.pack(f"={len(ids)}i", *ids)
        require(not subprocess.check_output([detector, "256"], input=stream), "short-period control")
        require(subprocess.check_output([detector, "512"], input=stream).split() ==
                [b"0", b"0", b"1200", b"300", b"1"], "long-period control")
        rows = [cohort(r, detector, periods) for r in read(reference)["scopes"]]
    return dict(detector_sources={p.name: sha(p) for p in sources}, original_scores_added=0, scopes=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--periods", nargs="+", type=int, default=[256, 512])
    args = cli.parse_args()
    print(json.dumps(audit(args.periods), indent=2))
