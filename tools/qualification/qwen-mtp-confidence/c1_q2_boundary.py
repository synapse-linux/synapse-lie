#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the first two Q2 MTP increments beyond 8K against their AR and MTP controls."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

from c1_ar_native import between
from c1_attention import release
from c1_factored_walk import ARCHIVE, PINS, read_archive, restore
from c1_hc_quality import device_payload
from c1_hc_start import read_frontier
from c1_release import verify_point
from c8_retained import id_hash
from report import check, read, sha

RUN = "g01-q2-walk-boundary-20261218-r1"
PLAN = "371a28ca258b8b82898356632b4cf62c18a80aaa8229559433caf1fd75e35c03"
BASE = "e689239b56a31c5f43b6f5bf61a9a59102edc1eb"
HIP = "e92bff668054477b69df1f1a2d6283c71a7d3a208d9ac616f993243e4d539946"
CONTROL = ("ar", "auto", "both", "both", "auto", "both", "auto", "auto", "both", "ar")
PROBES = ("ar", "auto", "panel", "hc", "both")
FRONTIERS = tuple(range(2048, 12289, 2048))
COUNTS = ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")


def compare(samples, phase):
    """Match adjacent A/B pairs in acquisition order. Keep both order effects."""
    check(phase in ("pp", "tg") and len(samples) == 8 and
          all(isfinite(x) and x > 0 for x in samples), "invalid rates")
    pairs = [dict(zip(CONTROL[i+1:i+3], samples[i:i+2], strict=True)) for i in range(0, 8, 2)]
    base = [pair["auto"] for pair in pairs]
    trial = [pair["both"] for pair in pairs]
    changes = [100 * (b/a - 1) for a, b in zip(base, trial, strict=True)]
    spread = 100 * (max(base) - min(base)) / median(base)
    gain = 100 * (median(trial) / median(base) - 1)
    ab, ba = median((changes[0], changes[3])), median(changes[1:3])
    if phase == "pp":
        passed = sum(c > 0 for c in changes) >= 3 and min(ab, ba) > 0 and gain > spread
    else:
        passed = min(changes) >= -2 and median(changes) >= -1
    return dict(auto=base, both=trial, paired_pct=changes, median_delta_pct=gain,
                control_range_pct=spread, ab_pct=ab, ba_pct=ba, passed=passed)


def submissions(lines, arm, *, frontiers=FRONTIERS, capture_from=8192):
    """Report actual host submissions. A probe cannot supply throughput."""
    check(arm in PROBES, "unexpected arm")
    calls, state = [], []
    positions = [i for i, line in enumerate(lines) if line.startswith("G01_CHUNK ")]
    check(len(positions) == len(frontiers) and not any(l.startswith("G01_STATE") for l in lines),
          "incomplete dispatch trace")
    for idx, (size, begin) in enumerate(zip(frontiers, positions, strict=True)):
        end = positions[idx+1] if idx+1 < len(positions) else len(lines)
        n, status, panel, regular, produced, resumed = map(int, lines[begin].split()[1:])
        check((size, 0) == (n, status) and produced == resumed and
              min(panel, regular, produced) >= 0, "prompt order or unpaired HC")
        calls.append([panel, regular, produced, resumed])
        if size >= capture_from:
            part = read_frontier(lines[begin:end], 128 if arm == "ar" else 135)
            check(part["calls"] == calls[-1][1:], "observer disagreement")
            state.append(part)
        else:
            check(not any(l.startswith(("G01_HC ", "G01_PART ")) for l in lines[begin:end]),
                  "unexpected capture")
    return dict(calls=calls, state=state)


def compare_probes(probes):
    """Compare within MTP first. An AR checkpoint has no predictor sections."""
    check(set(probes) == set(PROBES), "incomplete factorial controls")
    result = []
    for i, n in enumerate(FRONTIERS[-3:]):
        control = probes["auto"]["state"][i]
        same_state, same_logits, selected = {}, {}, {}
        for arm, probe in probes.items():
            state = probe["state"][i]
            if arm != "ar":
                same_state[arm] = state["state_sha256"] == control["state_sha256"]
            same_logits[arm] = state["logits"] == control["logits"]
            panels = n == 8192 or arm in ("ar", "panel", "both")
            hc = n == 8192 or arm in ("ar", "hc", "both")
            expected = [36 if panels else 0] + ([0, 46, 46] if hc else [46, 0, 0])
            selected[arm] = probe["calls"][i+3] == expected
        result.append(dict(frontier=n, same_mtp_state=same_state, same_logits=same_logits,
                           expected_calls=selected))
    return result


def historical(archive, tokens, plan, *, frontiers=FRONTIERS):
    files = read_archive(archive)
    for name, (_, pin) in PINS.items():
        check(sha256(files[name]).hexdigest() == pin, "historical asset drift")
    original = json.loads(files["tokens.json"])
    check(tokens == original[:frontiers[-1]] and len(tokens) == frontiers[-1], "wrong historical prefix")
    result = {}
    corpus = json.dumps(original, separators=(",", ":")).encode()
    for mode in ("ar", "mtp"):
        name = "q2-" + mode + "-new-a.jsonl"
        sealed = json.loads(files["strong-closure.json"])["artifact_hashes"][name]
        rows = restore(files[name+".factored"], corpus, sealed)
        jobs = [r for r in rows if r["event"] == "job"][:len(frontiers)]
        for j, exp in zip(jobs, plan["expected"][mode], strict=True):
            raw = json.dumps(j["output_ids"], separators=(",", ":")).encode()
            check(exp == dict(ids=sha256(raw).hexdigest(), counts=[j[k] for k in COUNTS]),
                  "reference outputs differ from plan")
        result[mode] = jobs
    return result


def walk(path, mode, tokens, history, reviewed, *, revision=BASE, frontiers=FRONTIERS):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    identity, = [r for r in rows if r["event"] == "identity"]
    expected = dict(build_id=revision, suite="corpus-walk-core", measurement_contract="core-corpus-walk-v2",
                    mode=mode, ctx_start=2048, ctx_max=frontiers[-1], step_incr=2048, prefill_chunk=2048,
                    frontier_count=len(frontiers), context_capacity=262273, rope_scaling="yarn2", users=1,
                    output_limit=128, input_kind="physical-tokens", live_session_cache=False,
                    prefix_cache_bytes=0, cache_policy="off", temporary_checkpoint_policy="snapshot-auto",
                    diagnostics_enabled=False, eos_policy="ignore", warmups=0, repetitions=1)
    check(expected.items() <= identity.items() and rows[-1] == dict(event="complete", exit_code=0),
          "walk protocol")
    inp, jobs, points = ([r for r in rows if r["event"] == k] for k in ("input", "job", "walk_point"))
    exact, elapsed = [], []
    for i, (n, prompt, job, point, ref, obs) in enumerate(
            zip(frontiers, inp, jobs, points, history, reviewed["obs"], strict=True)):
        verify_point(point, job, i)
        check(prompt["physical_ids"] == tokens[:n] and job["ssd_cached_tokens"] == job["live_cached_tokens"] == 0
              and (job["checkpoint_capture_ns"] > 0) == (i + 1 < len(frontiers))
              and (job["checkpoint_restore_ns"] > 0) == (i > 0), "prefix or snapshot")
        clocks = dict(pp=2048e9/point["prefill_ns"], tg=128e9/point["decode_ns"])
        counts = [job[k] for k in COUNTS]
        check(obs == dict(**clocks, counts=counts, snapshot=point["snapshot_payload_bytes"]),
              "review clock mismatch")
        exact.append([ref["output_ids"] == job["output_ids"], counts == [ref[k] for k in COUNTS]])
        elapsed.append(clocks)
    check(reviewed["exact"] == exact, "review output mismatch")
    return elapsed, exact


def resources(remote, name, *, frontiers=FRONTIERS):
    """I/O includes startup and teardown. It cannot be charged entirely to PP."""
    status = read(remote/(name+"-exit.json"))
    end = status["final_io"]
    check(end and len(end) == 8 and end[1] == (remote/(name+".jsonl")).stat().st_size,
          "incomplete I/O sample")
    polls = status["io_samples"] + [end]
    check(all(p and len(p) == 8 and p[6] <= p[7] for p in polls) and
          all(a[7] <= b[6] and a[1] <= b[1] and a[2] <= b[2] for a, b in zip(polls, polls[1:])),
          "non-monotone poll history")
    # Walk inputs are published with the job. The previous walk point
    # (or initial readiness) is the publication preceding admission.
    position, prior, brackets = 0, None, []
    for line in (remote/(name+".jsonl")).read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        position += len(line)
        if row["event"] in ("core_ready", "walk_point"):
            prior = position
        if row["event"] == "job":
            check(prior is not None, "missing publication before turn")
            brackets.append(between(polls, prior, position, row))
            prior = None
    check(len(brackets) == len(frontiers), "missing I/O interval")
    return dict(model_before=status["resident_before"]["bytes"]["model"],
                io_by_increment=brackets,
                model_after=status["resident_after"]["bytes"]["model"],
                process_read_bytes=end[2], major_faults=end[3],
                peak_cpu_mc=status["peak_cpu_mc"], available_min=status["lowest_available_memory_bytes"],
                seconds=status["seconds"])


def paired_timings(samples, *, frontiers=FRONTIERS):
    check(len(samples) == len(CONTROL) and all(len(s) == len(frontiers) for s in samples),
          "missing walk or frontier")
    timings = []
    for i, size in enumerate(frontiers):
        row = dict(frontier=size)
        for key in ("pp", "tg"):
            values = [s[i][key] for s in samples]
            row[key] = dict(ar=[values[0], values[-1]], **compare(values[1:-1], key))
        timings.append(row)
    return timings


def report(evidence):
    scope = evidence / RUN
    remote = scope / "remote"
    plan, review, record = release(scope, PLAN)
    check(plan["orders"] == [" ".join(CONTROL), " ".join(PROBES)], "comparison order")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "relink evidence changed")
    for kind in ("bench", "probe"):
        proof = read(scope/(kind+"-compact.json"))
        check(sha256(device_payload(remote/kind, proof)).hexdigest() == HIP, "different device code")
    tokens = read(remote/"tokens.json")
    history = historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan)
    samples, probes, parity, costs = [], {}, {}, {}
    trials = review["trials"]
    for step in plan["work"][2:]:
        name = step["name"]
        kind, number, arm = name.split("-")
        expected = CONTROL if kind == "bench" else PROBES
        check(expected[int(number)-1] == arm and step["argv"][0] == plan["assets"][kind]["path"]
              and step["argv"][4] == plan["model_assets"]["qwen_q2"]["path"]
              and step["env"]["G01_Q2_12K_HC"] == str(int(arm in ("hc", "both")))
              and step["env"]["G01_Q2_12K_PANEL"] == str(int(arm in ("panel", "both"))), "wrong arm")
        mode = "ar" if arm == "ar" else "mtp"
        clocks, parity[name] = walk(remote/(name+".jsonl"), mode, tokens, history[mode], trials[name])
        lines = (remote/(name+".stderr")).read_text().splitlines()
        if kind == "bench":
            check(not any(l.startswith("G01_") for l in lines), "instrumented timing")
            costs[name] = resources(remote, name)
            samples.append(clocks)
        else:
            probe = probes[arm] = submissions(lines, arm)
            check(trials[name]["chunks"] == [[n, 0, *c] for n, c in zip(FRONTIERS, probe["calls"], strict=True)]
                  and trials[name]["logits"] == [r["logits"] for r in probe["state"]]
                  and trials[name]["parts"] == sum(r["sections"] for r in probe["state"]),
                  "probe review mismatch")
    check(len(samples) == 10 and len(parity) == len(trials) == 15, "missing trial")
    witnesses = compare_probes(probes)
    timings = paired_timings(samples)
    checks = dict(archived_outputs=all(ok[0] for rows in parity.values() for ok in rows),
                  archived_counts=all(ok[1] for rows in parity.values() for ok in rows),
                  routes=all(all(w["expected_calls"].values()) for w in witnesses),
                  mtp_state=all(all(w["same_mtp_state"].values()) for w in witnesses),
                  logits=all(all(w["same_logits"].values()) for w in witnesses),
                  pp=all(t["pp"]["passed"] for t in timings[-2:]),
                  tg=all(t["tg"]["passed"] for t in timings[-2:]))
    return dict(schema="synapse-lie.q2-walk-boundary.v1", source=BASE, relink=True,
                images=47, hip_sha256=HIP, window=record, inputs=id_hash(tokens),
                binaries={k: v["sha256"] for k, v in plan["assets"].items()},
                timings=timings, probes=probes, witnesses=witnesses, resources=costs,
                matches=parity, checks=checks, diagnostic_pass=all(checks.values()))


def table(data, roles=("auto", "both")):
    out = ["| Frontier | First AR PP / TG | Last AR PP / TG | MTP control PP / TG | MTP trial PP / TG | PP change | Control range | TG change |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in data["timings"]:
        pp, tg = row["pp"], row["tg"]
        anchors = " | ".join(f"{pp['ar'][i]:.2f} / {tg['ar'][i]:.3f}" for i in range(2))
        values = " | ".join(f"{median(pp[k]):.2f} / {median(tg[k]):.3f}" for k in roles)
        out.append(f"| {row['frontier']:,} | {anchors} | {values} | {pp['median_delta_pct']:+.3f}% | "
                   f"{pp['control_range_pct']:.3f}% | {tg['median_delta_pct']:+.3f}% |")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "boundary table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
