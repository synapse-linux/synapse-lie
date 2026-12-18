#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 verifier width at recorded frontiers. No counterfactual tokens."""
import argparse
import json
from pathlib import Path
import subprocess

import q2_ssd_component_report as components
import q2_ssd_row_report as rows
from q2_ssd_rows import witness
from report import check, sha


def load_streams(evidence):
    streams = {}
    seals = {}
    for module in (rows, components):
        data = module.report(evidence, verify_storage=True)
        remote = evidence / module.WINDOW / "remote"
        seals[module.WINDOW] = data["window"]["release_sha256"]
        for key in data["trials"]:
            check(key not in streams, "duplicate phase")
            path = remote / ("q2-" + key + ".jsonl")
            records = [json.loads(line) for line in path.read_bytes().splitlines()]
            jobs = [r for r in records if r["event"] == "job"]
            check(records[0]["mtp_draft_tokens_requested"] == 0 and
                  all(j["max_decode_output_tokens"] == 8 for j in jobs), "wrong draft budget")
            sample, = [r for r in records if r["event"] == "sample"]
            histories = witness(path.with_suffix(".stderr").read_text().splitlines(), jobs, sample)
            streams[key] = (data["trials"][key]["capacity"], sample["ssd_hits"], histories)
    check(len(streams) == 8, "incomplete comparison")
    return seals, streams


def decisions(streams):
    reference = {}
    for key, (capacity, hits, users) in streams.items():
        for user, history in enumerate(users):
            output = [token for row in history for token in row[15]]
            check(len(output) == 128 and reference.setdefault(user, output) == output,
                  "different output at the same user")
            previous = None
            for row in history:
                size, base, grant, width, configured, seeded, serial, vector = (
                    row[2], *row[4:11])
                check(serial == (size == 1) and vector == (size > 1)
                      and configured == vector and width in (1, 2), "unexpected preparation")
                args = (capacity, base, grant, vector, configured, seeded, width, row[13])
                context = None
                if serial and grant > 1 and previous and previous[10]:
                    check(not seeded and width == 1 and previous[12] == 1,
                          "unexpected first serial decision")
                    context = dict(phase=key, hits=hits, user=user, offset=base-2048,
                                   grant=grant, previous_rows=previous[2],
                                   previous_accepted=previous[13])
                yield args, context
                previous = row


def compare(inputs, widths):
    changed = []
    singles = seeds = 0
    for (args, context), width in zip(inputs, widths, strict=True):
        _, base, grant, vector, _, _, control, _ = args
        if not vector:
            singles += 1
            seeds += base == 2048
        if context:
            check(control == 1 and width == 2 and grant >= width, "missing proposal")
            changed.append(context)
        else:
            check(width == control, "unexpected width change")
    return dict(preparations=len(inputs), single=singles, initial_single=seeds,
                changed=len(changed), changes=changed)


def report(evidence, executable):
    seals, streams = load_streams(evidence)
    inputs = list(decisions(streams))
    payload = "".join(" ".join(map(str, args)) + "\n" for args, _ in inputs)
    output = subprocess.run([executable.resolve()], input=payload, text=True,
                            stdout=subprocess.PIPE, check=True)
    comparison = compare(inputs, map(int, output.stdout.splitlines()))
    source = Path(__file__).resolve().parents[3]
    paths = ["src/models/qwen_mtp_length.c", "src/models/qwen_session_control.c",
             "include/lie/qwen_mtp_length.h", "adapters/gufo-state/qwen-mtp-q2-single-resume-edits.json",
             "tools/qualification/qwen-mtp-confidence/seed_peers/transition.c"]
    return dict(releases=seals, source={p: sha(source / p) for p in paths},
                scope="C17 one-step widths from control histories, assuming rewind to previous base",
                candidate_inference=False, **comparison)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("executable", type=Path)
    args = cli.parse_args()
    print(json.dumps(report(args.evidence, args.executable), indent=2, sort_keys=True))
