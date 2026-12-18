#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2/Q4 decode-only prompt boundary, including nonterminal chunks."""
import argparse
import hashlib
import json
from pathlib import Path

from c1_attention import release
from c1_decode_seam_probe import source
from c1_prompt_io import BACKED, SEALED, check_storage
import c1_prompt_only as initial
from c8_serial_compare import state_delta
from report import check, read, sha

PLAN = "3b68b0c10be18ae208efc6bbd33cfb9e621bd1e00755e8f9d68fbcaa58512cb5"
BUILD = "e53de50f4f796e216b165234b5cc94b140132412"
RUN = "g01-qwen-decode-seam-device-20261218-r1"


def check_chunks(lines, mode, chunk):
    marks = [i for i,line in enumerate(lines) if line.startswith("G01_CHUNK ")]
    check(chunk in (512, 2048) and [lines[i] for i in marks] ==
          [f"G01_CHUNK {n} 0" for n in range(chunk, 2049, chunk)], "incomplete chunk trace")
    boundary, = [i for i,line in enumerate(lines) if line.startswith("G01_HC ")]
    check(boundary > marks[-1], "early capture")
    drafts = [i for i,line in enumerate(lines) if line.startswith("G01_DRAFT ")]
    check(mode in ("ar", "mtp") and bool(drafts) == (mode == "mtp"), "missing control")
    for i in drafts:
        active, n, width = map(int, lines[i].split()[1:])
        check(not active and i > boundary and min(n, width) > 0, "draft before prompt completion")
    return len(drafts)


def snapshot(lines, mode, model, expected, chunk):
    if chunk == 2048:
        initial.probe(lines, mode)
        return initial.frontier(lines, model, mode, expected)
    value = initial.read_frontier(lines, 128 if mode == "ar" else 135)
    value.pop("calls")
    check(value == expected, "frontier review mismatch")
    return initial.state_parts(lines, value["logits"])


def check_chunk_state(whole, split):
    """Check only the observed 3b68b0c1 captures. Drift is not a future requirement."""
    # include/lie/state.h and src/models/kvc_qwen.c identify (role, layer).
    # Compare AR so that even a draft-specific checkpoint field cannot explain
    # a mismatch. state_delta already pairs each AR snapshot with its MTP peer.
    check(whole.keys() == split.keys() and all(whole[k][0] == split[k][0] for k in whole),
          "changed checkpoint layout")
    same = {k for k in whole if whole[k][1] == split[k][1]}
    check({(1, 0), (8, 0)} <= same, "changed prompt or n-gram history")
    for role in (5, 6):  # convolution and recurrent state, 36 linear layers
        layers = {i for kind, i in whole if kind == role}
        check(layers == {i for i in range(48) if (i + 1) % 4}, "missing linear state")
        check({i for kind, i in same if kind == role} == {0}, "changed linear drift boundary")
    check((2, 0) in whole and (2, 0) not in same, "missing prompt logit drift")


def compare_lengths(whole, split):
    """Chunk-sensitive output is distinct from a decoder discrepancy."""
    ids, target = whole
    other_ids, other_target = split
    check(len(ids) == len(other_ids) == 128, "truncated comparison")
    changes = [i for i, (a, b) in enumerate(zip(ids, other_ids, strict=True)) if a != b]
    masks = []
    for a, b in zip(target, other_target, strict=True):
        check(a["name"] == b["name"], "different entry order")
        if a["observed_route_mask"] != b["observed_route_mask"]:
            masks.append(a["name"])
    return dict(first_difference=changes[0] + 1 if changes else None, differences=len(changes),
                changed_masks=masks)


def report(evidence):
    _, _, previous = release(evidence / BACKED, SEALED)
    root = evidence / RUN
    remote = root / "remote"
    plan, review, record = release(root, PLAN, previous)
    old, _, _ = release(evidence / initial.RUN, initial.PLAN)
    proof = read(root / "proof.json")
    check(plan["source_plan"] == initial.PLAN and
          all(old[k] == plan[k] for k in ("model_assets", "tokens_sha256", "expected_frontiers",
                                          "archived_outputs", "expected_counts", "storage")), "inputs")
    check(sha(root / "proof.json") == plan["build_receipt_sha256"]
          and sha(root / "window.py") == plan["runner_sha256"]
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and sha(root / "probe.c") == proof["sha256"]["probe"] == hashlib.sha256(source().encode()).hexdigest()
          and proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"]
          and proof["source"] == proof["provider_source"] == BUILD
          and len(proof["hip"][1]) == 47, "build or observer")
    result = dict(window=record, build=BUILD, pairs={}, chunk_comparison={})
    for model in ("q2", "q4"):
        lengths = []
        ar_states = []
        for chunk in (2048, 512):
            seen, data, routes, streams = {}, {}, [], []
            for mode in ("ar", "mtp"):
                name = f"probe-{model}-{mode}-auto-{chunk}"
                key = f"{model}-{mode}"
                lines = (remote / (name + ".stderr")).read_text().splitlines()
                check_storage(lines, False)
                observed = check_chunks(lines, mode, chunk)
                events = list(map(json.loads, (remote / (name + ".jsonl")).read_bytes().splitlines()))
                check(events[0]["build_id"] == BUILD and events[0]["prefill_chunk"] == chunk and
                      events[0]["mode"] == mode and events[0]["cache_policy"] == "off", "identity")
                job, = [e for e in events if e["event"] == "job"]
                streams.append(job["output_ids"])
                check(job["prefill_tokens"] == job["prompt_tokens"] == 2048 and
                      job["prefill_calls"] == 2048 // chunk and job["output_tokens"] == 128 and
                      job["cached_tokens"] == 0 and len(streams[-1]) == 128, "job")
                receipt = review["captures"][name]
                check(observed == receipt["drafts"] and receipt["output"] ==
                      hashlib.sha256(json.dumps(streams[-1]).encode()).hexdigest(), "drafts or output")
                expected = receipt["frontier"]
                if chunk == 2048:
                    check(expected == old["expected_frontiers"][key] and
                          streams[-1] == old["archived_outputs"][model] and
                          receipt["counts"] == old["expected_counts"][key], "archived result")
                seen[mode] = snapshot(lines, mode, model, expected, chunk)
                table, = [e["kernel_plan"] for e in events if e["event"] == "kernel_dispatch"]
                # Count per job. A 512-token chunk can select a different plan.
                prefill = [e for e in table["entries"] if e["phase"] == "prefill"]
                drafts = [e for e in prefill if e["name"].startswith("mtp.")]
                check(len(drafts) == (4 if mode == "mtp" else 0) and all(
                    e["dispatch_count"] == 0 and not int(e["observed_route_mask"], 16)
                    for e in drafts), "nonempty prefill predictor ledger")
                routes.append([e for e in prefill if e not in drafts])
                data[mode] = dict(after_prompt=observed, counts=receipt["counts"],
                                  matches_2048=streams[-1] == old["archived_outputs"][model])
            check(bool(routes[0]) and routes[0] == routes[1] and streams[0] == streams[1], "pair")
            data["common"] = state_delta(seen["ar"], seen["mtp"], prompt_tokens=2048)
            data["target_submissions"] = sum(e["dispatch_count"] for e in routes[0])
            result["pairs"][f"{model}-{chunk}"] = data
            lengths.append((streams[0], routes[0]))
            ar_states.append(seen["ar"])
        check_chunk_state(*ar_states)
        result["chunk_comparison"][model] = compare_lengths(*lengths)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True))
