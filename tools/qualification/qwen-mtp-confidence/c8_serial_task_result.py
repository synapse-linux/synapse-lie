#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the eight Q2 cold C8 task probes. No timing data enters this comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path

from c1_attention import release
import c8_serial_compare as control
import c8_serial_quality_inputs as fixture
from c8_serial_tasks import GROUPS, MODES, commands, reviewer
from gdn_quality import oracle, score
from gdn_template import load_metadata
from report import check, read, sha

PLAN = "0ab46ec7976525b1dc2d2da02e0787a403a32f9b41241183879329891910ccd8"
RUN = "g01-q2-c8-task-serial-20261217-r1"


def byte_map():
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remap = iter(range(256, 512))
    return {chr(i if i in visible else next(remap)): i for i in range(256)}


BYTES = byte_map()


def decode(vocab, tokens):
    check(all(type(t) is int and 0 <= t < len(vocab) for t in tokens), "invalid token")
    return bytes(BYTES[c] for t in tokens for c in vocab[t]).decode("utf-8")


def inputs(evidence, plan, remote):
    header = evidence/"g01-q2-sparse-dpp-auto-quality-20261216-r1/q2-prefix.bin"
    controls = evidence/"g01-q2-hc-mixed-quality-20261217-r3/remote"
    metadata, groups = fixture.prepare(header, controls)
    material = fixture.materialize(groups)
    check(material == plan["qualification"]["groups"], "different tasks")
    for group, info in material.items():
        check(sha(remote/(group+".json")) == info["sha256"], "changed physical IDs")
    _, vocab, _, _ = load_metadata(header, fixture.Q2)
    seen = set()
    for cohort in read(controls/"quality-packed.result.json"):
        for key, reply in cohort["replies"].items():
            out = reply["output"]
            tokens = read(controls/(out["id"]+".0.output.json"))
            check(key not in seen and decode(vocab, tokens) == out["choices"][0]["message"]["content"],
                  "short answer decoder mismatch")
            seen.add(key)
    check(seen == set(oracle()) and len(seen) == 16, "missing decoder controls")
    return metadata, material, vocab


def observe(remote, trial, key, arm, cases, vocab):
    lines = (remote/(key+".stderr")).read_text().splitlines()
    sections = control.typed_sections(lines, 128 if arm == "ar" else 135)
    jobs = [r for r in control.control.rows(remote, key) if r["event"] == "job"]
    answers = [r["output_ids"] for r in jobs]
    expected = oracle()
    grades = {k: score(decode(vocab, ids), expected[k])
              for k, ids in zip(cases, answers, strict=True)}
    trace = trial["events"]
    check(trace["owners"] == 8 and trace["gaps"] == [1]*7 and max(trace["widths"]) == 8
          and len(trace["routes"]) == 32, "serial schedule")
    result = dict(grades=grades, finishes=trial["finishes"], empty=trial["empty"],
                  sizes=trial["sizes"], output_hashes=trial["output_hashes"],
                  intervals=control.intervals(lines), records=trace["records"],
                  widths=dict(Counter(trace["widths"])), host_per_chunk=trace["routes"][0],
                  accepted=sum(r["mtp_accepted_tokens"] for r in jobs),
                  proposed=sum(r["mtp_drafted_tokens"] for r in jobs), pairs=trial["pairs"])
    return sections, answers, result


def compare(remote, review, material, vocab):
    groups = {}
    for group in GROUPS:
        results = groups[group] = {}
        states, streams = {}, {}
        cases = material[group]["cases"]
        for arm in MODES:
            name = f"q2-{arm}-{group}-probe"
            states[arm], streams[arm], results[arm] = observe(
                remote, review["trials"][name], name, arm, cases, vocab)
            results[arm]["different_from_ar"] = [
                k for k, a, b in zip(cases, streams["ar"], streams[arm], strict=True) if a != b]
        check(states["mtp"] == states["prompt"] == states["combined"], "MTP frontier mismatch")
        check(all(control.state_delta(a, b) == 127
                  for a, b in zip(states["ar"], states["mtp"], strict=True)), "AR tensor mismatch")
    return groups


def report(evidence):
    prior = control.report(evidence)
    scope, previous = evidence/RUN, evidence/control.RUN
    remote = scope/"remote"
    plan, review, record = release(scope, PLAN, prior["window"])
    base = read(previous/"plan.json")
    check(plan["source_plan"] == control.PLAN and plan["work"] == commands(base, RUN)
          and not plan["assets"] and plan["retained_assets"] == {"probe": base["retained_assets"]["probe"]}
          and plan["retained_assets"]["probe"]["sha256"] == prior["binaries"]["probe"], "wrong probe")
    for field in ("model_assets", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[field] == base[field], "wrong "+field)
    source = reviewer((previous/"remote/review.py").read_text())
    check(source == (remote/"review.py").read_text(), "altered reviewer")
    namespace = {"__name__": "local_replay"}
    exec(compile(source, "verified-review.py", "exec"), namespace)
    check(review == namespace["review_tasks"](remote, PLAN), "review drift")
    metadata, material, vocab = inputs(evidence, plan, remote)
    return dict(window=record, build=prior["build"], probe=prior["binaries"]["probe"],
                tokenizer=metadata, inputs=material, shared_per_user=127, mtp_sections=135,
                trials=compare(remote, review, material, vocab))


def table(data):
    lines = ["| Q2 C8 probe | Direct | Corrected | Output IDs | Streams matching AR | Accepted / proposed | GDN C8 pairs |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, label in zip(MODES, ("AR", "MTP", "MTP + prompt", "MTP + prompt + verifier"), strict=True):
        rows = [data["trials"][k][mode] for k in GROUPS]
        scores = [str(list(r["grades"].values()).count("pass"))+"/8" for r in rows]
        same = 16-sum(len(r["different_from_ar"]) for r in rows)
        accepted, proposed, pairs = (sum(r[k] for r in rows) for k in ("accepted", "proposed", "pairs"))
        counts = "n/a" if mode == "ar" else f"{accepted}/{proposed}"
        row = [label, *scores, str(sum(sum(r["sizes"]) for r in rows)), f"{same}/16", counts, str(pairs)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "task table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
