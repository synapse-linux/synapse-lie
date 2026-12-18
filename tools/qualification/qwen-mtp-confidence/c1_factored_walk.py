#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the December 12 Halo walk without keeping eight copies of every prompt."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

from c1_release import verify_point
from c8_retained import id_hash
from report import check, read, sha

RUN = "g01-unified-halo-walk256k-20261212-r1"
ARCHIVE = "g01-physical-long-reference-20261216-r1"
RESULT = "g01-halo-unified-walk256k-2026-12-12.json"
PINS = {
    "plan.json": ("plan_sha256", "499fc9a7e39d7600fd19d275de9a044369ee351dbf4c4902d9f7602a7a7457e0"),
    "strong-closure.json": ("strong_sha256", "94ff58282c8c07ee17ae101c2d58e9dd633dfae136bd43716e9aea73ebddb4a2"),
    "release.json": ("release_sha256", "e8f06d388f5bc7e13bac56d9dbf3aa011c232b02b05d136fa0dca0ff727881ba"),
    "tokens.json": ("token_asset_sha256", "c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e"),
}
BINS = {"bench-reference": "retained", "bench-candidate": "unified"}


def read_archive(path):
    files = {}
    total = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            label, name = Path(member.name).parts
            total += member.size
            check(member.isfile() and label == RUN and name not in files and len(files) < 80
                  and 0 <= member.size <= 16*1024**2 and total <= 50*1024**2, "unexpected member")
            files[name] = archive.extractfile(member).read()
    return files


def restore(raw, corpus, expected):
    """Hash the original bytes. Parse only the small records and input metadata."""
    digest = sha256()
    rows = []
    count = 0
    for line in raw.splitlines(keepends=True):
        marker = re.search(rb'"physical_ids":\[(@([0-9]+)@)\]', line)
        if marker:
            size = int(marker[2])
            check(0 < size < len(corpus)-1 and corpus[size+1] in (44, 93), "invalid prefix length")
            count += 1
            start, end = marker.span(1)
            digest.update(line[:start])
            digest.update(memoryview(corpus)[1:size+1])
            digest.update(line[end:])
            line = line[:start] + line[end:]
        else:
            digest.update(line)
        rows.append(json.loads(line))
        check((rows[-1]["event"] == "input") == bool(marker), "missing or misplaced prefix")
    check(digest.hexdigest() == expected and count == 128, "raw stream mismatch")
    return rows


def replay(rows, refs, arm, prefixes):
    def events(kind):
        return [r for r in rows if r["event"] == kind]

    identity, = events("identity")
    expected = dict(suite="corpus-walk-core", measurement_contract="core-corpus-walk-v2", users=1,
                    ctx_start=2048, ctx_max=262144, context_capacity=262273, rope_scaling="yarn2",
                    step_incr=2048, prefill_chunk=2048, live_session_cache=False, cache_policy="off",
                    prefix_cache_bytes=0, output_limit=128, eos_policy="ignore", input_kind="physical-tokens",
                    diagnostics_enabled=False, warmups=0, repetitions=1, frontier_count=128)
    check(expected.items() <= identity.items() and rows[-1] == dict(event="complete", exit_code=0),
          "unexpected walk protocol")
    check([r["physical_ids_sha256"] for r in events("input")] == prefixes, "input drift")
    output = []
    for i, (job, point, ref) in enumerate(zip(events("job"), events("walk_point"), refs, strict=True)):
        verify_point(point, job, i)
        checked = ref[arm]
        check(ref["frontier"] == (i+1)*2048 and
              abs(2048e9/job["checkpoint_prefill_ns"]-checked["pp"]) < 1e-5 and
              abs(128e9/job["checkpoint_decode_ns"]-checked["tg"]) < 1e-6 and
              (checked["accepted"], checked["drafted"]) ==
              (job["mtp_accepted_tokens"], job["mtp_drafted_tokens"]), "frontier drift")
        output.append(id_hash(job["output_ids"]))
    check(len(output) == 128, "incomplete walk")
    return output


def verify(evidence, validation):
    files = read_archive(evidence / ARCHIVE / "sealed.tar.gz")
    record = read(validation / RESULT)
    short = evidence / "g01-unified-halo-walk8k-20261212-r1"
    recent = evidence / "g01-q2-sparse-dpp-auto-walk8k-20261216-r1"
    published = (evidence.parent / "docs/benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05")
    check(sha(published / "corpus-walk-256k.csv") == record["published"]["csv_sha256"], "published CSV drift")

    def load(name):
        return json.loads(files[name])

    def digest(name):
        return sha256(files[name]).hexdigest()

    for name, (key, pin) in PINS.items():
        check(digest(name) == record[key] == pin, "pinned asset drift")
    strong, receipt = load("strong-closure.json"), load("release.json")
    check(strong["plan_sha256"] == receipt["plan_sha256"] == digest("plan.json") and
          not strong["failure"] and strong["retirement_passed"] and strong["registry_owned"] and
          strong["model_metadata_unchanged"] and receipt["strong_closure_sha256"] == digest("strong-closure.json")
          and not receipt["future_grant"], "invalid closure")
    check(len(strong["scans"]) == 2 and all(not row["owned_pids"] and not row["kfd"]
          and not any(row["groups"].values()) for row in strong["scans"]), "unfinished retirement")
    tokens = load("tokens.json")
    check(len(tokens) >= 262144 and tokens[:8192] == read(short / "tokens.json") == read(recent / "tokens.json"),
          "inconsistent short reference")
    corpus = json.dumps(tokens, separators=(",", ":")).encode("ascii")
    prefixes = [id_hash(tokens[:i]) for i in range(2048, 262145, 2048)]
    modes = {v["commit"]: k for k, v in record["builds"].items()}
    outputs = {m+"-"+mode: {} for m in ("q2", "q4") for mode in ("ar", "mtp")}
    witnesses = {}
    hashes = strong["artifact_hashes"]
    check(len(hashes) == 67 and BINS.keys() <= hashes.keys(), "wrong inventory")
    for name, want in hashes.items():
        if name in BINS:
            check(sha(short / name) == want == record["builds"][BINS[name]]["sha256"], "binary drift")
        elif name.endswith(".jsonl"):
            rows = restore(files[name+".factored"], corpus, want)
            identity, = [r for r in rows if r["event"] == "identity"]
            arm = modes[identity["build_id"]]
            cell = name.split("-")[0]+"-"+identity["mode"]
            check(arm not in outputs[cell], "duplicate arm")
            outputs[cell][arm] = replay(rows, record["cases"][cell]["rows"], arm, prefixes)
            witnesses[name] = want
        else:
            check(digest(name) == want, "artifact drift")
    for cmd in load("plan.json")["work"]:
        name = cmd["name"]
        check(load(name+"-exit.json")["actual_exit_code"] == 0 and
              load(name+"-command.json")["argv"] == cmd["argv"], "unexpected command")
    check(load("review-exit.json")["actual_exit_code"] == 0 and
          digest("matched-comparison.json") == record["offline_review_sha256"], "review mismatch")
    for arms in outputs.values():
        check(arms["retained"] == arms["unified"], "output drift between builds")
    for model in ("q2", "q4"):
        check(outputs[model+"-ar"] == outputs[model+"-mtp"], "output drift between modes")
    return dict({key: value for key, value in PINS.values()}, files=len(hashes), binary_reuse=list(BINS),
                matched_builds=sum(len(v["retained"]) for v in outputs.values()), paired_modes=len(prefixes)*2,
                streams=witnesses, retained_outputs={k:v["retained"] for k,v in outputs.items()},
                physical_prefixes=prefixes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence, args.validation), sort_keys=True, indent=2))
