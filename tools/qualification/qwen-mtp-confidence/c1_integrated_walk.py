#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare a closed integrated Halo campaign with the published and retained walks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import c1_factored_walk as prior
from c1_attention import release
from c8_retained import id_hash
from report import check, read, sha

CAMPAIGNS = {
    "q2": ("g01-halo-final-walk-20261218-r1",
           "0d3758b64eea3d8a4322491e38154c9e613d98178cb3b1ce4df3940e318aed36"),
    "q4": ("g01-halo-final-q4-walk-20261218-r1",
           "faa97c3ae05c90628795a7a9570ab34dc1ae9715588d8cac1fdc0e4c6995e948"),
}
BUILD = "e53de50f4f796e216b165234b5cc94b140132412"
DEPTHS = (2048, 8192, 32768, 65536, 131072, 262144)


def seconds(points, field):
    check(all(isinstance(row[field], int) and row[field] > 0 for row in points), "invalid elapsed time")
    return sum(row[field] for row in points)*1e-9


def rates(points):
    return dict(pp=len(points)*2048/seconds(points, "pp_ns"), tg=len(points)*128/seconds(points, "tg_ns"))


def compare(rows, short, historical):
    """Report one long sample and a repeated 8K prefix without pooling their populations."""
    check([r["frontier"] for r in rows] == list(range(2048, 262145, 2048))
          and [r["frontier"] for r in short] == [2048,4096,6144,8192]
          and [r["frontier"] for r in historical] == [r["frontier"] for r in rows],
          "missing or reordered frontiers")
    full = []
    for row, original in zip(rows, historical, strict=True):
        point = row["frontier"]
        if point in DEPTHS:
            full.append(dict(frontier=point, candidate=rates([row]),
                             **{a: {k: original[a][k] for k in ("pp","tg")}
                                for a in ("published","retained","unified")}))
    return dict(
        selected_frontiers=full, pooled=rates(rows),
        median_point={phase: median(rates([r])[phase] for r in rows) for phase in ("pp","tg")},
        snapshot_s=sum(r["capture_ns"]+r["restore_ns"] for r in rows)*1e-9,
        changed_outputs=[r["frontier"] for r in rows if not r["identical_output"]],
        changed_counts=[r["frontier"] for r in rows if not r["identical_counts"]],
        short_repeat=dict(first=rates(rows[:4]), repeated=rates(short),
            same_ids=[r["ids"] == t["ids"] for r,t in zip(short,rows[:4],strict=True)],
            same_counts=[r["counts"] == t["counts"] for r,t in zip(short,rows[:4],strict=True)]))


def report(evidence, validation, model="q2"):
    name, digest = CAMPAIGNS[model]
    root = evidence / name
    old = prior.verify(evidence, validation)
    predecessor = None
    if model == "q4":
        name, prior_digest = CAMPAIGNS["q2"]
        _, _, predecessor = release(evidence / name, prior_digest)
    plan, review, record = release(root, digest, predecessor)
    historical = read(validation / prior.RESULT)
    archived = prior.read_archive(evidence / prior.ARCHIVE / "sealed.tar.gz")
    proof = read(root / "device-proof.json")
    check(plan["historic_plan_sha256"] == old["plan_sha256"]
          and plan["tokens_sha256"] == old["token_asset_sha256"]
          and plan["source"] == plan["assets"]["bench"]["identity"]["build_id"] == BUILD
          and sha(root/"device-proof.json") == plan["build_proof_sha256"]
          and sha(root/"stdout.patch") == plan["host_io_change_sha256"]
          and proof["hip_bundles"] == 47 and proof["streamed_sha256"] == plan["assets"]["bench"]["sha256"],
          "input or build drift")
    check(sha(root/"offline-review.json") == sha(root/"remote/review.stdout")
          and sha(root/"review.py") == plan["review_sha256"], "review changed")
    result = {}
    check(set(review["cases"]) == {f"walk-{model}-{mode}-{n}" for mode in ("ar","mtp") for n in (8192,262144)},
          "missing trials")
    storage = {}
    if model == "q4":
        receipt = b"LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 "
        current = [root / "remote" / (name + ".stderr") for name in review["cases"]]
        prior_names = [f"q4-{mode}-{arm}-a.stderr" for mode in ("ar", "mtp") for arm in ("new", "ref")]
        check(all(sum(line.startswith(receipt) for line in path.read_bytes().splitlines()) == 1
                  for path in current)
              and all(sum(line.startswith(receipt) for line in archived[name].splitlines()) == 1
                      for name in prior_names), "inconsistent Q4 row-storage path")
        storage = dict(row_storage=dict(mode="original-gguf", backing_used=False,
                                       current_files=len(current), retained_files=len(prior_names)))
    for mode in ("ar","mtp"):
        cell = f"{model}-{mode}"
        full = review["cases"][f"walk-{cell}-262144"]
        short = review["cases"][f"walk-{cell}-8192"]
        baseline = [json.loads(line) for line in archived[cell+"-new-a.jsonl.factored"].splitlines()
                    if line.startswith(b'{"event":"job",')]
        tokens = [j["output_ids"] for j in baseline]
        check([id_hash(ids) for ids in tokens] == old["retained_outputs"][cell],
              "historical output reference changed")
        # The frozen campaign hashes JSON arrays. The archival verifier uses
        # little-endian token words. Bind both encodings to the same IDs.
        compare_ids = [sha256(json.dumps(ids, separators=(",",":")).encode()).hexdigest() for ids in tokens]
        compare_counts = [[j[k] for k in ("mtp_drafted_tokens","mtp_accepted_tokens","decode_calls")]
                          for j in baseline]
        check(plan["expected"][cell] == compare_ids and plan["expected"][cell+"-counts"] == compare_counts,
              "frozen output reference differs")
        for r, h in zip(full["rows"], compare_ids, strict=True):
            check(r["identical_output"] == (r["ids"] == h), "wrong output comparison")
        result[cell] = compare(full["rows"], short["rows"], historical["cases"][cell]["rows"])
        if model == "q4":
            result[cell]["short_repeat"]["points"] = [
                dict(frontier=row["frontier"], **rates([row])) for row in short["rows"]
            ]
    cross = [a["frontier"] for a,b in zip(review["cases"][f"walk-{model}-ar-262144"]["rows"],
                      review["cases"][f"walk-{model}-mtp-262144"]["rows"],strict=True) if a["ids"] != b["ids"]]
    return dict(build=BUILD, window=record, corpus_sha256=plan["tokens_sha256"],
                historic_plan_sha256=old["plan_sha256"], cases=result, different_ar_mtp=cross,
                trial_witnesses={k:v["raw_sha256"] for k,v in review["cases"].items()}, **storage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence",type=Path)
    cli.add_argument("validation",type=Path)
    cli.add_argument("--model", choices=CAMPAIGNS, default="q2")
    arg = cli.parse_args()
    print(json.dumps(report(arg.evidence,arg.validation,arg.model),indent=2,sort_keys=True,allow_nan=False))
