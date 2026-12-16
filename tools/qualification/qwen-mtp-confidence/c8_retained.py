#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconstruct the original December 11 simultaneous 8K C8 controls from retained phase clocks."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import harmonic_mean
import struct
import sys

from report import check, read, sha

PLAN_RELEASE = {
    "g01-halo-q2-combined-c8-8k-20261211-r1": [
        "5eff0b91c7ffd40822a6dcb39b8ccc2500427ec7971355989c25ef2642502ee6",
        "5c6a36fa8d5664ed324d451247a6d364145fa8e44b944c5c653f90546d4b2634"
    ],
    "g01-halo-q4-combined-c8-8k-20261211-r1": [
        "daecffb20baa81376b08b44e36ec91a07baa6b8905ace1860ff95e035085b252",
        "505b67286ff6ec4f26581061267eac7ef9d1fd1865f7a326887ce46bb5a31719"
    ]
}
FRONT = "79d2465ca0d1476f423b5290daa2fdef6cc0580760b8cb901117d9e179fa5c94"
BINARY = "360e70ccadbd283717459c90fe38c7688d5d00512c53890023af7f55fdfa0218"
ORDER = ("ar-a", "mtp-a", "mtp-b", "ar-b")


def id_hash(ids):
    return sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def rebuild(root):
    # The read-only collector hashes the executable on the host. It copies only evidence.
    plan = read(root/"plan.json")
    strong = read(root/"strong-closure.json")
    final = read(root/"release.json")
    pair = PLAN_RELEASE[root.name]
    check([sha(root/file) for file in ("plan.json", "release.json")] == pair and
          strong["plan_sha256"] == final["plan_sha256"] == pair[0] and
          final["strong_closure_sha256"] == sha(root/"strong-closure.json") and
          strong["retirement_passed"] and not strong["failure"] and not final["future_grant"], "receipt")
    files = strong["artifact_hashes"]
    check(files["synapse-lie-bench"] == plan["binary_sha256"] == BINARY and
          plan["build_proof"]["source_sha256"] == FRONT and len(files) == 37, "binary or frontend")
    for name, digest in files.items():
        check(Path(name).name == name and (name == "synapse-lie-bench" or sha(root/name) == digest), name)
    review = read(root/"review.stdout")
    check(review["passed"] and review["plan_sha256"] == pair[0] and
          read(root/"review-exit.json")["actual_exit_code"] == 0, "review")
    model = plan["benchmark"]["model"]
    check(model == root.name.split("-")[2] and
          [s["name"] for s in plan["work"]] == ["preflight-bench", *(model+"-"+a for a in ORDER)], "order")
    corpus = read(root/"tokens.json")
    prompts = [corpus[i:i+8192] for i in range(0, 65536, 8192)]
    check(list(map(id_hash, prompts)) == plan["benchmark"]["physical_ids_sha256"] and
          len({tuple(row) for row in prompts}) == 8 and len(prompts[-1]) == 8192, "prompt identity")
    rates = {"ar": [], "mtp": []}
    target = None
    for step in plan["work"][1:]:
        name = step["name"]
        arm = name[3:]
        mode = arm.split("-")[0]
        check(read(root/(name+"-command.json"))["argv"] == step["argv"] and
              read(root/(name+"-exit.json"))["actual_exit_code"] == 0, "execution")
        log = list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines()))
        first = log[0]
        check(first["mode"] == mode and first["context_capacity"] == 16384 and
              first["prefill_chunk"] == first["prefill_capacity"] == 2048 and
              first["rope_scaling"] == "native" and first["cache_policy"] == "off" and
              first["build_id"] == plan["build_identity"]["build_id"] and
              first["input_kind"] == "physical-token-cohort" and
              log[-1] == dict(event="complete", exit_code=0), "geometry")
        storage, = [line for line in (root/(name+".stderr")).read_text().splitlines()
                    if line.startswith("LIE_QWEN_ROW_STORAGE ")]
        fields = dict(term.split("=") for term in storage.split()[1:])
        check(int(fields["selected"]) == int(fields["reused"]) == int(model=="q4") and
              int(fields["bytes"]) == (102400491520 if model=="q4" else 0), "row storage")
        jobs = sorted([s for s in log if s["event"] == "job"], key=lambda s:s["user"])
        check([s["user"] for s in jobs] == list(range(8)) and
              [s["physical_ids"] for s in log if s["event"] == "input"] == prompts and
              all(s["prompt_tokens"] == s["prefill_tokens"] == 8192 and s["prefill_calls"] == 4 and
                  s["live_cached_tokens"] == s["ssd_cached_tokens"] == s["cached_tokens"] ==
                  s["checkpoint_replayed_tokens"] == 0 and
                  s["decode_calls"] + s["mtp_accepted_tokens"] == len(s["output_ids"]) == 128
                  for s in jobs), "physical work")
        ids = [row["output_ids"] for row in jobs]
        if target is None:
            target = ids
        check(ids == target and list(map(id_hash, ids)) == review["output_parity"][arm]["per_user_output_sha256"],
              "output parity")
        sample, = [s for s in log if s["event"] == "sample"]
        times = sample["diagnostics"]
        check(times["valid"] and sample["decode_batch_rows"]+sample["decode_single_calls"] ==
              sum(s["decode_calls"] for s in jobs), "executor rows")
        numbers = dict(prefill_tps=65536e9/times["prefill_ns"], decode_tps=1024e9/times["decode_ns"],
                       wall_tps=1024e9/sample["wall_ns"], accepted=sum(s["mtp_accepted_tokens"] for s in jobs),
                       offered=sum(s["mtp_drafted_tokens"] for s in jobs))
        check(all(value == review["samples"][arm][key] for key, value in numbers.items()), "clock mismatch")
        rates[mode].append(numbers)
    result = {}
    for mode, samples in rates.items():
        result[mode] = {key:harmonic_mean(row[key] for row in samples)
                        for key in ("prefill_tps", "decode_tps", "wall_tps")}
        check(all(v == review["timing"][k][mode] for k,v in result[mode].items()), "harmonic mean")
    return dict(build=first["build_id"], source=FRONT, hashes=len(files), comparisons=32,
                token_digest=sha(root/"tokens.json"), samples=rates, rates=result)


if __name__ == "__main__":
    path = Path(sys.argv[1])/"g01-c8-reference-audit-20261216-r1/receipts"
    data = {name:rebuild(path/name) for name in PLAN_RELEASE}
    check(len({row["token_digest"] for row in data.values()}) == 1, "corpus mismatch")
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
