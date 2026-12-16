#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone CPU review of the physical C8 replay, with no executable imports."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import harmonic_mean
import struct
import sys


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def digest(rows):
    return sha256(struct.pack(f"<{len(rows)}i", *rows)).hexdigest()


def extract(root, name, model, mode, build, expected, corpus):
    log = [json.loads(row) for row in (root/(name+".jsonl")).read_bytes().splitlines()]
    require(log[-1] == {"event": "complete", "exit_code": 0}, name+" incomplete")
    def events(event):
        return [r for r in log if r["event"] == event]
    identity, = events("identity")
    expected_identity = dict(expected["identity"], build_id=build)
    require(identity == expected_identity, name+" changed identity "+str(sorted(
        k for k in set(identity) | set(expected_identity) if identity.get(k) != expected_identity.get(k))))
    require(identity["mode"] == mode and identity["suite"] == "core" and
            identity["execution"] == "shared-reactive-core" and identity["users"] == 8 and
            identity["cohort_kind"] == identity["input_kind"] == "physical-token-cohort" and
            identity["cohort_prompt_tokens"] == identity["cohort_stride_tokens"] == 8192 and
            identity["context_capacity"] == 16384 and identity["output_limit"] == 128 and
            identity["warmups"] == 0 and identity["repetitions"] == 1 and
            identity["prefill_chunk"] == identity["prefill_capacity"] == 2048 and
            identity["diagnostics_enabled"] and identity["reasoning_mode"] == "on" and
            identity["cache_policy"] == "off" and not identity["live_session_cache"] and
            identity["ssd_quota_bytes"] == identity["prefix_cache_bytes"] == 0 and
            identity["rope_scaling"] == "native" and identity["eos_policy"] == "ignore" and
            bool(identity["mtp_model"]) == (mode == "mtp"), name+" incompatible protocol")
    storage, = [line for line in (root/(name+".stderr")).read_text().splitlines()
                if line.startswith("LIE_QWEN_ROW_STORAGE ")]
    fields = dict(term.split("=") for term in storage.split()[1:])
    require(int(fields["selected"]) == int(fields["reused"]) == int(model == "q4") and
            int(fields["bytes"]) == (102400491520 if model == "q4" else 0) and
            fields["reader_status"] == fields["close_status"] == fields["copy_ns"] == "0",
            name+" backing path")
    dispatch, = events("kernel_dispatch")
    require(dispatch["kernel_plan"]["host_dispatch_observed"] is True, name+" no dispatch")
    sample, = events("sample")
    pp = sample["prefill_attention_dispatch"]
    require(pp["exact"] and not pp["overflowed"] and not pp["pending"] and
            pp["confirmed_batches"] == 32 and pp["unconfirmed_batches"] == 0 and
            pp["confirmed"]["attention_rows"] == 786432, name+" prefill counters")
    times = sample["diagnostics"]
    require(times["valid"] and sample["users"] == 8 and sample["output_tokens"] == 1024 and
            not sample["warmup"] and min(times["prefill_ns"], times["decode_ns"]) > 0 and
            times["prefill_ns"] + times["decode_ns"] <= sample["wall_ns"], name+" clocks")
    jobs, inputs = events("job"), events("input")
    require([j["user"] for j in jobs] == [r["user"] for r in inputs] == list(range(8)),
            name+" user order")
    hashes, counts = [], []
    for u, (job, row) in enumerate(zip(jobs, inputs, strict=True)):
        part = corpus[8192*u:8192*(u+1)]
        require(len(part) == 8192 and part == row["physical_ids"] and
                row["physical_ids_sha256"] == digest(part) == expected["inputs"][u], name+" corpus")
        require(job["finish"] == "length" and job["prompt_tokens"] == job["prefill_tokens"] == 8192 and
                job["prefill_calls"] == 4 and job["cached_tokens"] == job["live_cached_tokens"] ==
                job["ssd_cached_tokens"] == job["checkpoint_replayed_tokens"] == 0 and
                job["decode_calls"] + job["mtp_accepted_tokens"] == job["output_tokens"] ==
                len(job["output_ids"]) == 128 and
                0 <= job["mtp_accepted_tokens"] <= job["mtp_drafted_tokens"] and
                (job["mtp_drafted_tokens"] > 0) == (mode == "mtp"), name+" row accounting")
        hashes.append(digest(job["output_ids"]))
        counts.append([job["decode_calls"], job["mtp_drafted_tokens"], job["mtp_accepted_tokens"]])
    require(sample["decode_batch_rows"]+sample["decode_single_calls"] == sum(x[0] for x in counts),
            name+" decode rows")
    service = sample.get("decode_service")
    if service is not None:
        require(service["tokens"] == 1024 and service["scope"] == "completed_executor_calls" and
                service["calls"] == sample["decode_batches"]+sample["decode_single_calls"] and
                0 < service["duration_ns"] <= sample["wall_ns"], name+" decode service")
    return dict(name=name, outputs=hashes, counts=counts, dispatch=pp["confirmed"],
                exact_rows=sum(x == y for x, y in zip(hashes, expected["outputs"], strict=True)),
                drafts_match=counts == expected["counts"], decode_service=service,
                batches=sample["decode_batches"], singles=sample["decode_single_calls"],
                accepted=sum(x[2] for x in counts), drafted=sum(x[1] for x in counts),
                prefill=65536e9/times["prefill_ns"], decode=1024e9/times["decode_ns"],
                wall=1024e9/sample["wall_ns"])


def review(root, pin):
    require(sha256((root/"plan.json").read_bytes()).hexdigest() == pin, "plan hash")
    plan = read(root/"plan.json")
    require(sha256((root/"tokens.json").read_bytes()).hexdigest() == plan["tokens_sha256"], "corpus")
    corpus = read(root/"tokens.json")
    trials = {}
    for step in plan["work"]:
        name = step["name"]
        require(read(root/(name+"-command.json"))["argv"] == step["argv"] and
                read(root/(name+"-exit.json"))["actual_exit_code"] == 0, name+" command")
        if name.startswith("preflight-"):
            continue
        model, mode, rep, arm = name.split("-")
        cell = model+"-"+mode
        key = cell+"-"+arm
        build = plan["assets"][arm]["identity"]["build_id"]
        trial = extract(root, name, model, mode, build, plan["expected"][cell], corpus)
        trials.setdefault(key, []).append(trial)
    require(len(trials) == 8 and all([x["name"].split("-")[2] for x in pair] == ["a","b"]
                                   for pair in trials.values()), "incomplete comparison")
    matched = sum(x["exact_rows"] for pair in trials.values() for x in pair)
    drafts = all(x["drafts_match"] for pair in trials.values() for x in pair)
    rates = {k: {phase: harmonic_mean(t[phase] for t in pair)
                 for phase in ("prefill", "decode", "wall")} for k, pair in trials.items()}
    return dict(plan_sha256=pin, matched_rows=matched, exact=matched == 128, exact_drafts=drafts,
                timings_ok=matched == 128 and drafts, timing=rates, trials=trials)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
