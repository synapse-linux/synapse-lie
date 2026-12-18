# SPDX-License-Identifier: MIT
"""Offline verification shared by the Spark serial QSA checks."""
import json
import struct

from spark_release import digest, require


def walk(plan, files, name, mode, frontiers):
    stderr = files[name+".stderr"]
    stdout = files[name+".jsonl"]
    admit = [json.loads(row) for row in stderr.splitlines() if row.startswith('{"event":"qualification_admission"')]
    require(admit == [dict(event="qualification_admission", active_requests=1, state_slots=8,
                           context=262144, chunk=2048, kv_bits=8)], "slot admission")
    command = json.loads(files[name+"-exit.json"])
    stage = f'{plan["root"]}/run/{plan["label"]}'
    argv = [f"{stage}/build/slots-{mode}", "--suite", "corpus-walk",
            "--model", plan["model_root"]+"/Qwen3.8-Flash-Next-Q2.gguf",
            "--prompt-file", stage+"/corpus.txt", "--output", f"{stage}/{name}.jsonl",
            "--ctx-start", str(frontiers[0]), "--ctx-max", str(frontiers[-1]),
            "--step-incr", str(frontiers[1]-frontiers[0]), "--ctx-alloc", "262144",
            "--gen-tokens", "128", "--concurrency", "1", "--prefill-chunk", "2048",
            "--warmups", "0", "--repetitions", "1", "--rope-scaling", "native", "--restore", "auto"]
    require(command == {"exit": 0, "argv": argv}, "benchmark command")
    rows = [json.loads(row) for row in stdout.splitlines()]

    def event(tag):
        result, = [r for r in rows if r["event"] == tag]
        return result

    identity = event("identity")
    expected = dict(engine="qwen4exp-cuda", build_id=plan["commit"], suite="corpus-walk",
                    measurement_contract="corpus-walk-v2", context_capacity=262144, synthetic=False,
                    mode="ar", output_limit=128, ctx_start=frontiers[0], ctx_max=frontiers[-1],
                    frontier_count=len(frontiers), step_incr=frontiers[1]-frontiers[0],
                    restore_policy="auto", eos_policy="ignore", rope_scaling="native",
                    prefill_capacity=2048, prefill_chunk=2048, warmups=0, repetitions=1, concurrency=1)
    require(all(identity[k] == v for k, v in expected.items()) and rows[-1] == dict(event="complete", exit_code=0),
            "identity or completion")
    model = event("model_loaded")
    policy = model["admitted_execution_policy"]
    require(model["users"] == 1 and policy["kv_bits"] == 8 and policy["prefill_chunk"] == 2048, "admission")
    corpus = event("corpus")
    ids = corpus["physical_ids"]
    require(len(ids) == frontiers[-1] and corpus["source_text_sha256"] == plan["corpus_sha256"],
            "corpus mismatch")
    restores = [r for r in rows if r["event"] == "walk_restore"]
    require(len(restores) == len(frontiers)-1, "restore count")
    clocks = []
    prev = 0
    points = []
    inputs = [r for r in rows if r["event"] == "input"]
    samples = [r for r in rows if r["event"] == "sample"]
    for i, (n, inp, row) in enumerate(zip(frontiers, inputs, samples, strict=True)):
        sig = digest(struct.pack(f"<{n}i", *ids[:n]))
        require(row["point"] == inp["point"] == i and sig == inp["physical_ids_sha256"]
                == plan["prefix_sha256"][str(n)] and row["users"] == 1 and row["prompt_tokens"] == n
                and row["prefill_tokens_per_user"] == n-prev and row["output_tokens"] == 128
                and row["cache_tokens"] == prev and row["decode_single_calls"] == 128
                and not row["decode_batches"] and not row["warmup"] and row["rep"] == 0
                and row["full_output_budget"] == row["finite_frontiers"] == 1, "wrong sample")
        require(all(len(bytes.fromhex(row[k+"_logits_sha256"])) == 32 for k in ("prefill", "decode")),
                "invalid logits digest")
        for phase in ("prefill", "decode"):
            require(row[f"{phase}_end_monotonic_ns"] - row[f"{phase}_begin_monotonic_ns"]
                    == row[f"{phase}_ns"] > 0, "phase clock")
        require(row["prefill_end_monotonic_ns"] <= row["decode_begin_monotonic_ns"], "phase overlap")
        timing = dict(new_tokens=n-prev, pp_ns=row["prefill_ns"], tg_ns=row["decode_ns"])
        if i:
            r = restores[i-1]
            before = samples[i-1]
            require(r["tokens"] == prev and r["point"] == i and r["users"] == 1
                    and r["method"] in ("snapshot", "replay") and r["method"] == before["checkpoint_method"]
                    and r["prefill_logits_sha256"] == before["prefill_logits_sha256"]
                    and r["retained_bytes"] == before["checkpoint_bytes"]
                    and r["end_monotonic_ns"]-r["begin_monotonic_ns"] == r["elapsed_ns"] > 0
                    and before["decode_end_monotonic_ns"] <= r["begin_monotonic_ns"]
                    and r["end_monotonic_ns"] <= row["prefill_begin_monotonic_ns"], "invalid restore")
            timing.update(restore_ns=r["elapsed_ns"], retained_bytes=r["retained_bytes"])
        if i < len(restores):
            require(row["prefill_end_monotonic_ns"] <= row["checkpoint_begin_monotonic_ns"]
                    <= row["checkpoint_end_monotonic_ns"] <= row["decode_begin_monotonic_ns"]
                    and row["checkpoint_ns"] == row["checkpoint_end_monotonic_ns"]
                    - row["checkpoint_begin_monotonic_ns"], "checkpoint clock")
            timing["capture_ns"] = row["checkpoint_ns"]
        clocks.append(timing)
        prev = n
        points.append(dict(frontier=n, input_sha256=sig,
                           output_ids_sha256=digest(struct.pack("<128i", *row["output_ids"])),
                           pp_logits=row["prefill_logits_sha256"], tg_logits=row["decode_logits_sha256"]))
    return dict(witness=points, policy=policy, restore=[r["method"] for r in restores],
                log_sha256=digest(stderr.encode()), walk_sha256=digest(stdout.encode())), clocks


def verify_build(plan, files, *, http=False):
    require(not json.loads(files["masked-build-exit.json"])["exit"], "masked build failed")
    caches = []
    switch = "LIE_SPARK_QSA_MULTISLOT_PREFILL"
    for mode in ("OFF", "ON"):
        identity = json.loads(files[f"identity-{mode}.json"])
        require(identity["build_id"] == plan["commit"] and identity["engine"] == "qwen4exp-cuda"
                and (identity["ownership"] == "lie-owned-c17-cuda" and not identity.get("synthetic")
                     if http else not identity["synthetic"]), "wrong private build")
        for stem in ("flags", "executor"):
            flags = files[f"{stem}-{mode}.txt"]
            require((f"-D{switch}=1" in flags) == (mode == "ON")
                    and all(f"-DLIE_SPARK_QSA_{name}=1" in flags
                            for name in ("NATIVE_SCORE", "NATIVE_SELECT", "REFINE_PREFILL")),
                    "selector or prerequisite")
        cache = files[f"masked-{mode}.txt"]
        entry = f"{switch}:BOOL={mode}"
        require(cache.count(entry) == 1, "missing or duplicate CMake option")
        caches.append(cache.replace(entry, switch))
    require(caches[0] == caches[1], "options differ beyond the prefill selector")
