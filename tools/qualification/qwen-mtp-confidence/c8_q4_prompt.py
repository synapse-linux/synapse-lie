#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare integrated Q4 C8 prefill independently of the AR and MTP decoders."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

BUILD = "3a881efe662b4fe5cdf0bc008d87164b7aca5485"
LABEL = "g01-q4-c8-prompt-20261217-r1"
PARENT = "g01-q4-profile-routing-20261217-r1"
INPUT = "c360a9abfa70de9670e28497b91a44b289b586a8be790b6ae1e82ed8f92546c9"
ORDER = ("ar-off-a", "mtp-on-a", "mtp-off-a", "ar-on-a",
         "ar-on-b", "mtp-off-b", "mtp-on-b", "ar-off-b")
SWITCH = "LIE_DIAG_QWEN_Q4_C8_F32_PREFILL"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ids(values):
    return sha256(struct.pack(f"<{len(values)}i", *values)).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def commands(dest, model):
    bench = str(dest/"bench")
    masked = dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    work = [dict(argv=[bench, "--build-info"], timeout_s=15, env=masked, name="preflight-bench")]
    env = dict(LIE_DIAG_QWEN_BATCH_ADAPTIVE_COHORT_GATE="1", LIE_DIAG_QWEN_BATCH_ADAPTIVE_SECOND_DRAFT="0",
               LIE_DIAG_QWEN_BATCH_TWO_DRAFTS="0", LIE_DIAG_QWEN_BATCH_WITNESS="0",
               LIE_DIAG_QWEN_MIXED_GATE_ORDER="1", LIE_DIAG_QWEN_ROUTING_SLEEP_WAIT="1",
               LIE_QWEN_GDN_PREFILL_FUSED="1", LIE_QWEN_MTP_DS4_DEPTH="2",
               LIE_QWEN_Q4_DEFER_RESIDUAL="1", LIE_QWEN_Q4_MXFP4_WIDE_DOWN="1",
               LIE_QWEN_Q4_PP2048_EPILOGUES="0", LIE_QWEN_Q4_WIDE_MIXED_TILES="1",
               LIE_QWEN_Q4_WIDE_PAIR="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for name in ORDER:
        mode, variant, _ = name.split("-")
        args = [bench, "--suite", "core", "--model", model, "--tokens-file",
                str(dest.parent/PARENT/"tokens.json"), "--context", "16384", "--users", "8",
                "--prefill-chunk", "2048", "--prefill-capacity", "2048", "--warmups", "0",
                "--repetitions", "1", "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0",
                "--diagnostics", "--timeout-ms", "160000", "--ignore-eos", "--tg", "128",
                "--output", str(dest/(name+".jsonl")), "--report-output-drift"]
        if mode == "mtp":
            args.append("--mtp")
        args += ["--cohort-length", "2048", "--cohort-stride", "2048",
                 "--rope-scaling", "native", "--thinking", "on"]
        work.append(dict(argv=args, env={**env, SWITCH: str(int(variant == "on"))},
                         name=name, timeout_s=195))
    return work


def extract(root, name, corpus):
    rows = list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines()))
    def events(event):
        return [r for r in rows if r["event"] == event]
    mode = name.split("-")[0]
    identity, = events("identity")
    expected = dict(build_id=BUILD, mode=mode, suite="core", execution="shared-reactive-core",
                    users=8, cohort_kind="physical-token-cohort", input_kind="physical-token-cohort",
                    cohort_prompt_tokens=2048, cohort_stride_tokens=2048, context_capacity=16384,
                    output_limit=128, warmups=0, repetitions=1, prefill_chunk=2048,
                    prefill_capacity=2048, diagnostics_enabled=True, reasoning_mode="on",
                    cache_policy="off", live_session_cache=False, ssd_quota_bytes=0,
                    prefix_cache_bytes=0, rope_scaling="native", eos_policy="ignore")
    require(rows[-1] == dict(event="complete", exit_code=0) and expected.items() <= identity.items()
            and identity["generation"]["temperature"] == 0 and bool(identity["mtp_model"]) == (mode == "mtp"),
            name+" workload")
    storage, = [l for l in (root/(name+".stderr")).read_text().splitlines()
                if l.startswith("LIE_QWEN_ROW_STORAGE ")]
    fields = dict(term.split("=") for term in storage.split()[1:])
    require(all(fields[k] == "0" for k in ("selected", "reused", "copy_ns", "reader_status", "close_status")),
            name+" unexpected row backing")
    dispatch, = events("kernel_dispatch")
    sample, = events("sample")
    pp = sample["prefill_attention_dispatch"]
    require(dispatch["kernel_plan"]["host_dispatch_observed"] and pp["exact"] and not pp["overflowed"]
            and not pp["pending"] and pp["confirmed_batches"] == 8 and pp["unconfirmed_batches"] == 0
            and pp["confirmed"]["attention_rows"] == 196608, name+" prefill counters")
    times = sample["diagnostics"]
    require(times["valid"] and sample["users"] == 8 and sample["output_tokens"] == 1024
            and not sample["warmup"] and min(times["prefill_ns"], times["decode_ns"]) > 0
            and times["prefill_ns"] + times["decode_ns"] <= sample["wall_ns"], name+" clocks")
    jobs, inputs = events("job"), events("input")
    require([j["user"] for j in jobs] == [r["user"] for r in inputs] == list(range(8)), name+" user order")
    counts, outputs = [], []
    for u, (job, row) in enumerate(zip(jobs, inputs)):
        part = corpus[2048*u:2048*(u+1)]
        require(len(part) == 2048 and part == row["physical_ids"] and
                row["physical_ids_sha256"] == ids(part), name+" slice")
        require(job["finish"] == "length" and job["prompt_tokens"] == job["prefill_tokens"] == 2048
                and job["prefill_calls"] == 1 and job["cached_tokens"] == job["live_cached_tokens"] ==
                job["ssd_cached_tokens"] == job["checkpoint_replayed_tokens"] == 0 and
                job["decode_calls"] + job["mtp_accepted_tokens"] == job["output_tokens"] ==
                len(job["output_ids"]) == 128 and
                0 <= job["mtp_accepted_tokens"] <= job["mtp_drafted_tokens"] and
                (job["mtp_drafted_tokens"] > 0) == (mode == "mtp"), name+" row accounting")
        counts.append([job[k] for k in ("decode_calls", "mtp_drafted_tokens", "mtp_accepted_tokens")])
        outputs.append(ids(job["output_ids"]))
    require(sample["decode_batch_rows"]+sample["decode_single_calls"] == sum(x[0] for x in counts),
            name+" decode rows")
    return dict(outputs=outputs, counts=counts, dispatch=pp["confirmed"], batches=sample["decode_batches"],
                singles=sample["decode_single_calls"], pp_ns=times["prefill_ns"], tg_ns=times["decode_ns"],
                wall_ns=sample["wall_ns"], raw=digest(root/(name+".jsonl")))


def review(root, pin):
    require(digest(root/"plan.json") == pin, "plan")
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / LABEL
    require(plan["label"] == LABEL and plan["work"] == commands(dest, plan["model_assets"]["qwen_q4"]["path"])
            and digest(root/"bench") == plan["assets"]["bench"]["sha256"], "scope")
    path = (root.parent/PARENT if root == dest else root.parent.parent/PARENT/"remote")/"tokens.json"
    require(digest(path) == INPUT == plan["tokens_sha256"], "input")
    corpus = read(path)
    require(len(corpus) == 20480 and len({ids(corpus[i:i+2048]) for i in range(0, 16384, 2048)}) == 8,
            "unique physical slices")
    trials = {}
    for step in plan["work"]:
        name = step["name"]
        cmd, code = (read(root/f"{name}-{s}.json") for s in ("command", "exit"))
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                   TMPDIR=str(dest), **step["env"])
        require(cmd == dict(argv=step["argv"], env=env) and code["actual_exit_code"] == 0 and
                not code["error"] and code["peak_cpu_mc"] <= 100000, name+" exit")
        if name in ORDER:
            trials[name] = extract(root, name, corpus)
    return trials


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
