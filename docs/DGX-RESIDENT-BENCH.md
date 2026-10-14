# Original-model resident benchmark trials

The CUDA bench now supports `--warmups N --repetitions N`, with one weight load
and one fixed I/O pool per process, followed by fresh sessions for every trial.
This makes repeated whole-engine comparisons practical without ~128 s of loading
between observations. It changes no numerical kernel, public executor ABI or
inference thread count. MTP and vision remain with the other fork.

## Completed 8K/C1 observations

The dedicated .158 GB10 runs the original 48-layer checkpoint, revision
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`. Capacity 262144, chunk 2048, int8 KV,
32 greedy outputs, seed 1234/top-k 20/top-p 0.95, no MTP or prefix-state reuse.
Each arm loads once and executes one explicit warmup followed by five measured
trials. All 18 output sequences match the previous reference's 32 IDs. PLE data
uses buffered sparse filesystem reads; cache state is uncontrolled. The same
repetitive physical prompt is used in serial arm order1→16→64.

| Fixed I/O workers | Single load s | Prefill median token/s | Observed prefill min–max | Decode median token/s | Observed decode min–max |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 126.754930 | 1997.920243 | 1995.314638–2002.189432 | 29.622431 | 29.177060–29.819889 |
| 16 | 128.929422 | 1995.161654 | 1993.047685–2000.433199 | 28.653780 | 28.506426–29.359690 |
| 64 | 127.356637 | 1991.177327 | 1985.284016–1998.977415 | 28.341450 | 28.221289–28.877386 |

These are five observed samples per arm, not confidence intervals or proof of
statistical significance. Prefill includes sampling/readback/scheduling. Decode
uses 31 inter-output intervals, excluding the first output; generation wall
includes prefill. Load, shared setup and each fresh session's setup/retirement
remain separate. See the [full18 timing rows](benchmarks/2026-10-03/dgx-resident-bench/measurements.csv),
[raw records, startup and measured distributions](benchmarks/2026-10-03/dgx-resident-bench/measurements.json)
and [qualification receipt](benchmarks/2026-10-03/dgx-resident-bench/verification.json).
Individual native report tables are also retained for each worker count.

![Resident trials and observed ranges](benchmarks/2026-10-03/dgx-resident-bench/benchmark.svg)

## Effect of warming and I/O policy

The first 1-worker trial measures1814.99 prefill /23.56 decode token/s; its five
subsequent trials are faster. The measured prefill medians of1/16/64 workers are
close, while more workers do not improve measured decode on this repeated
workload. The preceding [single observations and read profile](DGX-PLE-POOL.md)
establish actual parallel preads and lower PLE-boundary gaps in that window;
they do not establish a universal 11%/24% throughput gain or an optimal default.

Every trial creates new KV, GDN, ngram, graph/session and sampler state. Warming
here includes GPU/allocator/host/filesystem effects; it does not mean reusing an
accepted prompt prefix. No cache-drop, physical SSD bandwidth, cold-cache control,
randomized arm ordering or new reactive-versus-nonreactive control is measured.
Default 16 remains the existing bounded read policy, pending broader workloads;
64 is not a demonstrated improvement. One creator/inference owner (plus the fixed I/O workers) and the
existing reactive dependency/credit path are preserved. This campaign makes no
native GPU batching or HTTP responsiveness claim.

## CLI and records

```sh
synapse-lie-bench --model /path/to/model --tokens prompt.tokens \
  --context 262144 --chunk 2048 --output-tokens 32 --concurrency 1 --kv-bits 8 \
  --temperature 0 --seed 1234 --top-k 20 --top-p .95 --io-workers 16 \
  --warmups 1 --repetitions 5 --memory-budget-mib 98304 --output trials.jsonl
synapse-lie-bench-report.py trials.jsonl --output reports/trials --no-plots
```

Total trials are bounded to 128. The flags opt into JSONL
`synapse-lie.cuda-bench.v2`; no flags retains the legacy v1 single-run format.
`loaded` owns the one `load_ns` and `shared_setup_ns`. Each ordered trial has an
explicit index/warmup flag, fresh setup/generation/retirement and a completion
record. The final completion includes actual trial count and full campaign wall.
Failure/cancellation stops subsequent trials. Generators, loans, flows and
sessions retire before the next trial; a failed close retains borrowed shared
owners until process exit. Loading and each generation have separate timeouts.

The reporter validates complete ordered campaigns, bounded timings/counts,
settings and physical input. It rejects failed, missing, duplicate or reordered
trials as a whole, including failures in warmups. It retains all raw samples,
computes median/min/max only from explicit measured trials per peer, and never
pools peer counts. The shared input is retained once in summary JSON to avoid
multiplying a long prompt by the trial count. `campaign.csv` reports loading;
`runs.csv` labels per-trial loading `shared-campaign`. `distributions.csv` contains
all measured values. Optional SVG/PNG export remains offline; no dependencies
were installed on .158. See the [record and timing contract](CUDA-BENCH.md).

## Qualification, failures and retirement

Production capsule `b3925015b57b9f01` builds a fresh optimized executable,
SHA256 `f4c98d8f03c7af028c30e0e8294df850a2ee29f844ea5382248e9ef6eb3e2a83`.
Follow-up capsule `4e384ab0df5535d2` changes only report/test handling of shared
inputs and figures; `fe829486dcd1b6d8` also flushes test stdout before deliberate
fault diagnostics/forking. Production sources remain unchanged in both.

Native Debug and ASan/UBSan suites pass 41/41. The changed fixtures exercise one
weight load/owner/pool, fresh states, empty queue before subsequent sessions,
second-trial failure, interruption between trials and pinned-owner retention on
close failure. Synthetic CUDA C1/C2 resident execution plus memcheck/initcheck
pass. Final focused Debug/ASan checks pass 2/2, including 19 Python report cases
with 2 optional Matplotlib skips. Real CPU-stub and synthetic GPU JSON records
also pass the reporter, visibly separate from original-weight inference.

Initial CUDA compilation exits 2 from a local-variable collision hidden by the
CPU-stub branch; the corrected native build passes. The first collector exits 1
because combined fixture stdout/stderr interrupts buffered JSON. The fixture
now flushes successful records before injecting failures; corrected collection
passes without rerunning original inference. Both failures and their actual
exit codes remain in local evidence.

All three original arms and the model-window controller exit0. The pinned
TensorFold reference is restored healthy/idle with full Config/HostConfig/Image/Id
and canonical mount entries preserved. After-inspect payloads are saved before
comparison. Model peaks are GPU 67 C/platform 77.3 C; minimum MemAvailable is
40559665152 bytes. At 1791012411266629230 ns, final postflight verifies 62 recorded
owned identities absent, all four 658-file source capsules unchanged, the same
lease free and 180 collected files by hash. No .157, dependency installation,
host tuning, publication or inter-thread ACK is involved.

The overall TensorFold performance target remains unmet. No new 128K/256K/1M,
quality, concurrency or matched TensorFold HTTP comparison is qualified here.
Remaining engine work includes HC fusion/writeback reduction, GPU sampling,
native batching/shared workspace and tokenizer/shared-client binding. Previous
thermally stopped 128K evidence remains incomplete.
