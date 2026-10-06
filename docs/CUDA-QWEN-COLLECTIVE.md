<!-- SPDX-License-Identifier: MIT -->
# Shared collective Qwen executor

The additive `lie/cuda_qwen_collective.h` ABI1 connects the original shared
buffer/GDN/State ownership to a C17 forward path. `synapse-lie-bench` selects
it with `--gdn-flow collective`. Model execution and mutable State ownership
live in the core; the client handles request selection, sampling and reports.
The HTTP layer is not involved.

## Execution and ownership

One existing CUDA queue executes a layer's decode pre-MoE work, prompt
pre-MoE work, then one joined MoE. Decode uses the complete active cohort;
prefill preserves per-State segments and 256-row attention tiles. GDN prompt
temporaries use exact rows, with Y acquired after front and retired after
back. HC branches remain deferred until their consumer. Sparse PLE uses the
shared pipeline, pinned original buffers and optional keyed read-ahead.

`begin` copies caller window/token metadata and starts bounded PLE futures.
`step` stages ready I/O, embeds, submits one complete layer, finishes, or
queries actual completion. Waiting for I/O/device work does not block the
owner thread; callers use the shared pipeline notification, completion fd
and watchdog. This adds no inference worker or compute stream. One layer is
the submission quantum; callback/thread count establishes no speedup.

`READY` exposes completed DEVICE logits. `accept` commits every input row
and starts a second completion frontier, which may also cover prior sampling
DMA on the same queue. Only completed commit publishes accepted positions and
ngram history. All pending decode contexts must participate in the next
decode cohort. GDN pointer/window/acceptance HOST descriptors stay owned until
the device consumer completes.

An IDLE reset clears CONV/REC/PLE state and EOS history, retires pending rows
and shrinks caches to initial capacity. Cancellation or partial submission
poisons the whole mutable cohort. Checked close drains before retirement and
retains its handle if I/O/device retirement fails. External weights, memory
and pipeline must remain alive until close succeeds.

Current scope is text, affine4 weights, BF16 or KV8, world size one and up to
16 physical States. The benchmark retains at least five original States,
depth six and the configured prompt window. It suppresses EOS before output
publication and accepts complete AR windows. Speculative prefix acceptance,
MTP and vision algorithms are outside this entry point.

## Benchmark and reports

Use the existing model/token inputs and admitted memory budget with
`--gdn-flow collective`. Explicitly preserve the comparison's `--chunk`,
`--context`, `--output-tokens`, `--concurrency`, KV format, I/O workers,
sampling parameters and EOS policy. `--chunk` is the shared prompt row budget;
decode rows are additional. Context must cover input, requested output and
the seven-row replay margin. `--prefill-heads` is rejected: this path projects
the selected prompt endings, as in the original flow.

The v1/v2 JSON records remain consumable by `tools/bench-report.py` for CSV,
JSON and plots. `gdn_flow` prevents combining collective and older algorithms
in one resident aggregate. `collective_*_bytes` describes one shared resource
group; `session_*_bytes` is its compatibility alias, not a per-user charge.
Sampler/client storage is additional. Native memory observations are retained
and a failed allocator observation rejects the report.

`prefill_window_ns` and `decode_window_ns` are shared-round wall times,
including I/O/submission. Requests in one round overlap; these times cannot
be added into GPU utilization. Existing token timestamps support TTFT and
decode throughput. Submission counters do not establish numerical success
or a reactive performance benefit.

## Qualification and remaining work

The focused `qwen-collective-owner-cpu` CTest passes in GCC Debug and with
ASan/UBSan/LeakSanitizer. It runs actual C17 owners and primitive validators
against inert DEVICE endpoints: 257/3-row segmented prefill, cache growth,
mixed decode/prefill, pending replay, read-ahead, reset/shrink and four
failure/cancellation boundaries. The actual client compiles against the HOST
CUDA interface. All 22 report tests pass using fabricated data. No numerical
CPU model forward is used.

Commands, actual exits and failed preparation attempts are retained under
`evidence/collective-integration-dev-r1` and
`evidence/collective-integration-san-r1`. The first sanitizer test could not
run LeakSanitizer under sandbox ptrace; the same instrumented binary passes
outside ptrace. These checks are HOST ownership/format evidence only.

The next gate is fresh CUDA SDK compilation and original-weight comparison
on .158. No new model result, memory-fit result or throughput is claimed.
Full algorithm acceptance also requires original synthetic warmup/cut,
MemoryGate/eviction and complete shared prefix/request/output policy. The
bench's repeated request warmups currently differ from original startup.
LIE fault/status observations add work that must be included when comparing
uninstrumented PP/TG against the frozen original. MTP/vision remain in their
separate forks. Do not repeat historical exhaustive constructor campaigns
unless a relevant regression or change justifies them.
