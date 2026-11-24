<!-- SPDX-License-Identifier: MIT -->
# Original-model attention-mask observer preparation — R427

The private observer is implemented and linked to the selected R420 captured
client. This block uses no GPU or original-model inference. It supplies no
actual model-mask overlap, loaded-module, throughput or quality result. R420
remains the normal bench/server reference and R426 the latest closed GPU window.

## Actual boundary and invariants

The existing call chain is `Executor::Attention -> rocm::WmmaCausalAttention ->
lie_hip_qwen_attention_wmma -> hipLaunchKernel`. The selected executor object
is identical to the qualified R406 object. Source inspection finds PP2048
already eager: the graph predicate requires `!prefill_phase && n<=kVecBatch`.
The shared `s_.mask` scratch is reused by the next attention layer.

The private captured-client extension is enabled only by
`LIE_DIAG_ATTN_MASK_DIRECTORY`. Its C17 owner bounds the state, borrowed buffers,
call ordinals, serialization and sticky failures. The host-only HIP bridge
forwards the original entry once, with every original argument and refusal
pointer, and preserves its actual boolean result. The launch wrapper forwards
the actual kernel once and preserves its HIP status. It then independently
checks the actual sparse early/late symbol, all ten launch arguments and
grid/block/stream/LDS; the counter's three arguments and by-value plan have
their own checks. Static linked relocations verify all three call edges.

For each selected accepted call, guard upload, whole-mask before copy,
read-only integer counter, whole-mask after copy and count/guard copy are
ordered on the original stream. Synchronization precedes device free and
host-buffer reuse. An unretired stream retains both buffers and the outstanding
ticket until process exit; successful model completion cannot free them or
turn the failed diagnostic into success. Wrong-owner/stale callbacks do not
release the ticket. Generation numbers remain distinct across recorder sessions.

Unexpected capture fails the diagnostic without injecting counter/copy commands
into the graph or changing the original enqueue/refusal result. No numerical
fallback, graph disable, model mutation, precision change or timing correction
is introduced. A nonzero client exit is preserved; a diagnostic failure can
only change a successful final client exit to1.

## Bounded archive and independent replay

The frozen geometry to be used by a later model window is2048 rows/pitch2050,
12 attention call ordinals at each of8K/32K/128K/256K. The ABI does not expose
layer identity: an ordinal must not be presented as a layer number.

`masks.bin` stores all48 expected records, each with its complete before/after
mask, pointer/shape/launch witnesses and3,584 integer counts plus two guards.
The fixed upper size is1,612,881,280 bytes; reusable host workspace is33,601,544
bytes and owned device counter storage14,344 bytes. An exclusive directory/file
open preserves prior results. The separate metadata retains actual client exit,
first sticky error and diagnostic-only/timing-unusable flags.

The independent Python reader reuses the qualified whole-row arbitrary-precision
bitset oracle, not the GPU word loop or synthetic input recipe. It checks every
raw word, guard, count, ordinal, pointer span, specialization and footer. Complete
single/pair/quad block-visit totals can inform a later grouping hypothesis; they
do not predict latency or establish numerical attention equivalence.

## CPU and static qualification

- Three focused CTests pass, including ASan/UBSan/LeakSanitizer.
- Normal and sanitized modes each pass591 CPU checks and42 injected bridge
  failures, including wrong actual launch operands/geometry/status, duplicate
  and missing launches, capture, allocation/transfer/free failures, changed masks
  and guards. The ordered call sequence and exact original forwarding verify.
- The independent reader rejects65 corrupted archives/metadata and validates
  all56 counts in the native C17 writer's asymmetric CPU fixture.
- The private binary retains all35 R420 numerical images byte-for-byte and adds
  only the exact counter image already qualified by R426. No numerical module
  was rebuilt. Original R420 bench/server/captured hashes remain unchanged.
- Masked build-info exits0. It is identity evidence, not model execution.

The first CPU build's unused mock counter error and the initial LSan sandbox
failure remain saved. The unchanged sanitizer binaries pass outside that
sandbox; no sanitizer or host safety setting was disabled. Local build/test
thermal observation stays below98C, with final CPU-test peak95C and private
link/build peak82.375C. GPU visibility is masked throughout.

Private binary:
`build/q2-attention-mask-observer-r427/synapse-lie-bench-attention-mask-observer`,
SHA256 `b140d91e3923a901acf114238e4263b926439216e667010f33efe020d863822f`.

Remaining: complete the run-level review, freeze a bounded original-model window
against R426 strong/release, then qualify all48 real records/172,032 counts,
actual loaded images, stream lifetimes and original route/output checks. No
smaller-query attention variant is implemented or selected here. Diagnostic
timings remain unusable for PP/TG;2300PP/37 ordinary AR and original precision/
task-quality gates remain open. MTP optimization remains paused.

[Source, command, image and CPU receipt](../../../../../development/validation/qwen-attention-mask-observer-preparation-2026-10-26.json).
