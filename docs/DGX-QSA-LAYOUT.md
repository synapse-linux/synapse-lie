# Restoring the original QSA score layout

The subsequent [router rounding correction](DGX-ROUTER-ROUNDING.md) identifies
the selected4K upstream counterexample and passes921 observed model fields
after restoring the original instructions. Timings and the failed128K gate
below remain the preserved pre-router baseline.

The native scoring port now restores the original 64-block CTA tile, four
warps and eight contiguous dimensions per lane. Its eight register row groups
reuse each query head, preserving the per-score FMA, half-warp reduction,
head accumulation and division order. This is conversion of the original
execution choice; it adds no C17 thread, allocation, host wait or public ABI.
The shared reactive, ownership and completion sources remain unchanged.

The current original `_scores` AST equals the retained MIT-derived function.
The v0.6.1 generated layout is `sizePerThread=[1,8]`,
`threadsPerWarp=[2,16]`, `warpsPerCTA=[4,1]`, tensor64x128, four warps,
one CTA and256 shared bytes. The independent original cubin SHA-256 is
6319c27fd36505b2e82c4e314fffb389e742ca89a58e42e7e60b62006c417d6d.
Original source/caches are not patched for this comparison; the complete
imported815-file original retains its licenses and pins.

## Operator qualification

Source capsule6c592c7d38d9b314 verifies391 files. Of179 production/build files,
only `kernels/cuda/qsa_score.cu` changes; the other178 hashes match the preceding
qualified runtime. Debug, Release and ASan/UBSan each pass seven focused CTests.
The CUDA build, ordinary small/stress/long suites, each suite under memcheck,
initcheck, racecheck and synccheck, and24 mixed-mode GPU guard cases all exit0.
All20 qualification arms and the controller exit0.

The17 ordinary synthetic cases cover sparse/dense transitions, unaligned
chunks, incomplete64-block tiles,256K and1M capacity, all three rotary modes,
wider cancellation inputs, graph replay and numerical/position faults. The
four sanitizer repeats bring this to85 case executions. Each compares scores
byte for byte to the current original cubin, with exact selection/chunk/replay
checks. The unchanged pool is checked separately against a historical MIT
pool cubin; that control does not qualify the current original pool ABI or
vision. The independent FP64 GPU formula remains a supplementary arithmetic
check; no exactness criterion or fault guard is relaxed.

One-million-position geometry is synthetic operator evidence, not an extension
of the model's262144-position configuration or long-context quality acceptance.

## Full matched AR controls

The native and unchanged original use131072 physical input tokens, context
capacity262144,2048-token prompt chunks, int8 KV, one request and256 AR output
tokens. Drafting is disabled; sampling runs on the GPU with temperature0,
top-k20,top-p0.95,seed1234. Native loading uses16 I/O workers. The original
five-slot MultiDecoder remains eager. Neither original HTTP nor its service
configuration is changed.

|128K control|Native|Unchanged original|
|---|---:|---:|
|Prefill, tok/s|1723.176|2346.690|
|Decode, tok/s|25.898|31.136|
|Complete256-output sequence|Equal|Equal|

These are one fresh serial paired trial, not a stable-gain estimate. The
preceding native control measured1600.903 tok/s prefill; the current value is
7.64% higher across campaigns. Filesystem/thermal history is uncontrolled,
so this difference alone does not isolate layout cost. Performance parity
remains open, along with HC fusion, multi GDN/attention, pending branch/buffer
reuse, next-chunk PLE reads and complete batch/mixed forward. The
[prior source/trace audit](DGX-EXECUTION-PATH.md) remains a frozen baseline.

The64-token prose control uses temperature1 and one resident warmup plus five
measured trials per backend, each with256 AR outputs. All12 full output
witnesses match. Native/original median prefill is335.234/338.350 tok/s and
decode30.230/35.677 tok/s. Full trial values and source-bound raw JSONL remain
in the preserved evidence. This short prompt does not exercise sparse scores.

## Actual long-context numerical gate remains open

Read-only observers capture the last row, position131071, of all12 attention
layers in the physical128K prompt. They compare72 actual fields: BF16 query,
the entire consumed pooled-key prefix,32768 F32 scores,2048 selected token
IDs, count and sparse flag per layer. All36 native status fields are zero.
Both completed model arms retain the same first output, token16.

Only24/72 fields match: counts and sparse flags. Query, pooled keys, scores
and selected IDs differ in each layer. The earliest mismatching block within
these captured pooled prefixes is652, covering token positions2608–2611;
this is not the identified first divergence of the entire model forward.
Queries and pooled keys differ before scoring, so matching the score kernel
at equal inputs does not close upstream model conversion. The diagnostic
quality controller correctly exits125 despite the equal generated token.

The initial original observer exits1 before saving its fields because its
assertion assumed a65536-score stride. Current original capacity reserves
seven additional cache positions:262151 positions,65538 score entries;
the native AR stride is65536. Correcting only the observer assertion preserves
all numerical functions and consumed32768-score comparisons. The corrected
attempt reuses the successful native observation with180 identical compiled
source files, a verified observer executable and108 file hashes. Both failed
controllers and the original assertion traceback remain recorded. No tolerance
is introduced and no numerical failure is promoted to acceptance.

A separate actual-input replay verifies all393216 F32 score values from these
12 original layer captures byte for byte. Native and reloaded current-original
cubins both match the actual original model scores, and the pooled inputs
remain unchanged. A follow-up also matches all24576 original selected token
IDs and all count/sparse flags at position131071/context131072, under the same
six GPU test modes. Release, host ASan/UBSan with leak detection, memcheck,
initcheck, racecheck and synccheck all pass; build plus six GPU arms/controller
exit0. It loads captured numerical witnesses, with no model weights or
CPU model forward. All179 qualified production hashes remain identical.

For this isolated replay, position131072 has the same32768 complete blocks as
the observed row131071 but completes no new four-key pool block. This avoids
recomputing/mutating imported pooled keys. The query and keys themselves are
unchanged actual model bytes. The score-only receipt remains separate. The
subsequent score/selection replay
restores position131071 and context131072 before selecting, with72 immutable
original input/output-file hashes. These results close scoring and selection
at these equal real inputs; the full-model input/query/pool/selection differences
above remain failed gates.

The next conversion work must locate the differing long-context frontier and
restore the original branches, fusions and buffer reuse before reorganization.
Full output ID equality and the improved observed prefill rate do not establish
full numerical or execution parity.

## Retained receipts and ownership

[Operator qualification](benchmarks/2026-10-04/dgx-qsa-layout/qualification.json),
[all short timings](benchmarks/2026-10-04/dgx-qsa-layout/prose-times.json),
[all128K timings](benchmarks/2026-10-04/dgx-qsa-layout/128k-times.json),
[actual field failures](benchmarks/2026-10-04/dgx-qsa-layout/capture-fields.json),
[actual-input exact scoring/selection replay](benchmarks/2026-10-04/dgx-qsa-layout/equal-input.json)
and [source/layout inspection](benchmarks/2026-10-04/dgx-qsa-layout/layout-inspection.json)
remain distinct gates. Raw local and .158 evidence retain every original input,
output, log, traceback and actual exit status.

Main collection verifies435 files/seven capsules, postflight290 retired owned
identities including collector retirement; the actual-input follow-up verifies
62 files/five capsules, postflight62 retired identities. Both archives and every
extracted hash pass locally. Final metadata independently retires each postflight
supervisor. GPU/lease free; reference STOP with full configuration/image/mounts
preserved.1557 monitor samples peak at GPU77 C/ACPI87.6 C, minimum reported GPU
thermal margin9 C, zero violations. No service restart, installation, tuning,
foreign process signal, model alteration or publication occurs.

The [current source audit](benchmarks/2026-10-04/dgx-qsa-layout/source-audit.json)
re-verifies all815 original files and all179 current compiled production hashes.
Run `python3 -B tools/tensorfold-execution-audit.py --qsa64 --output <path>`
for this explicit qualification; the preceding source audit remains historical.
