<!-- SPDX-License-Identifier: MIT -->
# CUDA query and cache preparation

## Vision MODE2 source handoff — 2026-10-09

The pinned `image_rows.py::rope_axis` uses t/h/w image coordinates only while
`pos < length`; after that it uses the text coordinate `pos + DELTA`. Current
`attn_prep.cu::prep_row` MODE2 reads `a.rope[pos*3+i]` unconditionally, while
its C contract requires an empty delta span in MODE2. The source therefore
does not yet reproduce text-after-image rotary unless another owner fills
every suffix coordinate equivalently. No such binding was established by this
audit. The finding was sent to the main coordinator for the separately owned
vision fork. It does not affect the selected text-only MODE0 comparison, and
no GPU test or vision source edit was made here.
[Source-bound handoff receipt](benchmarks/2026-10-09/vision-mode2-rotary-source-gap.json).

The [current KV4 source conversion](ALGORITHM-PARITY.md#four-bit-kv-source-conversion)
adds original four-bit quantization and packed cache stores to BITS0/8 and
rotary MODE across standalone/guarded/multi/storage dispatch, retaining the
existing stream/loan contract. The integrated benchmark now compiles and links
on `.158`; KV4 numerical and contract tests remain deferred. This build
supersedes earlier compilation deferrals below; historical execution results
retain their original scope.

The later [complete producer source](CUDA-ROTARY-PRODUCERS-SOURCE.md) restores
original projected-partner reads and independent normalization/BF16 rounding
before RoPE, replacing the preceding normalized-channel shuffle. Four-channel
vector input preserves public aligned4 loans. Current generated/numerical and
performance acceptance remains open; these changes are uncompiled/unrun.

The optional `lie_cuda_attn_prep` numerical library prepares projected Q/K/V
and indexer rows through a checked C17 interface. It implements RMSNorm,
rotate-half RoPE and optional H32/int4/int8 cache encoding without importing the
TensorFold runtime. Query projection, attention reduction, output gating and
projection, model/state ownership and serving remain separate components.

## Contract and supported geometry

`include/lie/cuda_attn_prep.h` declares ABI 1 for the current model geometry:
24 query heads, two KV heads, dimension 256; four indexer query heads, one raw
indexer key head, dimension 128; rotary half 32. Input projected rows contain
13952 BF16 elements: interleaved query/gate head pairs, keys, values, indexer
queries and raw indexer keys. This primitive does not read or validate gates;
the later attention gate must validate its own inputs/results.

Rows are 1..65535; `rows <= context <= capacity <= 1048576`. Capacity determines
cache extent; context bounds the current dynamic device-position window. This
operator extent does not extend the checkpoint's 262144-position configuration
or prove long-context model quality. Bits may be 0 (BF16 cache), 4 (packed int4)
or 8 (int8 cache). The new int4 path is source-integrated, not yet numerically
qualified. Norm epsilon must be finite in [1e-20,1].
All used spans must be aligned to four bytes and pairwise disjoint. Unused scale
or rotary spans must be empty, rather than aliases to unrelated buffers.

| Span | Representation |
|---|---|
| position | Device U32 cache-token start |
| projected | BF16 `[rows,13952]` |
| q_scale, k_scale, i_scale | F32 `[256]`, `[256]`, `[128]` |
| inv_freq | F32 `[32]` |
| rope | Optional I32 `[capacity,3]`, absolute cache-token t/h/w history |
| delta | Optional I32 `[1]`, signed text-after-image rotary offset |
| q, iq | BF16 `[rows,24,256]`, `[rows,4,128]` |
| k, v | BF16 or I8 `[capacity,2,256]`, or packed U8 `[capacity,2,128]` for int4 |
| k_scales, v_scales | FP16 `[capacity,2,8]` each, int4/int8 modes |
| index_keys | BF16 `[capacity,128]`, unnormalized keys for QSA pooling |
| status | Device U32 aggregate fault word |

C17 validates geometry, extents, overflow and aliases before any enqueue. The
caller owns allocations, current device, stream and completion. Enqueue resets
status and submits the preparation kernel on that stream, without allocation,
host wait, extra thread or frontier publication. A capture borrows addresses
and shapes, and rereads device position/offset/history when replayed.

## Candidate cache ownership and failures

Only cache slots `[position,position+rows)` can change; committed prefix and
unused suffix bytes remain untouched. Q and IQ are candidate row outputs.
A numerical fault prevents stores from that head, but other heads may already
have written candidates. Neither failure nor cancellation authorizes use of
those candidates or a partial state commit. Require successful device completion
and status zero before any use/publication. Retain all borrowed buffers through
completion after cancellation or partial enqueue errors.

| Status bit | Cause |
|---|---|
| 1 | Dynamic position window outside context/capacity |
| 2 | Nonfinite consumed input, normalization, rotary or transform result |
| 4 | Rotary coordinate outside [0,16777215] |
| 8 | Quantized scale cannot be represented as finite FP16 |

A zero group has FP16 scale zero and zero codes, as in the numerical reference;
zero is allowed. Finite BF16 values whose H32 scale overflows FP16 are refused,
even though their input type could represent them. Fault testing here is numeric
validation, not physical GPU fault recovery.

The additive `lie_cuda_qsa_score_guarded_enqueue` consumes an immutable upstream
U32 status, disjoint from every used scoring span. A nonzero word sets pool
status bit 16 and suppresses all key/query/pool/score reads and writes. The
existing guarded selector then reports upstream bit 4 and preserves IDs with
zero count/sparse. This gives a same-stream chain from preparation through QSA
without a CPU completion gate between its stages. A shared reactive completion
ticket and whole-model frontier commit remain the owner's future responsibility.

## Numerical path

Q/K/indexer queries use F32 RMSNorm with direct F32 scale vectors, then a BF16
boundary, rotate-half RoPE and another BF16 boundary. Raw values and raw indexer
keys come directly from projected BF16 rows. RoPE supports cache positions,
cache positions plus a device offset, or interleaved t/h/w positions using
section_h/section_w (model 11/10). Absolute history matches QSA pooling and keeps
chunk boundaries independent of rotary indexing.

For int8 caches, queries and keys share the orthonormal H32 basis. Values are
also stored in that basis; attention must apply H32 to its final weighted value
sum. `kernels/cuda/kv_math.cuh` isolates reusable numerical helpers from model
preparation: five ordered butterfly stages, bit zero first, and multiplication
by `1/sqrt(32)`. Four contiguous values per lane form each eight-lane group.

Per 32 values, the scale is F32 `absmax(H32(x))+1e-10`, stored as FP16. The
reciprocal used to choose codes is IEEE F32 division of the **unrounded** scale.
Codes are the clamped midpoint-grid integers
`clamp(floor(H32(x)/scale*128)+128,0,255)-128`. Subsequent dequantization must use
`(code+0.5)*stored_scale/128`, preserving the reference's midpoint convention.
Replacing this with rounded symmetric quantization would change the cache.
The numerical sources and vision patch are pinned in the provenance manifest;
original MIT notices remain in `third_party/`.

## Qualification design

`test-cuda-attn-prep small|long|offset TEXT_CUBIN OFFSET_CUBIN AXES_CUBIN` runs only in an
explicit leased GPU process. Three bounded, hash-recorded cached reference
specializations supply exact int8 comparison of Q/K/V, scales, indexer queries
and raw keys. They are loaded by the test process only; production has no
runtime dependency on the cached artifacts or Python. Image reference inputs
are adapted from the C ABI's absolute history to the reference's chunk-local
pointer without changing the underlying coordinates.

BF16 cases use an independent scalar FP64 GPU formula with explicit BF16 and
F32-angle boundaries. The bound is `0.0078125*max(abs(reference),0.001)+1e-6` on
normalized/rotary outputs only. Raw V/index keys and all bytes outside the cache
window must match exactly. GPU byte comparison avoids bringing entire large
caches to the CPU. No original model forward runs on the CPU.

Fourteen cases cover 1/7/33 rows, zero inputs, positive/negative impulses,
variable binary exponents, all rotary modes, BF16/int8 and 256K/1M cache
positions. A separate analytic check requires zero codes/scales for zero
value groups and saturated codes with the known FP16 scale in only the impulse's
32-value group. Unused gate channels deliberately contain NaNs. Exact chunk,
repeated graph, invalid dynamic position, unchanged projected input and cache
prefix/suffix checks cover ownership and replay.

Faults inject nonfinite Q/V/raw index keys, norm scales and inverse frequencies,
FP16 scale overflow, invalid text offsets and negative image axes. Restoring
inputs must recover the baseline. Six small cases also capture preparation →
guarded scoring → guarded selection: a single prep fault must stop downstream
reads/writes, preserve ID/score sentinels and zero dispatch metadata. These are
synthetic projected rows, not a full attention layer, model-quality result,
1M-context serving capability or performance measurement.


Four additional offset cases cover negative offsets, a zero rotary coordinate
at an aligned cache-block start and a deliberately invalid pooled-block anchor.
For example, cache position 2053 plus delta -2053 is valid for Q/K/V row zero,
but its first newly completed QSA block starts at 2052, giving anchor -1.
Preparation succeeds and QSA pool status bit4 refuses that block, propagating
to selection without score reads or ID writes. Starting at 2052 with delta -2052
makes both stages valid. The future owner must validate pooled-block anchors
or supply consistent absolute rotary history across a mode/chunk transition;
valid per-token coordinates alone are insufficient. The failed expectation that
both stages must succeed is retained in the evidence, not hidden by skipping
the boundary case. Nine cases require the valid captured chain and one requires
this QSA refusal after otherwise valid preparation.


## Native result — 2026-10-02

All **18 cases** pass on GB10: eight small, six long and four offset cases.
All **14 int8 cases** match the captured reference bit-for-bit for all output
spans, including every rotary mode and 256K/1M positions. The four BF16 cases
pass the independent FP64-bound check with maximum absolute output difference
**0.001953125**. This is operator evidence from synthetic rows, not accumulated
attention/model error or proof of universal numerical equality.

**19/19 CTests** pass in local and ARM64 Debug and ASan/UBSan with leak detection.
All 17 QSA pool/score regressions pass after adding the upstream guard. Small,
long and offset GPU suites each pass memcheck, racecheck and initcheck with zero
errors/warnings. Three exit-2 test attempts remain retained: two incorrect
whole-head impulse expectations and one incorrect expected-success assumption
for the negative pooled-block anchor. Corrections preserve the input cases and
production kernels; the final capsule differs from the base qualified one only
in the GPU test harness.

The [receipt](benchmarks/2026-10-02/dgx-attn-prep/verification.json) binds five
184-file snapshots, 34 native attempts (31 pass, three retained failures), 153
hash-verified files and all three compiled-reference identities. Postflight at
**15:19:04.131104 UTC** verifies all 68 supervisor/child identities absent, all
snapshots unchanged and the same lease free. GPU/platform peaks are 54/62.8 C;
minimum sampled MemAvailable is 9412501504 bytes. The 8192 MiB admission estimate
is not a reservation/cap, and ACPI sensors do not prove per-core temperatures.
The reference remains loaded, so this is not clean performance isolation.
No original model payload, `.157` action, foreign termination, installation,
tuning, deployment or publication occurs.

Next are attention reduction with quantized KV reads/H32 output, gating and
output projection, then the complete original-weight attention layer. PLE,
embedding/head, shared reactive completion/state ownership, full MTP/vision,
quality and matched whole-model performance remain required.
