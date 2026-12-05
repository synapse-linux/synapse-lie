<!-- SPDX-License-Identifier: MIT -->
# DS4 Spark decode source

Independently fetched from <https://github.com/matrixfede/ds4>, branch
`spark-top5-experts`, commit `31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e`.
`UPSTREAM.json` records SHA256 of the unmodified source and MIT license.
This snapshot is persistent reference source, not a linked DS4 engine.

`kernels/cuda/ds4_spark_decode.cuh` imports `matvec_f16_split` and `hc_mix`
with their `sum` and F16/Q8 `value4` dependencies. Retained execution structure:
four-wide original-weight loads, eight-warp interleaved K split with ordered
reduction for N4, and four warps per CTA/eight lanes per stream/shared rank
activation/XOR reduction for HC. No original model bytes are converted.

LIE boundary adaptations:

- N4 loads the caller's BF16 input instead of F32. An F32 instantiation is
  retained as a numerical oracle using exactly expanded BF16 input values.
- HC reads the BF16 activation already produced by LIE's activation/injection
  operator instead of repeating upstream's F32 SiLU. It preserves LIE's BF16
  projection, sigmoid, product and output boundaries. The source XOR reduction
  is retained and can differ from the former reduction's rounding.
- LIE's C17 owner validates and lends the buffers and CUDA stream; the wrappers
  allocate nothing, do not synchronize the host, and preserve graph capture.
- The HC wrapper is restricted to the model's D2560/S4/R320 single-row decode.
  Original F16 and Q8_0 are supported. Other row counts retain the Spark path.

Runtime callers are `cuda_qwen4exp_linear.c` for N4 and
`cuda_qwen4exp_hc_readout.c` for HC. See the existing SP10/SP11 entries in
`docs/DGX-SPARK.md` for validation and measured status. This import does not
claim parity with DS4's entire F32 state pipeline, MTP, or quantization options.

`kernels/cuda/ds4_spark_moe_decode.cuh` additionally imports the single-token
`moe_mv` execution structure and the IQ2_XXS/Q2_K branches of `value4`: four
output warps per CTA, route slots in grid.y, shared IQ2 code/sign tables,
four consecutive weights per lane, K stride128 and the source XOR reduction.
The shared Q8 slot uses the same launch and the source scalar K stride32.

Its boundary adaptations are explicit:

- `expert_value4` addresses either original GGUF blocks or SP02's lossless
  packed pair/down tiles. Quantized values, signs, scales and minima are
  unchanged; padded Q2 rows keep physical K768 but read logical K640.
- `activation4` reads LIE's BF16 loan, including unaligned and tail cases.
  Gate/up keeps the existing TensorFold BF16/clipping/SwiGLU epilogue; this
  does not claim DS4's complete F32 activation pipeline.
- LIE's selected shared-expert sentinel, route fault word and sticky status
  replace DS4's separate shared-slot convention. A failed grouped planner
  suppresses output writes. No buffer is allocated or synchronized here.
- `qwen4exp_q2_experts.cu::expert_enqueue_impl` and `gate_up_enqueue_impl`
  select it for rows1 decode only. Prefill and multirow routes retain the
  Spark kernels. The C17 model owner, stream and graph lifecycle are shared.

The fixed-route numeric fixture retains the prior Spark kernel as a paired
timing control and independently checks decoded values against a double-dot
oracle. Build, numeric and model qualification status is recorded in the
existing SP06/SP09 entries, not inferred from this source inventory.

The owner-requested full-chunk prefill experiment retains the same `moe_mv`
structure with tokens in grid.z, rounding decoded weights to the existing
BF16 prefill operand boundary. Its complete IQ2 gate/up, Q2 down and shared
Q8 path is tested at chunk2048, together with all active model features.
Candidate commit `5897c0b1` preserves the full implementation. It is not
selected for prefill after the complete 2K slowdown; production retains the
qualified decode path. The frozen candidate source and receipts are preserved under
`evidence/qwen38-ds4-moe-prefill2048-20261013-r2/`; phase-selection decisions
and measured results are recorded in `docs/PROGRESS.md`.

`kernels/cuda/ds4_spark_q8_decode.cuh` imports `matvec_q8` (upstream1144)
and `matvec_q8_split` (1261), selected through `q8_0_mm.cu::enqueue` and
`cuda_q8_0_mm_contract.c::lie_cuda_q8_0_mm_ds4_decode_selected`. Each lane loads
eight original signed codes with four halfword loads, multiplies the dot by
the native F16 scale, and retains the source XOR sum. Short/wide N<=1024,
K>=4096 uses eight cooperating warps and the ordered source warp reduction;
other eligible M<=8 shapes use four independent output warps per CTA.
The complete source supports all those shapes; paired timings select only
M1 N2560/K6144 and N320/K10240 by default. Larger joined input projections
and the output head retain faster packed Spark MMA. The numeric-only
`lie_test_q8_0_mm_ds4_enqueue` keeps the entire direct-source path testable.

Only the input loader (BF16 loan plus stride), BF16/F32 output epilogue and
immutable device guard are adapted. The raw resident Q8 bytes are consumed
even when a packed sidecar exists. No new weight copy, allocation, host wait,
state owner or model conversion is introduced. Unaligned/multirow fallback
and all prefill keep Spark. Real callers include the common dense bridge,
joined GDN/QSA input projections, GDN/QSA output projections and output head.
`q8_ds4_raw` / `q8_ds4_raw_split8` profile bins distinguish selection from
merely resident packed weights. The old Spark path is accessible only in the
numeric fixture for paired comparison; performance acceptance is recorded in
SP07/SP08 and PROGRESS, not inferred from the import.

`ds4_spark_native_decode.cuh` imports `dot`, `matvec_rows` and
`matvec_f16_split` for original F32/F16 native projections. ROWS1/2/4/8,
source vector-load eligibility, K strides and XOR/ordered-eight-warp sums
are retained. BF16 input stride and BF16/F32 output adapt LIE's loans;
validated partial scratch is untouched. The actual C17 dense bridge selects
it for decode M<=8/N>4, including GDN rates, router and F16 HC-down. The
`f16_ds4_native`/`f32_ds4_native` counters record real selection. SP10 records
16 numeric/graph cases and the complete model comparison, not bitwise parity.

`reference/SOURCES.json` inventories additional unmodified official sources
at the same pin, with URLs, byte counts and SHA256. These host/SSD/CUDA source
files are read-only reference material and are not linked into LIE. Merely
retaining them does not constitute an implementation import or acceptance.

The prefill import contains `matrix_tc`, `pack_half_components`,
`dense_f16_components` and the `hc_rows` stream epilogue into
`ds4_spark_native_prefill.cuh`. TF32 keeps the source64x16 padded planes,
separate correction accumulator, four MMA products and K256 flush; C17
`cuda_qwen4exp_linear.c` selects it for native prefill in the internal
qualification build. This is DS4's matrix fallback, not its cuBLAS dense path.
The source-selected short-F16 HC path uses row powers-of-two, scaled residual,
64x64/eight-warp half MMA and separate FP32 accumulators. Its runtime caller
is `cuda_qwen4exp_hc_readout.c`; the component scratch is budgeted and lent by
`cuda_qwen4exp_workspace_bind.c`, including the final head. Model weights stay
original; only activations are prepared transiently. Existing decode is intact.
HC fuses the source `hc_rows` stream loop after each projection, retaining
LIE's BF16 projection/gate/product boundaries and optional materialized up
output. Unaligned F16 loans retain the existing staged kernel. The generic
native TF32 scratch loan remains untouched; HC explicitly consumes its shared
phase-local scratch and submits pack/projection on the same stream.

The short-F16 HC path is automatic after the complete fixed2048-token/chunk
comparison confirms PP9.98% improvement; prior8K data is historical. The internal `LIE_DS4_NATIVE_PREFILL_CANDIDATE`
build definition defaults on; OFF retains a diagnostic control only.
The TF32 fallback remains unselected (`LIE_DS4_NATIVE_TF32_CANDIDATE` is
internal opt-in) after its section profile exposes a major prefill regression.
These two paths are evaluated separately; the HC improvement is retained.
Numerical, whole-model and quality status belongs to SP11 and PROGRESS.
`kernels/cuda/ds4_spark_dense_prefill.cu` now imports `dense_f16_blas`,
`dense_q8_blas`, `dense_blas`, their component preparation and rescale kernels.
Two F16 GEMMs and three Q8 GEMMs retain source order, coefficients and FP32
accumulation. Original Q8 codes/scales are expanded in bounded32-MiB component
tiles; the pedantic F32 fallback bounds decoded weights to64 MiB. The existing
short-F16 WMMA body is reused with an F32 output instantiation. BF16 activation
loans and optional final BF16 stores adapt the LIE boundary; sticky guards
prevent publication without introducing a host device-status wait.
`cuda_qwen4exp_weights.c` owns the startup/retirement handle;
`cuda_qwen4exp_workspace_bind.c` admits the complete projection scratch and
an explicit32-MiB cuBLAS workspace. The C17 common dense bridge is the runtime
caller in the internal qualification build. Synthetic CUDA arithmetic qualification passes24 dense cases in r18; model
quality/performance qualification is pending. Original FP8/native prefill
remains the default. The selected MoE and HC decode adapters also retain the donor's
per-token grid for1..8 rows;6 MoE8-row and6 HC2/4/8-row numeric cases pass.
Original-model cohort qualification remains SP18.

## Qwen35 tokenizer import

`ds4_qwen4_unicode.inc` is fetched unchanged from the same pinned commit.
`src/qwen_gguf_split.inc` preserves `ds4.c::bpe_tokenize_text_qwen35` branch
order and Unicode classes, with counted input and checked failure propagation.
`src/qwen_gguf_tokenizer.c` adapts byte encoding, hash tables and the original
lowest-rank/leftmost BPE merge loop to the LIE GGUF metadata API. Adjacent symbol
ranges replace per-merge allocations; no ranks, IDs or normalized bytes change.
Allocation/invalid metadata errors return statuses instead of exiting the host.
The tokenizer is a shared C17 library; HTTP executor binding is pending.

`kernels/cuda/ds4_spark_gdn_scan.cuh` adapts `gdn_scan` and its row policy:
128 threads per CTA, one state row per warp for T<=8 and four for T>8,
four contiguous key columns per lane and XOR reductions. The shared core
`lie_cuda_gdn_prefill` selects it for GGUF-tiled convention when the internal
`LIE_DS4_GDN_SCAN_CANDIDATE` build candidate is enabled. Default remains OFF.
LIE lends separate prepared F32 Q/K and gates, BF16 V/Y, and out-of-place
F32 state. Its existing front/back kernels, BF16 boundaries, guard and
`--fmad=false` contract remain; this is not full F32 DS4 pipeline parity.
No temporary allocation or host synchronization is introduced. Decode has an independent OFF-by-default `LIE_DS4_GDN_DECODE_CANDIDATE`:
its common decode entry uses the existing front/back and the same DS4 scan.
The C17 layout admits Q/Y for GGUF decode before binding; serial callers retain
a same-stream sticky finite check after the state/output writers. Replay and
non-GGUF conventions keep their existing paths. Both phase candidates still
need GPU compilation, numeric qualification and complete fixed2048 comparison.
Host admission/guard/alias/order fixtures pass with and without the decode
candidate, including ASan/UBSan; they are not GPU arithmetic evidence.

## Decode default selection after R36/R38

The later R36 fixed2048 comparison measures +6.33% TG with unchanged PP when
GDN decode and HC writeback rows1..8 are enabled together. R38 reuses four
original2048-token inputs through the shared C17 executor: all512 output IDs
match the baseline in each pair, with shared task limitations retained.
Fresh-build defaults now select that decode combination. GDN scan prefill and
cuBLAS prefill stay diagnostic OFF; all-row HC remains available. These results
supersede the earlier pending/default-OFF status above, without implying full
F32 DS4 pipeline parity or broad quality closure. See docs/DGX-SPARK.md SP16/17.

## HC retyping source import

`reference/qwen4_retype_dense.py`, `reference/qwen4_graft_shared.py` and
`reference/QWEN38_FLASH_NEXT.md` preserve the same pinned upstream source;
`reference/SOURCES.json` records paths and SHA256. The first script selects
F16 HC tensors; the second supplies `quantize_q8_0`.
`kernels/cuda/ds4_retype_q8.cu` adapts that conversion to a GPU warp per
32-weight block with explicit F32 rounding and a device non-finite fault.
It retains MIT provenance. The source operation is lossy F16-to-Q8_0; it is
not a lossless repack. C17 validates loans, with no allocation/wait in enqueue.
The target is now called during admitted weight startup; HC readout resolves
derived views for the explicitly selected phase. Original views remain intact.
Owner budgeting, retryable retirement, scratch reservation and bench/cache
metadata are wired and host checked. CUDA build/numerical and model
quality/performance remain pending; diagnostic default is OFF.

R41 qualifies the CUDA conversion byte-for-byte against the pinned Python
function and compiles the complete consumer path. R42/R43 find a missed
`dense_mm` case: Q8 HC inject N4/K10240 took LIE's scalar fallback instead of
upstream `matvec_q8_split`. `lie_cuda_q8_0_mm_ds4_decode_selected` now includes
that case for1..8 decode rows; host checks pass, corrected GPU acceptance is
pending. Conversion remains diagnostic OFF. See SP11 in docs/DGX-SPARK.md.

R44 validates the corrected selected N4 dispatch with twelve CUDA cases and
public-model counters. Decode-only HC Q8 improves fixed2048 TG27.779→29.201
(+5.12%) with unchanged PP. Quality texts differ; the SPSC response's fullness
check needs assessment, so the lossy derivative stays diagnostic OFF. The
implementation and speed evidence are retained independently of that gate.

## Remaining differences from the DS4 49 t/s recipe (source audit R47)

The upstream49/62 result uses MTP, a healed top5 checkpoint, HC Q8 and a
GPTQ-derived Q4_0 head. Three implementation gaps remain beyond HC retyping:

| Reference feature | Current actual LIE boundary | Consequence |
| --- | --- | --- |
| Five routed experts, trained shared width1280 | `src/models/qwen4exp_config.c` rejects anything other than ten/640; `cuda_qwen4exp_moe.c` binds11 slots and shared640 | The healed checkpoint cannot currently be admitted. Changing router count alone would not import this model. |
| Q4_0 head, `matvec_q4` | Source kernel is retained in `ds4_qwen4_cuda.cuh`; `dense_type_supported` accepts F32/F16/BF16/Q8_0 only | Head Q4 needs loader/owner/dispatch support and the actual GPTQ head weights. Requantizing the current head is not the same conversion. |
| CUDA MTP depth3 / draft rows65536 | Linked `cuda_qwen4exp_executor_optional.c` returns unsupported for MTP open/decode/info | Shared-core MTP interfaces do not establish this CUDA binding. Preserve the other fork's ownership. |

These are verified source gaps, not inferred from throughput. They do not
invalidate the selected stock-Q2 imports, nor imply that49 native AR tok/s is
impossible. They prevent claiming that the current runtime reproduces the49
recipe. Adding a different checkpoint and MTP is a scope decision; no original
model was modified, downloaded or converted by this audit. The original SP
identifiers and the stock-Q2 performance target remain unchanged.

R46 subsequently exercises HC retyping through the public CUDA scorer: paired
independent continuations yield aggregate conditional PPL+0.0298% over1536 tokens
per arm. That small average does not repair R44's specific SPSC fullness error:
with N8/read0/write8, the written `write+1 == read` is false despite occupancy8,
and the next modulo store overwrites slot0. The candidate remains retained,
without claiming exact quality equivalence or promoting a default.

### SP07 DS4 Q4_0 head decode primitive — October 14, 2026

The previously reference-only `ds4_qwen4_cuda.cuh::matvec_q4` is now imported
into `kernels/cuda/ds4_spark_q4_decode.cuh`, with C17 span admission and a CUDA
entry in `cuda_ds4_q4_decode.h` / `ds4_q4_decode.cu`. It preserves four output
warps, four code bytes per lane, paired low/high nibbles, eight-value dot order,
F16 block scales, K traversal, XOR reduction and row1/2/4/8 specialization.
BF16 input/stride, optional BF16 output and an immutable guard adapt LIE loans.
It requires original Q4_0 weights; it does not requantize the stock Q8 head.

Host geometry, bounds, alias, alignment, stride, output type and guard checks
pass normally and under ASan/UBSan. Evidence R49 records source function and
candidate hashes. The CUDA target is present but has not yet been compiled or
numerically qualified. It is not yet linked into the model dispatcher: Q4
prefill and complete loader/owner admission remain necessary before selecting
an actual Q4 head. Existing dense type refusal is deliberately retained until
those consumers exist. No new model support, speedup or checklist closure is
claimed; stock-Q2 inference and .156 remain unchanged.

### SP07 Q4_0 prefill consumer primitive — October 14, 2026

`cuda_ds4_dense_prefill_contract.c` and `ds4_spark_dense_prefill.cu` now accept
Q4_0 original rows for the donor `dense_blas` fallback: low/high nibble decode,
signed F16 scale, bounded64-MiB F32 weight tiles and pedantic F32 GEMM. Both
precision modes use this source fallback; no Q8 component decomposition or
permanent requantization is substituted. Existing Q8/F16 dispatch is unchanged.

The Q4 decode loader also now handles BF16 input/stride with only2-byte
alignment: aligned rows retain vector loads, other rows load four BF16 values
individually without changing dot/reduction order. This closes a mismatch
between R49's permitted spans and its initial8-byte vector load.

Both host admission fixtures pass normally and under ASan/UBSan. The existing
CUDA dense oracle is extended for signed Q4 scales, weight-tile crossing,
2048-row prefill and decode rows1/2/3/4/5/8 with odd strides, BF16/F32 output,
guards and input immutability. Those CUDA cases are prepared, not executed.
Evidence `evidence/qwen38-ds4-q4-prefill-import-20261014-r50/verification.json`.
Model owner/loader/common-dispatch integration and CUDA qualification remain
open; the Q4 model-admission refusal and stock-Q2 defaults remain unchanged.

`kernels/cuda/qwen4exp_q4_experts.cu` reuses the `moe_mv` and `value4`
warp layout previously integrated in LIE `357de908d`. For the original
Antirez Q4 trunk, the implementation decodes Q4_K gate/up and unpadded MXFP4
down on demand from the original loans. The [GGML wire notice](../ggml-mtp-codec-NOTICE)
records the scale and code rules. The C17 caller is `cuda_qwen4exp_moe.c`.
