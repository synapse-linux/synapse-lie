<!-- SPDX-License-Identifier: MIT -->
# PLE: sparse host rows and GPU candidates

Current source also converts selected FP8 and NVFP4 table rows to BF16 on the
mapped host owner. FP8 uses the original E4M3 scalar LUT; NVFP4 uses packed
E2M1 pairs, E4M3 per-16 block scales and one F32 global scale before BF16
rounding. Both use the same GPU BF16 stage/embedding path as BF16Table. This
does not admit the ModelOpt checkpoint's BF16 projections or other linears;
those remain G5. No build, model or performance qualification has run for this
increment. [Source mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

Current source also connects original BF16Table: one mapping per shard,
per-shard duplicate-preserving balanced gathers, one HOST/DEVICE values copy
and `_ple_embed_bf16` translated into CUDA behind PLE ABI3. Optional scale
rounds to BF16 before group32 F32 sums. The existing key/value, gate and
convolution sequence follows. BF16 with requested SSD stays mapped and omits
future lookups while retaining the original cold-start skip. The raw pread
API below is the older affine4 route and explicitly refuses BF16. The complete
model's alternative linear formats remain separate open work. No new build,
fixture execution, numerical qualification or benchmark has run.
[Operation mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

The [current source conversion](CUDA-PLE-ATTN-SOURCE.md) specializes the selected
embedding, gate and vector convolution constants and restores the original
packed-word/store/sum flow. It is uncompiled/unrun; the historical component
qualification below does not extend to this source. Tests remain postponed.

The shared C17 PLE path consists of immutable token indexing, metadata-only
weight bindings, bounded sparse row reads and an ordered CUDA branch. It is
independent of HTTP. It is a component of the pending autonomous model executor,
not a complete model/session implementation or a throughput result.

## Host indexing and weights

`lie_qwen_ngram` derives the pinned SplitMix64 multipliers and successive prime
head sizes. The ordinal indexes `config.ple_layers`; it is not a decoder layer
number. Input/history tokens are validated before writing IDs. EOS resets the
following tokens; an EOS token itself sees its preceding segment. Raw history
after an explicitly accepted prefix is materialized separately, including
`keep=0`. No plan or input history is mutated by indexing.

`lie_qwen_ple_weights` borrows a pinned weight index and owns affine4 views. Open
reads metadata only. A loading owner verifies the shipped I64 multipliers,
offsets and head sizes before gather; a failed recheck revokes verification.
Close follows completion of all users and precedes index close.

The original checkpoint's n-gram table has 320001536 rows, 160 columns and
32000153600 payload bytes. It remains on disk. Gather reads selected quantized
rows without an eager table load, mmap, dequantization or conversion. The shared
`lie_affine4_gather` primitive sorts selections in caller-owned aligned workspace,
coalesces adjacent unique rows within each matrix, and scatters duplicates into
the original order. Each plane read is bounded to 1 MiB. Gaps are not read.
Stats publish only after all reads and final shard checks succeed. A failed
gather invalidates the candidate output and workspace.

The gather limit is 1048576 selected head rows, not tokens. For 16 heads this
admits windows of up to 65536 tokens; normal prefill windows can be much smaller.
The workspace uses 24 bytes per selected row plus a 1 MiB read window for PLE
(mapping, deterministic sort, read staging). No thread or cache is created.
These blocking primitives belong to a bounded loading/I/O owner, never the HTTP
loop or active device owner. The [shared I/O queue and PLE adapter](IO.md) now
provide bounded asynchronous reads and completion loans, including pinned host
output consumed by a GPU transfer. Scheduling read-ahead within the complete
model remains integration work and has no measured overlap benefit yet.

Key/value projections remain separate, retaining the original affine4/group32
weights and decode split-K policy. The key shape `[10240,2560]` uses a different
split policy from stacking key and value into `[12800,2560]`; stacking would
change the arithmetic. The three norms use an explicit SCALE/DELTA conversion
into F32. Convolution weights remain BF16 `[10240,4,1]` from the checkpoint.

## Device submission and state

`lie_cuda_ple_args` owns no memory. C17 validation checks 27 canonical disjoint
spans, explicit key/value aliases, geometry and stream identity before launching:

1. Gathered row dequantization to BF16 embedding plus producer F32 group sums.
2. Separate guarded key/value projections borrowing those sums.
3. BF16-normalized key/query gating with signed square root, sigmoid, gated
   values and per-stream squared sums.
4. Dilated convolution over immutable old tail plus normalized current rows,
   BF16 SiLU/residual additions, new residual and normalized row candidates.

The reference's compiled normalization fuses `sum / D + epsilon` into FMA with
the rounded reciprocal of `D`. Native CUDA explicitly preserves that operation.
A separate multiply/add can change a later BF16 gate even when its FP32
difference is one bit. The retained diagnostic uses synthetic data only and
checks the actual reference disassembly; no tolerance was widened.

Status words reset in stream order. The immutable upstream flag protects every
numerical read. Each stage consumes the preceding completed flag; a kernel never
reads a status that peer blocks are writing. Final bits are 1 upstream failure,
2 embedding, 4 gate/projection and 8 convolution. A failed numerical candidate
may contain partial writes. Require successful enqueue, device completion and
zero final status before publishing any associated state.

The convolution tail contains `(taps-1)*dilation` rows: nine original rows of
four streams by 2560 dimensions. `lie_cuda_ple_prefix_enqueue` materializes the
last tail rows of `[old_tail; normalized_rows[:keep]]` into a separate candidate;
`keep=0` retains the old history. Nonzero final status suppresses reads/writes.
The C token-prefix function similarly prepares raw token history. Neither call
commits. The model/session owner must publish both at the same accepted frontier,
after completion, together with other layer states. No HTTP-owned state,
implicit CPU wait, new inference thread or CPU numerical forward is introduced.

## Qualification scope

CPU fixtures exercise indexing against golden vectors generated by pinned
TensorFold NumPy code, EOS segmentation, accepted prefixes, metadata binding,
deduplicated/coalesced gather, its 1 MiB boundary, short reads/EINTR/failures,
source mutation and descriptor/submission rejection. CUDA fixtures compare
embedding, sums, gating, convolution and candidate rows with captured reference
cubins; projections also have independent GPU FP64 envelope checks. They use
synthetic residual/history even when weights are original.

The [native receipt](benchmarks/2026-10-02/dgx-ple/verification.json) records
six original and two synthetic cases, 28/28 Debug/ASan CTests and zero errors
from memcheck/racecheck/initcheck on original 33-row PP/TG. All GPU numerical
checks use the original geometry D=2560, S=4, heads=16, head width=160, taps=4,
dilation=3; wider API geometry bounds are not broader numerical qualification.
Three retained exact-comparison failures precede the fused-normalization fix.
Final postflight verifies 80 recorded owned identities absent, five unchanged
capsules, the same lease free and all 187 collected files by hash. GPU/platform
peaks are 51/64.8 C. Reference cubins belong only to the fixture, not production.
No complete generation,
model quality, context limit, reactive speedup or matched performance claim
follows from these component checks.
