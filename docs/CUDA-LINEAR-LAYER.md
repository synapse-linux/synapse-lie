# C17 linear decoder layer

`lie_cuda_linear` composes one sequence through input residual/PSS → attention HC
→ projected DeltaNet → residual/PSS → MLP HC → MoE pairs → guarded residual/PSS
→ candidate validation. The original checkpoint's layer zero has this geometry
and no PLE. [PLE](CUDA-PLE.md), the [attention layer](CUDA-ATTN-LAYER.md) and
[embedding/head](CUDA-MODEL-IO.md) have separate component qualification.
Their full-model/session integration and tokenizer remain work.

## Ownership and arithmetic

`include/lie/cuda_linear_layer.h` is a separate ABI 1 operator contract. It
validates all 77 canonical spans and stage connections before enqueue. Both HCs
share rows, dimensions, stream count, rank, epsilon and PP/TG mode. GDN and MoE
must use the same prepared CUDA device and every operation the same non-default
stream. The current device is checked before the first writeback. Reused stage
inputs are explicit connections; all other required extents are disjoint.

The MoE expert-arithmetic flag is independent of the HC/GDN mode. A decode
layer may use grouped BF16 expert pairs, as the complete v0.6.1 multi-decoder
does for its base model. The final writeback derives its pair dtype from the
checked MoE descriptor. Buffer size, device, stream and alias checks still
apply to both numerical choices; operator ABI1 layouts are unchanged.

The input residual and GDN recurrent/convolution states remain immutable. The
two working residuals and output residual are distinct. GDN outputs and final
residual/PSS are private candidates. Submission performs no allocation, host
wait, thread creation or state publication. An owner must retain every span and
the stream through device completion, including after cancellation or partial
enqueue failure. Captured graphs borrow the same pointers and shapes.

The additive `lie_cuda_gdn_block_enqueue_summed` consumes HC's group sums, avoiding
the otherwise redundant input sum kernel. `lie_cuda_moe_pairs_enqueue` leaves the
ordered expert combination to HC writeback. Its `output` span must be zero;
pair values remain F32 in decode and BF16 in prefill. Writeback retains ordered
F32 FMA and the same BF16 branch/injection/residual rounding boundaries. This
removes the separate MoE combination kernel and intermediate combined buffer.
Ordinary GDN/MoE APIs retain their previous behavior and layouts.

`lie_cuda_hc_writeback_guard_enqueue` adds a disjoint device U32 fault operand.
The stream must order its producer before writeback. Nonzero suppresses branch
reads and all output writes. Linear composition connects it to MoE `counts[2]`.
The following asynchronous check resets and fills a separate device status:

| Bit | Meaning |
|---|---|
| 1 | Invalid MoE plan/router; writeback suppressed |
| 2 | Nonfinite candidate recurrent state |
| 4 | Nonfinite candidate convolution state |
| 8 | Nonfinite output residual |
| 16 | Nonfinite output sum of squares |
| 32 | Upstream failure in the additive guarded entry point |

The [cross-layer guarded entry point](CUDA-LAYER-GUARDS.md) suppresses numerical
reads/writes throughout the layer and reports only bit 32 on upstream failure.
The ordinary entry point retains its preceding status semantics.

Only successful device completion **and status zero** permit use of any
candidate. On MoE fault the checker skips suppressed output; on another numeric
fault candidates may have been written but must be rejected together. This is
not physical GPU fault qualification or a shared executor completion ticket.
The additional status memory pass is explicit overhead, to measure/consolidate
in the eventual model graph; it is not a claimed throughput optimization.

## Weight loading

`lie_qwen_moe_weights` is a C17 loading-owner API that borrows the immutable index
and owns routed/shared affine views. Open validates metadata without tensor
payload I/O. It binds each routed gate/up/down plane, the shared expert last,
BF16 router rows and the shared gate. It requires affine4/group32, matching
routed/shared widths and explicit model geometry. Close views before the index.
Reads preserve exact raw quantized bytes; any failed read invalidates staging.

The native fixture streams one expert at a time through a bounded host raw
matrix and packed-plane buffer. It keeps experts quantized on the GPU. The
additive `lie_cuda_affine4` loading operator expands only the small shared gate
from U32 nibbles/BF16 scales and biases to BF16 router values using explicit
F32 FMA then BF16 rounding. It accepts arbitrary rows and group32 columns with
checked bounds/disjoint spans. This is not a CPU dequantization/model forward.

## Qualification scope

`test-cuda-linear-layer MODEL decode|prefill 1|7|33` reads both layer-zero HCs,
GDN projections/parameters and all 513 routed/shared MoE entries. It detects the
normalization convention using all 48 attention HC norms. Inputs and initial
states are deterministic, nonzero synthetic data, not tokenized model prompts.
All transfers and kernels explicitly use the same nonblocking CUDA stream.

The test compares candidates exactly against ordinary GDN/MoE submission plus
separate HC writeback, exercising both removed intermediates. It checks exact
uneven chunks (one row, then up to seven), recurrent-state continuation, two
captured graph replays, immutable inputs, nonzero changed residuals and recovery
after a NaN input. A NaN router path must preserve output/PSS sentinels. Separate
tail-element injections exercise each candidate nonfinite status bit and reset.

Independent scalar GPU tests cover final residual writeback, router FP64
roundoff envelopes, stable expert selection and shared-gate/ragged 7×96 affine4
expansion. Component HC/GDN/expert numerical qualifications remain separately
documented. Exact equality with the decomposed implementation does not provide
an independent propagated whole-layer error bound, full upstream parity, model
quality, context coverage or PP/TG throughput.

The shared C reactive executor, completion-ticket/state commit, multisequence
batch policy, fused small-row HC, PLE/SSD overlap, complete model integration,
MTP/vision and matched full-model quality/performance gates remain required.

## Native result — 2026-10-02

All **six original-layer cases** pass: 1/7/33 rows in both PP and TG. Each reads
1623123968 original layer bytes (8284160 HC, 36280768 GDN, 1578559040 MoE) plus
983040 normalization-calibration bytes. All decomposed, chunk, graph,
input-immutability, fault-suppression/recovery and status-bit checks pass. Maximum
conditional router error/bound ratio is **0.00956404**, and maximum output
amplitude is 2.5. These diagnostics are not model logits or propagated quality.
Maximum explicit device allocations are 1678167336 bytes, excluding CUDA graph,
driver and sanitizer overhead. The test retains its scratch until process end.

**16/16 Debug and ASan/UBSan CTest** pass locally and on ARM64 with leak detection.
Original 33-row full-layer PP/TG memcheck and racecheck report zero errors and
zero race warnings. The 12 synthetic MoE PP/TG cases, original 33-row HC and
original projected GDN PP/TG regressions pass. All 23 native arms exit zero.
The first local receipt-generation attempt rejected a differing CTest summary
spelling; its exit 1 is retained. Correcting that evidence-parser spelling did
not change numerical/test criteria or rerun the successful native campaign.

The [verification receipt](benchmarks/2026-10-02/dgx-linear-layer/verification.json)
binds the 164-file source capsule and 95 hash-verified remote evidence files.
Postflight at **13:26:49 UTC** verifies all 46 recorded supervisor/child identities
absent, source hashes unchanged and the same lease free. GPU/platform peaks are
55/79.2 C and minimum sampled MemAvailable is 4904964096 bytes. Platform sensors
are ACPI observations, not per-core CPU evidence. The admitted TensorFold
reference remains loaded; admission estimates (4096/8192 MiB) are not memory
caps/reservations, and this coexistence is not clean performance isolation.
