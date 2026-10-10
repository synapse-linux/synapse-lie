# Native MoE dispatch parity with complete v0.6.1

The native Qwen base-model graph now selects grouped experts with BF16 pair
outputs for decode as well as prefill. HC, QMM, attention and DeltaNet keep
their separate mode. This preserves the complete v0.6.1 multi-decoder's
numerical dispatch policy without changing the shared C17 reactive contracts.

## Equal-input diagnosis

The preceding first-decode capture located the first difference after the
first MoE. A dedicated observer then retained the same input, router logits,
selected expert IDs and weights in native and unchanged-original runs.
All2560 input values,513 router logits,11 selected IDs and11 weights match.
Only3349 of7040 gate/up activations match; native pair outputs are FP32 while
the original's are BF16. An observer incorrectly asserted FP32 in the
original writeback and exited1. Its controller125, native0 and partial GPU
captures remain failure evidence; they are not a successful complete capture.

The complete original's `qwen4_exp/cuda/multi.py` constructs its base-model
buffers with `moe_prefill=True`. `state.py` passes that independent flag to
the MoE buffers even when the enclosing decoder is in decode mode. This
selects grouped expert arithmetic and BF16 pair output. The native graph had
tied every stage to one decode flag, selecting different expert arithmetic.
The expert CUDA source is identical across the retained original versions;
the engine dispatch choice explains the differing arithmetic on equal input.

## C17 composition and reactive ownership

The correction changes three C17 production sources: the Qwen graph's MoE
selection and two layer validators. Existing MoE layout functions size BF16
pairs correctly; existing writeback builders derive their dtype from that
descriptor. Each mode is independently validated, with the same row, device,
stream, span, alias and guard checks. Public ABI structures are unchanged.
Direct operator callers retain both supported expert modes.

No kernel arithmetic, first-party thread count, host wait, allocation at
submission, completion ordering or C17 demand/cancellation contract changes.
Diagnostic copies and waits exist only in the dedicated capture target.
This base-model policy does not define native MTP or vision behavior.

## Provenance and acceptance

The dispatch fact is observed in the complete unchanged Apache-2.0 v0.6.1
engine at pin17c73e189f5e6a5304cda7ea37f086f9c49b4788, with its existing
recipe/patch identity and notices preserved. The native C17 composition and
numerical ports retain their recorded MIT ancestry; no imported source is
relabelled. The complete Python/Torch/Triton path remains a separate reference.

Focused CPU contracts, mixed-mode GPU guards, first-decode field equality,
complete sampled outputs and matched performance are separate acceptance
gates. Debug/Release/ASan/UBSan each pass8 focused CTests. Ordinary GPU guards,
memcheck and initcheck each pass24 cases across all four surrounding/expert
mode combinations. The first fixture build's unused static helper exits2,
controller125; its evidence remains separate from the corrected build.

Corrected first-decode native/original GPU arms and controller exit0. All897
computed fields match, including all10 first-MoE/writeback fields and all248320
BF16 logits. Physical prompt64, selected position65 after one identical output,
capacity262144, chunk2048, int8 KV, C1, T1/top-k20/top-p0.95/seed1234, native
I/O16 and one inference owner. This does not prove equality of every persistent
state or later step; observer times are not throughput evidence.

| First decoded MoE field | Before exact | Corrected exact | Elements |
|---|---:|---:|---:|
| Input |2560|2560|2560|
| Router logits |513|513|513|
| Selected IDs |11|11|11|
| Weights |11|11|11|
| Gate/up activation |3349|7040|7040|
| Expert pairs |Different dtype|28160|28160|
| Writeback residual |Original observer failed|10240|10240|
| Writeback PSS |Original observer failed|40|40|

[Every first-decode field](benchmarks/2026-10-04/dgx-moe-policy/first-decode-comparison.json),
[equal-input diagnosis](benchmarks/2026-10-04/dgx-moe-policy/equal-input-diagnosis.json),
[all command exits](benchmarks/2026-10-04/dgx-moe-policy/qualification.json).

## Complete sampled-output failure retained

Both resident model arms complete one warmup and five measured256-output AR
requests. Each backend is deterministic, but all six native/current-original
sequences first differ at ordinal97, the98th output. The preceding policy
differed at ordinal20. Both GPU arms exit0; quality controller125.

| Observed medians, quality unqualified | Native | Unchanged v0.6.1 |
|---|---:|---:|
| Prefill to sample, token/s |340.3902|343.4573|
| Inter-output decode, token/s |30.2906|36.0931|

These are64-token prompt controls, not a262144-token physical-prefill result.
Arm order is native then original; filesystem/thermal history is uncontrolled.
No throughput improvement or performance continuity is accepted from outputs
that differ. Equality of one decode step is not complete decode acceptance.
The next numerical isolation must track subsequent steps and persistent state;
the present evidence does not identify the operator responsible. Long-context,
native batching, MTP/vision conversion and the shared production provider
remain separate work. Reactive C contracts stay intact; no reactive speedup
is established by this arithmetic correction.

[Every output witness](benchmarks/2026-10-04/dgx-moe-policy/output-comparison.json),
[every measured value](benchmarks/2026-10-04/dgx-moe-policy/timing-summary.json).

## Persistent collection

The collector verifies2921 raw files,11 source capsules and393 absent owned
process identities. Independent postflight verifies394 identities including
collector retirement, unchanged binaries, the same available lease, stopped
reference/configuration and no GPU clients. Archive and every file verify
locally. Archive SHA-256 is
`28956530b495831cd978f102779a942d4a2546710e33f17c7939b8d08fefb519`.
All source/build/cache/evidence paths remain persistent outside`/tmp`.
Across the five current attempts GPU/ACPI peaks are63/70.4 C, minimum observed
firmware headroom25 C and no monitor violations. Historical default C-entry
receipts in the collection are excluded from these thermal aggregates.
[Verification, thermal observations and open gates](benchmarks/2026-10-04/dgx-moe-policy/summary.json).
