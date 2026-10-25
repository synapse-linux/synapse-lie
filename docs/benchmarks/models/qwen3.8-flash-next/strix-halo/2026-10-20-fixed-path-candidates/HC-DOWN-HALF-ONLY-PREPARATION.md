<!-- SPDX-License-Identifier: MIT -->
# Private HC half-only publication preparation — R367

The current selected R361 prefill trace prices the complete HC family at
25.223% of kernel time and its fused down/SiLU/half producer at88.297420ms
for96 calls. The private candidate omits only the activated-F32 output store
when the resolved next consumer reads the already-existing half output.
All F32 arithmetic, rounding anchors, RN half conversion, K reduction order,
barriers and64x32/BK256 geometry stay. This is not a new F32-to-F16 conversion.

The logical omitted payload is2048x320x4=2621440bytes/call and251658240bytes
for96calls. These are store payloads, not measured DRAM or a prediction of
removing the producer's entire88ms. The original F32 scratch remains allocated.

The selected executor has13 exact low-rank F32 references: one metadata span,
one producer destination, seven native-fallback references, two excluded scalar
consumers and two tracing observers. RAW_Q8/RAW_F16/DEFERRED read the half rows;
the normalized Q8 view also resolves LOW_HALF. Three deliberately stale reader
maps fail. A future shared model caller must retain original F32 publication
for tracing/observation and all unqualified MTP/batch/Vision/steering paths.
No model caller or production default is added by this preparation.

Four C17 normal/sanitizer tests pass with ASan/UBSan/leak detection. Each policy
run checks327775 shape/phase/observer cases and eight resolved consumer states.
The original C17 implementation remains an exact source prefix. Both native GPU
functions, their ABI/resources and both public host entries remain exact to the
actual selected R361 object/image. The private entry has647 versus674 static
instruction packets,138VGPR unchanged,26->24SGPR,50688LDS and zero private
storage. F32 store packets8->0; eight half stores remain. This is compile/ISA
evidence only, without occupancy, numerical GPU or performance acceptance.

Initial missing-state linker exit1 and a rejected consumer-slicer endpoint are
retained with their corrected CPU results. GPU numerical qualification must
compare complete half arrays, independently check original F32/half rounding
and encoded FP64 witnesses, and verify the candidate's entire F32 allocation
stays poisoned. It must bind actual diagnostic and timing graph functions,
arguments, independent banks, edges and loaded images before timing claims.
The selected normal R361 build stays unchanged. P05 and the broader targets
remain open; MTP optimization stays paused.

[Source, audits and pending gates](../../../../../development/validation/qwen-hc-down-half-only-preparation-2026-10-25.json).
