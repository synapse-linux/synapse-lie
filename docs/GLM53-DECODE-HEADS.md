<!-- SPDX-License-Identifier: MIT -->
# Qwen Q8 vectors for Flash decode head projections

The default-OFF BATCH_PREFILL composition now also selects the already-present
original Qwen Q8_0 vector body for both DSA head projections during DECODE.
All11 DSA layers bind actual rank3 Q8 weights: K_B[256,512,64] and
V_B[512,256,64]. The scalar control and one-token PREFILL dispatch are retained.
This is implementation alignment under the owner GPU hold, not GPU numerical,
state, model-quality, memory-fit or performance acceptance.

Each projection packs64 distinct contiguous head inputs with the original
Q8_1 vector quantizer, then launches the same existing one-row Q8 vector body.
Head h selects weight bank h and packed input column h; output stays [64,M].
No transpose or host per-head inference loop is introduced. The vector packer
uses exact K256/K512 rows without the separate MMQ quantizer's K512 padding.
Its grid has64 input columns; these represent heads of one token, not64 tokens
or routed experts. Dot-product/reduction bodies are byte-identical to the
selected Qwen subset. New host launch helpers introduce no numerical kernel.

The existing batch scratch holds18432/36864 packed bytes followed by256 bytes
of identity IDs. A small first-party integer kernel writes IDs0..63 before
packing. All four buffers' owners, required extents, natural alignment and
mutable aliases are checked before any mutation. An active prepared-map ticket
or missing submission scope refuses the operation. FIFO keeps each consumer
ahead of scratch replacement by the next projection/MoE layer. No allocation,
view, model conversion, map replacement or persistent resource is added in
the layer graph; the44-buffer plan and public ABI remain unchanged.

This changes the candidate head activation arithmetic from F32 to the existing
Qwen Q8_1 preparation. Original stored Q8 weights are unchanged. Previous
vector/expert checks and matching a packed-input reference do not prove
independent activation-quantizer quality or full-model no-degradation.
The candidate stays opt-in and is not promoted. The new path also adds ID and
packing launches relative to the scalar head projection; any benefit or
regression must be measured in the complete admitted graph.

The existing native graph verifies exact head shapes/extents and K_B→attention→
V_B order through mixed prefill/decode calls, fixed allocation/handle counts
and no scalar head dispatch in candidate decode. Injected failures in either
head projection drain/poison while preserving all154880 caller outputs and
the public frontier. Candidate/default focused CTest2/2 and native
ASan/UBSan/LeakSanitizer2/2 pass with leak detection and no suppressions.
These mocks perform no model arithmetic.

The existing numerical GPU fixture prepares --decode-heads-only, eight unrun
cases at both actual64-head shapes: distinct finite rows, signed zero,
near-zero and large finite inputs. It compares every output and packed row
against separate original Qwen launches and samples independently decoded
FP64 dots conditional on those packed activations. It checks all identity IDs,
redzones, unchanged inputs/weights and refusal before mutation for short,
unaligned or aliased buffers, invalid shapes, missing scope and active maps.
The active-map check requires the MMQ candidate build. Both candidate/default
fixtures compile; this mode is not an automatic CTest or a benchmark tool.
No GPU fixture, original model or remote host is accessed in this source turn.

The exact selected15 vector/6 matrix files and333 canonical benchmark files
remain unchanged. Already-qualified compiler/native controls are hash-verified
and reused when unaffected. Compiler equality and independent address checks
remain distinct from actual GPU launch correctness and throughput.
[Source, local qualification and open gates](../config/glm53-decode-heads-qualification.json).
