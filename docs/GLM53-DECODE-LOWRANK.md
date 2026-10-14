<!-- SPDX-License-Identifier: MIT -->
# Original Qwen Q8 vectors for Flash K128 decode

The default-OFF BATCH_PREFILL composition now selects the existing Qwen Q8
vector for actual KDA F_B/G_B[128,8192] projections during DECODE. C17 checks
rank2/type8/width128/rows8192/bank0 before dispatch. The34 KDA layers make68
such calls. Genuine PREFILL keeps grouped direct F32 activations/FMA; scalar
and older vector controls retain their selection. No flag, stored format or
numerical body is added. The owner GPU hold remains active.

The copied Q8 vector uses32-value blocks. Its original256-thread quantizer
has four complete active waves at K128; remaining waves return before reading
or writing. It writes four36-byte Q8_1 blocks without dummy input, K-padding,
weight conversion or token-count change. The one-row original dot/reduction
body consumes four weight/packed blocks. Sixteen contributing lanes cover
128 codes once; others retain original zero partials/reduction semantics.

Host guards previously required K256 for every stored type. They now permit
exactly K128 for Q8_0; IQ2_XXS/Q2_K/Q4_K retain K256 geometry. A late incompatible
descriptor refuses the entire group before packing/output writes. Scratch
and F32 output now also require natural4-byte alignment, alongside input and
weight bases. Ownership, extents and mutable aliases validate before launch.
Existing scalar scratch holds148 bytes:144 packed bytes plus a zero bank ID.
FIFO consumption introduces no allocation, view, resource plan or public ABI.

This extends existing Q8_1 activation arithmetic into candidate low-rank decode,
and differs from original F32 activation arithmetic. Original stored Q8 weights
remain unchanged. Independent full-model/state quality is required before
promotion; source/compiler reuse proves no throughput gain. The MMQ prefill
loader still needs K256 and is not used for these roles.

The native graph records all68 exact-shape one-row calls during mixed phases,
checks no scalar low-rank fallback in decode and zero vector calls in PREFILL.
F_B/G_B failures drain/poison while preserving all154880 caller outputs/frontier.
Allocation/handle counts and shared persistent bindings remain fixed. Focused
candidate/default CTest2/2 and native ASan/UBSan/LSan2/2 pass with leak detection
and no suppressions; graph3696101/lifetime45. These are mocked invocation and
lifetime controls without model arithmetic.

Existing --decode-lowrank-only prepares four unrun synthetic K128/8192/bank1
cases: finite, signed zero, near-zero and large finite inputs. Independent
finite low-half scales/codes use host amax/F32 division/roundf and binary16 RNE;
every output has a decoded FP64 operator dot. Original one-/four-row outputs
and packed bytes are compared. Redzones, unchanged input/weights, short,
unaligned/aliased buffers, wrong row groups and late incompatible descriptors
are covered. The reference does not evaluate the upper sum, unused by Q8 dots,
or qualify complete activation packing/model quality. Both HIP compositions
compile the mode; no GPU execution or automatic GPU CTest is introduced.

Selected15 vector/6 matrix files and333 benchmark sources remain unchanged.
Saved byte-identical compiler controls and six unaffected native executables
are hash-verified/reused. Three existing build directories are reused; no
remote host or original model is accessed. A documentation patch-context
failure is retained separately from numerical/compiler evidence.
[Exact source and local qualification](../config/glm53-decode-lowrank-qualification.json).
