<!-- SPDX-License-Identifier: MIT -->

# Full-head GDN and half epilogue — negative component result

R119 qualifies an exact full-head recurrence with fused RMS/norm/gate/F16
publication, but the complete operator is slower:3.002957ms native versus
3.792289ms fused, **+26.285% latency**,0/12 improving measured pairs. The
candidate remains under `LIE_QWEN_GDN_FUSED_HALF_DIAGNOSTIC=1`, excluded from
normal compilation and not connected to any model caller. This is synthetic
component evidence, not a model benchmark or quality assessment.

## One hypothesis and preserved contracts

The existing four-token recurrence and standalone epilogue are shared through
`gdn_rows_body.inc` and `gdn_epilogue_body.inc`. Original code derives from the
recorded MIT Gufo pin `f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; the ownership
fusion is a local adaptation. One512-thread block owns all128 state rows of a
head, instead of two256-thread blocks. Four waves publish the four output rows
through two ping-pong LDS slots. Original history updates, Q/K and decay/beta
preparation, recurrent arithmetic and wave reduction order remain.

At2048 tokens,48 heads and128 dimensions, this removes a logical48MiB global
raw output plus its48MiB epilogue read per layer. This is an access budget,
not measured DRAM traffic or a promise of96MiB bandwidth savings. The candidate
adds6144B static LDS and changes workgroup ownership; static register/LDS
counts do not establish the cause of the measured regression.

C17 owns the narrow plan: convolved four-tap, row-split prefill,16 key heads,
48 value heads,128 dimensions, F16 output without snapshots. Unsupported
bindings refuse without enqueuing work. No allocations, stream waits or CPU
model forward are added to the operator. The enum value is appended without
renumbering old operations or resizing existing plan/binding structures.

## Failed attempts are retained

R115 passes16 rows but fails the following17-row fixture. R116 retains the
failed complete arrays before checking and names the first difference:
one half value at element28311, `0x9967` native versus `0x9966` fused.
Complete state, history, Q/K scales and decay/beta arrays match. The failing
value belongs to an earlier token, so this is not evidence of a tail-write bug;
the cases also use different asymmetric input seeds.

ISA inspection shows inlining reassociates the epilogue multiplication into
`v*norm*scale`, whereas the native module uses `v*scale*norm`. An attempted
`__fmul_rn` boundary alone compiles to the same reassociated instructions and
is not rerun on the GPU. Candidate-only explicit F32 multiply leaves enforce
the native rounding points. Every original device function remains byte-identical.
Neither exact comparison nor its limits were weakened to accept this fix.

## Corrected qualification

R119 uses the exact numerical object built with the provider's original flags.
All21 parent device functions match the retained production object byte for
byte; the diagnostic object contains one additional kernel. The normal object
has exactly the21 original functions and no additional kernel.

| Code object | VGPR | SGPR | Static LDS B | Scratch B | Workgroup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original recurrence4 |120|27|10400|0|256|
| Fused full head |133|37|16544|0|512|
| Original epilogue |35|22|0|0|256 actual launch|

Normal CTest and ASan/UBSan pass the2620 original PLE/GDN launch comparisons
and new pure C17 eligibility/plan checks. These are CPU contracts, not GPU
numerical evidence.

The separate GPU fixture completes14 full input/output records:
16/17/31/32/33/2047/2048/2049 rows, three captured31-row replays including
changed-input state/history continuations, and three distinct2048-row timing
banks. It verifies70 exact array pairs plus14 deliberately different raw-buffer
contracts: native raw is fully written, while fused global raw remains poison.
It also checks guards/inactive tails, immutable inputs,23 invalid bindings,
10,752 FP64 state witnesses,630 FP64 norm/gate/half witnesses and28 deliberately
corrupted state/half rejection controls.

Timing follows numerical acceptance: two marked warmups,12 alternating pairs,
three complete GDN calls on distinct banks per arm. State/history reset and
poisoning are outside device event timers. All252 timed state/history/half
arrays match retained complete references before buffer reuse; these arrays
are losslessly deduplicated to the three full timing records. Both timings
include history, preparation and recurrence; the native arm also includes its
separate epilogue. The arithmetic correction does not rescue performance.

The1,926,779,500-byte compressed raw archive remains in the owned remote run.
Every artifact is hashed, the complete archive is independently replayed by
GPU-masked CPU review after closure, and all19 smaller artifacts are verified
locally. No claim that the raw archive was collected locally is made.

R119 plan `3250c93ab14357d29c72922d4b47e34f6a06c1fc7debce95bb5d512a66d3f5ec`;
strong `a38f5dc9df8ac3ecbb13ab0c406ad944bcb5b84169681e10027ffffffcc129f5`;
release `f07cf4bc80d58ba31c2349e67017db4038b449fb07431f70e0f31ee99afbbf72`.
The external keeper verifies two empty owned PID/group scans, empty KFD,
unchanged model metadata and the release registry tail. Standing owner FD and
GLM-off waivers apply; no held-five-FD claim or future grant.

Portable [qualification record](../../../../../development/validation/q2-gdn-full-head-half-2026-10-21.json).

## Normal production delivery — R122

The normal numerical object contains exactly21 unchanged recurrent functions;
the fused kernel is absent. Existing HC prefill fusion and GDN window4 remain
selected, with no model allocation, MTP or benchmark change. R121's keeper
rejects a copied run-name prefix before admission; its actual failure is
preserved. R122 uses a fresh plan and live state after correcting that guard.

The unchanged `synapse-lie-bench --suite corpus-walk-core` compares the saved
R113 binary with the current normal build: physical2/4/6/8K, PP2048/chunk2048,
TG128/C1/noMTP, serving RAM cache0, exact temporary checkpoints and
capacity262273/YaRN2. These are one observation per product, not repetitions
proving a new gain or attributing their small differences to this extraction.

| Physical context | Saved PP t/s | Current PP t/s | Saved TG t/s | Current TG t/s |
| ---: | ---: | ---: | ---: | ---: |
|2048|1641.013|1636.740|28.051|28.080|
|4096|1546.892|1541.715|28.050|28.089|
|6144|1520.829|1515.390|28.051|28.103|
|8192|1504.923|1499.339|28.041|28.091|

All four128-token output streams match. The separate8K/TG1 launch trace
verifies192 qualified HC fusions,144 native GDN4 calls and zero full-head GDN
or previously excluded candidate calls. Frozen review and40 artifact hashes
pass, followed by the external owned-process/KFD/model/registry checks.

Binary `build/q2-gdn-native-product-r120/synapse-lie-bench`, SHA256
`246da1edb6d75200a2c665fbcc47dcf517d16b630f42f71d6b6140da2817a5ed`.
R122 plan `4c890bb7d64ae3b6ef620d93cfc7ca55bfed1aa7abb39901882da90068ca05a7`;
strong `304f403a9c2cd5de7aedf09cdc650409ba8d642ddb4de035fc2b169f4fd1e40f`;
release `0cbeea1d7cc2e7cf3027b2470761ecdb0abd4d47797da7ef0de22a53872cafdc`.
No owned workload, waiter, reservation or future grant remains. Larger dense
projection, readiness and ordinary-AR objectives remain open; MTP work stays
paused by owner priority.
