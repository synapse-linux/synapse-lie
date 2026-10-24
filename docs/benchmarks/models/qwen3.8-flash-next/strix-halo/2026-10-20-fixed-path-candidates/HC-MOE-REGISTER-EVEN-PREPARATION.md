<!-- SPDX-License-Identifier: MIT -->
# HC normalized-row register delivery preparation — October 24

R324 prepares one private P05 data-delivery experiment while the already
admitted R323 full256K comparison runs. This preparation snapshot contains CPU
checks and GPU-masked local compilation only. The subsequent
[R325 component qualification](HC-MOE-REGISTER-EVEN.md) passes; actual shared
model selection and model performance remain pending.

The retained R322 current-parent PP2048/TG1 trace records 46
`HcMoeHalfNextInjectKernel` calls taking 83.213280 ms, 6.7134% of prefill kernel
time. The complete HC role is 321.647079 ms, 25.950%. These are short-context
profile costs, separately from unprofiled TG128 throughput. Existing native
expert-combine/normalization/next-injection fusion is the comparator; reducing
launch count is not this experiment's mechanism.

## One delivery axis

The native fused kernel materializes 10240 normalized F32 values in LDS after
retiring the initial 2560-value MoE row. The candidate keeps streams 0 and 2
in the existing per-thread `v[]` registers and publishes only streams 1 and 3
to LDS. It preserves the expert FMA chains, residual writes, sum-of-squares
tree, scales, separate normalization rounding boundaries, F16 publication,
four-stream dot order, wave reduction and ascending final wave fold.

In particular, the two existing values remain distinct:

```text
half_input = residual * round_F32(scale * gamma)
next_input = round_F32(residual * scale) * gamma
```

For 256 threads, hidden2560 and four streams, the producer owns vector
`chunk * 256 + thread`. The three injection parts consume dimension
`4 * (part * 256 + thread)`. The mapping is:

```text
stream0 -> v[part]
stream1 -> LDS[dimension]
stream2 -> v[part + 5]
stream3 -> LDS[2560 + dimension]
```

The final part's threads128..255 carry zeros. All four original block barriers
remain, including the barrier retiring MoE reads before storage reuse, normalized
row publication and final partial reduction. Exact in-place injection follows
the existing C17 borrowed-span validator; partial overlap remains rejected.

The logical normalized-row LDS publication and consumer traffic halve from
40960 to20480 bytes each per token. This is a logical LDS budget, not measured
DRAM traffic. Register lifetime and the compiled instruction stream can offset
the saving.

## Actual static and CPU evidence

| gfx1151 kernel property | Selected native | Private candidate |
| --- | ---: | ---: |
| Static LDS bytes, including reductions | 41472 | 20992 |
| VGPR metadata count | 92 | 91 |
| SGPR metadata count | 38 | 38 |
| Private segment bytes | 0 | 0 |
| Static instruction packets within ELF function | 2833 | 2945 |
| Block barriers | 4 | 4 |

LDS falls by20480 bytes; instruction count grows by112. Metadata does not
establish achieved occupancy, a bandwidth limit or a speedup.

The initial2889/3059 count included trailing objdump alignment:56 native NOPs
and114 candidate code-end sentinels beyond ELF `st_size`. The corrected parser
checks every encoded instruction byte within each function and includes all
return blocks. Five parser cases cover padding, dual-word packets, branch
annotations, multiple returns and deliberately damaged inventories. Initial
whitespace/annotation parser failures are retained; numerical binaries and
compiled resource metadata are unchanged.

The rebuilt ordinary HC module retains all21 current-product native function
bodies and resource/argument metadata exactly. The private fixture retains its
ten common native bodies exactly and adds one distinct kernel. All11 bodies
and metadata are unchanged by the final executable link.

Seven focused CTests pass, including normal and ASan/UBSan/LSan ownership and
binding fixtures. The independent permutation fixture checks all10240 scalar
coordinates, all5120 unique odd-stream stores and128 tail threads, rejecting
ten deliberately wrong stream2 mappings. The existing C17 validator rejects58
invalid bindings. Reviewer fixtures reject changed graph scope, input seeds,
timing protocol, missing records and jointly corrupted FP64 witnesses. The
shared historical reviewer checks also pass. Local CPU peaks stay below98 C;
GPU visibility is masked throughout.

The new fixture uses the actual original-model router stride513. R322's
retained tensor descriptor gives `router.stack` width513; the shared model
caller passes `num_experts + 1`. Every new-mode case records this stride, and
the frozen preflight identity and independent FP64 checker require it. An
analytic CPU witness rejects substitution of257 while preserving the historical
fixture/oracle default257. Only the host fixture/input protocol changes: the
entire audited GPU image remains byte-identical. The earlier host executable
is retained separately, and all seven focused CTests pass after this correction.

## Tensor boundary budget

At the actual2048-row, hidden2560, four-stream, ten-expert envelope, logical
per-row tensor payload is:

| Role | Bytes per row |
| --- | ---: |
| Expert F16 output read | 51200 |
| Shared F32 row read | 10240 |
| Residual F32 read plus write | 81920 |
| Normalized F16 output write | 20480 |
| Router weights, gate, injection read/write and scale output | 156 |
| Total row-dependent payload | 163996 |

Gamma and next-injection weights add204800 bytes of constant tensor inputs.
Counting these once at the call boundary gives336068608 bytes; counting their
per-CTA row references gives755294208 bytes. Cache reuse, repeated scalar loads,
memory transactions and writeback are not measured here, so neither figure is
physical DRAM traffic. The private candidate changes none of these global
tensors; its byte saving is confined to normalized-row LDS delivery.

The same retained trace gives one actual Q8 vocabulary read at K2560/M248320:
675430400 weight bytes from34-byte Q8_0 blocks, taking3.087321ms. The resulting
218.776GB/s is a weight-payload/time proxy, not a measured hardware ceiling or
a limit on HC. Exact symbol plus grid must identify that call: the same generic
vector symbol appears123times across five output widths. The original name-only
selector failure is retained. The profiler reports native HC VGPR_Count96 and
SGPR_Count128, separately from ELF metadata92/38; no occupancy claim follows.

## Remaining qualification

The built numerical program reuses the existing complete-output harness. Its
private mode compares the selected fused one-kernel parent against the new
one-kernel candidate. The prepared protocol requires96 full-array pairs,
independent FP64 witnesses, two continuations, three changed-input graph
replays, actual captured function identity, guarded inputs/outputs and all
declared timing samples. After the measured work, the retained HSA image reader
must bind the co-resident parent/candidate code image to the audited bytes.
These were the preparation requirements; R325 subsequently completes them
with96 exact pairs,737856FP64 values, all graphs/loaded-image checks and full
raw-array CPU replay. Complete latency1.934437->1.797384ms(-7.084919%),6/6
favorable pairs,27verified hashes and independent external retirement.

The subsequent R325 local keeper/stage template passes36 rejecting scope,
archive, executable-identity and loaded-image controls, with18 protected keeper
functions unchanged from the completed R319. Its actual six-member stage
roundtrip and GPU-masked executable preflight pass. A premature freeze is
deliberately tested and refused locally before SSH because R323 had not yet
published its final verified release. R325 was a local method template
at that preparation checkpoint. It was subsequently frozen, admitted and
completed under its own recorded plan; the template checks are not GPU evidence.

The current shared model caller is `Executor::CombinePrepared` through
`lie_hip_qwen_hc_moe_next_inject`. A successful component still needs a private
shared-owner composition, actual launch proof and a matched original-model
comparison before automatic admission. Decode, MTP, other geometries and the
normal model selector remain outside this private fixture.

Evidence: local `evidence/q2-ar-prefill-recovery-20261019/r324-hc-moe-register-even/`.
[Source hashes, compiled images and preparation status](../../../../../development/validation/qwen-hc-moe-register-even-preparation-2026-10-24.json).
