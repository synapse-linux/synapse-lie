<!-- SPDX-License-Identifier: MIT -->
# Flash dense attention using owned Qwen WMMA

The first implementation following the [Kyojin review](GLM53-KYOJIN-AUDIT.md)
connects dense causal MHA to the initial Flash prefill window. It reuses the
owned Qwen attention and half-weight matrix kernels while LIE C17 retains
model binding, phase policy, resources and publication. Original antirez
Q8 K/V weights are decoded into bounded transient views; no model conversion,
external executor or new runtime dependency is introduced.

One new original-model run on the owner-reserved .155 lowers complete prefill
from **12.054312 to 8.007072 seconds**, equivalent to **169.898 to 255.774
tokens/s (+50.546%)**. This is an instrumented diagnostic with the same
physical 2048 input tokens, chunk2048 and TG128 as the retained parent.
The complete job and first-token latency worsen alongside increased memory
registration time. Independent model quality and canonical .157 performance
remain open; the candidate remains behind the existing default-OFF build gate.

## Complete comparison

The retained parent is `8ab441e897fcf7068072fceb9e9c74a7c3159878`, binary
`9fea8ff653630d3c228156a43efde7f90149fc2904e90786890eca722aed6e1b`.
It is neither rebuilt nor replayed. The new candidate is based on the audit
checkpoint `a34958a5d48356799c53fff990f103a7a54e2adf`, with binary
`7ee2c74d41b1bfe30c5d4bd22290cd982698b8901fe148767eaddd59a29edfcf`.

| Metric | Retained dense Q8 | Dense MHA candidate |
|---|---:|---:|
| Executor prefill, s | 12.054312 | 8.007072 |
| Equivalent diagnostic PP, tokens/s | 169.897715 | 255.773897 |
| Executor decode128, s | 14.292222 | 14.361596 |
| Equivalent diagnostic TG, tokens/s | 8.955920 | 8.912659 |
| Complete core job, s | 35.603823 | 41.632396 |
| First token, s | 19.907612 | 25.900876 |
| Setup `hipHostRegister`, s | 7.103894 | 17.462279 |
| Prefill GPU gap, s | 0.154460 | 0.086538 |
| Decode kernel sum, s | 12.390219 | 12.971176 |

Both use existing `synapse-lie-bench`, C1 autoregressive greedy generation,
context4096, no warmup, one repetition, zero prefix-cache budget and no token
padding/substitution. Input IDs have LE SHA256
`622f01dc382ad5d7678d0da3804dbea1c8d31999b578dfdac83dbb68b4e4605f`.
All 333 benchmark-core files remain unchanged. Rates are computed directly
from the existing executor timers; there is no normalization, outlier removal,
median substitution or comparison with external EXL3/speculative results.
Decode code is unchanged; its elapsed variation is not a decode improvement.
The cause of the observed setup regression was not independently established.

Complete prefill kernel accounting, in seconds:

| Stage | Retained dense Q8 | Dense MHA candidate |
|---|---:|---:|
| Latent DSA attention | 4.048208 | 0 |
| Dense WMMA attention | 0 | 0.192259 |
| Expanded K/V matrix projections | 0 | 0.156339 |
| Transient K/V weight expansion | 0 | 0.006584 |
| Expanded K/V narrowing | 0 | 0.035490 |
| Q8 per-head MMQ | 0.092115 | 0 |
| IQ2 expert gate/up | 1.393055 | 1.434556 |
| Q2 expert down | 1.066356 | 0.864710 |
| KDA | 1.362999 | 1.311842 |
| BF16 groups | 0.991830 | 0.999187 |
| F32 router groups | 0.791308 | 0.770437 |
| Dense Q8 I8 | 0.702484 | 0.733634 |
| Dense Q8 F16 | 0.158999 | 0.171334 |
| Q4 KDA MMQ | 0.468693 | 0.479151 |
| mHC/norm | 0.364588 | 0.364193 |
| Activation packing | 0.226384 | 0.167735 |
| Expert routing | 0.142242 | 0.145397 |
| Activation/combine | 0.080801 | 0.081377 |
| Final output Q8 vector | 0.003074 | 0.003054 |
| Dense DSA selection | 0.002875 | 0 |
| Other | 0.001425 | 0.000985 |
| Runtime fills | 0.000740 | 0.000513 |

The full new attention path costs **0.390673 s**, including K/V projections,
weight expansion and narrowing. The retained latent attention plus its two
head projections costs **4.140323 s**. Attention-only speed ratios must not be
reported as an end-to-end gain. Expert/KDA/packing variations remain visible;
the measured total PP improvement is 50.546% in rate, 33.575% in elapsed time.

## Dispatch and resource contract

`lie_glm53_mha_eligible` accepts 17..2048 tokens only when the entire visible
prefix is at most 2048. Short tails, one-token decode and sparse windows keep
the existing latent path. This result therefore establishes no gain beyond
the first dense window and no long-context model fit or serving capability.

The C17 graph validates original rank-three Q8 K_B `[64,512,256]` and V_B
`[64,256,512]`. K_B is transposed while decoding a temporary F16 view for key
expansion; original stored bytes are unchanged. Qwen's selected half-weight
GEMM expands the original F16 latent cache into 64 distinct key/value heads.
The selected causal WMMA attention then writes final 256-dimensional heads,
avoiding absorbed-query attention and the subsequent V_B head projection.

The existing 44-buffer session reuses retired `GB_Q_LOW`, `GB_ATTENDED` and
`GB_EXPERT` storage in FIFO order. Each expanded K/V cache needs
`visible_prefix * 64 * 256 * 2` bytes; shared projection scratch needs
16,777,216 bytes for decoded weights plus `visible_prefix * 64 * 256 * 4`
bytes for F32 output. The C17 plan sizes for the saved prefix, not only the
current short chunk. Canonical chunk2048 allocations already cover these
extents; smaller-chunk plans can grow existing allocations. There is no
hidden persistent cache, additional buffer slot or upstream allocator.

Before any latent/pool/tail mutation the wrapper checks all 20 descriptors,
complete extents, owners, alignment, mutable roles, pairwise aliases and active
expert-map overlap. The existing pool4 and latent-store bodies remain intact.
FIFO completion, failure drain/poison, cancellation and public frontier/logit
publication retain their existing C17 contract. Public ABI and metrics fields
are unchanged. Scheduling enables safe scratch reuse; this experiment does
not isolate or establish a reactive-scheduling throughput gain.

## Selected numerical source and precision

The retained LIE/Qwen kernel source SHA256 is
`c814538cb15699f3c0ace8d4abc4773efc6d9bbf78c0e2a663fc4554f0d0b331`,
based on independently pinned Gufo `f783fedb9bea2ec7de941f6da4e02f4a4596b29e`.
It includes owned LIE changes and is not pristine upstream. Six selected
files retain the original attention/F16 GEMM bodies, fragment/load/Q8 helpers
and MIT license. [Manifest](../config/glm53-qwen-mha-port.json) and
[selector](../tools/prepare-glm53-qwen-mha.py) pin and verify every selection
and adapted body. The manifest's initial `GPU_qualified:false` is historical;
the separate receipts below record subsequent actual qualification.

The attention body changes head geometry from 24 query/two KV heads to 64/64,
one head per CTA and 32 query rows, retaining its original causal partial-tile
correction, online softmax and F32 accumulators. Only the no-mask/no-output-gate
specialization is launched; Flash has no RoPE here. Half-weight GEMM retains
the selected split-K16 accumulation chains. Original Q8 model formats are
unchanged, but reassociating MLA products and using F16 query/probability/K/V
operands changes rounding. This is not a bitwise-equivalence claim.

## Actual validation and remaining limits

Four focused Release CTests and the same four native ASan/UBSan/LSan tests
pass: layout, graph, lifetime and executor contract. They cover prefix-based
scratch sizing, exact phase/weight binding and MHA failure drain/poison.
The first HIP build exits2 because the selected `LoadFrag` helper was omitted;
its logs are preserved. Adding that exact pinned helper allows build exit0.
Offline trace-analyzer tests pass and reject both generic fallback leakage and
an MHA entry in DECODE even when aggregate projection counts would match.

The existing GPU fixture's new `--mha-only` mode passes four .155 cases:
position7/T17, position0/T65, position2031/T17 and position0/T2048. Independent
FP64 checks cover 2,949,120 expanded projection values and 420 attention
outputs, with maximum absolute error 7.62939453125e-6 and zero exceedances of
the unchanged `8e-5 + 5e-5 * abs(expected)` threshold. Small expanded arrays
are exhaustive; prefix2048 projection comparisons are sampled. All expanded
and output values are finite, input/weight bytes and guards are preserved.
One 65-token call and 32+33 calls have byte-identical complete output and
latent/pool/tail state. A future-key change preserves the first query output.
Invalid short weights/workspace, query alignment and output aliases refuse
before mutation. Active-map overlap is checked in source but is not a new
executed GPU case here. Assertion counts are not model-quality sample counts.
[Functional receipt](../config/glm53-qwen-mha-functional-qualification.json).

The actual original-model trace records 11 new attention launches, 22 expanded
K/V GEMMs, 22 weight expansions and 22 narrowings. It records no latent
attention or Q8 per-head MMQ in this prefill and no new MHA work in decode.
The logical inventory remains 788 prefill projections in 746 projection kernels
and 810 per decode token. Both runs emit 128 tokens with finish=`length`;
the first 105 IDs match, with drift at zero-based index105 (1590 versus8387).
Full decoded continuations are retained. Passing new operators and a readable
truncated continuation do not establish independent task quality. Prior
compact-expert threshold failures, full-state/fault/long-context and .157
performance gates remain open.
[Model comparison receipt](../config/glm53-qwen-mha-model-qualification.json),
[complete runtime attribution](../config/glm53-qwen-mha-attribution-155-r1.json).

Both scopes close with actual child/runner exits0; the model analyzer exits0.
Functional CPU peak is71.125°C, model peak93.375°C. Functional release is
18:33:13.561407UTC and independent closure18:33:46.259381; model release is
18:38:22.138001UTC and independent closure18:38:40.537235. All142/530 frozen
source hashes, binaries, original model six-stat fields and archive members
verify. Raw profiler CSVs have a verified lossless archive and remain on disk.
The first notification-receipt recording exits1 after messages had succeeded;
the corrected receipt is saved without duplicate messages. All four start/final
notices succeed; owned groups retire, global KFD is empty and the original
lease is free. The .155 owner assignment persists with no active job, GPU
handle, lease or waiter. No .157 access, foreign process action or cleanup occurs.

## Next work

1. Sparse attention beyond2048: adapt a tiled latent QK/PV path with explicit
   C17 score-slice limits. The dense result does not optimize that path.
2. Wide BF16/F32 projections: their combined1.769623s remains larger than new
   dense attention; preserve original stored types and qualify any rounding.
3. KDA chunk64: retain recurrent state/tails while replacing the sequential
   recurrence, following the separate Kyojin preparation/precision contract.
4. Decode fusion and independent model quality remain separate work. Retained
   parent binaries, fixed benchmark tokens and historical failures stay intact.
