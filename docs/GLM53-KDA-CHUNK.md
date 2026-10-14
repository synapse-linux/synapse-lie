<!-- SPDX-License-Identifier: MIT -->
# Kyojin KDA integration and measured limits

2026-10-08. The owner now prioritizes Kyojin as the GLM optimization reference.
This implementation selects two native numerical bodies at
[`9b43d671640f227277dad68002679f9857aba336`](https://github.com/Yamz-Labs/kyojin/tree/9b43d671640f227277dad68002679f9857aba336):
chunk64 fused recurrence/output and the off-diagonal intra-chunk preparation.
The original antirez GLM5.3-Flash weights and existing LIE benchmark remain fixed.

The original-model diagnostic improves prefill but has a slower complete job
and changed output. Numerical and quality qualification remain open; the
model option `LIE_GLM53_KYOJIN_KDA` defaults OFF.
[Machine-readable evidence](../config/glm53-kda-chunk-qualification.json).

## Same original 16K comparison

Only the new candidate ran. The saved immediate parent was neither rebuilt
nor replayed. Both records use the same 16,384 physical input IDs, eight
2048-token calls, capacity 32768, C1 greedy AR, 128 output tokens, cache 0,
warmups 0/repetitions 1 and installed ROCm instrumentation on the owner-reserved
.155. These are instrumented diagnostics, not canonical .157 performance.

| Measure | Saved parent `46daff58` | Kyojin candidate `1cbbf447` |
|---|---:|---:|
| Prefill seconds | 86.899925 | 82.870397 |
| Prefill token/s | 188.538713 | 197.706305 |
| Decode seconds | 13.214979 | 13.313600 |
| Decode token/s | 9.685979 | 9.614229 |
| Time to first token seconds | 91.443066 | 105.027765 |
| Complete job seconds | 106.146096 | 119.887952 |
| KDA prefill kernel sum seconds | 10.982949 | 6.384705 |
| Model `hipHostRegister` seconds | 3.478749 | 18.545562 |

Prefill throughput rises 4.862%; KDA kernel time falls 41.867%. The registration
path was not changed and the reason for its slower observed invocation is
unproven. Its time is retained in TTFT/job duration. Other stages also vary;
the whole prefill delta is not a pure isolated-kernel comparison.

Both produce 128 tokens and finish by length. The first 12 IDs match; index 12
is the first difference. This establishes neither quality damage nor quality
parity. No model quality threshold or reference output was relaxed.

The trace verifies 272 complete KDA compositions: 272 calls to each preparation,
gate prefix, diagonal intra, native off-diagonal, inverse, native recurrence,
output norm and history save, plus 544 state transposes. No chunk KDA call
occurs in DECODE. All 6458 logical prefill projections and 810 per decode token
remain accounted for.
[Attribution](../config/glm53-kda-chunk-model16k-attribution.json).

The measured binary's build ID identifies Kyojin, but its provider/source-pin
strings still named the previous Qwen/kyuz0 composition. A subsequent metadata
fix corrects those two strings and passes the executor contract in Release
and native sanitizers. The saved measured binary and its source archive remain
unchanged; no numerical source differs, and the metadata build was not rerun
on the model. Both binary hashes are recorded in the qualification receipt.

## What was imported and adapted

The selected `kda_fused_h_o` body uses BF16 WMMA, F32 accumulation and one
workgroup per value head. Its original rounding points and explicit FMA
policy are retained. Namespace linkage and removal of `restrict` from its
single transient in-place state are recorded edits. Eight waves own disjoint
state columns; the state is read before the chunk loop and written after it.

The selected `kda_inter_off_kernel` body is unchanged. It reads coalesced
head rows once, shares gated operands in LDS and computes six off-diagonal
blocks with the original sequential F32 FMA chains. Head is the fastest grid
axis. Torch includes, bindings, allocator and execution environment are not
imported. [Upstream numerical source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/kda_inter.cu).

LIE supplies causal four-tap convolution, normalization and BF16 preparation,
F32 log2 gate prefixes, diagonal dots, a bounded triangular inverse, state
transpose, output norm and history publication. This is a complete adapted
operator, not a claim of bitwise equality to Kyojin's entire Triton pipeline.
The diagonal/inverse preparation still differs from its optimized pipeline.

The native fused kernel uses the upstream optional scheduling variant
`EXL3_KDA_PF_SPLIT=2`. This local compiler reports 256 VGPR and 56 bytes private
scratch for it: an upstream spill-free claim is not a local result. The native
off-diagonal kernel reports 176 VGPR and no private scratch.

[Source manifest](../config/glm53-kda-chunk-port.json),
[offline reproducible selection](../tools/prepare-glm53-kyojin-kda.py),
[licenses and provenance](../THIRD_PARTY_GLM.md).

## Phase, state and resource contract

The C17 graph opts in only for PREFILL suffixes512..2048. DECODE and smaller
prefill tails retain their existing entries. The private component additionally
accepts 1..2048 for numerical/tail qualification. A one-token PREFILL remains
a prefill operation.

At 64 heads and 2048 tokens, 239,337,472 transient bytes fit in the existing
268,435,456-byte GB_EXPERT allocation. No buffer slot or hidden allocation is
added. The prior layer's FFN output is consumed before reuse; FIFO scope owns
the workspace until KDA state/history publication and later FFN reuse.
State remains F32 in original `[head,value,key]` order; a transient transpose
adapts the native body. Original projections and weights are not overwritten.
The BF16 temporaries change arithmetic, not stored model formats.

The wrapper validates all 15 buffers, owner/extents/alignment/writability,
pairwise and workspace aliases, and active expert-map overlap before launching.
Cancellation and failures drain and poison without publishing a partial public
frontier/output. Public ABI, persistent formats and metric definitions do not
change. Focused graph/lifetime/layout checks pass 3/3 in Release and native
ASan/UBSan/LSan; default-OFF graph and metadata contract checks also pass.
The offline analyzer passes 12 cases, including complete stage accounting and
refusal of a leaked decode/fallback kernel.

## Component results, including failures

Both revisions test H1/T65 with an independent FP64 recurrence, H64/T2048
against the retained original F32 GPU recurrence, all output/state elements,
guards, immutable inputs and exact chunk-aligned continuation at 64/1024.
History is byte-exact to the original; whole versus split candidate state
and output are byte-exact. No nonfinite values occur.

The unchanged tolerance is `3e-5 + 3e-5 * abs(expected)`. The full R2 case
has 14,605,559 output and 241,836 state violations; output relative L2 is 0.0047062
and state relative L2 is 0.0044280. Both component processes therefore retain
exit 1. Timing still runs as the owner requested; numerical flags were not
used to discard the candidate without a real-model experiment.

| Full H64/T2048 paired diagnostic | Original ms | Candidate ms |
|---|---:|---:|
| R1: native chunk, initial LIE intra preparation | 38.557974 | 33.078340 |
| R2: add Kyojin native off-diagonal preparation | 202.825498 | 117.153600 |

These single cold operator timings include dispatch overhead and vary strongly
between processes. Do not compare their absolute times across revisions or
extrapolate either ratio to model throughput. The model trace above supplies
the actual repeated-stage attribution; no additional microbenchmark sweep ran.

## Next Kyojin transfers, ordered by current evidence

1. **Wide BF16 and F32 projections.** Current prefill spends 13.031s in the
   four-token BF16 groups and 6.308s in the router groups. Reuse Kyojin's wide
   GEMM dispatch ideas and owned Qwen matrix primitives for the original
   formats. A kernel-choice cache alone cannot fix the missing matrix path.
2. **Finish KDA preparation.** Diagonal intra costs 1.418s and the triangular
   inverse 1.386s; output norm and preparation cost 1.158s/0.994s. Port the
   pinned block preparation/merge and fuse compatible stages. The imported
   recurrence itself costs 0.902s and native off-diagonal preparation 0.243s.
3. **Gate projection fusion in decode.** Kyojin combines first low-rank gate
   consumers and folds the second projections into gate/norm operations.
   Adapt to original Q8 roles and preserve their rounding; prefill and decode
   keep independent dispatch decisions.
4. **Registration/startup investigation.** The recorded 18.546s registration
   explains much of the worse complete request. Bound any prefault/placement
   experiment separately; no foreign cache, service, governor or fan changes.

EXL3 weight codecs and speculative decode rates are not drop-in evidence for
the original antirez GGUF model or LIE autoregressive decode. Attention, state
continuation, independent quality and the original 128K model curve remain open.

All three owner-reserved .155 windows have verified terminal children/groups,
empty KFD, unchanged original lease 52/110474256 and collected hashes. Model
six-field stat identity is unchanged; child/runner/analyzer exit 0 for the
model. Its release is 21:18:43.759852 UTC and independent closure 21:19:15.341461 UTC.
No GPU job, lease or waiter remains. Peer notifications were attempted for
each window; the outgoing MCP endpoint was unreachable and delivery is not
claimed. No .157 staging, GPU use, cleanup or admission occurred.
