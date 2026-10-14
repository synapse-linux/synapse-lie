<!-- SPDX-License-Identifier: MIT -->
# GLM Flash matrix indexer with input-scaled refinement

The later [original-model 128K candidate-count diagnostic](GLM53-INDEX-128K-CANDIDATES.md)
now measures the previously missing passing-row distribution. It also
qualifies the counter's GPU predicate and a paired, synthetic 256-CTA grid
component; the historical pending-diagnostic statements below describe the
earlier checkpoint.

The opt-in Kyojin-inspired WMMA index scorer previously used a fixed `1e-4`
margin around the approximate rank-512 score. That margin restored the saved
original-model output, but it was measured rather than derived from the input
range. This experiment adds a second, default-OFF option,
`LIE_GLM53_INDEX_WMMA_BOUND`, which requires the existing WMMA option. It
measures the maximum absolute pooled F16 key and, for each query, the maximum
absolute F32 query element and sum of absolute F32 head weights. The threshold
is moved below approximate rank 512 by twice an input-scaled error envelope.
Scores above the threshold are recomputed by the original F32 scorer before
the final top-512 selection. Non-finite values and F32 queries outside the
supported F16 split range trigger full exact rescoring. DECODE is unchanged.

For finite operands, if every matrix score is within `E` of its original F32
score, an approximate loser below `rank512 - 2E` cannot enter the original
top 512. The code uses a deliberately generous F32 rounding envelope, plus
downward rounding of the threshold. **The gfx1151 WMMA accumulation contract
has not been independently proved against that envelope**, so this remains
a numerical experiment rather than a certified selection guarantee.

The direct same-input .155 fixture compares all live original F32 scores and
full top-512 orders at the 2K boundary and original16K shape. At 16K, raw
WMMA changes four of 2,048 query orderings and one selected set; input-scaled
exact refinement restores all 2,048 orderings. It recomputes 1,274,598 of
7,863,808 live scores (16.21%), versus 1,086,603 (13.82%) under the old
fixed margin. The matrix scorer plus F32 query packing takes 7.059 ms median
against 101.650 ms for scalar scoring on the same synthetic shape. Those
times omit refinement and the rest of the model.

One original antirez GLM5.3-Flash Q2 GGUF run used the unchanged 16,384
physical IDs, eight 2,048-token chunks, context capacity 32,768, cache off,
C1 greedy generation and 128 output tokens. The new candidate generated all
128 IDs exactly as the saved scalar control. Its instrumented trace confirms
77 launches each of matrix scoring, query packing, key maximum, bounded
threshold and exact refinement, with no scalar PREFILL scorer and no DECODE
leakage.

| Original 16K/TG128 diagnostic | Scalar control | Fixed-margin WMMA | Input-scaled WMMA |
|---|---:|---:|---:|
| Complete prefill, seconds | 67.483 | 72.809 | 92.288 |
| Complete prefill, tokens/s | 242.789 | 225.027 | 177.532 |
| Complete decode, tokens/s | 8.489 | 9.613 | 4.660 |
| GPU prefill idle gap, seconds | 0.152 | 5.249 | 15.063 |
| IQ2 paired expert kernels, seconds | 10.550 | 12.383 | 20.021 |
| Q2 scaled expert kernels, seconds | 6.807 | 6.827 | 10.674 |
| Index scorer + packing + refinement + both selections, seconds | about 5.15 | 2.340 | 5.268 |
| Generated IDs matching scalar | 128/128 | 128/128 | 128/128 |

The new key-maximum and bounded-threshold kernels together cost 0.051 s.
Exact refinement costs 4.731 s, including one 2.640 s call; other calls have
a 27.2 ms median. One IQ2 expert call lasts 7.696 s and one Q2 call 3.912 s.
The first prefill chunk alone contains 14.947 s of GPU idle intervals. These
events remain in the reported 92.288 s; no outlier is removed or throughput
recomputed. The one instrumented run establishes **no complete-prefill or
decode speedup**. It cannot assign the isolated stalls to this edit, and is
not canonical .157 performance evidence. The feature remains default OFF.

Subsequent alignment of the saved HIP API and memory-copy traces locates
14.912 s of that interval inside the first chunk's logits `hipMemcpyAsync`;
the device transfer itself lasts 0.053 ms. The scalar control's aligned API
call takes 5.057 ms. A later pinned-host trial still has a 668.926 ms API
call on the unchanged scalar numerical path and worsens whole prefill, so
pinning is rejected. Neither observation proves the cause of the runtime
stall. [Transfer trial and exact comparison](GLM53-PINNED-LOGITS.md).

Two production build attempts failed before GPU admission because unused
symbols were rejected by `-Werror`; a later CMake-wired fixture build exposed
one more unused variable. All three exit-code-2 records are retained. The
corrected production and bound-fixture builds and five focused CTests pass;
the offline trace analyzer passes 15 tests. Synthetic and original-model GPU children,
runners and independent closures exit 0. The original model's six stat fields
remain unchanged; owned processes/groups retire, KFD is empty and the
original lease is free. Four start/final notices were attempted for both
scopes but MCP transport failed, so delivery is not claimed. No .157, foreign
process/service action, dependency installation, tuning or model conversion
occurred. The active build is configured with both index options OFF and its
benchmark executable is restored byte for byte to the saved scalar parent
(`a302c3f54ec1795a5535c96d7dcc32f44955d25c6f9ad8c936870fe8af5ab1f1`).
The tested candidate executable remains under `run/glm53-index-wmma-bound-r1/candidate/`
(`c9a4b6d70416401e335086029f3e97dc8bc8bc5787fb2c908f2be47ca289f12e`).

- [Machine-readable outcome](../config/glm53-index-wmma-bound-trial.json),
  [verified model trace](../config/glm53-index-wmma-bound-model16k-attribution.json)
- [Synthetic result](../evidence/glm53-index-wmma-bound-paired-155-r1/command.stdout),
  [model result](../evidence/glm53-index-wmma-bound-model16k-155-r1/bench.jsonl)
- [Model source archive](../evidence/glm53-index-wmma-bound-model-source-r1/source.tar.gz),
  [GPU closure](../evidence/glm53-index-wmma-bound-model16k-155-r1/strong-closure.json)

## Same-binary original-model repeat

The later HIP API alignment found that the first run's 14.912-second interval
was inside the first chunk's logits transfer call, while the device copy took
0.053 ms. To determine whether that single run obscured a whole-prefill gain,
the **same saved candidate binary**, unchanged physical 16K IDs and identical
8×2048/TG128/cache-off contract were run once more on .155. The scalar parent
was neither rebuilt nor replayed. The repeat's first-chunk logits call takes
1.896 ms, with a 0.140-second total prefill GPU gap.

| Original GGUF 16K/TG128 | Saved scalar parent | Bound WMMA r1 | Same binary r2 |
|---|---:|---:|---:|
| Complete prefill, seconds | 67.483 | 92.288 | **63.044** |
| Prefill, tokens/s | 242.789 | 177.532 | **259.881** |
| GPU busy union, seconds | 67.314 | 77.222 | 62.902 |
| GPU span minus busy, seconds | 0.152 | 15.063 | 0.140 |
| Index scoring, packing, refinement and selection, seconds | 5.151 | 5.268 | **2.698** |
| Decode, tokens/s | 8.489 | 4.660 | 7.238 |
| Greedy output IDs equal parent | 128/128 | 128/128 | 128/128 |

The r2 prefill is 7.04% faster than the immediate scalar parent and its index
stages save 2.453 seconds. The two candidate prefill runs are far apart, and
the scalar controls also contain unrelated kernel outliers. This is a
promising **kernel** result and a fast whole-prefill observation, not a stable
whole-model gain or canonical .157 qualification. DECODE dispatch is
unchanged; its r2 trace includes 1.744-second latent-attention and
1.499-second routing outliers, so the lower decode rate is not attributed to
the prefill-only index edit. Matching 128 greedy IDs and the existing 2,048
synthetic top-512 orders do not prove independent logits, state or task
quality. The gfx1151 WMMA error envelope remains unproved. The feature stays
default OFF, and the active benchmark executable is restored to the saved
scalar SHA256 `a302c3f54ec1795a5535c96d7dcc32f44955d25c6f9ad8c936870fe8af5ab1f1`.

The repeat exits child/runner/analyzer0. Independent strong closure verifies
unchanged original GGUF six-stat identity, retired processes/groups, KFD
empty, artifacts hashed and the original lease free. Four start and four
final peer notices were attempted; MCP transport failed, so delivery is not
claimed. No .157, foreign service/process, dependency, tuning, conversion or
cleanup action occurred. The next gate is an independent numerical and
continuation check of this exact binary, followed by matched repeated rates
when a performance window is available; the slow r1 is retained in full.

- [Frozen repeat plan](../config/glm53-index-wmma-bound-model16k-155-r2-plan.json),
  [machine-readable decision](../config/glm53-index-wmma-bound-model16k-r2-trial.json)
- [Verified repeat attribution](../config/glm53-index-wmma-bound-model16k-r2-attribution.json),
  [original-model output](../evidence/glm53-index-wmma-bound-model16k-155-r2/bench.jsonl),
  [strong closure](../evidence/glm53-index-wmma-bound-model16k-155-r2/strong-closure.json)

## Exact-ID quality witness preparation

The existing `synapse-lie-bench --suite glm-quality` path now has a locally
built **matrix-index WMMA plus input-scaled bound** candidate, frozen at
`run/glm53-index-wmma-quality-r1/bench-ready/candidate` (SHA256
`7e07a7b53c9335d33ea1242b1778b27a5b691ebfb9118adf447c5a1a96dde414`).
The saved scalar quality control is
`run/glm53-quality-r1/bench-ready/control` (SHA256
`13fa17df940fa0dde14b8976be468219f65646dea34c4a5439cc76cb4e081054`).
There is no source-code delta in the numerical/bench paths since that
control build; the new Release/gfx1151 configuration changes the index
WMMA and input-scaled-bound options only. All other experimental features,
including fast SwiGLU, are OFF. A recompiled synthetic index fixture is
retained separately; the previously saved qualified fixture remains the
numerical reference.

The local configure/build exited 0/0 with GPU visibility masked. Three
focused CPU CTests passed, and both binaries validated the same saved 16,384
physical IDs with identical file and little-endian token-array SHA256. These
checks established build/input readiness only. The saved synthetic index
fixture had already exited 0 on `.155` for the 2K boundary and 16K shape;
it was not repeated. The original-weight result follows below.
[Exact build commands, exits, flags and hashes](../evidence/glm53-index-wmma-quality-local-r1/qualification.json).

The [prepared .157 comparison](../config/glm53-index-wmma-20261009-r1-prepared.json)
froze all six staged file roles and four commands: full-F32 quality
control/candidate first, then unchanged 16K core PP/TG control/candidate.
Local validation rehashed every frozen file and checked the same model path,
physical IDs, context, chunk and output limit in all four commands. This is
the pre-admission plan, retained to show the exact frozen input and binaries.

## Original-weight full-logit and matched .157 result

After the Q2 window's strong closure, a fresh `.157` admission ran the four
frozen commands on the original antirez GLM5.3-Flash Q2 GGUF. The quality
suite calls `lie_sequence_prefill`, which enters `prefill_batch` in both
Release binaries. The candidate build has both index-WMMA and input-scaled
refinement enabled; its sparse batch branch uses the WMMA scorer beyond the
2K position. The scalar control has those options disabled. Both have all
other experimental options, including fast SwiGLU, disabled. This window
did not collect a per-kernel trace, so individual launch counts and timing
are not claimed for this run.

All 129 complete F32-vocabulary frontiers—one after prefill and one after
each of 128 decoded tokens—are byte-identical between the two binaries.
The witness compares 154,880 F32 logits per frontier, or 19,979,520 values
per binary. RMSE, maximum absolute error and maximum relative error are all
zero; 128/128 greedy output IDs match. This directly qualifies the tested
16K input and continuation, not all possible prompts, lengths or task quality.

The canonical core pair uses the exact same 16,384 physical IDs, context
32,768, eight 2,048-token prefill calls, 128 single-token decode calls,
one user, zero warmups, one repetition and KV cache off:

| Original 16K/TG128 on .157 | Scalar control | Bound index-WMMA candidate | Change |
|---|---:|---:|---:|
| Prefill, seconds | 63.395 | 60.992 | −2.403 s |
| Prefill, tokens/s | 258.441 | 268.623 | +3.94% |
| Decode, seconds | 10.825 | 10.766 | −0.060 s |
| Decode, tokens/s | 11.824 | 11.890 | +0.55% |
| First token, seconds | 64.721 | 62.303 | −2.418 s |
| End-to-end wall, seconds | 75.782 | 73.311 | −2.471 s |
| Full F32 frontier arrays equal | 129/129 | 129/129 | exact |

The observed 2.403-second prefill reduction is close to the 2.453-second
index-stage reduction in the saved `.155` trace, but the new `.157` pair is
only one run in control-then-candidate order. It does not establish a stable
whole-model gain or assign all of the elapsed difference to the indexer.
DECODE does not use this index-WMMA path; its 0.55% rate difference is not
credited to the edit. The gfx1151 WMMA error envelope is still unproved for
arbitrary inputs, and quality beyond 16K is untested. The candidate remains
default OFF pending repeated matched core runs and wider-context quality.

All four commands exited 0. The independent closure verified the release,
32 copied artifacts, original model six-stat identity, retired owned
processes/groups, KFD empty and five original leases free. A second scan
verified seven reference model stat tuples unchanged. Start and final peer
notices were attempted, but MCP transport failed, so delivery is not
claimed. There is no own GPU job, lease, reservation or future grant.
[Machine-readable result and hashes](../config/glm53-index-wmma-20261009-r1-result.json);
[compact raw reports and closure receipts](../evidence/glm53-index-wmma-quality-20261009-r1/collection.json)
are tracked locally. The two complete F32 binaries remain in the persistent
local and `.157` `run/glm53-index-wmma-quality-20261009-r1/` stage, outside Git.

## Long-context workspace boundary

A CPU-only C17 probe of the compiled batch planner confirms that the same
2,048-token chunk is accepted with context capacity up to 1,048,576 tokens.
The planner preallocates the F32 index-score matrix for the full capacity,
even when the current chunk is early in the sequence:

| Context capacity | Index scores | Complete batch workspace |
|---:|---:|---:|
| 32K | 64 MiB | 2.62 GiB |
| 128K | 256 MiB | 2.81 GiB |
| 256K | 512 MiB | 3.06 GiB |
| 1M | 2 GiB | 4.56 GiB |

The 1M score buffer reaches the planner's single-buffer 2 GiB limit exactly.
The complete workspace excludes model weights, persistent state and other
allocations. This establishes resource geometry only: it does not prove
that the original model fits, serves or performs well at 1M. The indexer
switches to its streaming top-k path when the *end of the current batch*
exceeds 128K, regardless of preallocated context capacity. Every query in
that batch uses the chosen strategy, including the first few queries below
the threshold. That path needs separate quality
and performance measurement. A future score-buffer change
must update the C17 plan and both scalar and WMMA score/selector strides;
changing only the allocation would leave GPU indexing invalid.
[Probe outputs and source hashes](../evidence/glm53-index-long-context-layout-r1.json).

The opt-in WMMA plus exact-refinement path selects approximate top-512 once
before refinement and selects final top-512 again afterwards. At a 2,048-token
batch ending exactly at 128K, both use resident radix keys. The next batch
starts at 128K and ends at 130K; its planner chooses streaming radix for all
2,048 queries. In the finite-score path, each streaming selector can read
every visible score up to 34 times (one nonfinite scan, at most 16 radix
iterations with two scans each, and one gather). Preview plus final selection
therefore have a **68-read source upper bound per score**. For the first 2K
streaming chunk this is 188.46 GiB of requested F32 score values across 11
DSA layers; over the 128K-to-256K prompt suffix the bound is 17.53 TiB.
These are *worst source-level read requests*, not measured DRAM bytes or
runtime. Radix prefix skipping and caches may cut the actual traffic sharply,
and the nonfinite fallback follows a different algorithm. A canonical 128K
point does not exercise streaming selection; a 256K trace must time preview,
refinement and final selection separately. A small boundary diagnostic can
explain the transition without substituting new token counts for the agreed
canonical benchmark. [Source arithmetic and hashes](../config/glm53-index-selector-dual-pass-prefill-audit.json).
A [hierarchical exact-selection audit](GLM53-INDEX-HIERARCHICAL-SELECT.md)
shows one way to replace streaming rereads without changing finite top-512
order; its extra CTA and launch cost remain unmeasured.

The input-scaled refinement also computes one pooled-key maximum with a
single 256-thread CTA per DSA layer and sparse chunk. In the saved original
16K trace, its 77 calls total 0.033 s, versus 2.157 s for exact refinement;
the per-call median rises from 0.134 to 0.688 ms as the pooled prefix grows.
At 256K the last chunk would ask that one CTA to inspect 16 MiB of F16 keys
per layer, and the full prompt requests 11.085 GiB of key values across
layers and chunks. These are source read counts, not measured device traffic
or a runtime extrapolation. A two-stage maximum could reuse retired
`GB_ATTENDED` scratch and preserve the current finite/nonfinite result, but
would add one launch per layer. Measure this stage at 256K before changing
the kernel; the 16K evidence makes exact refinement the more important
current target. [Source and trace audit](../config/glm53-index-key-maximum-depth-audit.json).
[Validation record](../evidence/glm53-index-key-maximum-depth-audit-r1.json).

### Cumulative index-score work in a full prompt

The allocation table above describes *peak workspace*, not how many scores
are computed over a request. The current scalar and WMMA prefill scorers both
visit every causally visible pool row after the first dense 2048-token window.
For absolute token position `p >= 2048`, each of the 11 DSA layers writes
`floor((p+1)/4)` F32 scores. With 2048-token chunks, the source-level count
for a complete prompt of `P` tokens is therefore
`11 * sum(floor((p+1)/4), p=2048..P-1)` score cells. It excludes preview,
refinement and selector reads or rewrites, so its byte count is a lower bound
on score-matrix traffic, not a DRAM measurement.

| Prompt / capacity | Preallocated score buffer | Cumulative valid F32 score stores | Relative stores vs 16K |
| ---: | ---: | ---: | ---: |
| 16K / 32K | 64 MiB | 1.35 GiB | 1.00x |
| 32K / 32K | 64 MiB | 5.48 GiB | 4.05x |
| 128K / 128K | 256 MiB | 87.98 GiB | 65.01x |
| 256K / 256K | 512 MiB | 351.98 GiB | 260.07x |
| 1M / 1M | 2 GiB | 5.50 TiB | 4161.44x |

Each score also represents 32 logical dot products of 128 elements in the
original indexer. At 256K the source requires 94,482,798,080 valid score
cells across DSA layers, representing about 387 trillion logical products;
the WMMA high/low representation can execute more physical operations. The
score producer still writes all valid cells before top-k, even when the
selector switches to its streaming strategy above 128K. Thus lowering only
the selector's scratch or changing the prefill chunk size would not remove
the quadratic scorer work. A future streaming score/top-k fusion might avoid
the global score matrix, but preserving causal visibility, exact rank/ties,
non-finite behavior and the WMMA refinement bound needs a separate numerical
gate. First measure the index stage's share at 128K/256K with the original
model after the frozen 16K import gate; the 16K trace's 4.3% index share is
not evidence that it stays small at long context. No long-context rate or
memory fit is claimed by this source calculation.

[Exact static counts, formula and source hashes](../evidence/glm53-index-long-context-work-r1.json).

The saved `.155` original-model 16K trace gives a more specific index
priority than score-cell counts alone. Its 77 calls in each index stage
reconcile exactly with seven sparse 2K chunks times 11 DSA layers:

| Index stage | Complete 16K GPU kernel time | Share of index family |
| --- | ---: | ---: |
| Bounded WMMA score producer | 0.322 s | 11.94% |
| Exact F32 refinement | 2.157 s | 79.93% |
| Query pack, preview, bound and final top-k | 0.219 s | 8.13% |
| Whole index family | 2.698 s | 100% |

The refinement kernel checks every visible F32 score before deciding which
exact dots to recompute. The saved 16K trace thus checks 363.29 million
source score cells in 2.157 s, an effective 168.46 million cells/s **including**
all candidate-dependent dot work. Source cells grow 65.006x by 128K and
260.074x by 256K. Holding that effective 16K rate fixed gives a diagnostic
140.192 s and 560.876 s for refinement alone; these are not predicted GPU
times because candidate density, memory and launch behavior change with
depth. They show why the exact-refinement stage needs explicit long-context
timing before optimizing the smaller 16K key-maximum cost.
[Source counts, saved trace and scenario limits](../config/glm53-index-refinement-depth-budget-audit.json),
[arithmetic validation](../evidence/glm53-index-refinement-depth-budget-r1.json).

An offline extraction of this exact refinement kernel from the local gfx1151
fixture and both retained original-model candidate executables finds identical
1,092-byte function bodies. The compiled body uses **26 VGPR and 23 SGPR per
lane, zero spills and zero LDS**. It contains ten static `ds_bpermute_b32`
instructions for the wave reductions; their static count is not the number
executed for each passing row. Unlike the 247-VGPR WMMA producer below,
refinement has no evidence of register spilling. Reducing its registers alone
is therefore a weak first target for the measured 2.157 s. The useful next
diagnostic remains original-model 128K passing-row counts alongside the
refinement-stage time: those measurements decide whether to test the prepared
256-CTA cap, candidate compaction or a different score pipeline. This ISA
comparison establishes neither occupancy nor a 128K speedup.
[Exact three-image comparison](../config/glm53-index-refine-isa-three-image-compare.json),
[reproducible audit tool](../tools/glm53-audit-index-refine-isa.py),
[local command exits and hashes](../evidence/glm53-index-refine-isa-three-image-local-r1/receipt.json).
An [optional DPP reduction candidate](GLM53-INDEX-REFINE-DPP.md) now removes
most compiled cross-lane permutes while retaining the lane-zero addition tree;
its device equality and rate remain unmeasured.

The current WMMA producer launches one 32-thread CTA per 16-query by
16-pooled-key tile. For complete aligned 2K chunks, its exact launch count
over all 11 DSA layers grows as follows; the second count excludes only CTAs
that take the kernel's coarse causal early return:

| Prompt | Launched CTAs | CTAs past early return |
| ---: | ---: | ---: |
| 16K | 1,576,960 | 1,424,192 |
| 128K | 93,671,424 | 92,296,512 |
| 256K | 371,937,280 | 369,165,632 |
| 1M | 5,917,069,312 | 5,905,917,248 |

At 256K fewer than 0.75% of these CTAs return early, so improving that guard
cannot address the long-context work. Pinned Kyojin source uses a 64-query by
128-key Triton prefill tile with eight warps, 256-query row slabs and default
32,768-key score tiles. Each output tile covers 32 times as many cells, but
Kyojin writes F16 scores and uses tiled top-k merging; LIE writes F32 scores
and scans them again for exact F32 refinement. CTA ratio is geometry, not a
performance multiplier or matched benchmark. In LIE's saved 16K trace the
producer is only 0.322 s of the 2.698 s index family, versus 2.157 s of exact
refinement. A wider tile is therefore a measured hypothesis for long context,
not the first whole-model fix justified by the 16K trace.

Kyojin's default row-slab/score-tile backing is 16 MiB for its paged pooled
path when page entries divide 32,768. LIE's capacity-based F32 backing reaches
512 MiB at 256K and 2 GiB at 1M; the saved 16K run had a 32K capacity and a
64 MiB backing. LIE's preview, exact-refinement and final selector all address
that same capacity-based score matrix. Bounding it as Kyojin does requires a
coordinated C17 planner and scorer/selector/refinement change, with original
F32 rank, causal and tie behavior checked before any performance claim.
[Source hashes and exact grid arithmetic](../config/glm53-index-wmma-grid-depth-audit.json),
[offline validation](../evidence/glm53-index-wmma-grid-depth-audit-r1.json).

The scorer's source also repeats its packed query operands across key tiles.
Each active 32-lane CTA loads eight 16-half slices of both the high and low
query for each of 32 heads. Both wave halves load the same token query, giving
**512 KiB of source-level query load requests** and 8 KiB of pooled-key
requests per 16-query × 16-key CTA. For complete aligned prompts, the query
requests sum to 0.679 TiB at 16K, 44.010 TiB at 128K and 176.032 TiB at
256K across 11 DSA layers. These are operand requests in the HIP source,
**not** observed memory transactions or DRAM bytes; repeated addresses can
be coalesced or served by cache. A 32-key CTA that reused each query
fragment for two key tiles could halve the query requests if it did not
reload them, while increasing live keys and score accumulators. An offline
extraction of the local gfx1151 fixture's current scorer shows **247 VGPR
per lane, zero spills**, 48 static `global_load_b128` instructions and 16
static F16 WMMA instructions. The scorer's 3,964 machine-code bytes and
resource metadata are identical in the retained original-model `.155` bound
r2 and `.157` quality r1 candidate executables, each verified against its
frozen plan hash. This is already substantial register pressure;
blindly holding a second key tile live is a poor first candidate. The ISA
counts confirm a compiled vector-load body but do not measure dynamic loads,
cache misses, occupancy or model time. The saved 16K scorer is only 0.322 s,
so no wider tile is promoted from these counts.
First obtain canonical 128K scorer/refinement/selector times and candidate
counts. If the scorer is material, try register-aware reuse that keeps live
state bounded, compare code-object spill/resources, then measure the component.
[Reproducible source geometry](../config/glm53-index-wmma-query-traffic.json),
[audit script](../tools/glm53-index-wmma-query-traffic.py),
[three-image ISA comparison](../config/glm53-index-wmma-isa-three-image-compare.json).

A 2026-10-10 masked-gfx1151 screen tried separating each head's high and low
F16 WMMA chains while keeping both eight-step accumulation orders and their
final F32 sum. The experiment reduced the scorer from 247 to 244 VGPR and
31 to 24 SGPR, with no spills, but increased static instructions from 661
to 690 and function size from 3,964 to 4,012 bytes. It still requests the
same query and pooled-key fragments, so this is not the key-reuse transfer
suggested by Kyojin's wider tile. The candidate was not run on the GPU and
is not applied to the branch. The first masked configure exited 1 because
the Qwen MMQ/projections/GPU-scope prerequisites were omitted; the corrected
configure and fixture build exited 0. This static result is too small to
justify a full original-model run. The source patch and raw command exits
remain local.
[ISA comparison](../evidence/glm53-index-score-separate-halves-local-r1/isa-compare.json),
[candidate patch](../evidence/glm53-index-score-separate-halves-local-r1/candidate.patch).

The saved same-binary 16K prefill took 63.044243293 s. Its WMMA score stage
took 0.322103732 s and the complete index family 2.698000470 s. Removing
either stage with **zero replacement cost** would raise that one run's
throughput by at most 0.514% or 4.471%, respectively. This arithmetic gives
no long-context bound: cumulative valid score cells grow 65.01x from 16K to
128K while sparse query rows grow 9x. It does show that the scorer tile alone
cannot close the observed 16K whole-model gap.

Kyojin's tile-local top-k is exact for the *approximate* scores when each tile
retains at least 512 candidates under one total order. Applying that discard
before LIE's exact F32 refinement is unsafe. For a small top-2 example, one
tile's approximate scores `[10, 9, 8]` retain IDs 0 and 1, whereas exact
scores `[8, 7, 10]` select IDs 2 and 0. Every error is at most `E=2`; the
analogous `rank2-2E` cutoff is 5, so discarded ID 2 must be refined. A bounded
matrix design needs either the original full approximate matrix or a second
tile pass: first merge approximate tile top-512 to find global rank 512, then
regenerate each tile and exact-rescore every candidate at or above the
downward-rounded bound before merging exact top-512. It must preserve LIE's
lower-index tie order, non-finite/full-exact fallback and public selector's
destructive score marking. The second scorer pass and tile merges cost time;
smaller backing alone is not a speedup claim. The gfx1151 WMMA error envelope
also remains unproved.
[Timing arithmetic, counterexample and two-pass obligations](../config/glm53-index-tiled-refinement-audit.json),
[offline validation](../evidence/glm53-index-tiled-refinement-audit-r1.json).

The last 2K chunk reaches 0.073 s of WMMA scoring and 0.373 s of exact
refinement, compared with 0.020 s and 0.208 s in the first sparse chunk.
Sparse PV remains near 1.15 s per chunk in this one trace. Refinement sums
over the request range from 188.1 to 207.1 ms across the 11 ordered DSA
layers, only 1.10x from the lowest to highest. The refinement
kernel reads every approximate score and performs the exact F32 dot only for
scores above its bound. Its preview's top-512 winners alone imply at least
`11 * 512 * (P - 2048)` exact scores in a prompt of `P` tokens: 80,740,352
at 16K and 726,663,168 at 128K. The full scan still visits all valid score
cells, which grow 65.01x from 16K to 128K. This trace has no counter for the
actual number of passing candidates, so neither the 9x minimum rescore count
nor the 65x scan count is a runtime projection. Measure both stage time and
candidate count at the first canonical long-context point before selecting
an enlarged WMMA tile or a refinement compaction. The host is `.155`, so
these are diagnostic kernel durations rather than `.157` performance rates.
[Reproducible depth table](../evidence/glm53-index-depth-trace-16k-r1.json),
[offline reader](../tools/glm53-index-depth-trace.py),
[original-model input and trace attribution](../config/glm53-index-wmma-bound-model16k-r2-attribution.json).

The offline reader now hashes the ROCm CSV in 1 MiB blocks, so a long trace
does not require one whole-file Python allocation. It also accepts the
`index_scores_prefill` decode marker used by the opt-in F32 wave decode path,
while the bounded-WMMA prefill still uses `index_scores_wmma16`. A synthetic
256K/2K-chunk trace passes its dispatch and depth checks. Reanalysis of the
saved real 16K CSV reproduces the existing JSON data and SHA256 exactly.
This prepares attribution, not a 256K performance result.
[Focused test and preserved command exits](../evidence/glm53-index-depth-reader-long-context-r1.json).

### How much could a tighter threshold remove?

The current error envelope multiplies each query's maximum F32 magnitude by
the maximum F16 magnitude across **all pooled keys through the end of the
chunk** and by the sum of absolute head weights. For an early query this
includes later keys outside its causal score mask. One extreme key therefore
widens the cutoff for every query in that DSA chunk. This makes a causal
per-key or per-tile envelope a
possible experiment, but the current gfx1151 WMMA error guarantee is itself
unproved; simply lowering the margin would weaken the quality gate.

The existing `.155` numerical fixture already counts the bound's candidates.
At its 16K-shaped 2K chunk, 2,048 sparse queries yield 1,274,598 exact
rescored cells. The current rank-512 cutoff includes at least 1,048,576
cells (512 per query), leaving **226,022 cells, or 17.73% of current
rescoring**, as the maximum count reduction from threshold tightening alone
on that synthetic input. At its five-query 2K boundary, the count is 2,561
versus a 2,560 floor. These are counts, not original-model candidate counts
or a runtime saving; the same kernel still scans every visible score. A
different certified selection algorithm could avoid some of the current
top-512 exact dots, so the floor applies specifically to this cutoff scheme.
Before implementing a more complex per-key bound, record candidate counts on
the original long-context diagnostic. If those counts remain near the floor,
the more relevant target is the exact F32 dot path and its query reuse.
[Source formulas and fixture arithmetic](../config/glm53-index-refine-bound-audit.json).

The saved original-model 16K trace also separates the growth of two stages
without requiring another GPU run. From the first to the last sparse 2K
chunk, visible score cells rise exactly 5x (1,572,352 to 7,863,808 per
layer); bounded exact-refinement kernel time rises 1.789x (208.273 to
372.637 ms across 11 layers), and WMMA score time rises 3.659x (19.997 to
73.164 ms). Actual passing-candidate counts are absent, so this is not a
decomposition of refinement time into scanning and exact dots.

At the final query of a 16K prompt the refinement grid has 512 CTAs, eight
waves per CTA and one row check per wave; at 128K it caps at 1,024 CTAs and
each wave checks four rows. The present rank-512 scheme forces at least
12.5% of the 4,096 visible rows through exact scoring for that 16K query,
but only 1.5625% of 32,768 rows at the 128K final query. Actual fractions
can be higher, including 100% on a nonfinite fallback. Across complete
prompts, the minimum exact-dot count rises 9x from 16K to 128K, while the
full approximate-score scan rises 65.01x. These are source counts, not
128K timing or DRAM measurements. A direct original-model long-context
diagnostic needs the number of bound-passing rows by chunk and DSA layer
alongside stage timing; run it separately from canonical PP/TG. Those counts
determine whether dense candidate execution or the all-row WMMA producer
deserves the next implementation effort.
[Exact launch geometry and trace arithmetic](../config/glm53-index-refine-depth-geometry-audit.json).

The refinement grid limit also has a substantial launch cost. Counting only
the sparse chunks after the first dense 2K chunk, with the current 1,024-CTA
limit and all 11 DSA layers, gives the following source-level totals. A
512-query score tile changes the number of kernel calls but not these CTA
totals. The alternative limits are analytical; no launcher has been changed.

| Physical prompt | Refinement CTAs, limit 256 | Current limit 1,024 | Limit 4,096 | Current WMMA-score CTAs |
| ---: | ---: | ---: | ---: | ---: |
| 16K | 36,044,800 | 50,462,720 | 50,462,720 | 1,576,960 |
| 128K | 359,006,208 | 1,301,938,176 | 2,997,485,568 | 93,671,424 |
| 256K | 728,104,960 | 2,778,333,184 | 8,903,065,600 | 371,937,280 |
| 1M | 2,942,697,472 | 11,636,703,232 | 44,336,545,792 | 5,917,069,312 |

The current kernel assigns rows `blockIdx.x*8+wave` and advances by
`gridDim.x*8`. Changing only the grid limit still assigns each row to exactly
one wave, so it does not change the per-row F32 arithmetic. A 4,096-CTA grid
would, however, launch 2.30 times as many refinement CTAs at 128K and 3.81
times as many at 1M; it is not justified by the source alone. A 256-CTA grid
would launch 72.4% fewer at 128K but make each wave inspect up to 16 rows
instead of four, with the same candidate-dependent exact dots. The 16K
synthetic fixture's 16.21% candidate fraction cannot establish the original
model's 128K fraction. Thus the next diagnostic remains the original-model
passing-row count and per-stage time at one canonical long-context point;
that decides whether to try a smaller grid or candidate compaction. These
CTA counts are neither GPU time nor predicted throughput.
[Reproducible source-guarded audit](../tools/glm53-index-refine-grid.py),
[full table and source hashes](../config/glm53-index-refine-grid-audit.json),
[command exits](../evidence/glm53-index-refine-grid-offline-r1/receipt.json).

Query staging has a different break-even point in the **bounded WMMA
refinement** than in the direct all-row F32 scorer. `index_refine_scores`
reads all 4,096 F32 query values only for a row passing the cutoff, while
the launch reserves one CTA for every eight rows up to a 1,024-CTA cap.
At the last query of 128K or 256K, an unconditional 16 KiB query copy into
LDS in each of 1,024 CTAs would request 16 MiB of query data per DSA layer.
The present rank-512 scheme requires only 512 exact rows at its floor, or
8 MiB of logical query reads. At the last query of 16K the corresponding
figures are both 8 MiB (512 CTAs and 512 exact rows). Thus eager staging
does not even reduce requested query bytes unless more rows pass than CTAs;
it also adds LDS accesses and a barrier. These are source-level requested
loads, not measured DRAM bytes: the cache may already serve repeated reads.
The saved synthetic 16K fixture averages 622.36 passing rows per query,
but it does not establish the count or CTA distribution on original 128K
inputs. A conditional or row-compacted reuse design should follow measured
passing-row counts; eager LDS staging is not the next long-context test.

The current exact F32 prefill scorer also loads all 4,096 F32 query elements
for each valid pool score. Across 11 DSA layers, that is 1.488 trillion
logical query-element reads at 16K and 96.732 trillion at 128K. If none hit
cache, these reads would represent 5.41 TiB and 351.91 TiB respectively;
those are **not measured DRAM bytes**. A quality-preserving candidate is to
stage one F32 query per CTA and score several pool rows while retaining the
same product, reduction tree and head accumulation order. It would reduce
repeated global query loads but leave the 4,096 products and F32 score store
per pool unchanged. LDS occupancy and synchronization may offset the saving,
so kernel timing and full-logit identity are needed before any promotion.
This candidate concerns the direct all-row F32 scorer; the bounded WMMA
refinement above has sparse cutoff-dependent loads and a different threshold.
[Exact source-only counts](../evidence/glm53-index-query-reuse-static-r1.json).

The decode path has a different scaling boundary. It already uses the
parallel selector, but `lie_glm53_gpu_index_decode` still launches the
original score kernel over `floor(visible/4)` pools in each of 11 DSA layers.
Sparse latent attention then reads at most 2051 selected positions; its
selected-key span does not grow with the context. At a 256K visible prefix,
one emitted token requires 720,896 valid index scores across those layers,
at least 2.75 MiB of F32 score stores and about 2.95 billion logical
128-element dot-product multiplications. The corresponding 16K count is
45,056 scores, exactly 16 times smaller. These are source counts, not a
measured decode rate. A reactive scheduler can improve overlap among
independent sequences, but it cannot remove this one-sequence score work;
any C1 decode improvement must change the numerical kernel or selection
algorithm and pass the existing quality gate.
