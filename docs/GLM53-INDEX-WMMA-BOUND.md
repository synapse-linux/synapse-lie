<!-- SPDX-License-Identifier: MIT -->
# GLM Flash matrix indexer with input-scaled refinement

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

## Exact-ID quality witness prepared locally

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

The local configure/build exit 0/0 with GPU visibility masked. Three focused
CPU CTests pass, and both binaries validate the same saved 16,384 physical
IDs with identical file and little-endian token-array SHA256. These checks
establish build/input readiness only. After Q2's current `.157` window
strongly closes, fresh admission is required before running the
full-F32-frontier quality pair and canonical core PP/TG pair. The saved
synthetic index fixture already exited 0 on `.155` for the 2K boundary and
16K shape; repeating that identical synthetic check would not prove the
remaining original-model quality question. Neither the new quality candidate
nor its paired control has run original weights as this comparison. The
feature remains default OFF.
[Exact build commands, exits, flags and hashes](../evidence/glm53-index-wmma-quality-local-r1/qualification.json).

The [prepared .157 comparison](../config/glm53-index-wmma-20261009-r1-prepared.json)
now freezes all six staged file roles and four commands: full-F32 quality
control/candidate first, then unchanged 16K core PP/TG control/candidate.
Local validation rehashed every frozen file and checked the same model path,
physical IDs, context, chunk and output limit in all four commands. This is
only a local plan; it has no remote stage, job, lease or future GPU grant.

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
switches to its streaming top-k path beyond 128K capacity, which needs
separate quality and performance measurement. A future score-buffer change
must update the C17 plan and both scalar and WMMA score/selector strides;
changing only the allocation would leave GPU indexing invalid.
[Probe outputs and source hashes](../evidence/glm53-index-long-context-layout-r1.json).
