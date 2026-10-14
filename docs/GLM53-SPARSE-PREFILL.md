<!-- SPDX-License-Identifier: MIT -->
# Flash sparse prefill using Qwen WMMA primitives

The later [Kyojin-inspired query reuse](GLM53-LATENT-QUERY-PACK.md) narrows
scaled queries once per64-row slice, raises bounded scratch to38,830,080
bytes, and improves the same original16K prefill diagnostic twice. The
initial composition and measurements below remain historical.

The next Flash path is connected in the C17 PREFILL graph. It shares gathered
latent keys across 32 heads, computes QK and softmax statistics, then computes
PV in a separate pass. It uses the already-selected owned Qwen WMMA fragment
and load bodies, following the two-pass design identified in the
[Kyojin review](GLM53-KYOJIN-AUDIT.md). It imports no external executor,
allocator, Python/Triton runtime, model format or dependency.

All four new .155 GPU cases pass. One new full DSA component at position16384
with2048 tokens takes **0.412190 s**, versus **0.950936 s** for the retained
paired-head implementation: **56.654% less elapsed time, 2.307x rate**.
This includes original latent storage, pooling, index scores and selection.
It is a single synthetic component comparison timed through GPU scope drain,
not original-model throughput or canonical .157 performance.

## Explicit phase and memory policy

C17 selects the new entry only for PREFILL chunks of17..2048 tokens whose
complete visible prefix exceeds2048. The initial eligible dense window keeps
the [qualified MHA candidate](GLM53-DENSE-MHA.md). Short prefill tails and
one-token DECODE retain their previous entries. A one-token tail is still
PREFILL; dispatch does not infer the phase from its token count.

The new private composition retains original Q8 absorbed-query and output
head projections. It consumes the original token-major F16 latent512 cache
and the original per-query2051 selection slots, including the causal pool4
tail. Negative, future and out-of-range IDs are masked before reads. It changes
neither the selected order nor the persistent latent/pool/tail layouts.

Scores and statistics are sliced into at most64 query rows, with2112 padded
score columns per head. The initial C17 cap was **34,635,776** bytes, reusing
retired GB_EXPERT storage inside the existing44-buffer session. Existing
MHA/expert extents already cover this amount; no buffer or additional persistent
allocation is added. The workspace is reused only after FIFO consumers finish.

The compound wrapper validates all16 descriptors before the first state write.
The direct operator separately validates all five complete views, owners,
alignment, writeability, aliases and active expert-map overlap. Failure drain,
poison, cancellation and public output/frontier publication remain owned by C17.
Public ABI and metric fields are unchanged. This is a numerical optimization;
it does not establish an isolated reactive-scheduling speedup.

## Numerical mechanism and source

The QK pass tiles32 heads by64 selected keys with64-dimensional reduction
chunks. It scales each F32 query by1/16 and narrows to F16, reusing Qwen's
WMMA fragment mapping and F32 accumulator. Bounded LDS tiles avoid retaining
the entire512-dimensional query in registers. The pass writes F32 scores and
online maximum/sum statistics. PV stages16 gathered latent values at a time,
narrows the unnormalized exponentials to F16 and accumulates512 output
dimensions with F32 WMMA before dividing by the full row sum.

This is a new LIE composition of selected Qwen numerical primitives, not a
claim that an unchanged Qwen attention kernel implements Flash latent512.
The existing F16 helpers and MIT notice are pinned by
[the MHA source manifest](../config/glm53-qwen-mha-port.json).
The new C17/HIP sources, geometry, phase policy and Kyojin algorithm reference
are recorded in [the sparse port manifest](../config/glm53-latent-prefill-port.json).
Its initial unqualified flags are a preparation snapshot; subsequent evidence
is recorded separately below.

The original scalar path uses F32 queries and probabilities with a different
dot and reduction order. The new F16 operands and matrix accumulation change
rounding. Original weights are untouched; passing operator checks does not
prove full-model quality neutrality.

## Actual new-only qualification

| GPU case | Additional coverage |
|---|---|
| position2032 / T17 / capacity4096 | Crosses the dense/sparse boundary, invalid and empty IDs, nonfinite heads, refusal before mutation |
| position16384 / T65 / capacity32768 | Crosses the64-query workspace slice, complete output equality against32+33 calls |
| position131055 / T17 / capacity131072 | Causal reads at the128K frontier |
| position16384 / T2048 / capacity32768 | Full prefill geometry plus compound DSA comparison with retained paired-head attention |

The600 sampled independent FP64 outputs have maximum absolute error
**4.4778305363576965e-6**, with zero exceedances of the unchanged
`8e-5 + 5e-5 * abs(expected)` threshold. That oracle independently evaluates
the declared half-query dot and softmax; comparison with an F32-query FP64
reference separately measures a maximum6.7006173303657546e-7 change from query
rounding. It does not model task quality.

Every element of the complete coupled output is finite and compared against
the retained paired-head output: maximum difference **5.679205060005188e-6**,
zero threshold exceedances. Original latent/pool/tail state and selected IDs
match byte for byte. Complete split65 versus32+33 output matches exactly.
Future latent changes preserve the full first-query output. Input bytes and
buffer guards are checked. Short workspace, unaligned latent views, output
alias and one-token use of the new private entry refuse before mutation.
The source checks active-map overlap, but no new GPU case exercises that guard.
Large assertion counts are not independent numerical or quality samples.

Four focused Release CTests and the same four native ASan/UBSan/LSan tests pass:
batch layout, batch graph, session lifetime and executor contract. They verify
bounded scratch, exact phase selection, mixed shared-state bindings and
failure in the second sparse chunk with drain/poison and unchanged public
output/frontier. The initial build command exits2 because the newly introduced
CMake target required reconfiguration; logs are retained. Configuration and
actual HIP compilation then exit0. Existing build directories are reused.

The source-aligned GPU plan freezes147 files and binary
`363a5a05103392eae08499a5b830843fb28a2a8deb1310b02b27b8414b6a9ecb`.
Child and runner exit0, CPU peak78.625°C. Release19:10:23.060309UTC has SHA256
`381e3a6ce1ee30b87c156985f3cf6259340e6582818dd24dbec5c7b473f07a9c`;
independent closure19:11:10.453261 verifies all hashes, retired identities and
groups, empty global KFD and the original52/110474256 lease free. All four
start/final notices succeed. No original model or other host is used.
[Full receipt](../config/glm53-latent-prefill-functional-qualification.json),
[frozen plan](../config/glm53-latent-prefill-functional-155-r1-plan.json).

## Original-model 16K diagnostic

The existing benchmark is rebuilt without changing its333 frozen core files.
Its saved MHA parent remains available without recompilation. A separate
**16,384-token input, eight complete2048-token chunks, TG128** is prepared
from exactly the same benchmark project-notes generator and original GLM
single-user Low template. CPU tokenization uses the retained qualified
tokenizer, with complete roundtrip and segmented-template checks. Seventeen
actual tokenizer calls exit0; all six original-model stat fields are unchanged.
The accepted body prefix is88,721 bytes and physical-ID LE SHA256 is
`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`.
No token IDs are padded or repeated to reach the length. The fixed2048 input
and its measurements are unchanged.
[New point identity](../config/glm53-existing-bench-input-16384.json).

Both saved binaries now complete this new point on .155 with the same installed
profiler, capacity32768, C1, greedy AR, cache off, zero warmups and one repetition.
The reference is the saved dense-MHA parent `7ee2c74d`; the candidate is
`2c811659`. Neither is recompiled. No earlier2K run is repeated.

| Actual measurement | Saved MHA parent | Sparse PREFILL candidate |
|---|---:|---:|
| Physical prompt / output tokens | 16384 / 128 | 16384 / 128 |
| Prefill calls × tokens | 8 × 2048 | 8 × 2048 |
| Executor prefill, seconds | 139.035894 | 91.941413 |
| Diagnostic prefill, tokens/s | 117.840074 | 178.200436 |
| Executor decode, seconds | 13.551206 | 22.759141 |
| Diagnostic decode, tokens/s | 9.445654 | 5.624114 |
| Time to first token, seconds | 145.690854 | 97.312359 |
| Complete core job, seconds | 160.623147 | 121.268772 |
| Sparse attention kernel total, seconds | 67.015805 | 17.105474 |

Prefill rate increases51.222%; complete job time falls24.501%. Actual decode
rate falls40.458%, although its dispatch implementation remains unchanged.
The candidate trace contains four decode dispatches lasting1.343..2.392s,
against none exceeding1s in the reference. Two candidate prefill dispatches
also exceed2s. Their cause is unproven. These durations remain in every
reported result; no outlier removal, alternative median or normalization is
used. An unprofiled .157 comparison is needed before performance acceptance.

The trace verifies6458 logical prefill projections across6122 projection
kernels, including1050 BF16 calls and one vocabulary head per chunk. The first
chunk runs11 dense-MHA attention calls; all seven subsequent chunks run the
new sparse path, with2464 QK and2464 PV calls and zero old paired-head calls.
Decode retains810 logical projections per token, with no sparse-prefill or
dense-MHA dispatch. Eleven offline analyzer regressions pass, covering missing
slices, old-kernel fallback, phase leakage and mismatched physical input or
benchmark settings. The analyzer changes no benchmark or GPU code.

Both continuations reach the original128-token limit; the first differing ID
is at index19. The decoded texts address the same project-note request, but
this is not independent quality acceptance. Original model six-field stat
identities remain unchanged. Prior compact-expert numerical failures remain.

Reference/candidate plans `de7bc530`/`cb4e4f48` bind535/547 files. Both children,
runners and offline analyses exit0; CPU peaks95.25/95.5°C. Independent closures
at19:36:46.757217 and19:40:25.949905 verify retired processes/groups, empty KFD,
original lease52/110474256 free and artifact hashes. All four start/final
notices complete for each arm. Frozen source and raw-profiler archives are
verified; the original CSVs remain local. No other host is used by these runs.
[Complete comparison and evidence](../config/glm53-latent-prefill-model16k-qualification.json).

The owner has made .157 available for a separate unprofiled performance test.
The operator frontier at128K is not a128K original-model benchmark or fit claim.
Broad state/cancellation/GPU-fault, independent model quality and long-context
serving remain open. After the .157 comparison, the largest remaining measured
prefill areas are sparse attention17.1s, compact experts17.0s, KDA12.9s and
BF16 projections12.7s over the eight chunks. F32 routers add6.0s. These are
stage totals from this diagnostic, not predicted gains from future changes.
