<!-- SPDX-License-Identifier: MIT -->
# GLM sparse prefill: reuse scaled F16 query

The experimental GLM5.3-Flash sparse PREFILL path now scales and narrows its
F32 query once per at-most-64-token slice. Previously every 64-key QK tile
loaded the same F32 query and repeated `__float2half_rn(q * 0.0625f)` inside
the key loop. The new first-party HIP packing kernel retains that exact
expression and feeds the existing Qwen-fragment WMMA QK/PV composition. This
adapts the F16-query data path seen in pinned Kyojin source without importing
its model executor, format, runtime or numerical source.

The C17 plan adds a disjoint transient F16 query region before F32 scores
and statistics in retired `GB_EXPERT` scratch. Its maximum rises from
34,635,776 to **38,830,080 bytes**; all tested batch extents still cover it.
Original GGUF weights, persistent latent/pool/tail state, causal IDs, decode
dispatch, public ABI, resource ownership and metric fields are unchanged.
This is an inference-kernel gain, not an isolated reactive-scheduler result.

## Matched original-model diagnostic

The saved immediate parent and both new runs use the original antirez
GLM5.3-Flash GGUF on the owner-reserved .155, the same 16,384 physical IDs
(SHA256 `5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`),
eight full 2048-token chunks, TG128/C1 greedy AR, context capacity32,768,
cache0, warmups0, repetitions1 and the same installed ROCm profiler. The
reference binary/input are saved; neither is rebuilt or replayed. The two
new observations use identical candidate binary SHA256
`498ef547da6f70acb40a4c5742c65da8984243448272081685ba89897df916a6`.

| Metric | Saved parent | Query pack r1 | Query pack r2 |
|---|---:|---:|---:|
| Prefill seconds | 68.642213 | **66.723714** | **67.175051** |
| Prefill tokens/s | 238.687 | **245.550** | **243.900** |
| QK, 2464 calls, seconds | 9.056508 | 8.173195 | 8.322370 |
| New pack, 2464 calls, seconds | 0 | 0.236776 | 0.225689 |
| QK plus pack, seconds | 9.056508 | **8.409971** | **8.548059** |
| PV, 2464 calls, seconds | 8.017385 | 8.094155 | 8.094132 |
| Decode seconds | 13.175762 | 12.577806 | 14.816202 |
| Decode tokens/s | 9.715 | 10.177 | 8.639 |
| Complete job seconds | 88.746354 | 84.569306 | 87.558725 |

The net measured QK-plus-pack savings are **0.647** and **0.508 seconds**;
complete prefill improves **2.875%** and **2.184%**. Q4, mHC, scoring and
other unchanged stages also vary, so the entire prefill difference cannot
be assigned to query packing. Decode is untouched and its two timings move
in opposite directions; no decode gain is claimed. All 128 generated token
IDs exactly match the saved immediate parent in both new runs. That parent
already contains earlier unqualified GLM numerical changes: equal greedy IDs
do not qualify full logits, state or task quality. These are instrumented
.155 diagnostics, not canonical .157 rates or a long-context curve.

## Functional, lifecycle and provenance

The new-only .155 GPU fixture passes four sparse cases: the 2048 crossing,
65 rows split32+33, the 128K frontier, and T2048 coupled DSA. Its 600 sampled
FP64 comparisons add zero threshold failures; the coupled comparison has
zero out-of-tolerance outputs. Release layout/graph tests and native
ASan/UBSan/LSan layout/graph tests pass. The sandbox LSan attempt exits8
because it runs under ptrace; that actual failure and the native passing
rerun are retained. The three GPU scopes exit0 and are independently strongly
closed: original model six-stat identity unchanged, owned processes and
groups retired, KFD empty, original lease free. Start/final peer notices were
attempted for each scope; the MCP HTTP transport was unavailable, so delivery
is not claimed. No .157 use, model conversion, dependency, service change,
tuning or cleanup occurred.

The idea comes from the two-pass sparse attention path at
[Kyojin pin `9b43d671640f`](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1572).
The numerical WMMA fragments/load helpers remain the previously selected
Qwen MIT port, with hashes in the [sparse manifest](../config/glm53-latent-prefill-port.json).
The new packing and scratch plan are LIE-owned C17/HIP source. The next useful
test is full-logit/state quality against an independent reference, followed
by a matched context curve only after the point diagnostic is accepted.

- [Machine-readable comparison](../config/glm53-latent-query-pack-qualification.json)
- [Functional GPU result](../evidence/glm53-latent-query-pack-functional-155-r1/command.stdout)
- [First original-model trace and output](../config/glm53-latent-query-pack-model16k-attribution.json)
- [Second original-model trace and output](../config/glm53-latent-query-pack-model16k-r2-attribution.json)
- [First compressed raw trace](../evidence/glm53-latent-query-pack-model16k-155-r1/raw-trace-archive.json), [second](../evidence/glm53-latent-query-pack-model16k-155-r2/raw-trace-archive.json)
