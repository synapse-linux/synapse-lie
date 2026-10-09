<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash MTP decode boundary

This is an offline catalog and execution-contract audit. It neither executes
the original model nor establishes a speculative speedup or task quality.
The retained LIE `.157` 16K/TG128 result is **11.889 tokens/s plain greedy
decode**. Kyojin's published **30–32 tokens/s** uses a different EXL3 pack,
server workload, 256-token output and MTP speculation. Dividing the two rates
does not measure a kernel or an MTP speedup.
[LIE same-window result](../config/glm53-lossless-rate-157-r3-results.json),
[Kyojin method and rates](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/benchmarks.md).

## Original weights are present; execution is absent

The original catalog fixture has 29 tensors in embedded layer 45, totaling
**2,276,813,952 bytes (2.120 GiB)**. They are included in the full mapped
GGUF and excluded from the text trunk's 94,219,485,432 encoded-weight bytes.
This is not a separate sidecar or an extra required copy. The layer contains
the DSA/MoE body, four `nextn` norm/projection tensors, and the following
original encoded formats:

| GGUF type | Tensors | Encoded bytes |
| ---: | ---: | ---: |
| F32 (0) | 11 | 4,810,880 |
| Q8_0 (8) | 9 | 151,519,232 |
| Q2_K (10) | 1 | 792,723,456 |
| IQ2_XXS (16) | 2 | 1,245,708,288 |
| BF16 (30) | 6 | 82,052,096 |

The existing HIP numerical readers cover these types, but the MTP layer is
not a 46th trunk step. `session_open` binds its views, then allocates
recurrent/DSA state and iterates only layers 0–44. The provider returns
`LIE_UNSUPPORTED` for the MTP ABI. No draft tokens, MTP state or acceptance
are computed. Weight-format compatibility therefore does not constitute an
MTP implementation. [Catalog fixture](../tests/data/glm53-tensors.json),
[session](../src/models/glm53/session.c),
[capability stubs](../src/models/glm53/capabilities.c),
[retained C17 MTP ABI pin](../config/glm53-lie-bench-source.json)
(`.deps/glm53-lie-bench-core/include/lie/mtp.h` locally).

## Why the existing batched prefill cannot verify drafts

`prefill_batch` runs all 45 trunk layers for a suffix, reads only its **last**
vocabulary logits and advances `position` by the full suffix after success.
KDA convolution/recurrent buffers and DSA latent/pool/tail are mutated during
the run; an admitted failure poisons the session. A speculative verifier needs
target logits at every proposed position and must publish only the accepted
prefix. Calling the current prefill with draft tokens, then discarding a
rejected suffix, would leave future state contaminated. The C17 MTP ABI
already represents a completed target-verified burst and accepted/drafted
counts, but GLM does not implement its provider entry points.
[Current prefill](../src/models/glm53/prefill.inc),
[C17 MTP ABI pin](../config/glm53-lie-bench-source.json).

At one ordinary session frontier, the explicitly allocated mutable KDA and
DSA-tail buffers alone are:

| Buffer family | Source geometry | Bytes |
| --- | --- | ---: |
| KDA recurrence | 34 × 64 × 128 × 128 × F32 | 142,606,336 |
| KDA convolution history | 34 × 9 × 8192 × F32 | 10,027,008 |
| DSA tail ring | 11 × 2 × 4 × 128 × F32 | 45,056 |
| Three mHC scratch buffers | 3 × 4 × 4096 × F32 | 196,608 |
| **Naive full-frontier snapshot** | These four allocations | **152,875,008 (145.793 MiB)** |

This is a source-level copy-size example, **not** a required MTP allocation,
measured bandwidth or full state inventory. A shadow/recompute design may
avoid a full snapshot. Conversely it excludes MTP predictor state, per-draft
logits and temporary verification arrays. DSA prefix rows are append-only
under a correct visible-frontier policy, but overwritten tail slots and every
KDA recurrent frontier still need transactional handling. At 128K–1M, all
additional allocations require a measured memory-fit gate.

Layer 45 is a DSA layer. If its predictor state uses the current DSA latent,
pool and tail representation, its **own** capacity would add 142,610,432
bytes (136.004 MiB) at 128K, 285,216,768 bytes (272.004 MiB) at 256K, or
1,140,854,784 bytes (1,088.004 MiB) at 1M. These are source-geometry
projections, not existing allocations or a fit claim. They cannot be
silently shared with a trunk DSA layer because the predictor has different
weights and token frontiers.

## Decode-rate arithmetic, not a forecast

The retained 11.889 tokens/s plain decode corresponds to 84.111 ms per
emitted token. To reach 30–32 tokens/s with the **same target-pass cost**, a
speculative pass would have to emit at least 2.523–2.691 verified tokens on
average even if proposing drafts and validating them cost zero. For a
two-draft burst the maximum is three emitted tokens. At perfect acceptance,
the allowed extra target-verification plus draft time would be only
15.889–9.639 ms per burst at 30–32 tokens/s. These are conditional budgets
using LIE's one saved rate, not Kyojin acceptance measurements. Different
weights, request timing and verification geometry make a direct attribution
invalid.

The next implementation gate is a state-correct, bounded target verifier that
returns logits per proposed position and commits an accepted prefix, with
the original ordinary decode as an unchanged fallback. Then connect the
embedded MTP layer under the existing C17 ABI, qualify rejected/partial
bursts and cancellation against exact plain greedy output, and report draft
acceptance, target-pass width, memory peak and rate separately. Preserve the
canonical plain PP/TG comparison; a speculative rate is a distinct series.

Reproduce the catalog and frontier arithmetic from the read-only fixture and
`session.c`; no model payload or GPU is needed. Input SHA256s at this audit:
`tests/data/glm53-tensors.json` `7d709c1e91f4459b6e1cf6cf1bb0d785bfe2def245fa22bf328cb3414b57f057`,
`src/models/glm53/session.c` `bbe43f1ce4053a7ca68fca32fa0929e671ed2d63535d94a8d107f4e1c7f64f4b`,
`src/models/glm53/prefill.inc` `2b0d46794dbcc4fa5e82f0e2ffe33674bbe9590663df339e0fde43cbadb8e563`.
