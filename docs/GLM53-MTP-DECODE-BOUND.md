<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3-Flash MTP decode boundary

Current status, 2026-10-10: the historical inventory below predates the
implemented layer45 predictor and target/predictor transactions. The source
compiles and `LIE_GLM53_MTP` connects explicit admission through the existing
benchmark CLI and core worker. Two original-Q2 C1 screens at 2K found no MTP
decode gain; GPU-side greedy reduction lowered host transfer volume but did
not change decode throughput materially. Keep MTP opt-in. These runs are
performance observations, not quality qualification.
[Current roadmap and measured AR composition](GLM53-KYOJIN-PORT-ROADMAP.md).

This is an offline catalog and execution-contract audit. It neither executes
the original model nor establishes a speculative speedup or task quality.
The retained LIE `.157` 16K/TG128 result is **11.889 tokens/s plain greedy
decode**. Kyojin's published **30–32 tokens/s** uses a different EXL3 pack,
server workload, 256-token output and MTP speculation. Dividing the two rates
does not measure a kernel or an MTP speedup.
[LIE same-window result](../config/glm53-lossless-rate-157-r3-results.json),
[Kyojin method and rates](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/doc/benchmarks.md).

## Original weights and predictor execution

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
not a 46th trunk step. An explicit MTP open allocates a separate predictor DSA
frontier. Session source includes layer-45 forward, prompt-cache priming and
transactional predictor state; the benchmark worker now admits it through an
explicit opt-in and otherwise retains ordinary AR. This is a connected
experimental path, not a promoted decode optimization. [Catalog fixture](../tests/data/glm53-tensors.json),
[session](../src/models/glm53/session.c),
[capability stubs](../src/models/glm53/capabilities.c),
[retained C17 MTP ABI pin](../config/glm53-lie-bench-source.json)
(`.deps/glm53-lie-bench-core/include/lie/mtp.h` locally).

## Target verification source slice

Ordinary AR prefill still reads only its **last** vocabulary logits. On an
explicit MTP session, prompt prefill forms shifted post-norm target-hidden
rows on the GPU and primes layer 45's DSA latent/index cache in each existing
prompt chunk. One carry vector bridges chunk boundaries; the final prompt
token/hidden pair remains pending for the first predictor step, matching
Kyojin's cache frontier. The prompt hidden sequence never crosses to host
memory. MTP target verification evaluates shared
output norm/head rows for up to three proposed tokens. The current executor
uses a GPU greedy reduction to return each target token ID and transfers the
post-output-norm hidden rows for predictor reconciliation; the session's full
logit capture entry point remains available to callers that need it. The one-position
predictor applies `enorm`/`hnorm`, concatenation, `eh_proj`, layer-45 DSA/MoE
and the shared half-rounded output norm/head.

The session checkpoints the 34 KDA convolution/recurrent frontiers and 11
DSA tail rings before verification. Verification now records each of its up to
three per-token frontiers. A partial commit restores the snapshot for the last
accepted target row and no longer reruns the accepted target prefix; zero
acceptance restores the original checkpoint. Append-only DSA latent and pool
rows beyond the published position remain invisible and are overwritten as
the frontier advances. The original checkpoint is 152,678,400 bytes
(145.606 MiB); three state histories add 458,035,200 bytes (436.818 MiB), for
610,713,600 bytes (582.424 MiB) across checkpoint and histories. That history
allocation also writes about 436.8 MiB per three-row verification burst, so
the net decode effect must be measured. The source-level byte counts exclude
transient mHC scratch. Target capture adds 1,907,712 GPU bytes and
1,907,712 host bytes for row outputs in the original full-logit capture
design; the executor's current ID-only verification avoids that host-logit
staging. At 128K, the predictor adds
142,610,432 GPU bytes for its DSA frontier, 4,096 bytes for rolling-tail
rollback, 32,768 bytes for prompt carry plus the deferred row, and 635,904
host bytes for one-step output staging. Total added host staging is 2,543,616
bytes. These are source allocation sizes, not measured memory fit or copy
bandwidth. MTP memory reporting is connected, but no high-context MTP fit has
been measured.

The session source now has explicit predictor draft begin, abort and
accepted-input-prefix commit. Commit restores the saved rolling tail and
frontier, then primes only caller-aligned accepted rows through the cache-only
DSA path; it does not rerun predictor MoE. The target transaction restores an
accepted-row state snapshot. C17 burst orchestration,
stop/cancel publication and benchmark integration are connected and compile.
The host contract fixture covers full acceptance, partial acceptance, stop and
cancellation; it does not validate device-state replay. Original-model
measurements remain one-shot performance screens and do not qualify output
quality. Synthetic KDA and DSA GPU fixtures now compare all three stored
frontiers byte-for-byte with token-wise GPU execution, including a DSA ring
wrap. The first DSA run found a missing block barrier in history capture; the
fix and both run outcomes are retained. A one-shot original-Q2 2K/C1 MTP
screen then measured TG6.124 tok/s versus4.945 and5.033 in the two saved MTP
screens, with the same157 drafted/75 accepted. The saved AR sample remains
10.431 tok/s. This is an encouraging but unqualified single observation; MTP
remains opt-in. The additional history storage and write traffic are recorded
in [the result bundle](../config/glm53-kyojin-mtp-prefix-history-core2k-155-20261010-results.json).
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

This is a conservative source-level full-frontier example, not the exact MTP
checkpoint allocation or a measured bandwidth. The current target-side source
checkpoint copies KDA recurrence, KDA convolution history and DSA tail only:
152,678,400 bytes (145.606 MiB), excluding the 196,608 bytes of transient mHC
scratch. It also allocates 1,907,712 GPU bytes for target row outputs and
1,907,712 host bytes for output staging. This
does not include MTP predictor state, per-draft predictor workspaces or the
layer-45 frontier. The append-only DSA latent/pool rows beyond the published
frontier are hidden by position and overwritten during accepted-prefix replay.
The checkpoint copy size is source-derived; memory fit and copy bandwidth
remain unmeasured.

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

The target-capture, layer-45 forward, GPU prompt-cache priming, accepted-prefix
transactions and GPU argmax path are compiled and connected to the benchmark
worker. The `.155` screen with per-row state history measured 157 drafted/75
accepted over53 calls at TG6.124 tok/s, versus4.945 and5.033 in the two saved
MTP screens. Saved same-composition AR remains10.431 tok/s. This is one
favorable but unqualified MTP result; it does not change the plain-AR baseline
or promote MTP. History capture writes458,035,200 bytes per three-row verify
and allocates436.818 MiB beyond the original checkpoint. Report acceptance,
target-pass width, memory and rate separately; keep canonical plain-AR PP/TG
series separate. The source and raw run record are linked above.

Reproduce the catalog and frontier arithmetic from the read-only fixture and
`session.c`; no model payload or GPU is needed. Input SHA256s at this audit:
`tests/data/glm53-tensors.json` `7d709c1e91f4459b6e1cf6cf1bb0d785bfe2def245fa22bf328cb3414b57f057`,
`src/models/glm53/session.c` `bbe43f1ce4053a7ca68fca32fa0929e671ed2d63535d94a8d107f4e1c7f64f4b`,
`src/models/glm53/prefill.inc` `2b0d46794dbcc4fa5e82f0e2ffe33674bbe9590663df339e0fde43cbadb8e563`.
