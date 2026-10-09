<!-- SPDX-License-Identifier: MIT -->

# Q2 branch handoff to the main LIE integration

## Complete retained numerical integration — October 9, 2026

The current integration now includes the full retained numerical delta from
`q2-prefill-chunks-source.json`, through the exact
[optimized recipe](../adapters/gufo-state/qwen-q2-optimized-edits.json) and
[portable patch](../patches/gufo-q2-optimized.patch). All 21 numerical files,
including 13 additions, match the retained source hashes before composition.
This includes the mixed IQ2 tiles/sign expansion, scaled Q2 down path and
F16 intermediate, shared Q8 producer, HC/deferred norm, fixed-bound SSM/IQ2,
isolated scalar HC and decode-down kernels. It preserves the current C17 core,
sampling, state, EOS, MTP, vision, steering and long-context changes. Adjustable
prefill is already supplied by current `lie_prefill_capacity`; the historical
`prefill_chunk_tokens` field and old core are not duplicate build inputs.

`LIE_QWEN_Q2_OPTIMIZED=ON` is the default. Set it to OFF in both provider and
consumer builds to keep the format-only control. Build receipts reject a
selection/provenance mismatch. The independent pristine reference remains
unchanged. SSD identity includes the optimized recipe hash, preventing reuse
of prefixes across numerical implementations. RAM state remains model-local.

The fresh baseline on `.157`, source `39d683f1`, uses native `corpus-walk-v2`,
Promessi, chunk2048, allocated context133760, C1, greedy AR, TG128, no warmup
and one measured walk. Prefill/decode exclude checkpoint/restore:

| Context | New PP tokens | PP seconds | PP token/s | TG seconds | TG token/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2048 | 4.260604 | 480.683 | 5.878607 | 21.774 |
| 4096 | 2048 | 4.228727 | 484.307 | 5.871809 | 21.799 |
| 6144 | 2048 | 4.120839 | 496.986 | 5.856955 | 21.854 |
| 8192 | 2048 | 4.160584 | 492.239 | 5.871893 | 21.799 |

The missing throughput reproduces without HTTP or Harbor. The new composition
builds with HIP on the host and passes source/CPU/sanitizer checks. Its matched
original-Q2 walk now measures PP 1,590.477/1,512.515/1,513.096/1,502.603 and
TG 27.422/27.515/27.648/27.482 token/s at the four respective frontiers.
Both windows pass independent review and strong closure. The
[complete comparison and reproduction command](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#q2-optimized-corpus-walk-through-8k--october-9)
link the full raw evidence. One walk per arm is not a variance study.
Logits and output IDs differ from the format-only implementation at all four
points; task-quality and other-model gates remain open. The subsequent
[original-weight core gate](development/validation/q2-optimized-core-c2-failure-2026-10-09.json)
matches all 128 saved 8K output IDs in C1, then fails C2 with reproducible output
drift. Optimized C2 is explicitly unqualified. Terminal Bench uses C1 and
does not establish batched parity; its continuation is an independent gate.

The source owner confirms `feature/integrate-antirez-qwen` at `e3c3b4e5` as
the handoff reference. Its final retained numerical manifest has SHA-256
`e813f6f7937cb4c0fa01e9dcfcc1dca081e6a60273c6d93d7a6ecacce8f3c666`;
there is no later promoted numerical provider. The current integration rebuilds
the corresponding MMQ source alongside the provider, preserving the selected
file dialects and compile flags; it does not import the old binary archive.
Inherited numerical/quality limits below remain visible.

## Previous format-only integration

This branch is an isolated Q2 qualification lineage, not a replacement for the
current C17 server and model contracts. Integrate selected changes into the
current root deliberately; do not merge its historical source capsules or
overwrite current sampling, KVC, MTP, vision, steering or reactive scheduling.

## Native benchmark transfer

The current C17 integration now implements the method in
[`tools/walk-bench.inc`](../tools/walk-bench.inc), selected with `--suite ds4-walk`.
Use the [current CLI](guides/BENCHMARKS.md#incremental-raw-corpus-walk) rather
than the capsule's options below. Focused Debug and unsuppressed sanitizer
checks pass in the [HOST receipt](development/validation/ds4-walk-native-host-2026-10-08.json).
The selected original-format source transfer is also present in the current
provider's [exact recipe](../adapters/gufo-state/qwen-q2-format-edits.json),
selected by default-ON `LIE_QWEN_Q2_FORMATS`. Its 15 files and 38 hunks match
`patches/gufo-q2.patch` independently in pristine and current-feature composition.
The [current-provider HIP build](development/validation/develop-q2-halo-hip-build-2026-10-08.json)
now passes both sampler variants and seven consumers on gfx1151. Its matching
[original-weight gate](development/validation/develop-q2-halo-functional-2026-10-08.json)
passes Q2/UD-Q4 snapshot, replay and original-sampler output/logit parity at
2K/4K/6K/8K. Current Q2 core C2 matches C1 at 8K with 128 real batch calls;
UD-Q4 AR/MTP regression and the reactive loan/cancellation probe also pass.
This qualifies the selected current composition, not the optimized capsule or
its broader performance/quality claims. The following chain preserves the historical implementation
and provenance; it is not a production build input.

The DS4 advancing-walk implementation is the tracked
[`ds4-walk-bench.patch`](../experiments/ds4-walk-bench.patch), applied by
[`prepare-ds4-walk-bench.py`](../tools/prepare-ds4-walk-bench.py) to the
byte-verified counting benchmark capsule. The chain is
[`q2-exact-bench-source.json`](../config/q2-exact-bench-source.json) →
[`q2-counting-bench-source.json`](../config/q2-counting-bench-source.json) →
[`ds4-walk-bench-source.json`](../config/ds4-walk-bench-source.json).
The last manifest covers 1,290 source files. The patch targets
`tools/lie-bench.c`, the source of `synapse-lie-bench`, rather than the separate
`tools/executor-bench.c` C1 fresh-session harness. Its other hunks update
`tools/q2_exact_prompt.inc`, `tools/native/report.c`, `tools/bench-report.py`,
`tests/test_lie_bench.py`, `tests/test_native_bench.c` and focused CTest wiring.
Adapt those hunks to the current root interfaces; the old capsule is not an
integration base.

The walk tokenizes one raw-text corpus once, then advances one logical sequence
through contiguous exact frontiers. Each monotonic prefill interval encloses
only the newly appended tokens, with `frontier - previous` as numerator.
Each frontier runs greedy decode up to 128 emitted tokens. Before decode, it
captures bounded prefix state (at most 1 GiB) or chooses replay; restoring or
replaying happens outside prefill/decode intervals. LIE's state API restores
only into a pristine physical sequence, so the benchmark replaces that handle
between frontiers. DS4 restores in place. LIE may stop at EOS; DS4 excludes EOS.
These differences and incomplete output budgets remain visible in results.
Legacy direct suites are explicitly selected and marked deprecated pending
review. The report must keep the walk and full-prefill contracts distinct.

## Numerical executor actually measured

The Q2 DS4-walk GPU executable uses official Gufo pin
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`, linked locally against
four retained archives. Their complete SHA-256 values are fixed in
[`q2-counting-bench-build.json`](../config/q2-counting-bench-build.json), and
[`cmake/ds4-walk-bench/CMakeLists.txt`](../cmake/ds4-walk-bench/CMakeLists.txt)
verifies them before linking:

| Archive under `.deps/` | SHA-256 prefix | Role |
| --- | --- | --- |
| `build-prefill-chunks/cmake/curve/libq2_curve_adapter.a` | `b33c2608` | LIE/Gufo curve adapter |
| `build-prefill-chunks/cmake/hip/qwen/libgufo_qwen38_flash_next.a` | `7064043d` | Q2 host and HIP provider |
| `build-prefill-chunks/libq2_host.a` | `dfc418a7` | Host Q2 support |
| `build-hc-scalar-matched/cmake/hip/qwen/libgufo_qwen38_flash_next_mmq.a` | `5daa0088` | Matched-build numerical MMQ |

The provider source lineage is
[`q2-iq2-fixed-bounds-source.json`](../config/q2-iq2-fixed-bounds-source.json)
(parent `q2-ssm-fixed-bounds-source.json`) →
[`q2-hc-scalar-model-source.json`](../config/q2-hc-scalar-model-source.json) →
[`q2-hc-scalar-isolated-source.json`](../config/q2-hc-scalar-isolated-source.json) →
[`q2-decode-down-rows-model-source.json`](../config/q2-decode-down-rows-model-source.json) →
[`q2-prefill-chunks-source.json`](../config/q2-prefill-chunks-source.json).
Each manifest names its parent and tracked patch. The last manifest separates
seven provider files from three historical core files. Transfer the selected
provider implementation through the current provider build and ABI, while
retaining the current C17 core. The historical core patch is not a replacement
for the current server. The locally linked executable has SHA-256
`24b19cb7baa9b2a81af461e4dc69f16f6f66a010b9ef463452668d0c19e05a3b`
in [`ds4-walk-bench-build.json`](../config/ds4-walk-bench-build.json). Its
archives are ignored local artifacts, not portable merge inputs. A new root
build needs its own numerical, feature and performance qualification.

## Closed gates and limits

Focused synthetic DS4 accounting passes Debug and ASan/UBSan CTest, including
snapshot and replay. On `.157`, one real Q2 Promessi walk completed 2K/4K/6K/8K,
chunk 2K, C1 greedy, TG128, zero warmup. The child and runner exited 0; all 15
collected result files hash-verify; release and independent strong closure
completed. Prefill rates are 1598.535459, 1515.414412, 1502.308859 and
1485.978589 token/s; decode rates are 27.877890, 27.878246, 27.903018 and
27.964465 token/s. All four prefill/decode logits hashes and 128 output IDs
match the earlier full-prefill samples. See the [table and measurement
contract](DS4-WALK-BENCH.md), [validated result](../config/q2-ds4-walk-promessi-results.json)
and [raw evidence](../evidence/q2-ds4-walk-promessi-r1/results/00-q2-c2048.jsonl).

This does not qualify a DS4 walk beyond 8K, sustained 30-token/s C1 decode,
1500-token/s prefill through 128K, inherited task-quality neutrality, or the
current root's C17 feature composition. Earlier full-prefill curves have
different numerators and warmup policy, so their rates cannot be ranked
directly against the incremental walk. The inherited F16 intermediate change
still has an open quality gate. Preserve rejected or unpromoted experiments,
including lossy Q5 overlay, the negative V-block model trial, marginal IQ2
LDS/selector trials and generally slower 4K/8K prefill chunks. See
[quality status](Q2-QUALITY-PRESERVING-STATUS.md) and
[remaining work](Q2-REMAINING-WORK.md).
