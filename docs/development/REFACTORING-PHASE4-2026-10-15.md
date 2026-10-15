<!-- SPDX-License-Identifier: MIT -->

# Reactive core owner delivery — source-preserving scope

The source-verified boundary separates C17 owner scheduling, preparation, cache work,
prefill, decode dispatch/validation/publication and retirement. One owner loop,
reactive credit, cancellation and existing numerical policy remain. No attention
repair, tokenizer selection or kernel tuning is promoted in this delivery.

## Verification

- Final focused CTest: 11/11 normal and 11/11 ASan/UBSan. Logs and actual exits:
  `evidence/refactor-phase4-closure-20261015-r1/`.
- The isolated commit scope also builds and passes 14/14 focused sanitizer
  checks, including row preparation and decoding. Unfinished tokenizer, HTTP
  and parser changes are excluded from this commit; its tests use the matching
  parser contract. See `commit-{configure,build,ctest}.json` in that directory.
- Prepared-read retirement and the semantic terminal preserve both initiating
  and close/release errors. Raw flow termination can precede retirement.
- Final-source output IDs and both prefill/decode logit hashes match all four
  saved reader OFF/ON arms at all four matched frontiers (128 IDs each). The explicit replay is retained in
  `evidence/refactor-phase4-acceptance-20261015-r1/preservation-review.json`.
- The historical reference has different IDs; first differing positions are
  6, 4, 30 and 22. This predates the final source split. It is retained as a
  failed historical parity comparison, not rewritten as a pass.

## Required historical rate guard

Unchanged `corpus-walk-v2`, control/current/current/control, physical
2K/4K/6K/8K, C1 AR, chunk2048, TG128. Each frontier measures 2048 new prefill
tokens, with earlier prefix cached. Values below are the means of two samples.

| Physical frontier | Historical PP tok/s | Current PP tok/s | Historical TG tok/s | Current TG tok/s |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1552.309 | 1586.636 | 27.609 | 27.964 |
| 4096 | 1423.112 | 1511.235 | 27.734 | 27.959 |
| 6144 | 1419.837 | 1499.102 | 27.740 | 28.012 |
| 8192 | 1416.276 | 1482.767 | 27.746 | 27.976 |

Raw samples, identities and source manifest:
`evidence/refactor-phase4-acceptance-20261015-r1/`. Historical binary SHA256
`f5005d005359efaa46ed782039998d3575f29a3ef1fd95422466215698a01441`
remains retained at `run/halo-q2-attention-compact-corpus8k-20261012-r2/candidate`
on .157. Current binary SHA256:
`635e285233e36ad7badf24b1cb1137ccf3644905b6ef7dc6324bca655bbcc8fe`.

These rates show no observed decrease against that reference in this window.
They do not establish a causal speedup from the source split: historical
`phased-probe-v1` and current direct-executor corpus paths differ, as do their
pre-existing outputs. Gate 3 must still unify the clients; this receipt does
not silently replace the historical reference or close client parity.

## Separate core-owner observation

One instrumented original-model C1 8K request through `--suite core`:
four prefill calls and 128 decode calls, with no cache or MTP. This is an
absolute observation, not a before/after performance claim.

| Measurement | Recorded value |
| --- | ---: |
| Owner turns | 141 |
| Owner wall time | 9985.028 ms |
| Owner thread CPU (includes provider API CPU) | 9965.844 ms |
| Preparation CPU | 78.576 ms |
| Snapshot CPU | 0.040 ms |
| Slot scan CPU | 0.040 ms |
| 127 decode gaps total | 0.555 ms |

Categories overlap and must not be added or described as pure framework overhead.
No paired historical owner CPU observation exists. Evidence:
`evidence/refactor-phase4-host-20261015-r1/remote-stage/independent-review.json`.

Both windows completed collection, owned retirement and independent external
checks. Latest strong closure SHA256:
`26a28adae8fa4e9f40631b1bad43edd1edcc1bef691ca02530fa719ebaa11e4e`;
release SHA256:
`f05b8922f208cf601b52a1b86cdec53606edf846003f77e5173c615a7f897d17`.
No GPU job or future grant remains from these windows.

## Remaining boundaries

Cross-chunk attention sensitivity and its unselected experimental repair remain
separate numerical debt. Changing arithmetic or reduction order is outside the
refactoring roadmap. Gufo retirement must preserve the selected algorithm.
Original-model vision and full bench/server feature and ID parity remain open.
The limited owner delivery does not qualify those separate gates.

## Integration status

Source commit: `0ddfbcd8f18f04571cdf49f51036233d887d9074`. The local merge
into develop `d00352805684c8ba0b4bf16acce43b6a34768482` encountered 43 conflicts.
No merge commit was made. The attempt was aborted after preserving the full
inventory and conflict patch; develop was verified clean at its original HEAD.
Prepared-phase timing, reasoning metadata and extended model/codec contracts
must be reconciled without overwriting current behavior. Item 4.6 of the
roadmap records the exact remaining integration work. This source qualification
is not a claim that the phase is already merged or fully delivered.


The follow-up reconciliation on `feature/core-owner-phase4-integration`
passes the affected checks and delivery-end benchmark and is now integrated
locally into develop as `5a26a8de9dc2a6d64ab3fe35c7ad8bd791bf8f6a`.
Its parents are `d0035280` and `0ec4b3ab`; develop was clean and fast-forwarded.
The roadmap's 4.6a–e ledger and
`validation/refactor-phase4-reconciliation-2026-10-15.json` retain current status.
Original failures above remain historical; no push occurred.

## Integrated executable acceptance — October 15

Forty distinct focused ASan/UBSan CPU checks pass across final affected runs;
standalone GLM passes 3/3 in its separate configuration. Normal validation
passes 46 distinct checks across final affected runs (first run 45/46 exit8;
source-path CMake fixture corrected, affected rerun 1/1 exit0). Both Qwen and
selected GLM bench/server link. GLM's three missing executor APIs now expose
its existing literal-token, control-token and Low reasoning contracts; forced
closing remains unsupported. Shared C17 storage targets remove duplicate GGUF
composition. Numerical kernels, profile, reductions and precision are unchanged.

The final original-Q2 guard uses the same historical binary/corpus and ABBA
protocol above. These are means of two samples; each frontier times **2048 new
prefill tokens**, with the preceding prefix cached, not a fresh full-prefix PP.

| Physical frontier | Historical PP tok/s | Integrated PP tok/s | Historical TG tok/s | Integrated TG tok/s |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1557.551 | 1587.583 | 27.668 | 27.962 |
| 4096 | 1421.050 | 1508.476 | 27.780 | 27.965 |
| 6144 | 1418.729 | 1496.270 | 27.787 | 28.010 |
| 8192 | 1414.091 | 1485.510 | 27.666 | 27.967 |

Integrated Qwen bench SHA256:
`5101583668fc8926ccc84b9aa7d969eb25bb45218db5a8239bf09f9543a66285`.
Frozen plan SHA256:
`75ab085affa294a8e25a882e9896dcab258720cfa3d65e6eb50f46aeeaae634c`.
Evidence: `evidence/refactor-phase4-integrated-delivery-20261015-r1/`.
Both integrated arms match both previously accepted source arms at all four
frontiers: 128 IDs and prefill/decode logit hashes. This saved-trace replay
requires no additional model run. Historical output differences persist; the
same historical/current client-path limitation prevents causal speedup claims.
The bounded guard does not close gate 3 or qualify new GLM/vision/quality paths.

All four requests and review exit0; collection verifies 27 artifacts. External
verification passes two empty owned process/group and KFD scans, free private
ports, unchanged model metadata and the exact release registry tail. Locks
were omitted under the owner's standing waiver. Strong closure SHA256:
`aebcb2092ae3b13126fa5e91965730526f45944e18301c7b4ac7933d7d14d260`;
release SHA256:
`ab3a6014f6c2474cd3e589d88ed7317bdeb875dcd1db19601e59df83ca7ccbd6`.
No job or future grant remains. All 8,780 frozen source paths and 68 protected
pending-source entries were rehashed unchanged after the run.

Historical pre-integration evidence cited above is retained under
`worktrees/glm53-matrix-selection-plan/evidence/`; current integration evidence
is under `worktrees/refactor-core-integration/evidence/`. The 68 protected
future source entries in the former worktree are unchanged. The next delivery
is the existing shared-client/HTTP group (3/1/2), beginning with private request
interfaces (1.1); this phase does not close those later gates.
