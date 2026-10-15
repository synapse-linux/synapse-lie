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
