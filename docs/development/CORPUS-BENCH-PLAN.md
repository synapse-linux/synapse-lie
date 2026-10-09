<!-- SPDX-License-Identifier: MIT -->
# One corpus benchmark: implementation and handoff

This feature branch makes the direct advancing-corpus measurement the default
`corpus-walk`, retains `ds4-walk` as a deprecated v1 alias, and warns for
`fresh`, `http-curve`, and `http-multi` legacy diagnostics. It does not relabel
their historical evidence. Graphs remain an option on a measurement.

## User-facing command

The current branch accepts familiar DS4 benchmark spelling and one LIE extension:

```sh
synapse-lie-bench -m MODEL.gguf \
  --prompt-file data/bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 131072 --step-incr 2048 \
  --gen-tokens 128 --concurrency 4 \
  --csv results/corpus-c4.csv --graphs results/corpus-c4
```

`-m` aliases `--model`; `--prompt-file` aliases the old `--corpus`.
`--ctx-start`, `--ctx-max`, `--step-incr`, `--step-mul`, and `--gen-tokens`
replace the public `--sizes`, `--pp`, and `--tg` combination. The old spellings
remain accepted only for the deprecated alias. A scalar `--concurrency 1..8`
selects the number of independent sequences; default 1. `--csv FILE` writes
validated CSV and, without `--output`, preserves exclusive raw JSONL at
`FILE.jsonl`. `--graphs` is an optional export on the same evidence.
`--context`/`--ctx-alloc` record
the actual allocation; it must fit the largest frontier plus output. No hidden
intermediate token frontiers may enter the result.

DS4's additive rule starts at `ctx-start`, adds `step-incr`, and clamps the
last point to `ctx-max`. With `--step-mul F > 1`, the next frontier is
`ceil(current * F)`, at least `current + 1`, again clamped to `ctx-max`.
Reject impossible or duplicate geometry and report each point's exact new
token count. The `--step-mul` rule is described in upstream
[`ds4_bench.c`](https://github.com/antirez/ds4/blob/main/ds4_bench.c).

## Measurement contract

Tokenize the same raw UTF-8 corpus once, without chat framing. Each repetition
starts at an empty logical context. For each frontier, time only the new tokens
since the previous frontier. Capture each pre-decode state; restore it or replay
its prefix outside the PP/TG intervals before advancing. Record capture and
restore/replay methods, bytes, and monotonic start/end timestamps. The current
`walk_main` and `sample` functions in `tools/walk-bench.inc` and
`tools/lie-bench.c` implement the C1 and C>1 paths.

For C>1, maintain independent sequences at the same physical frontier. Prefill
them serially through the model's normal resource policy, then submit their
decode steps together through the existing C17 reactive inference path. One
event-loop/client counter or several serial decode calls are not evidence of
concurrency. The current JSONL reports per-user token counts, a common
prefill/decode interval, aggregate output/sec, actual batch calls/rows and
EOS/full-budget flags. Explicit per-user latency fields remain an improvement
for future heterogeneous cohorts. Compare C1 and C>1 using the same prefix IDs,
model, context allocation, chunk, sampling, and EOS policy. Never treat
excluded prefix replay as new-token PP speed.

Official [DS4 performance guidance](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md)
uses a fixed greedy, non-EOS generation probe. The new `corpus-walk-v2` sets
the shared engine's explicit ignore-EOS policy and requires the full output
budget. The old `ds4-walk-v1` retains natural EOS. These are distinct
measurement contracts, not only CLI aliases.

The native report parser (`tools/native/report_walk.inc`, `report.c`) now
validates `corpus-walk-v2` variable frontiers and concurrency separately from
the historical C1 `ds4-walk-v1` contract. It checks prefix hashes, restore
ordering, EOS budget and phase bounds before CSV/graphs. It never reinterprets
a v1 receipt as v2.

## Acceptance

- CLI: default and explicit `corpus-walk` produce the same C1 evidence;
  `ds4-walk` continues to read old flags, and invalid/mixed geometry fails.
- Synthetic fixtures: additive and multiplicative frontiers have exact token
  counts/hashes; C1 and C2/4 exercise actual reactive batch rows; the code
  prepares independent state serially. No GPU-speed claim follows.
- Report: valid v1 and v2 evidence export; mutated counts, hashes, restore
  order, concurrency, EOS and phase bounds fail closed. Graphs show PP and TG
  separately, with C1/C>1 selectable.
- Focused CTest with ASan/UBSan passes for the fixture. LeakSanitizer could not
  initialize under the local ptrace sandbox, so the passing run disabled only
  leak detection. The direct upstream reference executable still accepts only
  the historical v1 alias; it has not been ported to the v2 EOS contract.
  Real GPU performance and provider state restore require the repository lease
  protocol and remain a separate acceptance gate.

## Integration review — 2026-10-09

The reviewed source checkpoint `33a34237` passes four focused host CTests and
the same four contracts with ASan/UBSan and unsuppressed LeakSanitizer outside
the ptrace sandbox. The earlier handoff failures and leak-disabled run remain
historical evidence; the new review does not replace them.

Review fixes make the producer refuse early provider stops even for raw-only
output, require numeric geometry factors, and keep small valid frontiers within
the minimum context allocation. The separate reference CLI now defaults to its
implemented v1 contract and declares natural EOS in help/build identity. A C17
accounting-only fixture compiles that CLI branch, exercises v1 and refuses v2
before output/model admission. It is not numerical Gufo reference validation.

The renamed `corpus-walk-native-contract` covers default/explicit equivalence,
C1/C2/C4, clamped multiplicative geometry, malformed factors, raw-only policy
failure, native exports and v1/v2 comparison refusal. The native benchmark,
live/cache prefill and state-component regressions also pass. Actual exits,
failed fixtures, source hashes and the local evidence archive are bound in the
[host receipt](validation/corpus-walk-host-2026-10-09.json).
The user authorized local `develop` integration; publication and GPU v2
qualification remain separate transitions.
