<!-- SPDX-License-Identifier: MIT -->
# One corpus benchmark: source handoff

The public benchmark should be the direct advancing-corpus measurement currently
named `ds4-walk`. Rename it `corpus-walk`, select it when `--suite` is absent,
and keep `ds4-walk` as a deprecated alias for existing receipts. Mark `fresh`,
`http-curve`, and `http-multi` as legacy diagnostics; they are not substitutes
for this direct context curve. Do not silently change or relabel their old
evidence. Graphs remain an option on a measurement, not a measurement suite.

## User-facing command

Accept the familiar DS4 benchmark spelling and one LIE extension:

```sh
synapse-lie-bench -m MODEL.gguf \
  --prompt-file data/bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 131072 --step-incr 2048 \
  --gen-tokens 128 --concurrency 4 \
  --output results/corpus-c4.jsonl --graphs results/corpus-c4
```

`-m` aliases `--model`; `--prompt-file` aliases the old `--corpus`.
`--ctx-start`, `--ctx-max`, `--step-incr`, `--step-mul`, and `--gen-tokens`
replace the public `--sizes`, `--pp`, and `--tg` combination. The old spellings
remain accepted only for the deprecated alias. A scalar `--concurrency 1..8`
selects the number of independent sequences; default 1. Keep `--output`
exclusive JSONL for auditable evidence and `--graphs` as an optional export.
If CSV is added as `--csv FILE`, derive it from the same validated JSONL; do
not create a second timing implementation. `--context`/`--ctx-alloc` must record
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
`tools/lie-bench.c` provide the C1 baseline, but `walk_main` rejects users >1.

For C>1, maintain independent sequences at the same physical frontier. Prefill
them serially through the model's normal resource policy, then submit their
decode steps together through the existing C17 reactive inference path. One
event-loop/client counter or several serial decode calls are not evidence of
concurrency. Report per-user prefill and output, preparation wall time, common
decode interval, aggregate output/sec, per-user decode latency, actual batch
width and EOS/full-budget flags. Compare C1 and C>1 using the same prefix IDs,
model, context allocation, chunk, sampling, and EOS policy. Never treat
excluded prefix replay as new-token PP speed.

Official [DS4 performance guidance](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md)
uses a fixed greedy, non-EOS generation probe. The current LIE walk stops on
natural EOS. To claim DS4-equivalent TG, use the shared engine's explicit
ignore-EOS policy for this raw-corpus probe and require the full token budget.
If that is not yet available through the walk/reactive path, label the run
`natural-eos` and keep it out of matched DS4 decode comparisons. This is a
measurement-contract change, not just a flag alias.

The native report parser (`tools/native/report_walk.inc`, `report.c`) currently
assumes contiguous fixed 2K steps and one user. Give the new contract its own
version; retain exact v1 validation for historical `ds4-walk` JSONL. Validate
variable-step prefix hashes, C>1 rows, restore ordering and phase bounds before
exporting CSV/graphs. Never reinterpret a v1 receipt as v2.

## Acceptance

- CLI: default and explicit `corpus-walk` produce the same C1 evidence;
  `ds4-walk` continues to read old flags, and invalid/mixed geometry fails.
- Synthetic fixtures: additive and multiplicative frontiers have exact token
  counts/hashes; C1 and C2/4 exercise actual reactive batch rows; serialized
  prefill and independent state are witnessed; no GPU-speed claim follows.
- Report: valid v1 and v2 evidence export; mutated counts, hashes, restore
  order, concurrency, EOS and phase bounds fail closed. Graphs show PP and TG
  separately, with C1/C>1 selectable.
- Run focused CTest and ASan/UBSan for parser, state lifetime and metrics
  changes. Real GPU performance follows the repository lease protocol and is
  a separate acceptance gate.
