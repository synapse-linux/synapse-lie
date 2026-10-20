<!-- SPDX-License-Identifier: MIT -->

# Cache and timing comparability — October21

The current LIE corpus walk and the published external figures are not one
matched benchmark. Prefix reuse alone does not explain their performance
difference: LIE's advancing walk already reuses the preceding physical prompt.
The `cache0` shorthand means that the serving RAM snapshot cache is disabled;
it does not mean that every deeper point prefills its entire prefix again.

This is a read-only source/documentation audit and a replay of retained LIE
JSONL counts. No comparator was built or run. No benchmark, model, host setting
or Harbor code was modified. Full downloaded source identities and LIE counts
are retained locally in
`evidence/q2-ar-prefill-recovery-20261019/r117-benchmark-cache-audit/`.

## Distinct cache layers

- Live KV and recurrent state are the model's working context. They remain
  necessary when measuring generation at depth.
- A reusable prompt checkpoint or session cache avoids recomputing an already
  processed prefix when a new request arrives.
- Weight/PLE row caches, file page cache and compiled kernel caches affect
  first-use costs independently of prompt reuse. Disabling serving RAM
  snapshots does not flush these caches.
- A warmup can initialize kernels and clock state without permitting an
  already computed prompt to count as newly processed tokens.

## What the methods actually measure

| Property | LIE R113 selected production build | Gufo published Flash-Next table | HipFire published 0.4.1 throughput |
| --- | --- | --- | --- |
| Input | Exact raw physical IDs; no Chat template | Calibrated HTTP Chat prose/repetition | Synthetic pp8192 and Ciru32K prompt; separate decode prompts |
| Prefix reuse | One temporary prompt checkpoint, carried between advancing points | Enabled: depth is a cached conversation prefix | Headline PP explicitly labelled cold prefill |
| RAM serving snapshots | `--kv-cache-ram-mb 0` | Automatic RAM budget; focused repetitive repeat retains the sweep's17,213,143,040-byte budget | Session cache enabled by default,8GiB in0.4.1; this does not establish a hit in cold-prefill cells |
| Timed PP work | Exactly2048 new tokens at each point, chunk2048 | Approximately2048 new tokens after cached depth | Complete8192-token or32K prompt; Halo chunk ceiling8192 |
| Timing boundary | Whole synchronized core PP/TG phases; temporary checkpoint capture/restore outside PP/TG, recorded separately | Server response phase timings; no client whole-request substitution when phases exist | Distinguishes daemon rates, client TTFT and synthetic matrix device timers; those are separate metrics |
| Warmup/statistic | R113 delivery: one observation/product, zero explicit warmups; conditioning/history retained in earlier admission ABBA/BAAB | One warmed sample/point; some repetitive cells include an additional focused repeat | Three fresh-process repetitions, discard warm sample, report median/range |
| Capacity |262273,YaRN2 |133760 for single-user depth sweep | Release headline is not a PP2048 advancing-depth curve |
| Weights | Original antirez IQ2/Q2/Q8 and floating fixed paths | UD-Q4_K_XL plus shared-Q8 MTP sidecar | GPTQ3 MQ4/XTS artifact, MQ6 trunk and floating fixed paths; different rounding routes |

Gufo's current method and benchmark configuration were read from official
`gufo-org/gufo` at lookup revision
`f020bd3a037d58aa42138ca11fa895524e43cdd6`; the published table identifies
production build `fec4759d`, October18. Its
[measurement method](https://github.com/gufo-org/gufo/blob/f020bd3a037d58aa42138ca11fa895524e43cdd6/docs/models/qwen3.8-flash-next/QUALITY.md#benchmark-method)
specifies warmed requests and automatic cache RAM. The
[benchmark workflow](https://github.com/gufo-org/gufo/blob/f020bd3a037d58aa42138ca11fa895524e43cdd6/.agents/skills/benchmark-model/SKILL.md)
requires the newly processed and cached token counts to match the requested
suffix/depth. Its MTP PP summary selects the highest rate across the mixed
and repetitive workloads; that is not the same statistic as one fixed corpus.

HipFire's
[0.4.1 benchmark page](https://hipfire.dev/benchmarks/0.4.1/)
calls2072.9t/s at pp8192 and1776.5t/s at32K cold-prefill results.
Its [release notes](https://github.com/warpfront/hipfire/releases/tag/v0.4.1)
separately document the8GiB session cache and8192-row Halo chunk ceiling.
An enabled cache is not evidence that an independent cold request reuses a
prefix. The later roughly2300t/s figures in the
[0.4.2 changelog](https://github.com/warpfront/hipfire/blob/bfb90b9c822ec58c8f2ff1a0f01c3f4f0202c86d/CHANGELOG.md)
also include an NPU trunk route at16K; they are not the GPU-only PP2048 cell.
This audit does not reproduce those upstream measurements.

## Retained LIE counts: cache0 still reuses the prefix

R113's exact output log is
`r113-native-delivery/lie-q2-native-geometry-controls-20261021-r113/1-selected8k.jsonl`.
All four rows execute one2048-token prefill and generate128 tokens. Prefix
replay counts are zero. The checkpoint is captured before decoding, so the
generated suffix does not become the next corpus prefix.

| Post-prefill physical context | Reused prefix/depth | Newly prefilled tokens | PP t/s | Checkpoint restore ms | Checkpoint capture ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
|2048|0|2048|1638.180|0|9.971|
|4096|2048|2048|1542.670|4.683|11.472|
|6144|4096|2048|1515.195|5.022|19.646|
|8192|6144|2048|1495.947|5.887|0|

These transfer times are outside the reported PP/TG intervals and remain in
job totals. They must be included when comparing end-to-end request latency.
Do not describe the4K/6K/8K rows as full cold prefills. Likewise, Gufo's d8K
row contains an approximately8K reused prefix plus a new approximately2K
suffix: it is not LIE's8K post-prefill frontier. Gufo d4K aligns in depth with
LIE's6K frontier, but their different prompts, weights and capacities still
prevent a controlled speed-ratio claim.

## What remains to make a matched comparison

Keep the historical PP2048/TG128 corpus reference unchanged. Add separately
labelled comparisons only after fixing the intended scope:

1. Incremental-depth: same exact prefix and suffix IDs, reused-token counts,
   capacity/RoPE, chunk2048, generation length and sampling. Compare both phase
   rates and total latency including restore/capture.
2. Cold-prefill: no reused prompt tokens, same complete prompt length and chunk;
   pp8192/chunk8192 is a separate cell from PP2048 at depth6144.
3. Serving cache: compare the same ordered conversation histories and actual
   hit/miss/new-token counts. Cold and reused requests need separate rows.
4. Match warmups, process lifetime, repetitions, phase timers, AR/MTP mode and
   GPU-only versus GPU+NPU. Different quantized checkpoints remain a product
   comparison, not an isolated kernel or cache effect.

No additional GPU measurement has been launched for this audit. There is no
measured attribution of the external performance gap to cache policy.
