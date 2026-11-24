<!-- SPDX-License-Identifier: MIT -->

# Cache and timing comparability — October21

The current LIE corpus walk and the published external figures are not one
matched benchmark. Prefix reuse alone does not explain their performance
difference: LIE's advancing walk already reuses the preceding physical prompt.
The `cache0` shorthand means that the serving RAM snapshot cache is disabled;
it does not mean that every deeper point prefills its entire prefix again.

The external comparison is a read-only source/documentation audit and replay
of retained LIE JSONL counts. The separate R124 local-engine GPU measurement
below follows the owner request to test cache-enabled requests. No comparator
was built or run. No benchmark, model, host setting or Harbor code was modified.
Full downloaded source identities and original LIE counts are retained locally in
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

The original documentation audit launched no GPU workload. R124 below measures
LIE cache reuse only; it does not attribute the external performance gap to
cache policy.


## R124: cache-enabled original-model measurement

The owner requested a real cache-enabled test. R124 uses the already qualified
production binary SHA256
`246da1edb6d75200a2c665fbcc47dcf517d16b630f42f71d6b6140da2817a5ed`.
The unqualified SSM sixteen-wave candidate is **not** in this binary. No kernel,
algorithm, weights or benchmark implementation changes between cache modes.

All serving requests use the same 8192 physical IDs, C1, chunk/capacity 2048,
TG128, greedy AR ignoring EOS, context capacity 262273 and YaRN2. There are two
requests in the same process per mode, zero warmups, and a fresh process between
modes. Model loading is excluded from job totals. All six serving requests
produce the same 128 output IDs. Quality is not assessed.

The RAM comparison disables idle live-session reuse in both arms and enables
only serialized snapshots in the RAM arm, with a 1 GiB budget. The third arm
enables live-session reuse with serialized RAM snapshots off. This explicitly
separates two storage/lifetime mechanisms; disabling serialized snapshots does
not disable the working KV needed by attention.

| Mode/request | New tokens | Reused tokens | PP of new tokens t/s | TG t/s | First token s | Job total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|No reuse, request 1|8192|0|1565.044|28.031|5.426|9.969|
|No reuse, request 2|8192|0|1560.555|28.049|5.418|9.964|
|RAM snapshots, request 1|8192|0|1557.098|28.055|5.486|10.043|
|RAM snapshots, request 2|0|8192|N/A|28.094|0.176|4.714|
|Live only, repeated prompt, request 1|8192|0|1562.270|28.025|5.437|9.964|
|Live only, repeated prompt, request 2|8192|0|1559.835|28.075|5.440|9.964|

The second RAM request hits all 8192 tokens: zero prefill calls, 6.747 ms snapshot
restore, 175.534 ms first-token latency and 4.714 s total. PP is **not applicable**
because no new prompt tokens are computed; dividing 8192 by the restore time
would manufacture a prefill throughput number. The observed total is 53.06%
lower than this arm's initial 10.043 s request, while decode stays approximately
28.09 t/s. This RAM cold/hot pair is an observation, not a statistical
kernel-speed admission.

The cold RAM request performs three captures totalling 47.958 ms and retains
1,070,990,412 bytes. The 1 GiB bound applies only to this 8K snapshot diagnostic;
it is not a working-KV limit or a recommended 256K snapshot budget. The normal
live KV remains dimensioned by context and admitted sessions.

Live-only correctly reports no hit for this particular workload. It retains
the complete prompt **plus generated suffix**; the next identical 8192-token
prompt does not include the previous 128 generated tokens. Rewinding recurrent
state is not assumed. This is not evidence that live conversation continuation
fails or offers no benefit. A full-history continuation needs a different
ordered-input test and remains unmeasured here.

The unchanged historical corpus-walk reference is measured separately in the
same bounded window. It continues to compute exactly 2048 new tokens per point
using temporary prompt checkpoints and RAM snapshots off:

| Post-prefill context | New tokens | Reused tokens | PP t/s | TG t/s | Job total s |
| ---: | ---: | ---: | ---: | ---: | ---: |
|2048|2048|0|1642.106|27.798|6.030|
|4096|2048|2048|1547.453|28.096|6.050|
|6144|2048|4096|1520.685|28.111|6.080|
|8192|2048|6144|1500.876|28.093|6.082|

The historical 8K row measures2048 new tokens at depth 6144; the cold serving
rows measure all 8192 new tokens. They must not be presented as the same PP
cell. Full checkpoint costs remain outside canonical PP/TG and inside totals.

Frozen review and a separate GPU-masked CPU replay are byte-identical; all 45
artifact hashes and the external release check pass. CPU peaks 82.75 C and GPU
85 C, within the retained guards. The plan is
`e0a174b443286f3edbdd70fbdaf71bfbedc9518e18bfc07c0a6a8e0d8ac41daf`;
strong closure
`2c0237371da320a8c2fdf8da5ea2b62b1295b083b35ea502b3ea41ce30c8b005`;
release
`26b3565e099a7ac7a518aa8c1230d3bfec37422d24895ea7390701aaffc9dcc5`.
Two external owned-process/group scans are empty; KFD is empty, model metadata
unchanged and the registry ends at that release. Standing owner original-FD/
GLM-off waivers apply; no held-FD claim or future grant.

[Structured evidence and complete raw timing fields](../../../../../development/validation/q2-cache-comparison-2026-10-21.json).
Local retained commands, JSONL and receipts:
`evidence/q2-ar-prefill-recovery-20261019/r124-cache-comparison/`.


## R125: incremental RAM hits with 2048 new tokens

R124's fully cached repeated request does not measure PP. To obtain an actual
cache-enabled PP value, R125 runs one additional unchanged `synapse-lie-bench`
`corpus-walk-core` through the production core with `--restore cache`,
`--kv-cache-ram-mb 1024`, live retention off and no temporary checkpoint.
The binary, physical IDs, chunk2048, TG128, capacity 262273, YaRN2, C1 and AR
mode match R124. Each point computes exactly 2048 new tokens and the final
three points have real RAM snapshot hits; no prefix replay or live hit.

| Post-prefill context | New tokens | RAM-reused tokens | RAM PP t/s | Reference checkpoint PP t/s | RAM TG t/s | Restore ms | Capture ms | Job total s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|2048|2048|0|1640.554|1642.106|28.039|0.001|19.711|6.002|
|4096|2048|2048|1543.509|1547.453|28.051|4.662|23.312|6.070|
|6144|2048|4096|1521.045|1520.685|28.063|5.023|45.337|6.110|
|8192|2048|6144|1502.497|1500.876|28.047|5.870|63.572|6.149|

Rates remain approximately aligned with the historical reference because that
reference already reuses the preceding prompt. RAM persistence does not remove
more numerical prefill work from this incremental walk. Capture/restore costs
remain included in job totals and outside reported PP/TG. This is one
observation per point, not an accepted kernel-speed change. The historical v2
curve uses synchronized owner intervals; this existing v1 RAM route uses
completed prepared-phase intervals. Both timers and their actual counts are
retained, rather than silently replacing the reference's definition.

At 6K and 8K the 1 GiB snapshot bound evicts 2 and 3 old entries respectively; the
required longest 6144-token prefix remains available at 8K. The 8K RAM request
captures twice, taking 63.572 ms, while the terminal canonical point needs no
new temporary checkpoint. Its total 6.149 s versus canonical 6.082 s therefore
must not be sold as a cache throughput gain. No RAM budget or cache default
has been changed in the product.

All four 128-token output streams match their frozen historical witnesses.
Frozen and GPU-masked local reviews pass identically, all 21 artifact hashes
verify and independent external closure passes. Plan
`eb90785dd8afedc4aa6971fa10179129c49f5786361eeeef6809412174872da4`;
strong closure
`d5adb5d2a387dec3aab65d2417880edeab1f3b782fab18d278dde833a4456c22`;
release
`5ec261f0df47cceca5eb5322eda89029b94a17da08b1c29930ca9b46850a0f6a`.
No owned GPU job remains. This does not measure a 256K cache budget, live
full-history conversation continuation, MTP or an external engine.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r125-ram-incremental/`.
