<!-- SPDX-License-Identifier: MIT -->
# Lossless encoded-row history capacity: CPU qualification

R243 prepares a private capacity-only comparison for the original BF16/160
row reader. The [completed R244 model comparison](ROW-HISTORY-MODEL128K.md)
verifies actual selection, counters and all512points through128K. Results are
mixed; the global larger-cache policy is not admitted. Normal R223 remains
selected, while the qualified private variant and favorable contexts remain
for phase/layout follow-up. MTP optimization remains paused.

## Why this capacity

R242 localizes substantial reader waiting to same-file Btrfs decompression.
A bounded cache can avoid some repeated reads without changing any weight
bits. It cannot remove first-seen rows or every outside-callback wait.

The current C17 planner and an independent Python implementation reproduce all
64 original prompt row vectors through128K, matching the retained vector hash.
The initial census mistakenly modeled127 AR input steps per128-token output.
Runtime R244 counters and retained TG1 device traces show that this caller
samples an anchor, forwards it and then publishes it, including the last
emitted token. The corrected census therefore uses all128recorded output IDs.
The original127-step data and its qualification scope remain retained. Neither
the active benchmark nor numerical code is changed by this offline correction.
Native small requests harvest cached hits before issuing misses; large gathers
deduplicate/sort and look up in workers.

The following results are **serial address simulations**, not runtime hit
measurements, performance predictions or a claim about worker completion order.
All64depths and both prompt-only/prompt-plus-AR scenarios are retained.

|Slots|Encoded payload MiB|Simulated prompt hit % with intervening AR|
|---:|---:|---:|
|16,384, current|5|0.3591|
|65,536, old capacity experiment|20|2.3234|
|262,144|80|6.2568|
|1,048,576, candidate|320|10.7295|
|2,097,152|640|12.2677|

At128K the 1M-slot simulation retains12.3439% of the next prompt's unique
rows. At the initial2K point it avoids zero prompt misses: all rows are cold.
The observed address stream has1,755,463distinct prompt rows through128K.
Metadata, allocation faults, initialization, memory pressure and GPU
interference are additional costs, not included in these payload sizes.

The initial simulation omitted submit-side harvesting for small AR requests.
Its original outputs remain with an invalid-for-selection annotation. The
corrected census adds asymmetric deduplication/harvest/collision controls.
No runtime or speed conclusion is drawn from either simulation.

## Runtime count calibration and history scope

Both completed R244 warmups contain2,179,311native unique-row jobs:
2,048,239deduplicated prompt jobs plus64x128x16small AR rows. Native cache
hits are78,834versus323,668with1Mslots. The corrected serial simulation gives
78,824/323,671; actual workers may finish in another order or decline a busy
slot. These small differences are retained, not forced to match.

Runtime calls to `pread` fall2,100,477->1,855,643, or244,834fewer(-11.656%).
Actual owned memory rises5,703,936->348,391,680bytes(+326.8125MiB).
Both warmups exit0and close with no active/ready/borrowed output, I/O failures
or cancelled requests. These are whole-reader counters from declared warmups,
**not measured ABBA throughput results**, pure-prefill hit rates, physical I/O
bytes or proof of a beneficial memory/time tradeoff.

The128step accounting is corroborated by all64depths in each of two retained
TG1profiles: one embedding dispatch and48router dispatches per point. The raw
trace hashes and original frozen review/loaded-image checks are verified;
no profile is repeated. Sampling the first token from prefill logits does not
imply that this caller skips forwarding that token before publishing it.

For this exact corpus, unlimited retention of previously requested row IDs
would find293,561prompt jobs already requested(14.3324%). The1M-slot serial
simulation captures74.8621%of that opportunity. The other1,754,678prompt jobs
first request their row ID at that point. This is a history-cache abstraction,
not a latency/physical-bandwidth ceiling: page/block reuse or other algorithms
are outside its scope, and first requested does not mean cold physical I/O.

The opportunity is uneven:

|Row order|Prompt unique-row jobs|Previously requested prompt/AR rows|Reuse %|
|---|---:|---:|---:|
|2|1,000,701|267,896|26.7708|
|3|1,047,538|25,665|2.4500|

This argues for examining admission/pollution and allocation cost if another
history design is needed, rather than repeatedly enlarging a uniform cache.
It does not admit a new policy or justify sacrificing AR reuse. The completed
matched model report retains every regression alongside favorable contexts.

[All640corrected depth/scenario/capacity cells](ROW-HISTORY-CAPACITY-RUNTIME128.csv).
[Runtime calibration, source/trace hashes and per-head opportunity](../../../../../development/validation/qwen-row-history-runtime-counts-2026-10-23.json).

## Exact private implementation

The link-only C17 wrapper changes two fields at cold reader creation:

```text
cache_bytes:     8 MiB budget -> 320 MiB encoded payload / 1,048,576 slots
max_owned_bytes: 64 MiB       -> 512 MiB allocation ceiling
```

The original cache budget rounds down to16,384slots, or5MiB payload. The
existing reader computes and charges its actual metadata, worker scratch and
transient ID plans. The experiment does not duplicate private structure sizes,
silently shrink a refused allocation, create extra workers or change I/O mode,
read order, replacement policy, decode arithmetic, borrowed output or closure.
The512MiB value is an allocation ceiling, not an additional512MiB reservation.

Eligibility requires the original BF16/160 buffered geometry and exact default
cache/quota values. Nondefault values and other geometries pass through.
Options contain values, not their provenance: a caller explicitly choosing the
same default value is indistinguishable. The private override explicitly opts
into the larger quota; this is not a production automatic policy.

`LIE_DIAG_ROW_HISTORY_1M` is latched only at create. Missing/0 preserves native
options;1 selects the bounded candidate; invalid eligible values refuse before
allocation. There is no user-facing product option or KV-cache change. The
constructor and close logs expose real native ownership and read counters,
plus creation time. No per-read tracing is added to the throughput executable.

The R223 parent is reconstructed byte-identically before adding the wrapper.
All production link inputs are unchanged. Both throughput and separately
observed executables preserve the entire normal HIP module at
`dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`.
Disassembly confirms the actual NgramTable create/close callsites reach the
wrapper. R244 separately verifies runtime selection and performance; static
binding alone is not that evidence. No public ABI or normal client behavior
changes.

## CPU qualification

Four focused CTests pass in normal and ASan/UBSan/LeakSanitizer builds. The
sanitizer runs outside sandbox ptrace, with leak detection enabled. The new
private sparse-file fixture checks original BF16 bits against independent
integer extension, including both zeros, subnormals, extrema, infinities and
NaN payloads; repeated unsorted IDs; small and large gathers; native and
candidate slot collisions; output guards; latched selection; stale tickets;
nondefault budgets; exact allocation refusal; failed payload/metadata cleanup;
and checked/idempotent closure. Existing reactive reader/cancellation/retirement
fixtures also pass. These are CPU byte/lifetime checks, not model inference.

The actual upcoming stage and command builder pass5malformed-archive controls,
8wrong-effective-choice command controls,14binding controls and7mutated
full64-depth corpus/result controls. Original qualified files stay unchanged.
All local controlled work remains below98C; the standing GPU-window CPU limit
is100C. No model payload is read and no GPU work occurs in this CPU block.

## Model gate — completed without global promotion

Compare disabled/enabled capacity in the same executable with the historical
shared-core `synapse-lie-bench --suite corpus-walk-core` contract:
PP2048/chunk2048/TG128, C1 ordinary AR, all64physical depths2K..128K,
ctx262273/YARN2, RAM0/liveOFF/SSD0 and unchanged carried-prefix snapshots.
Two complete predeclared process warmups precede four ABBA walks. Two separate
TG1 readiness/counter walks remain diagnostic. Keep every slow point and
both signs of change; report cold creation, actual owned bytes, reader hits,
whole-process time and PP/AR separately. No future input is prewarmed outside
the measured/declared work and no original-model cache pages are evicted.

Promotion requires the real eligible model constructor, correct outputs,
bounded resource use and useful matched timing without an unexplained guard
regression. The old32MiB/cache-first experiments are not repeated as new work.
This prepares one R02 candidate; all16proposal families and2300PP/37AR
objectives remain open. A positive result would still need a shared normal
bench/server resource policy and ordinary integration qualification.

R244 completes the scope above, including independent replay,84hashes and
external closure. PP is positive at30of64depths, AR at12of64. At128K PP rises
7.408%with both adjacent pairs favorable; at2K/64K it falls2.412%/3.206%with
both pairs unfavorable. Whole-reader calls fall11.656%, but actual ownership
rises326.8125MiBand most ARguards are negative. The global policy is therefore
not admitted. The useful phase/layout envelope and shared normal-owner policy
remain open, without discarding the positive results or fitting a cutoff to
this corpus. [All samples, resource costs and decision](ROW-HISTORY-MODEL128K.md).

[Portable census, exact binaries, tests and source hashes](../../../../../development/validation/qwen-row-history-capacity-cpu-2026-10-22.json).
