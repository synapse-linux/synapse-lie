<!-- SPDX-License-Identifier: MIT -->
# Lossless encoded-row history capacity: CPU qualification

R243 prepares a private capacity-only comparison for the original BF16/160
row reader. No GPU model measurement or throughput gain is claimed here.
Normal R223 remains selected. MTP optimization remains paused.

## Why this capacity

R242 localizes substantial reader waiting to same-file Btrfs decompression.
A bounded cache can avoid some repeated reads without changing any weight
bits. It cannot remove first-seen rows or every outside-callback wait.

The current C17 planner and an independent Python implementation reproduce all
64 original prompt row vectors through128K, matching the retained vector hash.
The census also uses the exact 127 AR input steps from each saved128-token
native output. First-token-from-prefill accounting and restored physical prompt
history remain unchanged. Native small requests harvest cached hits before
issuing misses; large gathers deduplicate/sort and look up in workers.

The following results are **serial address simulations**, not runtime hit
measurements, performance predictions or a claim about worker completion order.
All64depths and both prompt-only/prompt-plus-AR scenarios are retained.

|Slots|Encoded payload MiB|Simulated prompt hit % with intervening AR|
|---:|---:|---:|
|16,384, current|5|0.3594|
|65,536, old capacity experiment|20|2.3240|
|262,144|80|6.2571|
|1,048,576, candidate|320|10.7299|
|2,097,152|640|12.2679|

At128K the 1M-slot simulation retains12.3439% of the next prompt's unique
rows. At the initial2K point it avoids zero prompt misses: all rows are cold.
The observed address stream has1,755,463distinct prompt rows through128K.
Metadata, allocation faults, initialization, memory pressure and GPU
interference are additional costs, not included in these payload sizes.

The initial simulation omitted submit-side harvesting for small AR requests.
Its original outputs remain with an invalid-for-selection annotation. The
corrected census adds asymmetric deduplication/harvest/collision controls.
No runtime or speed conclusion is drawn from either simulation.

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
wrapper. Static binding does not substitute for the pending runtime selection
and performance gates. No public ABI or normal client behavior changes.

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

## Pending model gate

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

[Portable census, exact binaries, tests and source hashes](../../../../../development/validation/qwen-row-history-capacity-cpu-2026-10-22.json).
