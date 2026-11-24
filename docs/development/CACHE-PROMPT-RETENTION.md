<!-- SPDX-License-Identifier: MIT -->
# Prompt retention under cache pressure

## November 14: preserve numerical partitions and both input anchors

The original-weight R1073 diagnostic completed all 32 AR/MTP calls but failed
qualification. The additional unaligned input checkpoint changed numerical
prefill partitions: no candidate initial row matched the fresh reference bit
for bit, and some generated outputs changed. Under the real roughly three-state
automatic budget, generated captures also evicted the complete input. The
[fully collected failed result](validation/mini-cache-failed-diagnostic-reconciliation-r1076-2026-11-14.json)
retains all 286 hashes and all six traces, with an identical offline replay of
the failed review. Its native external port-check failure and the later
unchanged-checker retirement pass remain separate immutable receipts.

The shared C17 core now captures an earlier trimmed/aligned input only when
ordinary prefill reaches it. It does not add a numerical prefill cut to obtain
that checkpoint. A short prompt below the minimum aligned frontier retains its
complete prompt; an unaligned restored prefix does not acquire a new cache-only
split. Existing cold, continued, explicit-checkpoint and steering boundaries
keep their prior contracts. Physical input tokens are never rewritten or
re-evaluated to construct a snapshot.

The complete input is still captured before decode, best effort. Later generated
captures protect both the longest compatible stable prefix and the exact
complete-input record when present. If those distinct anchors plus the new
capture cannot fit, skip the optional capture before eviction. If the complete
input itself cannot coexist with the stable prefix, the stable fallback retains
priority. Protection belongs to that capture, not a permanent pin: unrelated
requests can replace these records. Matching uses scope, canonical physical
prefixes, compatible context and each record's visibility kind.

RAM includes metadata and in-progress allocation in its existing byte limit.
SSD independently charges logical and allocated bytes, including a replacement
until atomic rename. Neither store changes the utility ranking for unprotected
entries. No new thread, model geometry, numerical kernel or wire format is added.
The additive `lie_store_write_anchors` API carries the two lengths/kinds on the
existing bounded I/O ticket; old `write_prompt`, `write_ex` and `write` remain
wrappers with their original contracts. Public structures and executor ABI stay
unchanged. Bench and HTTP receive the policy through the same C17 core.

[R1077 HOST qualification](validation/mini-cache-native-boundaries-retention-host-r1077-2026-11-14.json)
first reproduces both regressions, then passes 13 focused tests normally and
with native ASan/UBSan/default LeakSanitizer. Native and KVC fixtures cover
one-, two-, three-record and ample RAM/SSD budgets, exact repeat, another changed
tail, disk restart, explicit keys, cache-off, preparation, temporary checkpoints,
automatic budgeting and steering scope. These synthetic checks are not numerical
model or performance evidence. A new original-weight qualification is required;
the failed R1073 candidate and DRY policy are not promoted.

The [R1078 coherent pair](validation/mini-cache-native-partition-paired-build-r1078-2026-11-14.json)
then passes the [actual R1079 RAM-cache qualification](validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json):
all 32 derived original-weight AR/MTP calls complete, all 24 initial target rows
match their fresh references bit for bit, all 24 output streams agree and all
eight cache checks pass. Both complete repeats execute no prefill. All 288 hashes
and six traces are collected; independent HOST replay is identical. The native
external port-check failure remains separate from the later positive retirement
reconciliation. This qualifies the current cache contract for those cases,
not a Mini generation-quality fix or GPU SSD qualification.

The earlier [R1067](validation/mini-stable-prompt-checkpoint-host-r1067-2026-11-14.json),
[R1071](validation/mini-stable-and-complete-cache-host-r1071-2026-11-14.json),
[R1072](validation/mini-completed-cache-paired-host-build-r1072-2026-11-14.json)
and [R1074](validation/mini-cache-pair-static-ABI-r1074-2026-11-14.json)
records qualify their historical HOST slices only. The retired prefix audit
measures a changed tail in 473 prompt pairs; potential saved input tokens are
not a measured speedup or a cause of the earlier generation failures.

## Historical complete-prompt correction

The DS4 progressive schedule previously left an uncached prompt tail and allowed
a generated checkpoint to evict the last prefix usable by the same input. At
128K/4 GiB the earlier native-format campaign repeated 102400 prefill tokens.
That [negative result](../archive/CACHE-DS4-GPU.md) remains historical evidence.

The shared C17 core now also captures the completed prompt before decode, subject
to the existing minimum and byte budgets. An exact hit performs no new capture.
Generated, retirement and shutdown captures preserve the longest cached prefix
usable by the original request. If both records cannot fit, optional retention of
the generated record is skipped before evicting the prompt. With sufficient
space both remain available for growing conversations. This is a LIE serving
policy addition; it does not change the DS4 payload, upstream utility formula,
precision, numerical kernels or available compression.

Protection is local to each capture, not a permanent pin. A different request can
replace the entry. If the complete prompt is too large, the longest retained
waypoint remains the fallback. Matching uses physical tokens and the original
request's visibility-key kind; generated raw keys need not have that same kind.
RAM accounting includes metadata, and refusal occurs before the new host-state
allocation. Other jobs retain their normal eligibility and output-credit rules.

The optional SSD worker applies the same rule independently of RAM, using its
identity-bound token-prefix index and context/chunk compatibility. Both logical
and allocated file bytes count; an old replacement remains charged until atomic
publication. Quota refusal counts as `ssd.skipped`, not an I/O error. Capture and
staging of a candidate may already have occurred before the worker rejects its
write, so this is not a claim of zero generated-capture cost with SSD enabled.
No provider call or model-specific geometry enters that worker. RAM remains on
by default, SSD opt-in, with one device owner and one optional I/O thread.

The additive `lie_store_write_prompt` API accepts the original prompt length and
key flags separately from captured metadata. Existing `write`/`write_ex` retain
their unprotected behavior; core clients receive the new policy through the
same `lie_core` contract. No public structure, executor ABI or KVC wire version
changes. `--cache-policy legacy` retains the previous aligned capture schedule.

## Functional qualification

`cache-prompt-retention-native` and `cache-prompt-retention-kvc` use a tiny,
deliberately synthetic provider: complete unaligned prompts, single-record RAM
pressure, oversized-prompt fallback, generated-state reuse with ample space,
replacement by unrelated requests, visibility isolation, independent-process
SSD restart and RAM promotion. Bounded opaque trailers exercise SSD quota pressure
without large tensors. Existing reactive SSD fixtures still verify peer progress
and cancellation while I/O is held. These are NOT-INFERENCE checks, not a second
real model-family binding or GPU performance evidence.

Full ASan/UBSan/LeakSanitizer: **39/39**. Headless utility/compression/interchange
OFF: **10/10**, with the progressive policy still enabled to exercise LRU.
Both server and benchmark link against the unchanged HIP provider in a new
private build. [Source/binary-bound CPU receipt](../benchmarks/2026-10-02/prompt-retention/cpu-receipt.json)
preserves all commands, four failed focused attempts and their corrections.
Sampled local CPU peak across preparation was81.125 C; no GPU/model work ran.

## Declared GPU comparison

Next campaign: `.157`, original Qwen3.8 Flash Next UD-Q4_K_XL, the unchanged
complete-history KVC provider, chunk2048, TG128, one warmup and three measured
cohorts. Pair legacy and repaired DS4 policy at 8192/C4/context16384 and
131072/C1/context262144, both with4 GiB RAM. Require every warm prompt to be
fully reused and all output IDs to match its paired control. Report first-cohort
PP, warm TG/TTFT/capture/restore, complete-cohort throughput and retained bytes.
Any matched median slowdown above5% remains explicit; fixed order and three
cohorts do not establish statistical significance or a reactive speedup.

Separately run an8192/C1 SSD producer and restarted reader with RAM disabled,
512 MiB quota and staging. Both must retain the complete input despite final
captures, with exact output IDs and zero warm executed-prefill tokens. Record
load/identity-hash startup, SSD read/write and device restore separately. Compare
quota/evictions/skips and drain the writer before inspecting durable state.

Source/binary/CPU receipts are frozen before launch. Q2/Point handover and fresh
four-lease admission remain mandatory for each arm. The established CPU/GPU
thermal observation and independent1Hz observer remain unchanged. Verify all
owned processes and observer retired, model stats unchanged, KFD empty and four
unchanged/free leases before releasing the window. No GPU result is yet claimed
for this repair; previous reports retain their own source identities.
