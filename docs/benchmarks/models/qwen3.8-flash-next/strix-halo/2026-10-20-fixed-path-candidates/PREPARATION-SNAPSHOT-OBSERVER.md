<!-- SPDX-License-Identifier: MIT -->
# Existing preparation snapshots: attribution audit and observation method

This continues existing R02.scope4 after the [complete prospective 256K comparison](ROW-CONTEXT-RETENTION-MODEL256K.md). It introduces no new proposal family or selected product.
The saved-data audit reads all 768 original snapshots, including 512 measured snapshots, and checks original logs before/after. No model is rerun.

## What the saved counters establish

| Measured case at 256K | PP ns | Reads between snapshots | Encoded bytes | Cache hits between snapshots |
|:---|---:|---:|---:|---:|
| control-a | 3220742112 | 31757 | 10162240 | 2099 |
| candidate-a | 3835540643 | 31757 | 10162240 | 2099 |
| candidate-b | 3259201726 | 31756 | 10161920 | 2100 |
| control-b | 3147582583 | 31756 | 10161920 | 2100 |

Counts agree exactly inside each adjacent OFF/ON pair despite the retained PP regression. These slices are between preparation refreshes: they include work across job phases and are not isolated PP counters. Equal counts do not establish equal missed-row identities, file-page residency, service time or GPU work.
Every final snapshot trails actual reader retirement by 48 reads, 15360 encoded bytes and 2000 cache hits. That is 2048 additional logical row accesses in all six processes. The public core snapshot copies the last owner refresh; it does not freshly query the reader when the bench emits its sample. Decode does not independently trigger this preparation refresh.
Across measured points, the observed preparation span is 99.965312%..99.999463% of PP duration. Its endpoint can be confirmation after forward when the asynchronous bind did not observe early readiness. It is not a disjoint I/O timer and must not be subtracted to infer numerical GPU time.
The existing stage already maintains reader-active, owner-resume and timed-read counters, but all 768 standard samples omit them because numerical diagnostics are disabled. The source and decoded actual core ABI agree. This limits attribution; it does not invalidate the unchanged PP/AR phase clocks or the verified comparison.
[All actual snapshot observations](ROW-CONTEXT-RETENTION-MODEL256K-SNAPSHOTS.csv).

## Qualified observer, not an inference result

The C17 qualification-only wrapper delegates exactly once to the same public core snapshot at the client call already made after each job. It emits the existing counters to the owned diagnostic stderr log. It adds no clock, row read, forward, GPU diagnostics, GPU synchronization, thread or core API.
Eleven CTests pass normally and eleven pass with ASan/UBSan/LeakSanitizer, leak detection enabled outside ptrace and without suppressions. CPU fixtures verify argument/result/output/error and errno preservation, unavailable/invalid/untimed data, full unsigned 64-bit JSON values, ABI/size refusal and failed observation output. Fixture timings are invented contract inputs, not model measurements.
The real diagnostic bench callsite enters the observer, which delegates to the original C17 function. Its actual ABI guard is version2/192bytes. Parent objects and libraries, original HSA/retirement probes and the complete HIP numerical module remain unchanged. The masked build-info exits0. The observer is not part of a normal product.
The first link/compile/module commands exit0, but the original call allowlist exits1 because it omitted the libc errno accessor. That failure remains. The corrected strict allowlist admits only the original snapshot, errno accessor and stdio call; the same linked bytes pass without recompilation. The earlier JavaScript patch-generation error occurred before applying files and is retained separately.
Local audit/CTest/link/verification peaks are 85/86.25/86.25/85.5C under a 98C CPU guard, GPU masked, nice10 and at most two build jobs. No original payload, inference, measured speedup or runtime observer selection is claimed.
The next diagnostic must use fresh frozen scope/live admission and preserve the canonical complete history, native outputs and numerical diagnostics disabled. It must reconcile new observations with the existing sample fields and reject missing/stale/invalid clocks. Reader activity and owner resume can overlap GPU work; no physical storage cause or bandwidth ceiling follows from their sum. Normal admission and broader optimization work remain open; MTP stays paused.

[Exact source, CPU checks, failures, build inputs and actual machine-code binding](../../../../../development/validation/qwen-preparation-snapshot-observer-2026-10-23.json).
