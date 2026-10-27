<!-- SPDX-License-Identifier: MIT -->
# Complete attention projection qualifier — R470/R471 preparation

The retained R459 hypothesis propagates only M13312/K2560 through the native
Q8/F16 numerical body. R421's historical attention-projection profile accounts
for46.833ms/12calls in the8Ksuffix. This is a retained source-cost observation,
not a new R467 measurement. The candidate is private and unselected.

The full qualifier is now host-built without any numerical GPU compilation.
Its exact R459 object contains23native functions plus the one private entry;
all native functions/metadata match the selected R467 projection object.
Both actual runtime roles intentionally alias this single complete24-function
module. The expected original23-function module is not claimed resident.
Actual loaded-image and graph-function evidence remains required at runtime.

## Frozen synthetic coverage

| Rows | Physical position | Weight bank | RoPE mode |
|---:|---:|---:|---|
| 1024 | 0 | 0 | native theta |
| 1025 | 1 | 1 | mRoPE prefix/delta |
| 2048 | 0 | 2 | custom frequencies/attention |
| 2049 | 262144 | 0 | mRoPE prefix/delta |
| 4096 | 4096 | 1 | native theta |
| 6144 | 131072 | 2 | custom frequencies/attention |
| 8192 | 262144 | 0 | custom frequencies/attention |

Each case compares complete native/private Q/gate/F16K/F16V arrays. Input rows
cycle through three distinct generated classes, permitting independent full
integer references without sparse output sampling. A changed-input replay
uses the next input bank at the same device addresses. Native gate/V must
match exact integer/RN-half references; Q/K mathematical FP64 errors are
diagnostics. Complete native/candidate bit parity is the numerical gate.
This preserves the retained route; original-F32/task quality stays separate.

All padded query/gate rows and complete untouched KV prefixes/tails are
retained and checked. The archive saves112full arrays/14paired comparisons,
including guards. Export-only head-major Q/gate ordering is lossless and
outside timing; device storage and computation are unchanged. Raw payload is
10,487,355,272bytes before compression. All saved array bytes are reviewed.

Fourteen captured one-node graphs must match actual exact symbols, all12
arguments/160bytes,72-byte nested descriptor and the existing C17 validator.
Each case has six alternating-order rounds, the first two declared warmups;
each arm gets eight prewarm and eight timed complete-operator replays.
All84timing samples/56measured samples are retained, with per-pair signs.
These are operator timings, never model PP/TG or concurrency evidence.

## CPU preparation evidence

- Independent literal decoding produces359424exact integer references;
  normal and ASan/UBSan/LSan outputs are byte-identical.
- The actual linked half converter passes29826literal roundtrips/four ties.
- The independent reader rejects33bad arrays/guards/replay/timing records.
- R471 scope/transport checks reject86defects; all eight real staged files
  roundtrip, and actual child exit7 and refusal of existing outputs survive.
- Twenty ownership functions including main are AST-exact to R460. Staging
  changes only the two typed filenames; fresh-state checks reject17defects.
- Local CPU peak78.625C, GPU visibility masked. An initial local NumPy lookup
  formatter error is retained and corrected; no GPU/stage resulted.

R471 is one bounded synthetic window: fixture at most900s, whole window1800s,
CPU100C, fresh R468 predecessor/boot/registry/KFD/model metadata/RAM/storage
and CPU-reader checks. Leases=[]/owner-waived-five-fds; no waived locks or peer
grant is claimed. No model inference/hash/copy, new quantization, dependency
installation, remote build, host tuning, cleanup, deployment or future grant.

The current selected normal build stays R467. Actual GPU arrays, modules,
graphs, timing, complete independent review/replay and external retirement
are still pending. No acceleration or qualification follows this preparation.

[Preparation receipt](../../../../../development/validation/qwen-attention-full-fixture-preparation-2026-10-27.json).
