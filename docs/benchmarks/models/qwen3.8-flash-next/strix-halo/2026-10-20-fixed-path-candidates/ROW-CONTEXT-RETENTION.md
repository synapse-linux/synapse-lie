<!-- SPDX-License-Identifier: MIT -->
# Context-scoped encoded-row retention: shared owner and client binding

R273 completes the source/CPU and static-client prerequisites for a prospective
bounded policy after the [full 256K comparison](ROW-PHASE-ADMISSION-MODEL256K.md).
The earlier globally applied variant regressed whole-curve PP by 1.403% and AR
by 0.279%. Its descriptive 10K–128K PP gain of 4.858% motivates this new test;
it is not a measurement of the selector implemented here.

## Shared C17 decision

`src/models/qwen_row_retention.c` validates the actual immutable model metadata,
reader geometry, target and context before constructing a copied policy.
`src/models/qwen_preparation.c` chooses one hint for each validated physical
frontier. The reader/staging owner retains that hint with the accepted ticket;
there is no mutable reader-wide setting that can retag issued work.

The original metadata describes 320,001,446 used head rows in a table padded
to 320,001,536 rows. The boundary comes from the supplied offset of the first
three-gram head: **160,000,374**, not half the padded table. Unknown profiles
keep native publication. The fixture's metadata is independently taken from
the retained R209 metadata audit, not generated from the policy implementation.

This private prospective envelope requires all of:

- `gfx1151`, the qualified original BF16 table with 160 elements per row;
- context capacity 262273, chunk 2048, explicit prefill, configured width one
  and exactly one registered preparation sequence when a plan is admitted;
- physical request end from 10240 through 131072 inclusive;
- the original auto-32-worker buffered reader, three requests, requested 8 MiB
  cache/effective 16384 slots/5 MiB payload and unchanged 64 MiB owner quota;
- at least 1024 distinct requested rows, checked using the existing dedup plan.

Only publication of missed rows at/above the boundary is suppressed. Hits in
either range still work; every miss is read and decoded normally. Rows, float
bits, dedup/sort order and numerical algorithms are unchanged. No extra sort,
thread, lock or cache payload is introduced. AR, a model with an admitted MTP
predictor, vision, legacy/unscoped submits and unsupported cases remain native.
This policy is compiled only with `LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC=1`;
`LIE_QWEN_PLE_CONTEXT_RETENTION=0/1` is read once at cold owner configuration.
It is not a new public tuning option or a selected product default.

Lookahead inherits the parent's copied scope and chooses for its own future
frontier. Thus a parent ending at 8K can prepare a limited 10K child, while a
parent ending at 128K prepares a native 130K child. Promotion checks scope as
well as the original exact tokens, history and key. A scope mismatch refuses
promotion without losing the retained hint. Restore/cancellation invalidates
logical identity while the staging pool independently retires issued reads.
New multi-sequence work is native; opening another sequence cannot rewrite
already admitted tickets. Concurrent original-model behavior is not qualified.

## Actual verification

All **69 focused CTests pass normally and with ASan/UBSan/LeakSanitizer**,
including 25 new model-owner cases and 11 request-level cases. Leak detection
is enabled outside ptrace, without suppressions. Checks cover all 128 policy
frontiers through 256K, exact metadata/padding and unsupported geometry, cold
configuration, native AR/MTP/vision/cohort paths, both lookahead crossings,
scope mismatch, restore, cancellation with held I/O, real EIO, repeated-row
fallback, exact copied BF16-to-F32 bits and output guards.

These use an unlinked private sparse file at the metadata's address space.
Only one invented 320-byte marker row is written; remaining rows are holes.
There is no original-model payload read, CPU model forward or GPU inference.

Nine complete C17 before/after object pairs are byte-identical with the new
flag zero: reader, stage and preparation owner in normal, retained cold-policy
and retained service-credit configurations. A complete C++20 provider object
pair is also identical with the flag zero. The public reader/stage/preparation
ABI remains version 2. Combining the two competing retention variants is
rejected at compilation.

Both private model clients are linked from retained R223 inputs. Their actual
machine-code callsites connect `lie_model_preparation` to C17 cold configuration,
the provider submit callback to scoped C17 submission, and the C17 plan to
retained staging/reader submission. Every unaffected archive member is compared
byte-for-byte; the complete HIP module in both binaries is unchanged:
`dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`.
Masked bench build-info and server help exit zero. This proves static linkage,
not that a real GPU request has selected the new policy.
The subsequent R275 comparison below separately verifies actual selection.

Normal/sanitizer/object/client checks peak at 87.5/91.625/90.125/92.75 C CPU,
under a 98 C guard, nice 10, at most two compiler jobs and GPU visibility masked.
The first normal build's exit 2 is retained: an extra requested test target was
absent from core-only CMake. The first private provider build's exit 1 is also
retained: `Session::MtpEnabled` is private. The binding now uses the existing
public model predictor-admission fact, so any MTP-admitted model falls back.
No failed test outcome is relabeled or hidden.

## Remaining admission

R274adds qualification-only owner/reader retirement reports to both private
clients. Ten actual-owner cases pass normally and with sanitizers,including
both crossings,scope mismatch,minimum-unique fallback,cancellation and EIO.
The two reports occur after cold owner/reader retirement only;there are no
request/phase callbacks,per-read messages or added GPU synchronizations.
They distinguish requested plan masks from effective limits and preserve real
errors. Both linked HIPmodules remain identical. The bench additionally uses
the already-qualified unchanged post-main loaded-image bridge. Peak CPU77.875C.
[Exact probe source,20CPUchecks,links and bytes](../../../../../development/validation/qwen-context-retention-probe-2026-10-23.json).
This closes the observation prerequisite,not actual model selection or speed.

R275 now completes the fresh prospective original-model comparison over the
entire advancing history through 256K: PP2048/TG128, two declared warmups and
four ABBA walks, fixed physical/native output vectors and unchanged cache/
snapshot protocol. All 768 points and 104 hashes verify; actual loaded images,
requested-plan masks and effective reader limits pass in both measured ON arms.
Each reports 60 limited/68 native plans and 60 effective limits, with no I/O or
remaining-borrow faults. All commands, per-case/full reviews, exact saved-data
CPU replay and external retirement pass.

The predeclared 10K..128K PP benefit is +2.449%, with both aggregate pairs
positive. It is retained. Whole-history PP is +2.318% with opposite pair signs;
at 256K PP regresses 10.239% in both pairs. Later-native AR changes -0.053298%
with both aggregate pairs negative. Native fallback after 128K has therefore
not established the required whole-history guard. Every positive/negative
context and separate load/snapshot/process cost remains.

Normal-product admission against the retained selected reference remains open.
The next discriminator is actual readiness/service and later cache history;
whole-reader counters do not attribute physical I/O or isolated phase wait.
No fitted winner-only policy, normal promotion, task-quality result, MTP
optimization or completion of the broader 16-family roadmap follows.

[Complete prospective table, decision and exact closure evidence](ROW-CONTEXT-RETENTION-MODEL256K.md).

The subsequent R276 saved-data audit finds equal between-snapshot read/byte/hit
counts at256K inside each pair, but those snapshots span phase boundaries and
omit final decode work. They do not establish identical missed rows or service
time. The observed span can include forward computation. A C17 observer for the
already maintained ready/owner clocks now passes22normal/sanitizer CPU contract
checks and actual private-bench linkage with unchanged numerical bytes. No
original-model observation from that probe is claimed yet.
[Attribution limits and qualified observation method](PREPARATION-SNAPSHOT-OBSERVER.md).

R277 qualifies and freezes two fresh diagnostic full256Kwalks using those
existing clocks, with numerical modules and the canonical corpus protocol
unchanged. CPU fixtures reject76packet/clock/command controls and55scope/stage
controls; actual model observation remains pending at this checkpoint.
R02.scope4 and normal admission remain open.
[Exact diagnostic scope and qualification](ROW-CONTEXT-READINESS-MODEL256K.md).

R277 then completes both actual256Kdiagnostic walks:all256clockpackets,48hashes,
native inputs/outputs/images and exact CPUreplay pass. The later-native PP
shift558.035ms per point tracks reader-ready558.990ms; owner resume stays
below36.829us. This closes actual observer selection and reader-versus-owner
attribution for this diagnostic. It does not distinguish physicalIO,codec,
workspace,reclaim or scheduling,or establish that the policy causes the
service shift. R275's midrange benefit remains retained; normal and full
history admission stay open. [Actual data and limits](ROW-CONTEXT-READINESS-MODEL256K-RESULT.md).

[Exact sources, failed attempts, all checks, callsites and client hashes](../../../../../development/validation/qwen-context-retention-owner-2026-10-23.json).
