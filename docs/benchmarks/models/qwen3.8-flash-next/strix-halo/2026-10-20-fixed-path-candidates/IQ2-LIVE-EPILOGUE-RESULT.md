<!-- SPDX-License-Identifier: MIT -->
# IQ2 dead-tile epilogue qualification — October 25

Both private instances are numerically exact but slower. BN64 and BN128 stay
OFF. The selected R334/R335 normal product is unchanged; no new full-model
benchmark or task-quality result is claimed. This resolves the separate
[R338 preparation](IQ2-LIVE-EPILOGUE-PREPARATION.md), not broader P02 work.

|Tile|Component cohort|Native ms|Candidate ms|Latency change|Favorable measured pairs|
|---|---|---:|---:|---:|---:|
|BN64|uniform|5.589698|5.638051|+0.865%|1/6|
|BN64|nonuniform|4.674324|4.721464|+1.008%|0/6|
|BN128|uniform|3.869922|3.933353|+1.639%|0/6|
|BN128|nonuniform|3.193644|3.243764|+1.569%|0/6|

Timings enclose the complete paired projection/SwiGLU eager route, including
its original stream synchronization and C17 launch boundary; they are not
GPU-only event timings or model tok/s. Each cohort has two predeclared warmup
pairs followed by six measured AB/BA pairs; each arm has two conditioning
calls and 64 timed calls. All 32 qualified rows, including warmups and the
one favorable BN64 pair, are retained in the [sample ledger](IQ2-LIVE-EPILOGUE-SAMPLES.csv).
The per-width timing distributions follow the mixed encoder width domain;
their expert counts differ, so do not compare BN64 absolute time to BN128
absolute time as an isolated width speedup. Neither reproduces an exact
saved model live-count histogram. No fitted context cutoff is introduced.
The synthetic input row pool has 2048 rows; uniform and nonuniform cohorts
have 20,480 and 15,476 routed output slots respectively. These are fixed
component fixtures, not two canonical top10 model requests.

Each window passes 30 complete pairs: 14 unique full arrays plus 16 exact
array references, 832,828,400 logical compared bytes per arm, 960 encoded
FP64 witnesses, three changed-input graph replays and 110 GPU refusal
checks. Nonpadded tails, poisoned guards, required stores and complete zero
output are checked. Both exact graph symbols/grids and full actual loaded
images match. Frozen review and independent GPU-masked CPU replay agree;
all 28 hashes per window verify. Full gzip arrays remain on .157, without
a second local raw-array copy. No model inference/quality evaluation occurs.

The earlier R339 attempt is retained as a failure. Numerical main reports
completion, but post-main HSA capture returns1 because the expected candidate
file came from an earlier compile. Its `.text` and `.rodata` match the final
image, while symbol/string/hash/dynamic sections differ. Function/metadata
equality therefore cannot replace complete image identity. Its 16 raw timing
rows remain [separate and unqualified](IQ2-LIVE-EPILOGUE-FAILED-ATTEMPT-SAMPLES.csv);
none is substituted into the qualified comparison. Initial exit codes,
files, strong closure and release remain intact. Corrected R339b uses a
fresh plan/admission against the independently retired failed attempt.

The reusable pre-stage gate now verifies that each complete expected role
image occurs in the actual executable and contains the exact reached
function. Eight deliberate faults, including the original stale image with
identical instructions, are rejected for each width. The existing ELF ISA
reader five-test regression passes. These are qualification-tool changes,
not a numerical/kernel or normal runtime fix. Older frozen evidence stays
unchanged; the new R339b/R340 methods use the additional gate.

Skipping dead source work does not improve this schedule. Extra VGPR and
static instructions are recorded in R338, but no dynamic resource/counter
measurement establishes the cause. This negative applies to these exact
instances/cohorts, not every live-row specialization or the complete IQ2
algorithm. The next P02 intake is actual paired gate/up operand reuse,
rather than another claim to remove already skipped WMMA work.

Both owned workloads, reviews and supervisors are retired. Two independent
external scans per window confirm absent owned PID/start/groups, empty KFD,
unchanged boot/model metadata and the exact registry release. Ports/HTTP
are outside this scope. Leases=[]/owner-waived-five-fds; no waived-lock
acquisition, holding, release or reacquisition claim and no future grant.

BN64 plan `1f751d5ab9ee588f8007bee78913695af9e3ef3da711aa6fded5af2f410cd7fc`.
Strong `9dd1481e361105dd479449c0757ddb0d531bfc998003d8e19d62cd1caa2a4524`.
Release `fb322057d89b945b0e73fde04c5efa139611c9177c3e58abeaebadef24d51c71`.

BN128 plan `e2a668dc842e94d3afa24e82704a3920de87ef85b18fb1c5f7f7bf3e73ff1bdb`.
Strong `cd11b96505400689e13448678031b0753966322115354659a7d2d95c211498dd`.
Release `9dc79419b1e1b2bd42bf98f94ae0c29c067252b0b76238aa09ddbfd1cb9b9232`.

[Typed result and all proof identities](../../../../../development/validation/qwen-iq2-live-epilogue-qualification-2026-10-25.json).
