# Final F32 candidate disposition — R906/R907

The optimization campaign is stopped. The tiled candidate is **not qualified
for delivery** and remains excluded. Original Mini R908 uses the saved R897
original-F32 SGEMM/SmallGemm server, not the narrowed parent or tiled candidate.
There is no new throughput result from R906/R907 and no task-quality claim.

## Numerical result

R906 executes the unchanged C17 fixture on original F32 router and alpha/beta
samples at N2048/K2560/M513 and M96. Both commands exit0. Six eager/capture/
changed-replay output epochs pass their native checks. The initial independent
reader then exits1: it incorrectly expects the declared8448-byte LDS size in
the profiler's dispatch-allocation field, which actually reports8704bytes.
The original failed scope and its exact sources remain preserved.

R907 corrects only that reader expectation. It reuses the exact saved arrays,
inputs and three actual tiled launches per command; it does not repeat these
GPU fixtures. Independent FP64 review passes all3741696outputs, including
2494464exact basis outputs, guards, non-half-exact activation input and nine
actual saved-array corruption refusals. The oracle and error bounds are
unchanged. This is the two-case fixture envelope, not a task-quality result or
a general dense-input proof for every model operation.

## Model gate and disposition

R907 then starts the first planned profiled original-model AR diagnostic.
The native client emits its completion record, but the strict post-main
loaded-image capture cannot find the expected55144-byte tiled code image:
25memory objects are inspected, both expected image roles have zero matched
storage bytes, and the actual client/wrapper command exits1. The saved trace
contains zero `F32StackTile32K32Kernel` launches. The gate therefore fails;
MTP profiling and the twelve unprofiled cost processes are not started.

This is a missing model-path/image qualification, not a measured speed
regression or a failed model-task verdict. The numerical result does not
override this failure. No further kernel variant or tuning attempt is admitted
under the closing campaign. The candidate's runtime integration remains open
for a separately requested future investigation.

## Retirement and next quality test

| Scope | Actual workload status | Collected hashes | External retirement |
|---|---:|---:|---|
| R906 | 1, reader failure retained | 56 | PASS |
| R907 | 1, model image gate retained | 39 | PASS |

R906 strong SHA256
`a0a3283098af8832e8c47fad3db9497510d5a4da1949f982b15e44ddfa4c229c`;
release
`0a1379f2d2eb948d673a57d42e0c856655a8028f87d065a0f2dd4fd5b24aefdc`.
R907 strong
`7a11bf5e38c95021615e253fba607322f84322c5fb81597c2b839d90e8c7a75b`;
release
`f21e6086130aa02dc12345b52f464de17a14ae78460d6088fa573c66d0a10381`.
Both independent checks find no owned identities/groups or KFD clients and
verify unchanged model metadata and the corresponding registry release.
FD/port locks were owner-waived; none are claimed.

R908 is one original19-task Mini, thinkingON/embeddedMTP, C1/one attempt,
context262144/Yarn2/chunk2048/output16384/autoRAMKV/live cache. Original
Mini/Harbor prompts, sampling, history, verifiers, timeouts and native failures
remain unchanged. Saved R897 server SHA256
`b6ffc38b0b84c50a16718b9e6fe21f667e300abb128164f7ccc03bf6802d4f41`.
R908 now completes all19original tasks with18PASS/one native verifier FAIL and
zero exceptions. Independent review,795collected hashes and external retirement
pass; mteb-retrieve's reward0 remains unchanged. Full-suite success is not
qualified. R895 also scored18/19,but failed nginx instead; one attempt per task
with different generated work establishes no general quality improvement.
See [the final R908 report](MINI-ORIGINAL-F32-R908.md) for all native task times,
counter comparisons, the failed check and exact closure receipts. The tiled
candidate stays excluded, with no further optimization or future GPU grant.
