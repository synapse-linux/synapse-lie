<!-- SPDX-License-Identifier: MIT -->
# R778–R780: shared-core attention integration and model test

R780 is now closed: all eight model commands/reviews, 147 hashes, exact CPU
replay/publication verification and external retirement pass. Whole-curve
PP is +0.466166%, positive in both orders; both existing early/late envelopes
are positive in both orders. Retain for normal delivery; normal R757 stays
selected until the default artifact is qualified. Local losses, unfavorable
profiles and the original R779 review failure remain.
[Final complete table](ATTENTION-UNIFORM-KEYS-MODEL256K-R780.md) and
[existing-envelope decision](ATTENTION-UNIFORM-KEYS-MODEL256K-R780-POST-REVIEW.md).

The checkpoint entries below preserve their original observation times.

The latest integration has passed its host and artifact checks. Its actual
original-model benchmark R780 was admitted on `.157` at
`2026-11-06T01:17:29.163262+00:00`. At the saved observation at 01:18:39 UTC,
both masked preflights passed, the keeper was alive and its owned GPU client
was executing the first 256K control profile. No new model throughput result
or completed comparison is claimed at this checkpoint.

At the second saved observation, `2026-11-06T01:22:42.036984+00:00`, the
complete control profile and its independent case review both exit 0; the
candidate profile is next in the same admitted keeper. CPU is 77 C. The
control's 204.989-second elapsed case includes instrumentation and review;
it is not an unprofiled throughput measurement. Final warmups/ABBA remain.

The candidate profile also completes with model and independent review exit 0
(212.086 seconds including instrumentation and review). A separate read-only
check of both closed reviews proves actual selection of all 1,524 target
calls in each arm: 372 early and 1,152 late, plus 12 unchanged dense calls.
All 128 prefill chunks, expected function identities/grids, complete target
images in both arms, other prefill/decode counts and geometry, and the profile
output ID agree. This is actual model-launch evidence; it does not qualify
the pending complete warmups, ABBA throughput or all output streams.

The instrumented profile evidence is unfavorable and remains visible:

| Diagnostic interval, ns | Control | Candidate | Candidate minus control |
|---|---:|---:|---:|
| Complete target kernel sum | 26429165962 | 27386316439 | +957150477 |
| Other kernel sum | — | — | +4655138445 |
| Complete prefill span | — | — | +5634149087 |

The signed kernel/overlap/gap/span ledger closes to zero. These sequential
diagnostic intervals include instrumentation; they establish neither an
unprofiled PP/TG regression nor a hardware-resource cause. No negative sample
is dropped and no selector is fitted to these profiles.

A CPU-only inspection of the exact saved AMDGPU images distinguishes compiler
used-register metadata from the encoded allocation request. Installed LLVM
23.1.4's `AMDHSAKernelDescriptor.h` supplies the descriptor size, offsets and
bit masks through a compiled C++20 constant probe; no target ABI layout or
register granule size is guessed. Four actual `.kd` objects are read, each
entry pointer resolves to its exact audited function, and descriptor LDS,
scratch, kernarg size and wave32 fields match the saved metadata. The whole
images are those verified resident in both actual model profiles.

| Existing kernel envelope | Used VGPR, parent → candidate | Encoded granulated VGPR request | Other resource words |
|---|---:|---:|---|
| early | 219 → 210 | 27 → 26 | RSRC1 changes; RSRC2/3 unchanged |
| late | 215 → 210 | 26 → 26 | RSRC1/2/3 all unchanged |

Both use LDS 29744 bytes and zero scratch. All SGPR request encodings stay
zero despite used-SGPR metadata changing 46 → 47. These are raw encoded
resource requests, not counts of physically resident waves or a measured
occupancy result. In particular, the late variant has no smaller encoded
VGPR request. Its lower used count alone cannot establish more residency.
Early/late are the existing kernel envelopes, not a fitted context cutoff;
this observation does not select either path or explain the timing causally.
See `descriptor-resource-check/result.json` and
`descriptor-profile-envelopes.json` under the R780 evidence directory.

The same saved profiles attribute 20.4021% of parent target time to early
(5.392093293 to 5.496756389 seconds) and 79.5979% to late
(21.037072669 to 21.889560050 seconds). Both instrumented envelopes lose;
early's smaller encoded request is not a demonstrated speedup either.
The unchanged late request therefore matters to most of this target's
observed cost, while causality and unprofiled gains remain unproven.

At `2026-11-06T01:39:02.956308+00:00`, the complete control process warmup
and independent case review also exit 0 (864.726 seconds). All 128 physical
frontiers 2K–256K and all 128 full output streams of 128 IDs match the fixed
reference. A read-only inspection at 01:40:09 UTC rechecks selector/command,
loaded target images and source storage metadata. The candidate warmup is
active under the same keeper. This closes one predeclared warmup, not a
measured ABBA arm; no warmup rate is used as the comparison result.

The candidate process warmup also completes with model and independent case
review exit 0 (867.714 seconds). Inspection of both closed reviews at
`2026-11-06T01:55:01.665572+00:00` verifies 256 complete output streams of
128 IDs against the fixed reference, both command selectors, target images
and storage metadata. The first measured `control-a` walk is now active.
The four measured walks and their final comparison remain pending.

At `2026-11-06T02:10:20.263361+00:00`, the first measured `control-a` walk
has completed all 128 frontiers with model and independent case review exit 0
(867.074 seconds). The same keeper is running `candidate-a`, last observed
at frontier 45056. Three measured walks and the complete paired decision
remain pending; one successful control is not a comparative result.

A separate CPU-only completion observer waits for the existing local GPU
driver to terminate successfully. It pins ten source files, then performs
collection/external retirement checks, exact saved-review replay, retention
or inspection of the closed first pair, integer-time analysis, signed profile
attribution, publication and independent final verification. It cannot start
another GPU workload, restart this one or promote an artifact. It stops at
the first failed driver/helper. Its retained-pair guard refuses 11 malformed
or changed fixtures; check-plan and CPU thermal checks pass. No active walk
measurement was read by those CPU fixtures.

The first measured `candidate-a` also completes with model and independent
case review exit 0 (865.272 seconds). The saved 02:22:50 UTC observation shows
the same keeper running `candidate-b`. A subsequent read-only first-pair
inspection initially exits 255 at SSH connection establishment; the local
wrapper exits 1. That failed transport and empty stdout are preserved under
`first-pair-readonly-transport-timeout`. It started no GPU work and the
existing inference process was not restarted. Fresh observation restores
access to the same supervisor; repeating only the unchanged CPU inspection
at 02:26:13 UTC succeeds.

That inspection verifies all 256 full 128-ID measured A-pair output streams
against the fixed reference, OFF/ON command geometry, complete loaded target
images and source storage metadata. The first pair is functionally complete.
`candidate-b` and `control-b`, final ABBA qualification and publication remain
pending. No partial throughput decision is published.

## Tests executed and tests pending

| Block | Executed evidence | Status |
|---|---|---|
| R777 numerical operator | 29 full GPU output pairs, 176,615,424 bit-exact values, nine changed-input graphs, FP64 witnesses, 96 timings, 37 hashes and exact saved-array replay | Passed; timings mixed |
| R778 shared C17 entry and handle bridge | Normal and ASan/UBSan/LSan programs; accepted/refused views, selector parsing, sticky failures and actual saved-handle address interception | Passed |
| R779 actual build | 18 compile/link/preflight commands; **19/19 CTests**; bench, server and captured bench linked | Passed build and tests |
| R779 frozen independent review | Reviewer reads missing `commands` key from build receipt | **Failed**, original exit 1 retained |
| R779 separate post-release review | Reads the existing hash-bound `commands.json`; rechecks 820 artifacts, 105 retained linker inputs, archive members and all 40 GPU images in each client | Passed on the same saved artifacts; no rebuild or GPU execution |
| R780 method controls | 53 scope, six streaming-stage, eight trace and 19 live-state defect refusals; saved full-256K walk/trace reader replay; 22 lifecycle helpers unchanged | Passed CPU checks, not new inference |
| R780 publication preparation | Independent calculator reproduces all 128 historical contexts and 768 saved samples; 15 malformed inputs refused; all nine order-sign combinations; five premature collection/publication refusals and final-verifier guard | Passed CPU checks without reading active walk measurements |
| R780 actual model | All eight commands/case reviews/final review; 768 full output streams, 147 hashes, exact replay/publication and two external scans | Complete; PP +0.466166%, retained for normal delivery |

[R777 timings, including losses and both orders](ATTENTION-UNIFORM-KEYS-R777.md)
remain operator milliseconds, not model tok/s. Normal R757 remains selected;
[R758](Q8-CU-NORMAL-MODEL256K-R758.md) is its last qualified normal-artifact curve.
The complete R780 curve above compares the private same-binary OFF/ON binding.

## One shared implementation

The generated private binding includes the existing
`src/models/qwen_attention_tagged_submit.c` phase/view owner and
`kernels/hip/qwen_flash/attention_tagged_residency.hip` handle bridge.
The R757 executor and all unrelated archive members remain exact. All 39
selected GPU images remain, with the exact qualified R777 image added.
Bench, server and captured bench have the same GPU image inventory.
No numerical object or executor was recompiled in R779.

The saved normal R757 artifacts are under
`evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/build/model`.
The frozen plan's descriptive `build/q8-cu-normal-r757` label is an alias,
not an existing local directory. Actual staged artifacts are pinned by their
separate paths, sizes and hashes; runtime never resolves that label. Final
publication uses the existing artifact path, with the frozen label preserved.

Both arms materialize both complete attention images. Only the internal
`LIE_DIAG_ATTENTION_UNIFORM_KEYS` selector differs. The candidate preserves
floating-point expressions, precision, key order, mask semantics and barriers.
Tail, other phase and unsupported-shape fallback remain native. Source and
handle tests do not establish actual model dispatch; R780's saved traces must
verify that separately.

## Frozen model comparison

Run: `lie-q2-attention-uniform-keys-model256k-20261106-r780`.
Plan SHA256:
`f3b0e57f29cc65b8f01a5ea82d9fc536b8bec6595aa8cf6228430410cb67ae82`.

- Same captured executable/path in both arms, original read-only Qwen Q2 GGUF.
- `synapse-lie-bench --suite corpus-walk-core`, C1 AR, no MTP.
- PP2048, chunk2048, TG128; all 128 physical frontiers from 2K through 256K.
- Identical physical input IDs, context capacity 262273, Yarn2, RAM0/liveOFF/
  SSD0, restore-auto and unchanged snapshot protocol.
- Separate 256K/TG1 OFF/ON profiles, then complete OFF/ON process warmups,
  followed by OFF/ON/ON/OFF measured walks. Profile rates are excluded from
  throughput comparisons. Keep all samples, both order strata and losses.
- Require the expected early/late attention launches, unchanged non-target
  geometry and decode dispatch, resident image identities and all full
  128-output-ID streams against the retained reference.
- CPU limit 100 C, at most 900 seconds/profile, 1500 seconds/walk and 12000
  seconds for the scope. Bounded keeper owns retirement, strong closure and
  release; external checks and saved CPU replay follow.

The owner waived the original lock/port checks: `leases=[]`, `ports=[]`,
`lease_policy="owner-waived-five-fds"`. Fresh registry, boot, KFD, model stat,
storage, SDK, CPU and memory checks passed and repeat in the runner. No model
payload hash, conversion, installation, tuning, remote build or foreign
cleanup. No new quality qualification, normal promotion, deployment or future
grant follows from admission.

## Retained records

Under `evidence/q2-ar-prefill-recovery-20261019/`:

- `r778-attention-uniform-keys-model-preparation/local-checks.json` and
  `local-commands.json` retain actual host/sanitizer commands and exits.
- `r779-attention-uniform-keys-model-build/verification.json` remains failed;
  `post-release-static-review.json` records the separate successful audit.
- `r780-attention-uniform-keys-model256k/window-plan.json`, method controls
  and `live-observation-1.json` retain the new scope and actual live identity.
- `actual-model-launch-proof.json` and `closed-profile-costs.json` retain
  both completed model profiles and their complete signed interval ledger.
- `closed-control-warmup-proof.json` retains the closed full-walk inspection;
  final publication must reconcile its saved case hash against strong closure.
- `closed-warmup-pair-proof.json` checks both completed warmups, all 256 output
  streams and OFF/ON bindings. Their hashes must also reconcile at closure.
- `publication-preparation-tests.json` records the closed-data calculator
  and premature-publication tests. These do not start inference or change
  the frozen workload/reviewer. Independent rate/order arithmetic is retained.
- `finish-preparation-tests.json`, `finish-closed-start.json` and
  `postprocessing-observer-start.json` retain the tested completion observer,
  its exact source pins and live tool handle. Final observer result is pending.

R779 strong closure:
`ab716e5b9d1d072fa3287f54aa7e9897f170648fa04acb47508c6d20f5712b22`.
Release: `13a202988a5d75fe0b995c1d1f32ba822af699cfa47ce30609e3bdf3f0398836`.
Both failed-review statuses and two clean external retirement scans remain
explicit. The first post-review model-stat reader failure is retained beside
the corrected successful CPU-only audit.

MTP optimization stays paused. P01/P05 and the overall 2300 PP / 37 ordinary-AR
objective remain open. No additional kernel experiment precedes this model gate.
