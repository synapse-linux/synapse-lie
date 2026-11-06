<!-- SPDX-License-Identifier: MIT -->
# Generic Q8 owned build method: R801

R806 current update: actual GPU arrays,21graphs/27changed-input replays,loaded
native/CU images and168timings now pass;29hashes,independent remote review and
complete saved local CPU replay agree. Results are mixed;four positive
shape/route cells are retained,global CU/model promotion is not made.
[Full measured table and selective follow-ups](Q8-GENERIC-CU-OPERATOR-PREPARATION-R795.md).
Earlier pending statements below preserve their historical preparation scope.


## R805 actual build complete; GPU operator qualification remains

R805 plan`5cdc9ad0151f6060525f654b2a66206008ae6a6b66260e35678c607ef439648b`
passes fresh read-only and live admission against the independently retired
R801 failure. Actual CMake commands now satisfy the unchanged strict compile
guard. Both private HIP objects compile;all13required commands and all16CTests
pass with no skipped tests. This includes actual normal and ASan/UBSan/LSan
host checks and four independent reader tests. Separate build review passes.
The selected native object is imported unchanged,not recompiled.

| Static property | Native | Private WGP sentinel | Private CU |
| --- | ---: | ---: | ---: |
| Wave size | 32 | 32 | 32 |
| VGPR / SGPR | 14 / 12 | 14 / 12 | 14 / 12 |
| Static LDS / scratch bytes | 0 / 0 | 0 / 0 | 0 / 0 |
| Function instruction bytes | 464 | 464 | 464 |
| Instruction packets | 82 | 82 | 82 |
| WGP mode | 1 | 1 | 0 |

Full instruction bytes/order match SHA`228f1ab72200e24ebdceb7a36ae895d3d275cfe8c88a5297848fa2baba6a7b96`.
Descriptor comparison permits only verified entry-offset relocation and CU/WGP
bit;metadata agrees apart from name/mode. No arithmetic,format or instruction
change is inferred or introduced. The actual linked client contains exactly
the imported native image and CU candidate;the WGP sentinel is excluded.
Registers/static metadata do not establish achieved residency or speed.

All243collected artifact hashes and two independent external retirement scans
pass. Strong SHA`60b792a063f726b677ef3fe48b149281dde6023f9f8ecf09e277d627de039392`;
release SHA`9fbfc5a79863b7350ca76b5bc21281620bad714461e9f3b6dde8df103f850697`.
Peak observed remote CPU68.875C is below100C. Model metadata is unchanged;KFD
and owned PID/groups are empty. No model/GPU forward,installation,tuning or
normal-default promotion occurred. R801's failed attempt is retained separately.

The built operator binary SHA is
`8067d8457693c44b37505054a96bd9a1503677a0906253516ff92fefcf41e9bf`.
Its prepared complete-array/graph/loaded-image/timing sequence remains to run
under a fresh bounded R806 scope. Build/host tests alone prove no device parity
or speedup;normalR757 remains selected. Evidence:
`r805-q8-generic-cu-build-retry/{build-result,verification}.json`and the collected
original build receipt,static audit,13command records,Junit files and review.


## Actual R801 attempt and strict-standard retry R805

The original Mini now completes19/19,11passes;795hashes and its independent
retirement verify. R801 freezes against that exact release with plan
`1b6d0c9bcf47215979e39ad7b07a64b351e6cce1f72ce695b7f2fc0ce7a56ca2`.
Fresh live gate/admission passes. Actual CMake configuration exits0,but the
pre-compilation command guard exits1 on CMake's additional `-std=gnu++20`.
The later retained native `-std=c++20` would override it;the strict guard still
intentionally refuses unqualified options. Neither private HIP object compiles;
there is no numerical or speed result. Do not relax the original guard.

All122collected hashes and two external retirement scans pass. Failed strong
SHA`8474c62b9e6151234ff99be4f521b268c3e7186c9393842118abeb5d091c78cc`,
release SHA`ece3dd19811ef1bd2fd692ccc1004ad29b400277e4e991bbe3a07c2fdb69f3b1`.
The nonzero build/driver/collection verdicts remain failed;cleanup is separate.

R805 sets only `CMAKE_HIP_EXTENSIONS OFF` in the private qualifier. The new
capsule differs only in this CMake input and its two derived manifest/contract
records;all kernel/native-object bytes and the compile guard remain exact.
Existing launcher/driver/reviewer/extraction/lifetime helpers are reused;only
the controller/external-verifier labels change. Three actual CPU commands pass:
48transport/scope refusals plus positive extraction,complete capsule input
verification,and existing driver contracts. Replaying the actual old configured
commands with just that standard token changed passes the unchanged guard.
This is a conditional CPU replay,not a new CMake/HIP build result.

Evidence:`r801-q8-generic-cu-build-method/verification.json`and
`r805-q8-generic-cu-build-retry/{preparation,local-checks}.json`under the recovery
ledger. R805 still needs a fresh predecessor-bound freeze/live admission,actual
private build/16CTests/static review,closure and later GPU operator qualification.

## Earlier preparation record


R801 prepares the existing owned build lifecycle for the final R800 capsule
`db334769a75a8a2e2d75f0b32e1174cf7d056ed37c5eee3d230cd79f353aeed2`.
There is no new frozen admission plan, remote stage, HIP build, numerical result
or performance measurement. Original Mini R792 remains the sole `.157` scope.

## Reused lifecycle and adapted artifact review

The qualified R790 keeper's 18 helper function bodies and its helper loader,
staging function and main lifecycle are preserved exactly. The build worker,
safe unpacker, launcher and foreground status driver are reused byte-for-byte;
the external verifier
changes only its scope label. The new controller changes the label/schema,
installed SDK/tool set and bounds: build2700s,review600s,whole3600s,CPU100C.
Owner-waived original FDs/ports remain waived. Boot, registry, KFD, model stat,
resources, owned groups, strong closure, release and external scans stay required.

The separate CPU reviewer now checks this build's actual artifacts rather than
the old metadata-only host relink. It requires all 13 command records in order,
their real successful exits and outputs, the exact 12+4 named CTest results,
source inventory and static-audit identities, and unique Ninja execution rows
for both private numerical objects. It recomputes the native/WGP/CU static audit
in another masked process, re-extracts the linked client's complete images and
requires the native/CU pair with no sentinel. It checks actual build-info and
the absence of metadata-triggered capture files, then rechecks source and SDK
inputs. Actual GPU arrays, graph replay, loaded modules and timings remain
outside this build review and require the later operator qualification.

The terminal collector reuses both bounded extraction functions from the Mini
collector exactly. It refuses transfer before the keeper has terminated,
checks remote receipt/registry/KFD identities, bounds each file to128MiB and
the expanded scope to1GiB, verifies the complete collected inventory and runs
the independent external verifier. Failed builds remain collected failures.

The CTest executable is now included in the installed tool set. Its identity
was collected read-only while Mini remained active; no compiler, task or GPU
work was started. Fresh live checks are still required at actual admission.

## Transition from Mini

The prepared freezer first requires R792's original frozen plan identity,
complete collected inventory, matching strong/release receipts, the original
external-check hash and two empty scans covering every owned group. Container
retirement and model metadata must agree. Original task/quality failures remain
preserved; cleanup success does not turn them into passing tasks.

Only after this local closure gate passes can it perform a fresh read-only
boot/registry/KFD/model/resource/SDK check, verify that the Mini keeper identity
has retired, and write a predecessor-bound build plan. The launcher repeats the
existing live admission gate before stage. Neither freezing nor queue delivery
is admission or a future grant.

`validation-fixture.json` is explicitly **not an admission plan**. It retains
historical predecessor data solely for local metadata/transport tests. No file
named `masked-build-plan.json` exists for this scope.

## Actual local controls

- 48 invalid transport, scope and extraction cases are refused; positive staging
  and bounded workspace extraction use CPU fixture bytes only.
- 17 invalid command/Ninja-log records are refused. The standalone reviewer
  actually returns1 on missing real build artifacts; no mock positive HIP-build
  review is claimed.
- The exact keeper retirement functions close a newly created two-process CPU
  group. The parent reaps its child; PID/start identities and group membership
  disappear. No foreign process is signalled.
- 19 synthetic closure defects are refused, including missing group coverage,
  nonempty KFD/containers, changed artifacts/receipts and incomplete collection.
  These are parser/gate tests, not evidence that the real Mini has closed.
- The real freezer CLI returns1 before remote preflight and creates no admission
  plan while the authoritative Mini collection is absent.
- Eleven unsafe synthetic archive variants are refused. The standalone collector
  actually returns1 before SSH for an unstarted scope and creates no archive.

The first successful method checks are retained alongside the strengthened
reviewer and final controls. All five final CPU test programs pass; peak70C is
below the98C local bound. No actual CMake/Ninja/HIP build or positive complete
build review has run. No kernel, selected model path, cache or task changes.

## Remaining sequence

- [x] R800 source/native input capsule and internal driver.
- [x] Owned lifecycle composition, independent artifact reviewer and transition
  gate, with local refusal and real owned-process controls.
- [x] Mini terminal collection, original results, strong/release and external check.
- [x] Fresh build freeze/admission; actual two private HIP objects, 16 CTests,
  static and independent build review, strong/release/external verification.
- [x] Fresh operator scope: complete arrays/graphs/loaded images and matched timing (R806).
- [ ] Model qualification and promotion only if warranted by measured results.

At12:05:44UTC the same Mini keeper/server and runner10 are live. Nine of19tasks
have terminal receipts, five pass. `headless-terminal` reports
`VerifierTimeoutError` after1203.824157s; `mailman` is active. No cause is inferred
from that exception alone, and the original test continues unchanged.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r801-q8-generic-cu-build-method/`.
