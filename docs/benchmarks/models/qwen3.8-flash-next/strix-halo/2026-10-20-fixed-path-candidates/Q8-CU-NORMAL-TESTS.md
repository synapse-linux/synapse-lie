<!-- SPDX-License-Identifier: MIT -->
# Normal Q8 CU delivery: actual tests after R751

R757 is the current normal-build qualification, following the failed R752,
R753, R754, R755 and R756 attempts. Its outcome is recorded separately from the preceding
original-model measurements. The selected normal artifact remains R718 until
the normal-artifact model gate passes. MTP optimization remains paused.

| Attempt | Test actually executed | Outcome |
|---|---|---|
| R752 | Strict source-package extraction | Failed before compilation: four upstream policy-metadata paths refused |
| R753 | Canonical CMake provider-source composition | Failed before compilation: original retained provenance manifest absent from export |
| R754 | Canonical source, public HIP CU compile, complete function/metadata audit, 24 CTests | 23 passed; base attention-signature composition failed; no normal client link or model benchmark completed |
| R755 | Public HIP compile and 25 CTests, including replay-only composition | 23 passed; base/replay composition exposed a further IQ2 scope-signature dependency |
| R756 | Public HIP compile and 26 CTests, including grouped-only composition | 24 passed; strict guard refused an ambiguous base-signature suffix (11 matches instead of one) |
| R757 | Complete named function anchors; public HIP compile, 26 CTests, three normal client links and independent review | PASS: 26/26, zero skipped; 7,364 collected hashes and two external retirement scans pass |

All five failed attempts retain their actual exit status and independent
post-release checks. No failed attempt is presented as a successful benchmark.
The package corrections preserve the original path and provenance checks.

## Source corrections exercised by R755–R757

The replay option introduces the `indexer_ready` argument. The source recipe
previously selected the corresponding Q8 signature using the native-MTP option
and applied the replay-shaped indexer recipe even when replay was absent.
R754's base-signature CTest exposed that composition error.

The correction selects the signature using the option that introduces it and
adapts the two exact base-arity coordinates in the shared indexer recipe.
Mandatory replacement counts remain. A new replay-only CTest complements the
existing base and native-MTP cases. R755 then exposed that the IQ2 prefill
recipe also assumed the optional exact-down signature. R756 adapts the borrowed
scope argument for base/grouped/exact-down signatures and adds grouped-only
coverage, without changing the numerical body. R756 correctly refused an
ambiguous base parameter suffix. R757 uses the complete named `MoeExperts`
definition and declaration rather than a suffix shared by eleven functions. Normal replay/native composition must still
match the complete frozen R751 source byte for byte.

The historical attention comparison reverses only the two declared automatic
CU edits before comparing against its unchanged historical source digest.
This does not modify compiler input. Partial and duplicated reference edits
must fail their negative controls.

## Required verification

- [x] Actual canonical CMake source equals the retained normal source.
- [x] Public normal CU module has the qualified complete function bytes and
  kernel metadata; all 38 selected native numerical images remain exact.
- [x] All 26 CTests execute and pass, with none skipped: actual linked HIP key,
  16 normal/sanitizer lifetime runs, two matrix tests, automatic policy,
  base/native/replay/grouped caller composition and both attention checks.
- [x] Bench, server and captured client link the same normal provider without
  private linker interposition or a diagnostic runtime switch.
- [x] Independent artifact review, complete collected hashes and two external
  owned-process retirement scans pass.
- [ ] Original-model corpus-walk on this normal artifact, PP2048/chunk2048/
  TG128, C1 AR, 2K through 256K, before normal artifact selection.

Build/CTest work is GPU-masked. It cannot establish model throughput or task
quality. The latest completed model comparison is R746: ordinary AR aggregate
26.600333 to 26.650369 tok/s (+0.188101%); PP is an unchanged-dispatch guard.
The separate R750 SSM CU operator is slower by 3.995355% and stays excluded.

Evidence roots under `evidence/q2-ar-prefill-recovery-20261019`:
`r752-q8-cu-normal-build`, `r753-q8-cu-normal-build-r2`,
`r754-q8-cu-normal-build-r3`, `r755-q8-cu-normal-build-r4`,
`r756-q8-cu-normal-build-r5`, `r757-q8-cu-normal-build-r6`.
Each includes its frozen scope, actual command logs and release verification.

## R757 completed result

Actual CTest: 26 tests, zero failures, zero skipped, 128 seconds. The normal
shared provider compiles and links into all three clients. Each retains all
38 original numerical images plus the new normal CU image. The complete CU
function and kernel metadata match the already qualified instance; the whole
image hash differs because this is a new compilation, not the old binary.
No original numerical object was recompiled. The normal entry has no private
runtime selector and uses no linker wrapper.

The independent remote build review exits 0. All 7,364 collected artifact
hashes verify locally; two external scans confirm owned processes/groups absent,
KFD empty and unchanged boot/model metadata. CPU peak 68 C under the 100 C bound;
GPU temperature observed at most 37 C, with GPU visibility masked and no model
inference. No performance or task-quality claim follows from this build.

Plan: `432ee1b372a535915ef75147ff0d457df83bdd247617254ecb075ad3595c98c2`.
Strong closure: `7fef1f10a4b0ff7a1adc5191a291f6c5e2eee6682d70f6144968dcf5a0d0d001`.
Release: `fdae192682fc05d57e7030b8c9c5743d0b67fdbc48244234fde665c871b62cbf`
at `2026-11-05T20:44:32.220942+00:00`. Owner-waived leases/ports remain empty;
no waived check, deployment or future grant is claimed.

Reproducible actual command, run by the frozen keeper in its GPU-masked workspace:

```text
/usr/bin/ctest --test-dir build/contracts --output-on-failure --output-junit CTest.xml
```

Machine record: `docs/development/validation/qwen-q8-cu-normal-build-r757-2026-11-05.json`.
Actual log: `evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/CTest.stdout`.
All failures above remain unchanged. The next gate is a separate original-model
measurement of this normal artifact, before selection; R746 measured the private
predecessor and does not silently count as that new test.
