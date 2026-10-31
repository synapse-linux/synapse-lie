<!-- SPDX-License-Identifier: MIT -->
# R648: automatic shared HC panel delivery prepared

The normal shared model can now select the qualified original-F16 HC panel
without an environment variable or a new CLI option. Actual bench, server and
captured bench are built from the same C17 selection, budget and mirror owner.
All 37 complete embedded GPU images are byte-identical to R645/R646/R647.
No GPU object was recompiled and no original-model request ran in R648.
Selected normal R627 remains unchanged until actual normal-delivery qualification.
MTP optimization remains paused; the broader performance objective stays open.

## Selection and ownership

`lie_qwen_hc_up_panel_mode_resolve` is the one C17 selection boundary. In normal
builds it ignores diagnostic environment settings. In an internal comparison
build, the existing strict parser preserves OFF/prepared-native/panel choices.
The owning target enables the normal path only for optimized gfx1151 builds
outside other diagnostic comparisons. Unsupported targets remain native.

The model still inspects all actual original and uploaded F16 tensors before
allocation: M10240/K320, one expert, 96 sources. Their lossless permutation
requires 629145600 additional bytes (600 MiB), while originals stay resident.
Preparation fits this against the existing host/device reserve, all requested
session state and deferred scratch. Unknown headroom or an unsupported model,
original type, wave size, vision or MTP state uses the native path. Accepted
allocation, preparation or consumer failure stays an error; it cannot trigger
a native retry over incomplete work.

Both consumers select the panel only for ordinary 2048-row prefill. Tail,
ordinary decode and unqualified routes retain native dispatch. Mirrors prepare
and drain once before graph capture. Existing executor/graph borrows pin them
and their source roots through checked retirement. No allocation, packing,
device query or additional CPU model arithmetic is introduced into forward.

## Reproducible build integration

The provider source recipe now includes the existing shared model constructor,
two consumer hooks and executor retirement. The canonical CMake binding replaces
each owning numerical source once with its complete panel-bearing translation
unit, preserving prior compile definitions, options and include directories.
The same two reversible address edits generate the panel bodies from canonical
sources; no separate numerical copy is maintained. Native exports stay unique.

The complete current normal source recipe was composed from the independently
pinned pristine source. All five resulting real host files are byte-identical
to those compiled for this build. This checks the actual source recipe rather
than only an old retained generated tree. Numerical objects are reused exactly.

The existing qualification-named internal launch ABI is retained to preserve the
qualified numerical objects. It is not a public runtime switch or an additional
model execution path. Provenance and typed contracts remain owned by LIE.

## Checks actually executed

| Check | Result |
|---|---|
| Focused CTest | 7/7 pass outside the ptrace sandbox |
| ASan/UBSan/LeakSanitizer | All three sanitized owner/diagnostic/automatic suites pass, leak detection enabled |
| Automatic adapter | NULL, OFF, prepared-native and invalid diagnostic environment values cannot change normal selection |
| Scope and lifetime | Original-type, MTP, vision, target, wave, headroom, consumer failure and borrow-before-close checks pass |
| CMake eligibility | All 40 target/optimization/comparison combinations pass |
| Real CMake binding function | 10 generated-command cases pass, including 4 expected invalid target/source refusals |
| Actual host compilation | 3 current C++20 model/executor/engine files and 2 C17 policy objects compile |
| Source composition | Five complete current host files match their actual compiled inputs; 28 missing/duplicate anchors refused |
| Product links | Bench/server/captured link and GPU-masked build-info/help checks pass |
| Complete numerical modules | All 37 images exact; all untouched archive members exact; selected R627 binaries/archives unchanged |
| Environment isolation | HC diagnostic environment literal is absent from all three normal binaries |

Initial failures are retained. The first sandboxed CTest exits 8 because
LeakSanitizer cannot run under ptrace; the identical binaries pass all seven
tests outside that sandbox without disabling leak checks. Two initial source
composition probes used incomplete capability profiles and failed their exact
anchors. The final probe uses the retained profile's native/cache/grouped/down
MTP capabilities and F32-attention option, while inference remains ordinary AR.
No MTP algorithm or model request was changed to make this check pass.
The first binding test's local historical-build dependency was replaced with
the exact qualified body hashes, so the test also works in a clean checkout.

The alternate optimized recipe without native MTP capability still refuses an
existing indexer signature anchor; native capability without its grouped/down
inputs similarly refuses existing verification anchors. This preparation does
not qualify those alternate profiles. Their dependency/signature reconciliation
is retained as shared-engine build debt. The actual retained normal profile,
including all five compiled host files, is regenerated exactly. No algorithm
was changed or assertion weakened to conceal an alternate-profile failure.

## Remaining milestone

- [x] Shared normal selection, source generation, target binding and lifetime.
- [x] Focused host/sanitizer contracts, actual compilation and three links.
- [x] Exact complete numerical images and unchanged selected artifacts.
- [ ] Freeze a fresh normal-delivery comparison against R627 and the latest
  released registry tail; verify actual normal model preparation and launches.
- [ ] Measure standard PP2048/TG128 corpus walks with all warmups/order samples
  and output guards, then collect/review/strong-close/release/replay.
- [ ] Select the qualified normal artifacts only after that actual GPU gate.

[Bound preparation receipt](../../../../../development/validation/qwen-hc-up-panel-normal-preparation-r648-2026-10-31.json).
[Complete preceding model comparison](HC-UP-PANEL-MODEL256K-R647.md).
