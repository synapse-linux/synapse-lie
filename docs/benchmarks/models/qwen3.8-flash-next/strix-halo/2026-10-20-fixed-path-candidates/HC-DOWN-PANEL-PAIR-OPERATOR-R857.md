<!-- SPDX-License-Identifier: MIT -->
# Paired-feature HC: numerically qualified, slower operator

R857 executes the private HC paired-feature candidate prepared in R845. Full
numerical and runtime-image checks pass, but **the complete operator is9.457%
slower**. All12 measured pairs regress. The native path stays selected; no
production route, model benchmark, MTP optimization or quality claim follows.

## Actual comparison

Original F16 weights and activations, M320/K10240/T2048, eight wave32s,
BM64/BN32/BK256 and both F32 and RN-half publications are preserved. Two ordered
F32 K16 chains, scale0.25 and SiLU are unchanged. Native5x64 groups become3x64
with2/2/1feature panels, reusing each B tile. The last group never publishes a
sixth panel. No original F32 weight is narrowed or requantized.

The prior R842 model attribution reaches this HC stage96times per PP2048 chunk,
88.349402ms at2K and90.970371ms at256K. Those profiled family times explain
why the hypothesis was tested; they are not this synthetic operator's timing,
physical bandwidth, or a measured model improvement.

## Executed build and complete machine audit

R854 compiles one numerical HIP unit plus16host units and passes six actual
C17/C++20 normal/sanitized/graph/composition/audit CTests. Independent replay
agrees on all complete machine/ABI/resource facts. The native function,
metadata and descriptor match the retained actual-model reference, normalizing
only its relocated entry address. Native function SHA256 remains
`2c4f0be9f6476db57b290f216f741a658c6dde68f255e66801c12631557267f1`.

| Static fact | Native | Paired candidate |
| --- | ---: | ---: |
| Complete function bytes | 3652 | 6040 |
| Instruction packets | 598 | 1017 |
| Used VGPR | 138 | 202 |
| Descriptor-reserved VGPR | 248 | 248 |
| Static LDS bytes | 50688 | 50688 |
| Scratch bytes / spills | 0 / 0 | 0 / 0 |
| Kernel argument bytes / borrowed pointers | 32 / 4 | 32 / 4 |

This is a static depth/resource profile, not measured occupancy. Both variants
reserve248VGPRs; the different used counts alone do not prove an occupancy
change or explain the slowdown. Actual loaded whole-image bytes and the reached
function symbols are checked again in R857.

## Preserved integration failures and artifact recovery

R855 fails CMake configuration because the source export omitted the component
recipe. No compile or GPU execution occurs. Its575artifact hashes and independent
retirement verify; the failed workload stays failed.

R856 extends the source-only export with the existing component recipe,
capture wrapper, graph helpers and reader dependencies. It imports the exact
R854 numerical object and the qualified R763 native fallback object; the
fallback numerical source still matches the current tree. CMake configures,
compiles/links and passes the real-reader CTest. The actual compile census is
one HIP fixture, one C++20 capture wrapper and three C17 units, with **zero
new numerical-kernel compilations**.

The first build-record checker incorrectly demanded a HIP offload flag on the
C++ wrapper and exits1 after those commands pass. Original driver/scope failure,
logs, compiled binary and all644hashes remain unchanged. A corrected read-only
local replay verifies the actual command classes, refuses four wrong command
records, rehashes the frozen inputs and binds the complete embedded numerical
images. It repeats neither compilation nor CTest, executes no GPU/binary, and
does not rewrite the failed scope. R857 separately executes its own masked
build-info preflight successfully before its GPU fixture.

Early local method/export failures, their sources where retained, actual exits
and thermal logs remain separate from numerical failure. Donor-specific case,
review and recovery-path literals were corrected before the R857 plan froze.
The final47method negative controls pass and preserve the qualified ownership/
retirement helpers and real nonzero child status. None of these preparation
failures is a numerical rejection or a speed measurement.

## GPU correctness and runtime custody

The unchanged full-operator fixture and independent reader verify:

- 120complete F32/half array pairs:104use the private selected shape and16are
  explicitly labelled native-fallback pairs.
- 216FP64 witnesses, including120on the private shape; maximum observed absolute
  error is0.00007971531938366638 under the retained original tolerance.
- 8662720independent F32-to-RN-half rounding checks, all guards and unchanged inputs.
- Three graphs with changed inputs, eight observed kernel nodes,32explicit
  arguments and five dependency edges, including actual5x64/3x64grids.
- The complete native and candidate images captured from the executing process
  match the expected paired image. Fallback runtime-image capture is not claimed.
- 168timed complete arrays and36deliberately incorrect array/oracle controls
  rejected by the retained reader.

The complete raw arrays stay remotely retained; a second GPU-masked CPU replay
of every saved array agrees with the frozen review. Both review and actual
fixture exit0. This is synthetic operator qualification, not a model-quality
gate or proof of a new production-model launch.

## Measured operator timing

Same process and event boundaries, three distinct operand banks,48complete
calls per event,14alternating pairs. The two declared warmup pairs are excluded;
all12remaining pairs and slow samples are retained. Each arm has500ms idle and
64graph replays/192complete prewarm calls outside the timed interval. No
profiler contributes to the event comparison.

| Matched scope | Native ms/call | Paired ms/call | Latency change |
| --- | ---: | ---: | ---: |
| All12 measured pairs | 0.726871524 | 0.795611647 | +9.456984% |
| Native first, six pairs | 0.726103492 | 0.795297278 | +9.529466% |
| Candidate first, six pairs | 0.727639556 | 0.795926015 | +9.384655% |

Logical W+X requests fall629145600to545259520bytes per complete operator,
13.3333%, but those are not observed DRAM bytes. Reuse/cache effects, additional
instructions, registers, barriers and longer groups remain possible costs;
this run does not isolate which caused the slowdown. No physical bandwidth
ceiling or bandwidth-bound verdict is issued. Coarse retained clock/power
samples are descriptive and do not provide per-arm clock normalization; power
mode was not separately captured and no host/clock/fan setting was changed.
GPU/CPU peaks during the fixture are56/74C, below the admitted bounds.

The measured negative is decisive in this envelope: zero of12pairs improves.
Do not integrate or run a full-model benchmark for this candidate. The native
fallback remains available; no conclusion is transferred to a different tile,
regime, model, architecture or unrelated algorithm. No new PP/TG is claimed.

## Closure, receipts and remaining work

R857 plan SHA256:
`05e3b724cbffe3988e2cd3cf540da05ab62043d7b00ba39ed54061478bf632c8`.
Strong closure SHA256:
`b20378d2e0a7789b211c0f123a5b1b68245069a036f81c4019a1e40f707aeb8d`.
Release SHA256:
`0a65300af2970fa3306cadaea0544dbdfa535e0306a23f244f4113bf1b084430`.
Release is09:36:55UTC. External two-scan owned PID/group/KFD retirement, model
metadata and registry receipt checks pass. The owner-waived FD/port policy
remains explicit; no unacquired locks or untested ports are claimed checked.
All33artifact hashes verify,32locally and the raw archive through remote replay.
No future grant or reservation remains.

- [x] Actual HIP numerical build and six CPU CTests: R854.
- [x] Complete native/candidate machine/ABI/resource audit and independent replay.
- [x] Actual qualifier link, real-reader CTest and corrected saved-artifact review.
- [x] Full GPU arrays/FP64/guards/changed graphs/runtime images and operator timing.
- [x] Admission decision: retain native; candidate regresses9.457%latency.
- [ ] Next existing candidate: Q8 original-weight cache-hint preparation R851-R853
  still needs its actual complete HIP build and numerical/performance qualification.

The broad optimization objective and measured PP/TG targets remain open.
Evidence directories: `r854-hc-down-panel-pair-build/`,
`r855-hc-down-panel-pair-client-build/`, `r856-hc-down-panel-pair-client-build-r2/`
and `r857-hc-down-panel-pair-component/` under
`evidence/q2-ar-prefill-recovery-20261019/`. `result.json`, the original review,
all timing pairs, corrected CPU review and closure receipts retain the decision.
