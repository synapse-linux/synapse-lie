<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 BN256 sixteen-wave prefill screen

The current matched GLM-5.3-Flash original-Q2 16K checkpoint is 481.909
prefill tok/s. Its earlier 467.560-tok/s kernel trace attributes 2.293 s to
the two reached original-Q8 BK4 dense shapes and 4.431 s to dense Q8/I8 as a
whole. These timings are prioritization evidence, not a prediction of this
candidate's gain.

Kyojin uses shape-specific tiles to reuse weight fragments over more input
tokens. The saved [prototype patch](../experiments/glm53-q8-bn256-wave16.patch)
at commit `d6d3a9b7` motivated the now independent
`LIE_GLM53_Q8_BK4_BN256_WAVE16` option. It adapts that idea to LIE's
original Q8_0 weights and Q8_1 activations: the
existing BK4 prefill kernel keeps 128 output rows and sixteen waves but expands
its token tile from 128 to 256. Both F32 and F16-output BK4 launch grids use
256-token columns; a partial 256-token tail keeps the selected BN128 tile so
the wide CTA cannot read beyond the packed input. Other matrices and one-token
AR decode are untouched. The
option defaults OFF, including in the named profile. The older 128x128
sixteen-wave option remains separately selectable; CMake rejects conflicting
tile options.

At a 2,048-token chunk, each reached Q8 matrix occupies 34 MiB. The wider
tile needs eight rather than sixteen CTAs per 128-row output block, halving
the **logical** repeated weight reads per projection call from 544 to 272 MiB.
L2 may already satisfy much of that traffic, so these are not measured DRAM
bytes or latency savings. The token GEMM work is unchanged.

The initial [GPU-masked gfx1151 static receipt](../config/glm53-q8-bn256-wave16-static-20261013-r1.json)
records a successful HIP object compile and `git apply --check` at the
prototype commit. Against the
BN128 sixteen-wave object, both BN256 outputs use 55,296 rather than 36,864
bytes of LDS per CTA and 196 rather than 162 VGPR per thread, with no reported
private bytes or spills. Static WMMA instructions per wave rise from 32 to 64
while CTA count halves at N=2,048. This geometry may limit resident CTAs or
increase scheduling cost.

Two complete `synapse-lie-bench` executables were subsequently compiled
locally with GPU visibility masked. Their CMake caches differ only in the new
BN256 option, and the [paired build receipt](../config/glm53-q8-bn256-wave16-codegen-20261013-r1.json)
pins both hashes and build IDs. All twelve control dense device-function
bodies are byte-identical in the candidate; only the two BN256 F32/F16 BK4
bodies are added for full 256-token tiles. Against the **selected
eight-wave BN128 control**, BN256 changes 203→196 VGPR/thread and
36,864→55,296 LDS bytes/CTA; both report zero spills. Compilation and
static isolation establish neither launch feasibility, output agreement nor
whole-request performance.
The [additional reachability audit](../config/glm53-q8-bn256-reachability-20261013-r1.json)
checks the pinned source against the current checkout and runs the original
Q8 dense plan fixture under ASan/UBSan. Both reached `(K,M)=(4096,8192)` and
`(8192,4096)` shapes select BK4 at `N=2048`; the candidate source sends a
full 2048-token chunk to the BN256 F32 or F16 kernel while the control keeps
BN128. Both BN256 device stubs are linked. This confirms a source-level path,
not an observed model launch; the admitted GPU comparison must still verify
actual dispatch and full-request latency.

Next, use a frozen original-weight physical-16K C1/chunk2048/TG128/cache0/
no-MTP ABBA comparison on `.157` after the Q2 ownership window closes. Compare
prefill and AR TG from canonical durations and retain any gain only for the
phase it improves. BN128 sixteen-wave remains an independent candidate; the
BN256 screen should determine whether the larger reuse opportunity warrants
integration before spending a second window on wave ownership alone.
The [locally validated draft plan](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-draft.json)
pins the binaries, physical token IDs and independent reviewer. It is marked
non-executable until the live predecessor, registry, model witness and five-FD
admission have been refreshed and the plan has been frozen.

## Original-model result

After the Q2 window closed, the frozen [plan](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-plan.json)
ran four original-weight requests in control/candidate/candidate/control order
on `.157`. All commands and the independent review exited 0. The same 16,384
physical token IDs, eight 2,048-token prefill calls, 128 ordinary AR output
tokens, cache-off state and no-MTP mode were verified for each request.

| Phase | BN128 control | BN256 candidate | Change |
| --- | ---: | ---: | ---: |
| Prefill | 483.050 tok/s | 472.015 tok/s | −2.284% |
| Ordinary AR decode | 14.934 tok/s | 14.926 tok/s | −0.055% |

The unchanged decode dispatch is only a guard. The prefill loss is larger than
the 2.598-tok/s spread between control samples and the candidate's best
477.994 tok/s remains below the control's worst 481.755 tok/s. Keep BN256 OFF
for the canonical 16K path. Its extra LDS and 512-thread CTA may be part of
the cost, but this run does not isolate a causal kernel bottleneck. The first
command's cold model load is outside the canonical prefill timer.

The [result receipt](../config/glm53-q8-bn256-wave16-core16k-157-20261013-r1-results.json)
links the raw local evidence. Both collection manifests' 77 evidence-file
hash entries verified; strong closure, release of all five original FDs and
two external empty-process/KFD/free-lock scans passed. No quality score or
output-ID agreement was used as a performance veto. This result does not
measure longer contexts or the separate BN128 sixteen-wave variant.
