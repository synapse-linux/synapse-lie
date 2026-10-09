<!-- SPDX-License-Identifier: MIT -->
# GLM paired-expert fast SwiGLU screen

`LIE_GLM53_ROUTED_FAST_SWIGLU=ON` is a default-OFF PREFILL candidate for the
original-format paired IQ2 gate/up expert kernel. It replaces only
`expf(-gate)` with the device's `__expf(-gate)` after the original asymmetric
gate clamp and symmetric up clamp. The gate, division, multiplication, output
type, packed/residual treatment, expert order, original antirez bytes and
DECODE dispatch remain as before. Kyojin uses the same fast-exponential
primitive for sigmoid evaluation in its pinned HIP numerical paths, for
example `sigmoidf_` in `hc_mix.cu`; this is an adapted arithmetic choice,
not a copied EXL3 expert kernel. It may change F32/F16 rounding and needs
independent quality qualification.

The paired IQ2 body is a material prefill cost: 336 calls account for
10.525 seconds in the saved original 16K trace. Matched offline gfx1151
builds exit 0/0. The actual BN64 pair body falls from 1,866 to 1,645 static
instructions (−221, −11.8%), while staying at 102 VGPR and zero private
bytes. Its 16 `v_ldexp_f32` instructions disappear; the 16 native
`v_exp_f32` instructions and full-division sequences remain. BN48 pair falls
1,529→1,361 instructions. Only the three paired IQ2 specializations change
among twelve device functions; Q2 down and separate IQ2 are byte-identical.
The default BN64 and BN48 machine-code hashes match the prior saved control.
Static instruction counts are **not** dynamic execution time or a model
speedup. [Complete code-object record](../evidence/glm53-routed-fast-swiglu-local-r1/static.json).

A separate `__fdividef(gate, 1 + expf(-gate))` screen did **not** change
any of the twelve compiled gfx1151 device functions versus ordinary `/`;
the three paired IQ2 bodies are byte-identical. Kyojin uses `__fdividef`
in other numerical paths, but here the compiler already generates the same
device code. That option was removed before GPU use.
[Static comparison and retained device ELFs](../evidence/glm53-routed-fast-div-local-r1/static.json).

The existing compact-expert numerical fixture still offers its original
`--compact-experts-only` exact comparison. A new, separate
`--compact-experts-fast-exp` diagnostic reports every fused-versus-original
middle-output difference, checks every element against the **unchanged**
`8e-5 + 5e-5*abs(reference)` bound, and retains the independent FP64 dot
checks on full small cases and sampled 16K-shaped rows. This mode does not
describe unequal outputs as bit-exact. A pass would establish only the
fixture's numerical contract; full model logits/state, continuation quality
and throughput would remain open. The CMake-wired fixture builds offline and
is frozen at `run/glm53-routed-fast-swiglu-r1/numeric-ready/test_glm53_numeric_gpu`,
SHA256 `c6077330b91984984c6cc0d442e2a184600ce516bb8e0036ee3c7a99025c4935`.
Focused host compact/batch layout CTest passes 2/2. **No GPU numerical or
model run has occurred for this candidate.**

The matched `synapse-lie-bench` control and candidate now build from this
same source snapshot and CMake configuration, differing only in
`LIE_GLM53_ROUTED_FAST_SWIGLU=OFF/ON` (aside from generated build paths).
Their saved executables are `run/glm53-routed-fast-swiglu-r1/bench-ready/control`
(SHA256 `fea93aefdf40f8f50f4b9d323f29041d4b02f7e701e3a37eca45f2d6af52c7a4`)
and `run/glm53-routed-fast-swiglu-r1/bench-ready/candidate`
(SHA256 `35ec0d31b9b6788b61a2ce3f7e319e7edac6029834de84729356925f36ff23e1`).
Both local configure/build and no-model `--help`/`--build-info` exit 0;
the routed object hashes match the static screen above. These executables
have **not** run original weights. The saved physical 16K IDs retain SHA256
`86372469f5557622ac28e60b924a28611bdf40eddabae1b5a99b5a99de48a5cd`.
[Bench build record](../evidence/glm53-routed-fast-swiglu-local-r1/bench-ready.json).

Run the saved diagnostic first in a fresh admitted functional GPU window.
Only if its full-array and FP64 limits pass should the unchanged physical
16,384 IDs and saved control be used for a same-host paired-expert component
and complete PP/TG comparison. A separate original-model quality check is
required before enabling the option by default. The exact-ID `--suite core`
comparison reports IDs and timings, but no logits. The direct benchmark path
can hash the full prefill and final-decode logits; it generates its own prompt
and cannot consume the fixed physical IDs. The new
[`--suite glm-quality` witness](GLM53-QUALITY-BENCH.md) uses those exact IDs and
captures every emitted frontier, but remains unrun on original weights. The
saved `--suite core` pair remains the canonical 16K performance comparison;
the quality witness does not inspect recurrent state or replace task tests.

GLM maintains exact NON USE on `.157` for
`halo-q2-reasoning-effort-20261009-r1` through strong closure, release of the
five original FDs and four final notices. The [fallback declaration](../evidence/q2-reasoning-effort-nonuse-r1.json)
does not imply future GPU admission.
