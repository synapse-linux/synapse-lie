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

Run the saved diagnostic first in a fresh admitted functional GPU window.
Only if its full-array and FP64 limits pass should the unchanged physical
16,384 IDs and saved control be used for a same-host paired-expert component
and complete PP/TG comparison. A separate original-model quality check is
required before enabling the option by default. GLM maintains exact NON USE
on `.157` for the new Q2 reasoning-diagnosis window through release of the
five original FDs and four final notices. The [fallback declaration](../evidence/q2-reasoning-diagnosis-nonuse-r1.json)
does not imply future GPU admission.
