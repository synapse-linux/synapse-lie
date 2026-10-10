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
Focused host compact/batch layout CTest passes 2/2. The `.157` GPU fixture
ran in admitted window `glm53-kyojin-fast-swiglu-20261009-r1` and exited **1**:
six cases and 652,500,330 checks found 1,938,132 changed fused outputs, all
inside the existing fused-versus-original tolerance, with maximum absolute
difference `3.814697265625e-6`. Its independent legacy FP64 threshold had
478 failures (48 at eight tokens and 430 at 65 tokens). The saved original
exact-kernel baseline records the same 478 FP64 failures, so that diagnostic
does not isolate a new fast-exp error, but its exit is still a failure and
was never waived as a pass. The r1 runner skipped all model commands.
[Actual r1 exits and raw fixture output](../evidence/glm53-kyojin-fast-swiglu-20261009-r1/release.json).

The matched `synapse-lie-bench` control and candidate now build from this
same source snapshot and CMake configuration, differing only in
`LIE_GLM53_ROUTED_FAST_SWIGLU=OFF/ON` (aside from generated build paths).
Their saved executables are `run/glm53-routed-fast-swiglu-r1/bench-ready/control`
(SHA256 `fea93aefdf40f8f50f4b9d323f29041d4b02f7e701e3a37eca45f2d6af52c7a4`)
and `run/glm53-routed-fast-swiglu-r1/bench-ready/candidate`
(SHA256 `35ec0d31b9b6788b61a2ce3f7e319e7edac6029834de84729356925f36ff23e1`).
Both local configure/build and no-model `--help`/`--build-info` exit 0;
the routed object hashes match the static screen above. These executables
then ran the original antirez GLM-5.3-Flash Q2 weights in a fresh admitted
window `glm53-kyojin-fast-swiglu-20261009-r2`. The saved physical 16K IDs retain SHA256
`86372469f5557622ac28e60b924a28611bdf40eddabae1b5a99b5a99de48a5cd`.
[Bench build record](../evidence/glm53-routed-fast-swiglu-local-r1/bench-ready.json).

The r2 original-model comparison kept 16,384 physical IDs, 32K context,
2,048-token chunks, TG128, one user, no warmup, one repetition and RAM KV
cache disabled. All four quality/core child commands exited 0. The canonical
core pair produced these one-shot numbers:

| Variant | Prefill | Decode | First output ID |
| --- | ---: | ---: | ---: |
| Control | 262.600 tok/s | 11.819 tok/s | 785 |
| Fast exp | 263.199 tok/s | 11.813 tok/s | 7984 |

The nominal prefill change is +0.228%, decode −0.050%; one pair does not
establish a repeatable speedup. The [exact-ID full-logit witness](GLM53-QUALITY-BENCH.md)
also changes the **first greedy output token**. Its prefill logits differ by
up to 1.8174 F32 units (RMSE 0.3609), and the control argmax margin is
0.6173. Only this first frontier is comparable: later frontiers condition on
different output tokens. The candidate remains default OFF, with **task quality
unassessed** and no repeatable performance gain established. The earlier
quality rejection based only on this token change is withdrawn in the
[quality audit](GLM53-QUALITY-AUDIT.md). This is an original-weight numerical
result; it does not establish task-quality scores or an accuracy threshold.
The [historical decision and full window hashes](../config/glm53-kyojin-fast-swiglu-trial.json)
are preserved; the [new audit record](../config/glm53-quality-audit-20261010-r1.json)
supersedes that decision's interpretation, not its measurements.
The two 76.2 MiB F32 witness files remain in persistent `run/` storage locally
and on `.157`; the compact report, JSONL, actual command exits and closure
receipts are retained in `evidence/`.

Both GLM windows have independent strong closure, empty KFD, retired owned
processes/groups, unchanged model metadata and five original leases free.
The r2 [release](../evidence/glm53-kyojin-fast-swiglu-20261009-r2/release.json)
and [strong closure](../evidence/glm53-kyojin-fast-swiglu-20261009-r2/strong-closure.json)
grant no future `.157` admission. Outgoing Codex queue notices failed at the
local MCP transport; the shared coordination fallback records their delivery
as false.
