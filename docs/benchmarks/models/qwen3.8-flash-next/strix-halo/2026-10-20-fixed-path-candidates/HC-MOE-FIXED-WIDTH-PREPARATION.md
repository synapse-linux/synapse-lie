<!-- SPDX-License-Identifier: MIT -->
# Fixed-width HC MoE preparation — R408

The selected register-even HC MoE kernel still receives `hidden` at runtime,
although its shared model owner admits only hidden2560, four streams and
ordinary PP2048. This private candidate makes only that width a compile-time
constant. It includes the existing numerical body without editing or copying
its expressions. Expert count, gate stride and injection parts remain runtime
parameters; geometry, lane ownership, four barriers, buffers, F32 arithmetic,
F16 publication and in-place injection contract are unchanged.

The retained R396 diagnostic identifies this reached kernel at 76.612 ms for
46 calls in the 2K prefill chunk (6.285% of all kernel time), and 76.769 ms at
256K. R396's original geometry qualification remains failed; this cost intake
is its separately validated CPU postmortem, not new throughput evidence.
The current R406 HC object and selected function match the retained code bytes.

| Static property | Selected register-even | Fixed width |
|---|---:|---:|
| Instruction packets inside exact ELF function extent | 2945 | 2129 |
| Function bytes | 15416 | 11804 |
| `v_rcp_iflag_f32` packets | 11 | 0 |
| `v_readfirstlane_b32` packets | 20 | 0 |
| Integer multiply-high packets | 48 | 8 |
| Branch packets | 92 | 71 |
| VGPR | 91 | 103 |
| SGPR | 38 | 30 |
| Static LDS bytes | 20992 | 20992 |
| Private segment bytes | 0 | 0 |
| Block barriers | 4 | 4 |

This is a 27.71% reduction in static instruction packets, not a measured
latency reduction. Register demand rises. Dynamic instruction counts,
occupancy, physical DRAM traffic and performance remain unmeasured. Logical
boundary payload remains 336,068,608 bytes per 2048-row call; counting constant
gamma/injection weights per CTA gives 755,294,208 operand bytes. These are
source-derived operand budgets, not hardware traffic or a bandwidth ceiling.

Constant width also lets the compiler fold the normalization reciprocal to
F32 `0x39cccccd`. The retained parent computes it at runtime. Their output
equivalence is not assumed: the full-array GPU gate must verify it before
timings can qualify this candidate. Shared source expressions alone do not
prove identical generated floating-point rounding.

All eleven common device functions remain byte- and metadata-identical to
the current HC module. The new entry has the same argument layout; its host
validator rejects any non-2560 width before enqueue. No normal provider build
includes the new header, and no existing model selector changes.

Eight CPU CTest cases pass, including two ASan/UBSan/LSan executables and the
existing numerical-review/parser rejection tests. The additional reader
rejects stale experiment identities, omitted observations and wrong refusal
counts. The fixture retains the existing full-array/FP64 and changed-input
graph protocol; only its comparator and explicit identity change. The masked
build-info exits0. The fixture embeds the exact audited numerical image.
Local compilation uses at most two jobs with GPU visibility masked; CPU peaks
at 89.625 C. No GPU numerical result or model speedup is claimed.
The first local report generation exits1 on CTest summary wording; the failure
is retained and the corrected report verifies all eight individual PASS rows.
No build, test or GPU workload is repeated to resolve that reporting issue.

Next, qualify the 96 full-array pairs, FP64 witnesses, tails, in-place state,
34 invalid bindings, three changed-input graph replays and all timing samples
under a fresh bounded component window after R407 closes. Only a qualified
positive proceeds to the shared model caller and matched PP2048/TG128 checks.
R393 remains selected; MTP optimization remains paused. R407's already frozen
inputs and active GPU workload are untouched.

[Source hashes, complete resource record and remaining gates](../../../../../development/validation/qwen-hc-moe-fixed-width-preparation-2026-10-26.json).

The R409 CPU component method is now ready with the same saved binary and
complete numerical image. It passes 49 rejection checks, the exact seven-file
stage roundtrip, masked identity and preservation of a real failed child's exit.
All18 owner helpers, retirement block, launcher and driver remain unchanged.
Its local draft specifies one180s fixture within1200s, CPU100C, with every
measured pair and both order strata retained. An initial local preparation
SyntaxError is preserved; the corrected method passes with CPU peak84.125C.
No R409 GPU command or remote stage has occurred. Freeze and admission require
R407's verified closure followed by fresh live checks.
[CPU method receipt](../../../../../development/validation/qwen-hc-moe-fixed-width-component-method-2026-10-26.json).
