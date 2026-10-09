<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 expert superblock scale reuse

`LIE_GLM53_IQ2_SCALE_REUSE=ON` is a default-OFF GPU candidate for the GLM
paired IQ2 gate/up prefill kernel. It keeps the original antirez GGUF bytes,
expert grouping, output arithmetic and Q2 down path. The change follows the
measured first-party [Qwen scale-reuse experiment](Q2-IQ2-PREFILL-REUSE.md):
the F16 scale in one IQ2 superblock covers eight 32-value groups, or four
`BK=2` stages. The baseline reloads and widens that header in every stage.
The candidate reads it at the first stage of each superblock and holds the
same F32 value in a register for the next three. The group-specific factor,
multiplication order and F16 rounding remain in the same source expression.
No new upstream numerical source or weight artifact is imported.

This adapts a data-reuse and staging idea to the original IQ2 representation.
Kyojin's expert grouping is already implemented by LIE; the external EXL3
decoder is not part of this candidate. The pinned Kyojin review and the
next format-independent questions are in [the audit](GLM53-KYOJIN-AUDIT.md).

Both baseline and candidate compile offline for gfx1151 using identical
ROCm 7.2.4 Clang `-O3` flags. Compilation exits are 0/0. The relevant paired
kernel has no spill and unchanged LDS; one more VGPR is live:

| Paired IQ2 tile | Baseline instructions | Candidate instructions | VGPR | LDS bytes | Private bytes |
|---|---:|---:|---:|---:|---:|
| BN16 | 790 | 791 | 82 → 83 | 11,392 | 0 |
| BN48 | 1,529 | 1,527 | 94 → 95 | 15,488 | 0 |
| BN64, actual 2048-token prefill | 1,866 | 1,866 | 102 → 103 | 17,536 | 0 |

Both Q2 down specializations have identical disassembled instruction hashes.
Static global-load instruction counts are unchanged: the header load remains
in the refresh branch but executes once per four stages. The static body
does not establish a runtime gain, nor does it establish model quality.
[Complete code-object comparison](../evidence/glm53-iq2-scale-reuse-local-r1/static.json).

The C17 option configure, focused layout build and two layout tests each
exit 0. The actual CMake gfx1151 routed target also configures and builds
with the option enabled, exit 0/0, without opening the GPU. These are build
checks, not numerical GPU evidence. The next eligible
GLM window should run the existing original-format routed numerical fixture
with baseline and candidate on the same inputs, check full arrays and the
independent error oracle, then measure paired IQ2 component time with a
saved unchanged control. A whole-model 16K/TG128 comparison is justified
only if the component gain survives that screen. The `.157` Core-19 window
has explicit GLM non-use through strong closure and five-FD release; no GLM
GPU run, model load or performance claim was made for this candidate.

The existing `synapse-lie-bench` and numerical fixture now also build offline
with this option and are frozen at
`run/glm53-iq2-scale-reuse-r1/candidate/` in the GLM worktree. Their SHA256
values are `d964bae7e999f774a8080ccf20efb3de79f872c7d1ccdbc107079770c603de15`
and `974ae8360c8176c7e6be7fbea7047034b58566bf0ea821cf342353a97935b85a`,
respectively. The saved default reference benchmark is
`a302c3f54ec1795a5535c96d7dcc32f44955d25c6f9ad8c936870fe8af5ab1f1`;
no reference binary was rebuilt for this preparation. The
[matrix index candidate](GLM53-INDEX-WMMA-BOUND.md) has since passed its
first matched `.157` 16K quality/rate gate; repeatability and long-context
quality remain open.

The related Qwen scale-reuse GPU trial later improved its paired-expert
component by 0.815–3.743% against a repeated control, yet its original-model
prefill fell below the repeated reference at six of eight context depths.
This is a transfer warning, not a GLM result. In the saved GLM 16K trace,
paired IQ2 accounts for 10.525 of 62.902 seconds of prefill GPU work. Even
if this GLM candidate saved 1–3% of that kernel time, the complete-prefill
effect would be about 0.17–0.50% before other overhead and measurement noise.
Its actual BN64 body gains one VGPR and removes no static global-load
instruction, since the header load remains in a less frequent branch.
The candidate stays frozen and default OFF. A later GLM component result
could overturn this priority estimate; the newer
[compact raw-prefetch import](GLM53-IQ2-COMPACT-PREFETCH.md) has a larger
static reduction in the active BN64 body, pending integrated tests.
[Qwen component and original-model results](Q2-IQ2-PREFILL-REUSE.md).
