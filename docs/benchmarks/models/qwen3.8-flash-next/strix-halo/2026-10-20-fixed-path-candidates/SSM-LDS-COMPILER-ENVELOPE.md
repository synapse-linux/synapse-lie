<!-- SPDX-License-Identifier: MIT -->
# SSM wider-K feasibility: compiler resource evidence — R356

The largest reached normal short-context fixed projection uses original Q8_0
weights, F16 input and F32 accumulation at M16384/K2560/N2048. The current
R335profile prices its36calls around154ms. Existing prepared-half, input-late,
register-A, feature/token reuse and changed-wave instances retain their scoped
negative results. This probe answers a separate remaining P01question: can a
plain larger native shared panel be emitted with the current toolchain?

The selected body allocates one decoded A panel and one B panel, with the
convolution transpose sharing the same arena after computation. Its formula is:

```text
panel_bytes = BK * (BM + BN) * 4 * sizeof(uint4)
LDS_bytes = max(panel_bytes, unchanged_SSM_transpose_bytes)
```

For the reached BM256/BN128geometry:

| K32 blocks/stage | Decoded A bytes | B bytes | Total LDS bytes | Source K stages | Source loop CTA barriers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2, selected | 32768 | 16384 | 49152 | 40 | 80 |
| 4, hypothetical full panel | 65536 | 32768 | 98304 | 20 | 40 |

These are source budgets and barrier arithmetic, not measured instruction
execution, traffic or speed. Increasing BK alone does not reduce logical global
weight/input payload. The native SSM epilogue also has an explicit BK2admission
assertion; no original BK4SSM kernel is compiled by this resource experiment.

A separate initialized volatile-shared-memory probe, with no model or launch
wrapper, reuses the actual retained parent HIP compiler/options and gfx1151.
It checks exact emitted LDS metadata and retained shared-memory reads/writes:

| Requested LDS | Actual compiler exit | Emitted group LDS | Scope |
| ---: | ---: | ---: | --- |
| 49152 | 0 | 49152 | Native-size resource control only |
| 65536 | 0 | 65536 | Compiler emission only; not executed |
| 98304 | 1 | no accepted image | Compiler resource refusal |

The last diagnostic is `local memory (98304) exceeds limit (65536)` for this
compiler/target. This establishes the current compiler's refusal of that
allocation, **not a measured physical GPU limit**. Accepted64KiBmetadata does
not qualify silicon execution, occupancy or an actual SSM implementation.

The first checker required DS read/write mnemonic spellings, but the volatile
probe is lowered to FLAT loads/stores through two explicit `src_shared_base`
operations. That actual checker exit1 remains. Corrected analysis keeps the
source and requested allocations unchanged, requiring either real DS reads/
writes or the observed shared-aperture FLAT path, exact group-LDS metadata and
a barrier. It does not label this lowering as the native SSM instruction path.
The corrected driver exits0 while retaining the expected98304compiler exit1.
Local peak70.875Cunder98C, GPU visibility masked; no kernel is loaded/launched,
model inferred or remote machine changed.

The next actual larger-K design therefore needs a compact operand residency
or a different bounded ownership scheme, with current-parent ablation and the
original code/scale reconstruction and ordered K16 accumulation preserved.
Simply increasing BK in the selected full decoded layout is not compiler-
admitted. This is a design constraint, not a performance veto on the wider-K
algorithm or proof that the previous negative instances exhausted P01.

R355, which ran independently during these compilations, retains its exact
frozen sources, binaries, commands and reviewer. No product default or measured
PP/AR changes follow from R356. Hardware/actual-SSM numerical/performance gates, broader
P01/P05 and2300PP/37AR remain open.

[Source, exact commands/metadata/diagnostics and limits](../../../../../development/validation/qwen-ssm-LDS-compiler-envelope-2026-10-25.json).
Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r356-ssm-LDS-compiler-envelope/`.
