<!-- SPDX-License-Identifier: MIT -->
# Selected QMM and expert source audit, 2026-10-08

This review follows `0fbe2ed3` and covers the selected single-GPU affine4
group32 Qwen forward at TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, recipe
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`. The current worktree is the
authority. Only source text, existing documentation and Git metadata were
read; no configuration, build, test, numerical simulation, compiler, SDK,
GPU, model or remote process ran. The owner's test deferral remains in effect.

## Direct numerical body comparison

Manual unified source diffs compare retained original files with current native
files. The comparison includes stage loaders, register producers, shared-memory
copies, MMA loops and epilogues; it is not a compiler or numerical test.

| Original numerical body | Native body | Remaining source differences |
| --- | --- | --- |
| `cuda/kernels/qmm.cu`: lane kernel and ordered reduction | `qmm_decode.cu` | Additional `GUARDED` template argument, device guard parameter and early return. The remaining numerical statements are unchanged. |
| `cuda/kernels/qmm_prefill.cu`: Tile, BF16 pair FMA and prefill kernel | `qmm_prefill.cu` | Same immutable device guard addition and one explanatory comment; original padded-column predicates are present. |
| `cuda/kernels/qmm_frag.cuh`: complete helper body | `qmm_frag.cuh` | Provenance/SPDX prefix only. |
| `cuda/experts.cuh`: complete helper/epilogue body | `experts.cuh` | Provenance/SPDX prefix only. |
| `cuda/experts_prefill.cu`: Pre, pair FMA and prefill kernel | `experts_prefill.cu` | Early return on the LIE plan fault word. Numerical staging, loop and epilogue body stays. |
| `cuda/experts.cu`: decode helpers/kernel and plan kernels | `experts.cu` | Plan fault return and explicit invalid-ID checks in small/wide rank and scatter. Valid picks retain the original rank, histogram, item and scatter algorithm. |

TensorFold-derived source notices remain in place. Matching the newer reference
does not relabel the retained initial MIT expert implementation or alter the
frozen vendor tree. The QMM files retain MIT AND Apache-2.0 as recorded earlier.
[Source identities and exact scope](../third_party/tensorfold-qmm-expert-selected-source-audit.json).

## Actual selected dispatch

The original family `_mm` selects shared fragment group32 matmul for ordinary
projections. The shared Python wrapper selects `qmm_group` only for group64
with reduction on an eligible chip. That grouped kernel is not the selected
group32 model path. Native group32 decode retains BM16/32/64, BN64, WM1/WN4,
four stages, PIPE=false and the original ordered K-slice behavior.

The original and native prefill dispatch tables retain all twelve tile choices.
Selected default tile0 is BM128/BN128/WM2/WN4/stages3. Raw weight and parameter
copies retain the original padded-column bounds. This review does not extend
the source claim to arbitrary shapes, unsummed inputs or another quantization.

Original serial `decode.Engine` creates its main decode buffers with
`moe_prefill=True`. Native serial resources use the shared buffer-group layout,
whose decode role selects the same flag. Actual forward `moe_args` borrows
that flag and its pair output type; the selected primary decode and prompt
therefore use the original expert prefill arithmetic, not the F32 decode form.
Prefill kernels retain GS32/RT2/WM2/WN4, with EPI2 gate/up and EPI3 down.

The reviewed forward source also preserves HC decode fused eligibility through
16 rows, prompt attention preparation/pooling followed by 256-row attention
windows, pending MoE writeback and final prompt-end selection before mixer/head.
This is review of these decisions, not every operation in those consumers.

## Build definitions and native boundaries

Retained original QMM and expert extension definitions request `-O3`; the
selected native targets request `-O3` too. Original GDN extension definitions
request `-O3 --fmad=false`, matching the corresponding native target options.
Neither reviewed original QMM/expert definition adds `--use_fast_math`.
This establishes declared options, not the actual installed toolchain, inherited
flags or emitted instructions.

Raw C17 launch wrappers replace ATen tensor access and current-stream discovery
with admitted spans and the owned stream. Shared setup/occupancy registries and
guard validation remain native ownership differences. They can affect resource
use or latency and must be included in later whole-path measurements. This
source review changes no ABI, State/KV, buffer lifetime, worker, metric or
reactive credit/frontier and does not modify numerical bodies.

The Python path already invokes these CUDA numerical bodies. A faster HOST
language alone does not establish faster execution of their GPU arithmetic.
Current compiled correctness, intermediate/State/logit/token identity, resource
behavior and matched repeated cold/warm long-context PP/TG remain unaccepted.
The next source review can focus on remaining Triton-derived mappings and
whole-path gaps rather than rewriting these already corresponding bodies.
[Checkpoint](benchmarks/2026-10-08/qmm-expert-selected-source/checkpoint.json).
