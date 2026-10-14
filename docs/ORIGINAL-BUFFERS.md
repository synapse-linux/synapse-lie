<!-- SPDX-License-Identifier: MIT -->
# Complete original window resources

The subsequent [shared GDN owner](CUDA-QWEN-GDN.md) now holds the group's decode
projection/OUT/XS and same native allocator/queue, with original transient-Y
ordering. Collective graph/bench selection and physical state/warmup parity
remain open. The buffer constructor receipt below retains its recorded source.

The additive C17 `cuda_qwen_buffers` component translates the complete frozen
TensorFold `Buffers`, `AttnScratch`, `MoEBuffers` and grouped `Plan` constructors.
All 80 named tensor slots have explicit shape, dtype, placement, initialization,
logical bytes and allocation bytes. Absent conditional tensors remain absent.
This is actual CUDA allocation/loan/retirement source, with pure HOST planning;
it has no Python/Torch production dependency or numerical CPU forward.

Each tensor is a separate request to the existing shared native allocator, in
original constructor order. Six HOST tensors use separate pinned allocations.
The original staging event belongs to each window; initialization and numerical
consumers use the allocator's existing ordered queue. Zero initialization stays
ordered on that queue. A new CUDA helper creates the prompt's integer window
indices `arange(rows)[:, None] + arange(taps)` without reading model payload.
Creation adds no stream, worker or HOST wait. The new CUDA helper has not been
compiled or executed with a physical CUDA SDK/device in this qualification.

Important original allocations remain explicit:

| Resource | Preserved constructor rule |
| --- | --- |
| Decode DeltaNet projections | Every linear layer, all admitted decode rows |
| Prompt DeltaNet projections | One linear-layer plane, full prompt buffer |
| Attention partials/scores | Original capacity and `min(rows, 256)` only for prompt |
| Grouped expert items | Allocate for tile 16, even when the consumer uses tile 64 |
| Small expert `rank`/`hist` | Keep one-element allocations |
| Prompt vocabulary output | Sixteen possible prompt endings |
| PLE input | Allocate both affine4 and BF16 formats and their pinned HOST forms |
| MTP scratch | Allocate all seven original tensors in every window |
| Distributed scratch | Preserve world-dependent shapes in the standalone planner; no distributed execution claim |
| Split-K partials | Original `1` prompt element or `32 * max(rows, 4) * 2560` decode elements |

The original expert `counts` tensor has two I32 fields, eight logical bytes.
LIE's current numerical fault contract requires a third field. The owner exposes
the unchanged logical view and explicitly charges a four-byte diagnostic suffix
to the backing allocation. The reference comparison never equates this extra
storage with original tensor bytes. Existing numerical CUDA bodies are unchanged.

Real HC/MoE binding functions map the original mutable tensors into the existing
numerical contracts and validate them before submission. Decode HC down partials
use the original `part`; prompt down uses `dn` or `dn_mix`. Injection A/M loans
remain separate. Expert pairs retain the original BF16/F32 dtype, complete item
capacity and rank/hist sentinel allocations. Counts backing includes its fault
suffix. These bindings do not launch numerical work or commit state.

The group owner reproduces the original `buf`, optional `mbuf`, and `pbuf`
constructor calls. Decode capacity is `slots * (depth + 1)`, including AR. Actual
MTP weight presence selects `mbuf`, independently of whether drafting is used.
Converged prompt capacity adds the full decode capacity. Five slots, depth six,
and 2,048 prompt rows therefore allocate 35/35/2,083 rows when MTP is present.
Whole-group device/pinned/metadata admission precedes any allocation. Holds keep
all descriptors and GPU/I/O loans alive. Group close refuses any held role before
freeing another, then performs one shared-queue drain. Partial allocation,
drain/free/unpin failures retain all remaining children and allocator pins.

All 26 selected CTests pass in GCC Debug, Clang Release and GCC ASan/UBSan/LSan,
78 executions with leak detection. Each mode preserves 240 standalone constructor
cases and 96 group cases, 35,044 logical tensor comparisons. The three preserved
datasets contain 720/288 cases and 105,132 tensor comparisons. Seven original
methods/functions and five original group-constructor statements execute
unchanged over inert allocation endpoints, without importing Torch. This covers
rows 1/7/35/256/2083, capacities through 1,048,576, both MoE dtypes/defaults and
standalone world-dependent shapes. The actual C17 owner and shared allocator
exercise 109 create/78 close faults and 340 group-create/225 group-close faults
per configuration, HOST zero checks, loan aliases, creator/device restrictions,
budget-before-backend refusal and checked retry. GPU tensors remain synthetic
addresses and have no CPU numerical payload.

Preparations retain actual build exit 2 for a missing parser link, Clang's unused
fixture wait counter and a misleading fixture indentation. Their frozen sources
and available passing preliminary controls remain historical; only the final
unchanged source campaign is qualified.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/original-buffers-host-qualified.json).

The group is not yet selected by a collective model graph or the bench. Current
bench executors still use the preceding graph arenas. Original shared GDN round
scratch, physical state banks, five-slot state construction, collective PLE/
pending/commit ownership, prefix/request/output/cache policy and original warmup
must use these resources in the complete graph before fresh SDK/model and
matched uninstrumented PP/TG acceptance. Constructor metadata proves neither
physical memory fit nor whole-model algorithm/performance parity.
