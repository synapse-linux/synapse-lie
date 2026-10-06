<!-- SPDX-License-Identifier: MIT -->
# Original pre-MoE and joined expert stages

The original converged forward prepares decode and prefill separately up to
each layer's expert input, appends decode rows after the prompt rows, runs the
grouped experts once, and defers each window's slice until its next HC or final
mixer. Running two independent full layers cannot reproduce that flow.

`cuda_pre_moe.h` exposes the four selected original numerical variants: cohort
linear-cycle decode, linear prefill, dynamic multi attention decode and dynamic
attention prefill. Existing full/deferred layer entries use the same preparation
before their unchanged expert/check sequence. Preparation consumes the prior
branch, runs HC/branch/HC, and stops before the new experts. It does not publish
pending output, check final layer status, commit state, allocate, wait, record
an event or create a worker. All original descriptor/table/weight/state loans
stay with the caller through the subsequent MoE and actual retirement. Full
layer geometry is validated before submission; this boundary does not remove
the existing conservative admitted MoE workspace. DeltaNet may fold preceding
accepted replay into retained recurrent state, without publishing a new accepted
prefix. A partial in-place fold cannot be rolled back or replayed after failure;
the caller must retain the existing poison/drain behavior.

The linear-cycle layer now accepts the actual GDN cohort rather than requiring
one sequence. HC stream count remains a separate model dimension. One input
projection, original front/tree/back, output projection, HC and expert pipeline
cover the contiguous cohort rows. Validation checks every sequence's retained
convolution/recurrent allocation and the complete HOST loan arrays, including
the consumed incoming branch. The previous C1 device validation body is
unchanged; an additional observation kernel checks peer states for cohorts
larger than one. This new CUDA observation has not yet been SDK/model qualified.

`lie_cuda_moe_mixed` receives an admitted grouped BF16 expert descriptor for
`Rp + Rd`, where its input already holds the prompt prefix. It submits one
guarded exact-byte copy of the decode input into the tail, then one existing
router/select/group/gate-up/down pipeline. Grouping uses the original 64-row
prefill tile even for the included decode rows. There is no combination or HC
writeback in this stage. Its pending views are:

| Consumer | Y rows | Weight rows | Injection/residual/PSS |
| --- | --- | --- | --- |
| Prefill | `[0, Rp)` | `[0, Rp)` | Original prefill window |
| Decode | `[Rp, Rp + Rd)` | `[Rp, Rp + Rd)` | Original decode window |

Y remains BF16 and weights F32. Both consumers borrow the joined plan's fault
word. HOST output remains unchanged on refusal or partial submission failure.
Metadata, windows, joined workspace, guard and HOST output must be disjoint.
The caller supplies the common validation guard and proves both preparations
ready; it retains all resources until both pending consumers and the actual
device frontier retire. Success is submission, not completion or acceptance.

Guarded copy is now a model-independent C17 contract and separate CUDA library.
The existing Qwen entry points remain available; their copy kernel body is
unchanged. The new copy API requires an immutable guard and retains exact-copy
and partial-overlap rules. It creates no numerical allocation or queue.

GCC Debug, Clang Release and GCC ASan/UBSan/LSan each pass all 24 selected CTests,
72 executions with leak detection enabled. Each mode preserves 20 comparisons
with unchanged original `compute_mixed`, `_pre_moe`, `moe_block`, `moe` and
`select` bodies: 60 records. Tensor/backend endpoints are inert metadata
fixtures, not CPU model arithmetic. Native callbacks exercise the real C17
joined pipeline and all six partial-failure boundaries in 20 row geometries,
including 2048 prompt plus 35 decode rows. Cohort controls cover three contexts,
two layers, reordered preceding folds, partial acceptance and all retained
state/HOST loan aliases. Existing original capacity/cache/admission controls
also pass. The runner verifies the actual CTest selection count.

The preliminary campaign did not select the renamed cohort test; it is retained
as unqualified preparation. Two later test failures retain their exact source:
the first expected three saved rows instead of the full preceding six-row
window, and the second attempted to seal an already poisoned cycle. Final
controls preserve the real pending window and existing poison/drain behavior.
[Source-bound HOST receipt](benchmarks/2026-10-06/read-ahead/mixed-moe-host-qualified.json).

Existing bench full layers select the shared preparation, but the joined stage
is not yet selected by a collective model graph. The current client still
advances independent executors. Shared original buffers/banks, five-slot
startup, collective graph/PLE/commit ownership, cache/prefix/request policy,
output clipping and synthetic/MTP warmup remain open. No new CUDA SDK, real
model, physical memory-fit or PP/TG qualification is claimed. Those gates must
use the final complete algorithm and fresh coordinated GPU admission.
