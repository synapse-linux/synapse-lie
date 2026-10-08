<!-- SPDX-License-Identifier: MIT -->
# MoE router warp geometry and staging source

Following `4b2b95a6`, manual source inspection found all four native router
warps distributed across N, including BM64/128. The pinned original compiler's
MMAv2 balancing rule instead selects WM2/WN2 for these shapes. Native source
now retains that grid and the original stages4/3 requests. The numerical BF16
`mma.sync.m16n8k16` chain and each output's increasing K order stay.

This is source conversion, uncompiled and unrun. All configuration, builds,
preparation and tests remain postponed by the owner's explicit instruction.
No SDK, GPU, model or remote execution occurred. Text-only official compiler
source retrieval is recorded separately; no historical qualification is extended.

## Selected source mapping

The frozen original `cuda/moe.py` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788` supplies BM/BN/BK and four warps.
The independently fetched official Triton compiler source at
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad` supplies these inferred MMAv2 rules:

- SM121 selects MMAv2; its warp heuristic balances 16x8 repetitions, breaking
  ties toward M. The linear layout makes N the fastest varying warp dimension.
- Direct dot operand loads have latency `num_stages-1`. Higher-stage consumers
  occupy earlier clusters. The ordinary MMAv2 path allocates the corresponding
  cyclic shared-buffer distance; the extra WGMMA buffer does not apply.
- Each operand load becomes its own async copy/commit, followed by a local
  register load at its first use. Expansion may issue speculative copies;
  a final wait drains them, and a subsequent compiler pass optimizes waits.

These rules explain the native source choices below. The actual original
router TTGIR/PTX and NVIDIA wheel transforms have not been qualified for this
increment; source inference is not evidence of identical generated code.

| Rows | BM/BN/BK | WM/WN | Requested stages | Shared buffers | Shared bytes | Native pending-group wait |
| --- | --- | --- | --- | --- | --- | --- |
| 1–16 | 16/32/256 | 1/4 | 4 | 3 | 73728 | 4 |
| 17–32 | 32/64/64 | 1/4 | 3 | 2 | 24576 | 2 |
| 33–64 | 64/64/64 | 2/2 | 3 | 2 | 32768 | 2 |
| 65+ | 128/64/64 | 2/2 | 3 | 2 | 49152 | 2 |

Each native K tile submits separate A and B commit groups. The prologue primes
all shared buffers; the wait leaves at most two groups per newer tile pending,
then a CTA barrier publishes the completed oldest tile. Its complete A/B
fragments are loaded before the ordered MMA chain. A second CTA barrier prevents
a faster warp from overwriting shared operands still used by another warp;
the retired slot receives the future tile. Masked tail copies zero-fill and
retain the group count. A final wait0 drains all outstanding copies.
There are still two CTA barriers per K tile and no new HOST worker, allocation,
stream synchronization or completion event. Nonselected K tails keep the
previous native bounds guard; the selected D2560 divides every BK.

## Shared setup and ABI

The BM16 case needs 73728 dynamic shared bytes, exceeding the default 48 KiB.
The isolated CUDA wrapper requests the shared-memory opt-in through the existing
bounded C17 `lie_kernel_setup` core. Its checked callback executes the SDK setter;
matching borrowed-registry calls skip it. Other tiles fit within48KiB and do not
use an opt-in entry. Guarded and unguarded BM16 kernels use distinct symbols,
adding at most two keys to the existing 128-entry parent registry.

`lie_cuda_moe_args` appends an optional opaque `kernel_setup` loan. Actual shared
serial/collective forward and graph builders propagate the already pinned
memory-parent registry; buffer rebinding copies the whole argument. NULL direct
callers configure per call. The loan adds no owner and is never closed by MoE.
Creator/context/module lifetime, checked failure and retained partial enqueue
follow [the shared setup contract](KERNEL-SETUP.md).

ABI version 1 remains size-checked, but this argument and containing structures
grow: every consumer needs a coherent rebuild. Old binary objects are
incompatible. HTTP, persisted State, reactive queue/completion ownership and
model pair-output/deferred HC policy are unchanged. Setup failure returns before
this router launch; earlier model work can still be queued and must be drained.

## Remaining acceptance

Actual original shared swizzle/vectorization, local-load/ldmatrix lowering,
post-expansion wait optimization, register allocation/spills and instruction
schedule remain to be compared against generated artifacts. The native shared
layout remains row-major with scalar32-bit fragment pairs. Complete generated
pipeline correspondence therefore remains open despite the corrected source
geometry and prefetch distance.

One deferred grouped campaign must cover extended ABI and creator/module
lifetimes, opt-in failure, small/tail shapes and guard behavior, CUDA race/memory
checks, original-model intermediates/tokens and repeated matched cold/warm and
long-context PP/TG. No speedup or whole-engine 1:1 parity is claimed.

[Pinned source and licenses](../third_party/triton-f797708c-pipeline/README.md),
[current derivation audit](../third_party/tensorfold-moe-source-audit.json),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
