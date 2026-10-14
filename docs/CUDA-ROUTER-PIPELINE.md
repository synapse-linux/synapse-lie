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

## Swizzle and matrix-load source conversion — 2026-10-08

Following `cb011295`, the native router now translates the pinned compiler's
direct BF16 dot operand layout instead of row-major shared storage and scalar
32-bit pairs. This is another uncompiled source change; tests remain postponed.
Five additional official source files are retained verbatim with MIT provenance.
No compiler, SDK or numerical artifact was prepared or executed.

The selected D2560/NE513 router now also retains the original compile-time D
and NE parameters, including the shared expert. Other admitted dimensions or
expert counts retain the existing generic fallback. Public argument layouts,
geometry and numerical policy are unchanged by this specialization.

The [pinned layout constructor](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td)
uses kWidth2 for direct BF16 operands. For K-contiguous BK64/256, its formulas
give vec8/perPhase1/maxPhase8. Native A and physical `[N,K]` B store each
16-byte copy at `row*BK + (col XOR ((row%8)*8))`. This permutes complete
eight-value sectors, preserving their internal order, allocation size and
alignment. The same transform supplies all subsequent matrix-load addresses.

Both operands now use `ldmatrix.sync.aligned.m8n8.x4.shared.b16`. A loads
one M16/K16 tile; B loads an N8/K32 tile and splits its four returned words
between two consecutive K16 steps. Their per-lane address and register mapping
is explicit in source:

| Operand | Address row before swizzle | Address column before swizzle | Returned matrix sectors |
| --- | --- | --- | --- |
| A | `16*(m*WM+warp_m) + lane%16` | `16*kk + (lane/16)*8` | M0/K0, M8/K0, M0/K8, M8/K8 |
| B | `8*(nt*WN+warp_n) + lane%8` | `16*kk + (lane/8)*8`, kk increases by2 | N0/K0, N0/K8, N0/K16, N0/K24 |

The complete register tile remains materialized before the dot. Operand loads
now visit the outer tile before K, matching the compiler operand register order.
The MMA loop still visits K, M, N in that order and uses the same four A/two B
words per instruction. BM/BN/BK, warp grids, stages, shared-buffer counts/bytes,
copy/commit groups, waits, publishing/reuse barriers, final drain, guard and
global output bounds stay. No allocation, HOST worker, stream, event, device
wait, ABI, HTTP or persisted State change is introduced. Actual shared model
callers use the existing router dispatch and memory-parent setup loan.

This mapping was initially inferred from pinned compiler source and PTX operand
structure. A subsequent [read-only original compiler-cache inspection](benchmarks/2026-10-09/router-original-ttgir-ptx-readonly.json)
confirms the four BM/BN/BK shapes, MMAv2 warp grids, vec8/perPhase1/maxPhase8
shared swizzle, x4 matrix-load instruction, pending-group waits and shared-byte
declarations in cached SM121 original TTGIR/PTX. The cache's original `moe.py`
hash matches the retained reference exactly. This replaces the uncertainty
about **original generated** geometry for these specializations; current native
compiled register/address/barrier schedule, numerical equality and performance
remain unaccepted. The previous row-major/scalar mapping and historical results
are not relabeled as qualification of this source.
[Current derivation](../third_party/tensorfold-router-ldmatrix-source-audit.json),
[source checkpoint](benchmarks/2026-10-08/router-ldmatrix-source/checkpoint.json).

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

These rules explain the native source choices below. The subsequent cached
original TTGIR/PTX confirms the listed geometry and instruction families for
the installed SM121 compiler; it does not establish native generated-code
identity or whole-model acceptance.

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
bounded C17 `lie_kernel_setup` core. The common `src/cuda_kernel_setup.c`
binding executes the SDK setter; matching borrowed-registry calls skip it.
Other tiles fit within48KiB and do not
use an opt-in entry. Guarded and unguarded BM16 kernels use distinct symbols.
Selected D2560/NE513 and generic variants therefore add at most four keys to
the existing 128-entry parent registry. Together with the previously audited
72 QMM identities, the QMM/router envelope is 76 entries. The subsequent
grouped-prefill setup adds three identities and grouped decode retains two
launch-capacity query keys, making the combined envelope 81 of 128 entries.
A selected router uses only its selected pair; no registry
owner or capacity is added.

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

Original cached shared swizzle, MMAv2 warp mapping, x4 matrix-load type,
wait-group constants and shared-byte declarations have now been read directly.
Native shared storage uses the corresponding source swizzle and matrix loads.
Exact original/native shared addresses, register packing, post-expansion wait
optimization, register allocation/spills and instruction schedule remain to be
compared with **current native generated** output. Complete pipeline, numerical
and throughput acceptance remain open.

One deferred grouped campaign must cover extended ABI and creator/module
lifetimes, opt-in failure, small/tail shapes and guard behavior, CUDA race/memory
checks, original-model intermediates/tokens and repeated matched cold/warm and
long-context PP/TG. No speedup or whole-engine 1:1 parity is claimed.

[Pinned source and licenses](../third_party/triton-f797708c-pipeline/README.md),
[earlier routing/staging derivation](../third_party/tensorfold-moe-source-audit.json),
[current operand derivation](../third_party/tensorfold-router-ldmatrix-source-audit.json),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
