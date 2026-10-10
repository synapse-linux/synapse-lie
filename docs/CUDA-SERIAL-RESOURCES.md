<!-- SPDX-License-Identifier: MIT -->
# Original serial Engine resources and GDN binding — source WIP

The dedicated serial branch now has C17 source for original Engine storage,
independent State and twin ownership, plus actual serial GDN chain/replay
bindings. It is uncompiled/unrun and does not yet implement the entire serial
forward/request/graph path. A one-member MultiDecoder is not substituted for
the serial reference. Historical GPU results do not qualify these additions.

The subsequent private numerical increment binds common forward.compute,
serial main attention and accepted-prefix commit to these actual resources.
It remains uncompiled/unrun and still lacks its dedicated reactive controller
and client adoption. [Current numerical source scope](CUDA-SERIAL-FORWARD.md).

## Original reference and preserved geometry

The independently retained TensorFold v0.6.1 source pin is
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, with the complete frozen recipe
patch. The engine is Apache-2.0 with retained older MIT notices and recipe MIT;
its original LICENSE/NOTICE/LICENSES remain authoritative. This increment
changes no original capsule or CUDA numerical kernel body.

`decode.py:Engine.__init__`, `Engine.twin`, `state.py:State.__init__`,
`forward.py:gdn_block/commit` and `gdn.py:chain/replay` define the selected
world1 MLX path. The serial startup differs from MultiDecoder:

| Resource | Dedicated serial source |
| --- | --- |
| buf | max(8,depth+1) rows, original moe_prefill=True |
| mbuf | Same row bound when weights contain MTP, original default moe_prefill=False |
| pbuf | Configured prefill rows, without converged decode-row extension |
| State caches | Full initial admitted capacity, including model MTP caches |
| State replay operands | Separate K/V/G/beta for every linear layer at the serial row bound |
| MultiDecoder Scratch | Absent |
| twin | Shares exact buf/pbuf and weights; new full State; no mbuf or inherited graph |

`lie_cuda_qwen_slots_state_plan/create` are additive independent-State APIs.
They reuse the original State tensor/cache constructors, without allocating
Buffers or shared pending-tree Scratch. Existing MultiDecoder construction
still starts States at min(256,capacity); its public ABIs are unchanged.

## Shared C17 ownership and finite admission

`lie_cuda_qwen_serial_resources_plan/create` admit complete original buf/mbuf/
pbuf then State before any backend resource request. All device allocations
and initialization use the existing model allocator and ordered compute queue.
No inference worker, extra compute queue or completion bridge is created.
Existing original buffer staging events remain with their buffer owner.

The primary pins its actual weight store and shared allocator. Each twin owns
an independent State, holds the parent's main/prompt buffers and retains its
parent through checked close. Model MTP caches still exist in a twin State
when its weights have MTP; absence of mbuf does not change those weights.
Parent close refuses surviving twins. Exactly one parent/twin can borrow
mutable shared scratch at a time, with a checked monotonically increasing
generation; stale/repeated tickets refuse.

The ticket is HOST ownership metadata, not GPU completion proof. The inference
controller must retire actual consumers on the same queue before resource
retirement or close. Partial creation retains a poisoned handle. An unfinished
twin prevents new family scratch loans until cleanup; failed drain/free/unpin
retains the remaining resources and reservation. State loan metadata is cleared
when State close succeeds, including later close retries.

Plans include exact owner/child metadata and requested buffer/State allocations,
excluding weights and native allocator/runtime overhead. Twin admission checks
the parent's aggregate device/pinned/metadata budgets before allocation. Full
reservations stay charged across partial failure until checked twin close.
Snapshots distinguish own versus family reserved bytes; they do not report
physical fit or infer actual partial allocator use.

## Actual original serial GDN primitives

`lie_cuda_gdn_serial_layout/validate/enqueue` retain the existing original
chain/replay kernels, launch geometry, saved operands and arithmetic. Their
serial descriptors have no CONV_OUT; replay also has no projection or CONV_IN.
Unlike the older candidate-tail convenience operation, neither serial call
submits a convolution-tail kernel. Original forward.commit owns the later
accepted-prefix window shift. Guard and operand checks precede submission.
New serial size outputs remain unchanged on refusal.

`lie_cuda_qwen_serial_resources_gdn_chain` binds actual per-layer main-model
projection, original parameter slices, current recurrent bank, alternate bank,
conv window, saved State operands and original gout/gxs scratch. It requires
the current shared-resource ticket and prepared same-device launch.
`gdn_replay` binds the exact saved accepted prefix; a fully accepted window
skips replay as in the original. No per-call allocation, worker or host wait.
Primitive failure poisons the owner while retaining its live resource ticket.

These primitives do not flip cur, shift convolution/PLE windows, commit token
history/position, project remaining layers, sample or capture CUDA graphs.
The complete dedicated serial controller still must perform that original
sequence. Snapshot chain/replay counters count successful submissions only;
they are not completed arithmetic or performance measurements.

## Prepared controls and remaining acceptance

Prepared CPU-only lifetime controls exercise distinct parent/twin State loans,
shared buffer identity, exclusive scratch, generations, owner/device refusal,
aggregate budgets and every observed construction/close endpoint failure.
The existing GDN control source now also checks serial chain/replay submission
order without a tail, zero-row replay and disjoint/immutable output admission.
Inert DEVICE endpoints allocate no DEVICE payload and perform no model math.
These controls have not been compiled or executed.

Complete dedicated serial forward/attention/MoE/head and accepted-prefix commit,
serial prefill/kept-state/request integration, graph capture/replay/warmup and
remaining constructor settings before one grouped coherent build and focused
CTest/ASan/UBSan campaign. Installed original SDK/tokenizer/LSE artifacts and
actual original-weight State/logit/token/grammar/failure parity then require
fresh coordinated admission and original lease. Matched repeated performance
follows algorithm acceptance; Terminal Bench remains last. The selected text
path does not qualify the separate vision fork or tensor parallelism.

[Source-only checkpoint receipt](benchmarks/2026-10-07/serial-resources-source/verification.json).
