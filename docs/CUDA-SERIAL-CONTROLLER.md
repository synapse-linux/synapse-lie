<!-- SPDX-License-Identifier: MIT -->
# Dedicated serial reactive controller — source WIP

Shared C17 source now owns the original serial State/buffers/twin and numerical
binding from 543e6140/27a6787c. It supplies actual staging, resource admission,
bounded numerical progress and consumer lifetimes. Full serial request/prefill/
kept-state/sampling/grammar adoption, original graphs/warmup/startup and client
selection remain. All new and inherited additions remain uncompiled/unrun;
source alone proves neither whole-engine1:1 nor GPU/performance parity.

## Original reference and shared core

The selected world1 affine4 MLX text reference is the complete independently
retained TensorFold v0.6.1 path at 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
with recipe patch 4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. Original capsule
bytes and CUDA numerical bodies are unchanged. Original Apache-2.0 license,
older MIT notices and third-party notices remain authoritative; first-party
controller source is MIT. No model payload, SDK initialization or GPU run
occurs in this increment.

The subsequent unqualified graph source increment adds actual cache/capture/
replay/destruction and main serial dispatch, with exact original keys/buckets.
Full serial MTP/request/startup/client adoption remains; SDK queue-scope
differences are explicit. [Current graph source](CUDA-SERIAL-GRAPHS.md).

`lie_cuda_qwen_serial` is a public C17 primitive owner independent of HTTP and
client transport. It owns original dedicated resources, private shared compute
context, admitted controls, immutable original IDs, n-gram keys and four pinned
status bytes. The actual borrowed model/catalogue/direct queue/PLE pipeline/
completion must outlive checked close. Weight store, allocator and pipeline
are pinned. It creates no model-wide I/O queue, inference thread, compute queue,
completion event or bridge. Numerical preparation reuses the same existing
device/HC qualification helpers; a twin borrows its parent's qualifications.

The private working context retains its earlier collective type name because
both original Python Engine and MultiDecoder use forward.compute. Serial
construction never calls collective_create/begin/policy or constructs pending-
tree Scratch. Reordering those private common definitions follows the complete
reference path and baseline acceptance; the shared core owns lifecycle now.

## ABI1 admission, family and failed construction

Options specify capacity/depth0..15/prefill rows/KV0,4,8 and exact prefetch0/1.
The existing resource options' budgets now bound the entire controller family:
resources, control allocation, maximum original prefill/preparation temporary
peak, pinned status and owned metadata. Weight payload, borrowed model-wide
pipeline/bridge and native allocator/SDK/OS overhead are excluded. Counters are
reservations rather than actual physical fit or partial allocator segment use.

Primary and twin plans distinguish independent full State from shared buf/pbuf.
A twin has no mbuf; model MTP caches still follow its actual model. Additional
controller reservations are charged before child State requests; State charges
its exact own share. Partial creation, live cancelled I/O, failed drain/free/
unpin/close retain the owner and remaining reservations. Parent close refuses
surviving twins. Controller metadata/configuration and weights stay retained
across resource-close retries; extra child reservation is removed only after
checked child resource/allocator/weight cleanup. No new family work is admitted
while a child is failed or closing. Outputs refuse owned/borrowed storage aliases.

## Original stage and reactive progress

Window admission validates IDs, buffer/state bounds, completion eligibility,
family scratch and current/optional-future PLE room before taking a new loan.
accepted0 retains no new window/resource loan. Accepted IDs are copied to finite
owner storage, preserving original ple_last IDs even if MTP reuses pbuf.ids_host.

For a nonfinal prompt piece, exact raw history after all current prompt IDs
produces the next piece's n-gram keys. Future prefetch precedes current stage/
gather, as decode.prefill_chunk/read_ahead do in the original. Stage queries
the existing original Buffers.staged event before any shared pinned reuse.
It then copies/enqueues IDs before current PLE gather, observes the actual
model-wide future, fills words/scales/biases pinned triplets before their three
original H2D copies, releases the read consumer and records the same staged
event. No substituting MultiDecoder's different read-ahead/ID-copy order.

One owner step queries stage, observes I/O, embeds, submits one complete model
layer or finishes the original mixer/head. Numerical work remains on the same
queue with no per-layer HOST completion. STAGE/NotReady requires a shared
reactor polling deadline of 1ms; no extra owner timer/thread is created. PLE
waits use the existing shared pipeline wake. Timer readiness is never GPU
completion. There is no busy wait, process waiter or blocking read/join of I/O.

## Queued output and original HOST frontiers

OUTPUT is an explicitly queued DEVICE loan, not completed logits/State/model
evidence. It includes exact stream, guard, rows and absolute base position.
Mask/capture/sampler consumers enqueue on that same queue. With logits=True,
diagnostic readback is queued before the original sampler's HOST frontier;
the controller does not arm a separate forward event. Output retirement checks
the original bridge identity, latest later generation and actual completed
event. It can observe another original consumer's READY point without retiring
that consumer's bridge; already retired IDLE points only match that generation.
Final masks/capture/sampler loans must all retire before commit/buffer reuse.

An intermediate logits=False prompt has no original sampling HOST frontier.
The caller first queues all DEVICE clones/MTP consumers on the same queue,
then releases output eligibility by queue order. Actual State/scratch/tensors
remain held through final checked completion/drain. No new between-chunk or
between-commit/next-forward HOST event is inserted. A persistent uniform session
guard preserves earlier asynchronous faults across pieces; source guards are
not erased by the next embed. Explicit HOST qualification of a no-logits output
first queues its diagnostic while IDLE, then requires a fresh later bridge point.

Original accepted-prefix commit requires retired output users and idle original
sampling/capture completion. It preserves short replay/full-window skip, bank
flip, one original all-layer convolution shift, PLE history/tail and position.
Reset zeros original conv/rec/PLE tail/history/positions, leaves KV storage
unchanged and remains ordered before following compute. Finishing queues final
guard readback, after which the caller uses the existing original end-of-
generation HOST frontier. Actual final commit/readback completion permits
resource retirement. The controller never retires an external sampler's bridge.

Abort/close are shutdown paths: external sampler/mask/capture users first abort
and retire, own PLE gather is cancelled/observed/released, and only this borrowed
queue is drained. Another twin's scratch or externally ARMED/READY bridge
refuses teardown. GPU errors/pending I/O preserve handles for checked retry;
neither metadata counters nor wake/timer alone authorize freeing consumers.

## Prepared controls and remaining acceptance

Config-only metadata controls cover 54 combinations of depth, KV format, prompt
row bound and model MTP presence, original full-capacity State, twin accounting,
finite complete-envelope refusals and unchanged outputs. They have not been
compiled/run. Existing collective HOST fixtures explicitly refuse every newly
referenced serial arithmetic endpoint; they fabricate no successful serial
forward. These are not actual controller lifetime/fault/SDK/model qualification.

Complete serial prefill/kept-state/request/sampling/grammar adoption, original
graph capture/replay/warmup/startup and real core/client selection. Then one
grouped coherent build with focused actual controller lifetime/order/cancel/
alias/partial-failure controls, CTest and ASan/UBSan; installed original SDK/
tokenizer/LSE artifacts under fresh global admission and original lease;
original-weight full State/logit/token/grammar/failure parity; and matched
repeated original/native performance. Terminal Bench remains last. The separate
vision fork and tensor parallelism are outside this selected text block.

[Source-only checkpoint receipt](benchmarks/2026-10-07/serial-controller-source/verification.json).
