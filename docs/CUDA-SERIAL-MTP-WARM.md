<!-- SPDX-License-Identifier: MIT -->
# Serial MTP and graph warm — source WIP

The shared C17 serial owner now supplies original MTP stage/compute/graph
dispatch, cache-position/drafted bookkeeping and consumer lifetime APIs. It also
owns the original both-parity/all-window main graph warm, followed by MTP graph
warm. Complete serial prefill/kept-state/request/sampling/grammar, synthetic
prompt warm/reset and real client/default selection remain. All new/inherited
serial source is uncompiled/unrun; no SDK/GPU/model/performance qualification.

The unchanged reference is independently retained TensorFold v0.6.1
17c73e189f5e6a5304cda7ea37f086f9c49b4788 and recipe patch
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, specifically original
`decode.py`, `mtp.py`, `graphs.py`, `forward.py` and `state.py`.
Vendor bytes and numerical CUDA bodies are unchanged and retain their own
licenses/notices. New controller source is MIT. Existing MTP weights/operators
are reused; separate vision/additional model MTP work remains with its owning fork.

## Shared primitive contracts and original order

`cuda_qwen_serial_mtp.h` adds typed ABI1 input/ticket/output/status contracts.
Main options/windows remain unchanged. Separate immutable MTP IDs preserve main
PLE history through pbuf.ids_host reuse. Primary planning reserves that storage;
twins have no MTP IDs/mbuf and refuse MTP. Finite warm metadata lives in the
owner. No new pinned status, queue, completion event or inference worker.

- FORWARD computes without position changes, as Engine.mtp_forward.
- PREFILL processes shifted prompt IDs with pbuf/logits=False, then advances MTP
  position before main commit.
- ABSORB queues rewind by prior mtp_drafted, clears it, computes kept rows, then
  advances length by their count.
- DRAFT appends one chained draft, advancing length and drafted count.

Stage queries the original staged event, queues IDs H2D, LAST H2D, optional
residual D2D and the same event record. Existing compute preserves embedding/
norm/fc_e/fc_h/add_streams, attention/HC/MoE/final mixer and original projection
selection. A missing draft head falls back to the main head. mbuf last_only/
logits uses the attached graph cache; prompt MTP remains eager as original.

Outputs are queued DEVICE loans; actual original sampler completion qualifies
logits/guards and remains externally owned. No-logits consumers can retire
eligibility by queue order while resources remain held until checked final
completion/drain. Main begin/commit/reset/finish refuse active MTP/warm users.
Fault/cancel/failed close retain source loans and storage for checked retry.

Original final prefill clones logits/last residual/kept tail before MTP and main
commit; first-token sampling comes later. `output_retire_cloned` therefore
releases original prefill eligibility only after ALL DEVICE copies/consumers
are queued on the exact stream. Copies remain caller-owned through the later
sampler. No intermediate HOST wait or completed-copy/numerical claim. Decode
retirement remains unchanged.

## Original Graphs.warm

`cuda_qwen_serial_warm.h` exposes begin/step/status. rows0 selects cache max;
model startup must pass depth+1 as FlashNext. Main rows1..rows run at parity0,
then parity1. Saved cur is restored BEFORE MTP rows1..rows, which use the main's
last full-window residuals. No accepted-prefix commit or main/MTP position change.

Staging stays outside capture. Shared reactor stage polling, I/O wakes and
existing missing-key completion drive bounded progress without busy waits or
per-layer HOST events. Intermediate warm views clear by queue order; the final
existing bridge/readback covers all compute before scratch retirement. Only own
warm points retire here. Capture count is the original before/after difference.

State remains dirty as original. This does not replace decode.warm: the synthetic
prompt min(prefill_rows+19,capacity), kept point max(1,len-1), full prefill/MTP/
cut/snapshot/greedy-first-sample, kept clear and reset still must follow. Torch
global-barrier/pool/capture-stream differences remain unqualified; see
[graph contracts](CUDA-SERIAL-GRAPHS.md).

## Remaining gates

No build/test/sanitizer/SDK/GPU/model-payload/performance activity here. Existing
prepared 54-shape serial metadata controls cover whole-owner reservation changes
when eventually compiled; they prove no MTP arithmetic or runtime lifetime.
Complete full serial request/startup/client source before one grouped build,
actual controller/MTP/graph/order/cancel/alias/partial-failure CTest and ASan/UBSan,
installed original SDK/tokenizer/LSE under fresh global admission, full original-
weight State/logit/token/grammar/failure parity and repeated matched performance.
Terminal Bench remains last.
[Source receipt](benchmarks/2026-10-07/serial-mtp-warm-source/verification.json).
