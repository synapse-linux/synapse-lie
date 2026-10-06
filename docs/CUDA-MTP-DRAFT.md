<!-- SPDX-License-Identifier: MIT -->
# Original collective draft loop bound to the C17 numerical owner

Prepared owners now connect candidate production and automatic HOST sampling
before the existing completion. [Current packet integration](CUDA-DRAFT-PACKET.md)
has focused HOST qualification; CUDA arithmetic and main speculative acceptance
remain open. The following records the earlier staging-only checkpoint.

The additive collective draft API connects `lie_draft` to original main
residuals, staging/tables, full MTP and independent cache-position fills in
the model core. HOST qualification uses inert numerical endpoints. Bench
requests remain AR; GPU candidate production and speculative acceptance
remain unfinished. No fresh CUDA SDK/model/performance qualification follows.

## Original operands and selection

At TensorFold17c73e18, `gdn_multi.keep` returns absolute kept **row indices**.
`MultiDecoder.round` passes those lists to `_draft_all`, which passes them as
`keep` into `mtp_stage`. This binding preserves that literal choice, deriving
indices from retired main segments/kept counts and using their corresponding
`STREAMS` slices. It does not substitute verified token IDs for those operands.

Only live, nonwaiting admitted slots with kept rows from the last retired main
decode round can begin, once per round. `remaining_outputs` is original
`count - len(out)` before publishing the round's new outputs. The controller
preserves room/depth zero, copied continuations, confidence stopping, filtered
logit/residual indices and absolute positions. Copy-index production and the
separate single-engine prompt-join draft branch are still open.

## Reactive progress and ownership

STAGE/DEVICE/PICKS append phase values without changing old values/layouts.
Begin owns bounded metadata, queues stale-draft trims and initializes the
private guard once. Working MTP frontiers remain separate from accepted HOST
frontiers. Stage queries the original staging event before rewriting HOST
IDs/LAST, then copies residual slices, packs independent head tables, submits
full MTP/reduced last-row projection and queues new MTP position fills. Later
stages read preceding head `STREAMS`, on the same CUDA queue.

The existing completion object retires the checked guard frontier. NotReady
adds no repeated compute/upload or HOST overwrite. Tables retire before HOST
lengths/draft counts publish. Main positions, PLE history, pending GDN rows and
round count do not advance. No extra worker, completion object, queue or
explicit drain is added. Partial failures poison and retain loans through close.

PICKS loans completed contiguous BF16 DEVICE logits and original row selectors.
Physical token/confidence picks select the next stage or complete unverified
proposals. Invalid picks preserve the ready cohort. Loans expire at next
begin/reset/room/close; consumers must retire first. Reset clears draft counts
and invalidates proposals. Plans account for controller/kept scratch; the client
header consumer recompiles. No CPU model forward or full-row HOST fallback exists.

## Evidence and remaining boundaries

Four focused final-source CTests pass Debug and ASan/UBSan/LeakSanitizer:
existing AR owner, MTP forward, prompt absorption and new draft binding.
Sixteen BF16/KV8 traces cover cohort shrinking, copy/confidence branches,
room/depth zero, copied metadata and a synthetic 128K position. Actual staged
IDs/LAST, D2D sources, table positions, F32 draft descriptors, publication/waits
and eleven failure retirements pass. Unchanged `gdn_multi.keep`/`_draft_all`
AST methods match all sixteen traces. Candidate picks are explicit fixtures;
GPU arithmetic, long-context model inference and sampling are not tested here.
[Source, artifacts, actual exits and limits](benchmarks/2026-10-06/draft-binding/verification.json).

Initial build exit2 is a fixture indentation warning. Three CTest exits8 expose
fixture expectations/counters: multi attention owns its input projection;
MoE counters accumulated across independent owners; RMS counters were not reset
between fault fixtures. Failed sources/artifacts/exits remain. Initial GDB
diagnostic exits1 on startup/ptrace refusal; its isolated retry exits0 after
observing SIGABRT and is diagnostic evidence only.

GPU top-k/first-max/logsumexp production must join the original single-packet
readback frontier. Current binding exposes completed DEVICE logits and does
not qualify that timing cost. Speculative prefix acceptance, constructor warm/
partial cuts/kept snapshots, prefix restore/resume-tail and pending pressure
remain. A fresh complete SDK build and integrated State/logit/token/fault
checks precede matched repeated performance. Historical GPU evidence retains
its original source identity.
