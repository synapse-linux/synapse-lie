<!-- SPDX-License-Identifier: MIT -->
# Original serial request prefix cache — source WIP

Shared C17 source now drives original FlashNextEngine `_resume`, `_start_from`,
`_remember`, template snapshot points and cache-backed prefill. Actual first
grammar/sampling/logprob/advance and decode/draft orchestration, full synthetic
startup warm and real client/default selection remain. All new/inherited serial
source and controls are uncompiled/unrun; no whole-path parity/performance claim.

## Reference and shared engine boundary

Independent frozen TensorFold v0.6.1 source
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, provides `cuda/engine.py`,
`tensorfold/cuda/markers.py`, `engine/prefill_plan.py` and original decode/State
operations. Vendor/numerical CUDA bodies remain unchanged with licenses/notices;
first-party control/contracts are MIT. No peer/DS4 code/artifact is imported.

`cuda_qwen_serial_cache.h` adds shared typed ABI1 ownership and progress APIs.
Cache is primary-State only, with original four accepted keys plus one inflight
key/snapshot. Its controller uses the existing prefill, queue, staging event,
PLE wakes and completion. No HTTP, MultiDecoder policy, new worker/queue/event
or per-piece HOST frontier. Default prefix reuse belongs to the future engine
constructor; creating with unavailable markers still preserves final-prefix
reuse. SSD remains separate optional/default-off.

## Original cache decisions and prefill selection

- Lookup chooses the longest exact physical-token prefix strictly shorter than
  the incoming prompt. Equal-length ties keep the first entry in insertion order.
- Before any State overwrite, no hit clears all keys; a hit retains only its
  shorter exact ancestors in prior order, followed by the hit. Extending branches
  are retired before prefill. Caller-held views/pins refuse admission first.
- Marker decisions preserve original PrefillPlan points and snapshot_points:
  second message opener plus the latest positive assistant/header point or
  second opener from their union; sort/unique and MIN_GAP256 filter. Assistant
  matches keep original per-header-column Boolean-mask operations.
- `_decode` stops additionally require cached+256<=point<entry_end; entry_end
  is max(1,prompt length-1). Explicit points, including explicit empty, preserve
  the original override. Otherwise original marker decisions supply the points.
- Cache-backed prefill uses MTP absorb when resident, same-State resume,
  keep_at=entry_end and all original keep callbacks. Each new prefix replaces
  duplicate keys, retains the last three others, then appends the new one.
- After the actual first-token consumers complete, original final `_remember`
  reorders the same final snapshot, including keep_at==resume on a one-token
  extension. It does not clone an extra snapshot or close that same object.

Raw reset/restore or prefix overwrite of a primary with live cache keys refuses
without cache branch invalidation. Raw decode still appends after the accepted
frontier. No-draft serial fallback and its lazy independent twin remain with
the future complete request wrapper; it must not clear this primary cache.

## Snapshot lifetimes and finite admission

Cache pins retained snapshots; prefill separately pins resume/final references.
An evicted resume stays retained until prefill releases it, matching Python's
live resume dictionary. Default markers generate at most two intermediate
points, with the original four-cache-plus-one-inflight peak. Arbitrary explicit
points can evict the live resume and require an additional retained snapshot;
its real kept owner remains charged and can refuse further family admission.
No extra recurrent/conv/KV payload copies are made to handle that reference.

Cache admission checks the original five-snapshot DEVICE/HOST peak against
actual family remaining budgets, but charges payload only through lazy kept
owners. Key storage is five full-capacity physical-ID arrays; marker IDs and a
full-capacity Boolean matcher have finite metadata reservations. The temporary
explicit point filter is separately charged through its entire copy/admission
peak and released after prefill copies it. No KV snapshot clone.

Final logits/residuals remain queued DEVICE clones owned by prefill. Real
grammar/sampler/capture borrowers complete on the same queue and later existing
completion; this controller never retires a foreign completion. DONE releases
numerical eligibility while clones remain held through initial draft readers.
Explicit release closes prefill, then any evicted resume; cache keys remain.

Shared kept-close admission checks pins/views/all family MTP sources before
dropping pins or latching cleanup, preserving consumer progress on refusal.
Fault abort first retires external consumers, then cancels/drains own work.
Partial construction/retirement failure retains exact keys/handles/reservations
and blocks new family work. Parent close refuses cache/prefill/kept handles.
Counters/key counts are HOST decisions, not qualified GPU residency, completed
prefill, physical fit, latency or throughput. Failed/closing phases are unusable.

## Original tokenizer marker artifact

`tools/tensorfold-v061/build-original-serial-markers.py` is a prepared build-only
helper. It calls frozen original TemplateTokens/message_markers/ChatTemplate,
checks original module bytes and pins, and binds marker IDs to unchanged small
tokenizer/config/template metadata and installed SDK versions. Missing tokenizer
or original caught template errors preserve original unavailable-marker fallback.
CUDA visibility is hidden and initialization is refused; no weights/inference.
The helper has not been run and actual marker/SDK identity is not qualified.

Installed original SDK/artifact extraction and actual client marker loading still
require their source-bound qualification under fresh coordination. This helper
does not replace the original tokenizer or run Python model forward inside C.

## Prepared controls and remaining gates

Prepared config-only controls cover18 depth/KV-metadata/MTP-model shapes,
five-snapshot admission and one-byte-below refusals. Literal key cases cover
strict extension, exact-length refusal, ancestors, branching/miss and first-tie
order. Marker cases cover second opener/latest assistant union, MIN_GAP,
unavailable markers and mask-budget refusal. They are uncompiled/unrun and do
not qualify cache lifetimes/residency, arithmetic, faults, SDK or performance.
KV4 remains metadata-only; selected real baseline is affine4/world1/BF16 text.

Finish actual first-token/grammar/logprob/draft/decode/request fallback,
synthetic warm and client/default selection. Then one grouped coherent build,
focused controller/cache lifetime/fault/order/alias/partial-close controls,
CTest/ASan/UBSan; installed original SDK/tokenizer/graph qualification; actual
original-weight full State/logit/token/grammar/failure parity and matched repeated
performance. Fresh global coordination/original leases precede remote work.
Terminal Bench remains last; C language alone guarantees no GPU speedup.

Source receipt: `benchmarks/2026-10-07/serial-cache-source/verification.json`.
Local exact commands/exits/source archive/commit receipts:
`evidence/serial-cache-dev-r1/`. Source metadata sealing is not a build/test.
