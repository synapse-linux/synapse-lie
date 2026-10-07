<!-- SPDX-License-Identifier: MIT -->
# Original draft packet flow in the shared C17 core

The initial chain now has a DISTINCT additive world1 Engine.sample_draft
producer/consumer: LSE first, greedy max OR unsorted top-k, positive top_k0
full vocabulary, and original3/2*k+1 serial packets. Existing collective
_picks described below keeps its original order/width. Initial prompt/controller
adoption, confidence0 mapped sample and GPU acceptance remain open.
[Current initial producer](CUDA-INITIAL-PACKET.md).

`cuda_draft_packet.h` ABI1 composes the original TensorFold `_picks` sequence
over model-independent CUDA loans. `lie_cuda_qwen_collective_draft_prepare`
admits its configured sampling and the original default head map into the
actual collective owner. Subsequent draft steps produce and consume packets
automatically; clients supply no numerical picker. The existing unprepared
DEVICE-logit API remains for metadata fixtures. Bench requests still select AR.

## Original tensor and sampling sequence

The source reference is TensorFold v0.6.1 at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. Original `_draft_all` filters head
logit rows when copied continuations remove peers. The producer preserves that
separate BF16 materialization when selected rows differ from source rows,
then converts the selected contiguous cohort to F32. Cohort size determines
the original top-k and reduction geometry, rather than retaining removed rows.

Each cohort uses original maximum positive-temperature `top_k + 8`, or 1,
clipped to vocabulary. Independent single/multiblock top-k precedes the
ten original maximum/first-column and logsumexp stages. Separate I64-to-F32
conversions retain the original index and maximum-column representation.
Concatenation produces F32 `[rows, 2*k+3]`:
values, float indices, maximum, float first column, raw logsumexp.
The producer uses selected elementwise copy/cast kernels; their native launch
geometry and installed PyTorch vendor equivalence remain GPU acceptance work.
The original numerical top-k/reduction source and notices remain separate.

Exactly one D2H copies that packet plus a separately declared four-byte LIE
fault suffix. It replaces the previous four-byte guard-only draft readback.
The suffix is an additional LIE observation, not an original numeric column.
Nonzero guards suppress numerical payload access; the status kernel still
writes the suffix and CUB may operate on its private scratch. Copy-only cohorts
skip candidate production, retaining their existing checked completion.

After the enclosing completion retires, the C17 HOST consumer checks the
suffix and every float index before integer conversion, maps columns to physical
IDs and preserves original keyed sampling/min-p and temperature-1 confidence.
Only then may checked MTP frontiers and the next draft stage publish. Proposals
remain unverified; main State/output acceptance is a separate operation.

## Resources and reactive progress

Admission captures actual SM/thread/register/block attributes and prepares
CUB plans for every cohort size. It owns a shared-pool arena, scan temporary,
pinned small-packet destination, candidate-column metadata and sampler storage.
The immutable generic ID map is borrowed; the collective owns its default map.
Collective preparation copies per-physical-slot settings and accounts added
DEVICE, pinned and metadata bytes against remaining budgets. It currently
occurs once per owner; changing request sampling settings remains future work.

Submit performs no allocation, SDK storage query, worker/event creation,
explicit synchronization or accepted State publication. Selected HOST row,
slot and absolute-position metadata is copied before return. The packet owner
uses the existing queue and enclosing completion; NotReady leaves every loan
and table in flight without resubmission or premature HOST sampling.
Checked close follows the enclosing successful drain even after partial error.
Standalone callers must establish that same retirement before sample/close.
No HTTP, Python/Torch production runtime or CPU neural forward is introduced.

## Source-bound HOST qualification

Eight focused Debug and ASan/UBSan/LeakSanitizer CTests pass. Ten BF16/KV8
controls cover greedy/stochastic mixed cohorts, changing widths, copied peers
and automatic chain progression. Thirty candidate cohorts match unchanged
original `_picks`: 38 physical tokens and 38 confidence representations agree,
with maximum observed difference 0 ULP on the recorded local NumPy version.
Two cohorts materialize filtered BF16 rows. Tensor endpoints only return
explicit candidate fixtures; no selection/reduction/neural CPU math is run.

Twelve submission/SDK/status/column/completion failure controls retain loans
and leave accepted frontiers unchanged. Thirty observed constructor-call and
allocation failures, six budget refusals and small/multiblock owner lifetime
controls pass. Invalid cohort order/extents/aliases submit nothing; sampler
refusals preserve output. Initial compiler exit2 and two CTest exits8 remain
with their source/binary snapshots: missing fixture math declarations/formatting,
then fixture counters not reset between MTP rounds and failure cases.
[Sources, artifacts and actual command exits](benchmarks/2026-10-06/draft-packet/verification.json).

No new CUDA compilation, actual SDK query, GPU candidate math or original-
weight inference is qualified. Full fresh dependency rebuild, installed-vendor
equivalence and integrated State/logit/packet/stochastic/mixed/long/fault checks
remain. Main speculative acceptance, request sampling reconfiguration, copy-
index/single-engine branches, constructor warmup/cut, prefix restore/resume,
pending-stream pressure and matched repeatable performance are still required.
