<!-- SPDX-License-Identifier: MIT -->
# Original serial compute and accepted-prefix commit — source WIP

Private C17 numerical binding now connects original Engine resources from
543e6140 to the original shared forward.compute helpers. It does not yet supply
a dedicated reactive controller or select that path from a client. New source
and prepared metadata controls remain uncompiled/unrun. Historical GPU results
do not qualify these additions or prove whole-engine1:1/performance parity.

The subsequent public C17 primitive owner supplies original staging/read-ahead,
finite family reservations and reactive consumer lifetimes over this numerical
binding. Full request/graph/client adoption and grouped qualification remain.
[Current controller source scope](CUDA-SERIAL-CONTROLLER.md).

## Reference, reuse and source boundaries

The frozen TensorFold v0.6.1 pin is 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
with complete recipe patch at 4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. Its
original Apache-2.0 license and retained older MIT/third-party notices remain
authoritative; all original capsule bytes remain untouched. Both original
Python Engine and MultiDecoder call forward.compute. The C17 binding reuses
that numerical path and its private working context, rather than creating or
beginning a collective scheduler. Existing CUDA translations retain provenance.

`lie_qcol_serial_bind/begin/commit` are private source methods, not a new public
engine ABI. Bind requires an active exclusive resource ticket, actual ready
weights, matching allocator/queue/device/catalogue and independent State-only
resources. It refuses a collective policy or pending-tree cycle. Main/prompt
and optional MTP buffers are the exact held original views. Finite control
allocation/preparation, state position/reset and exact token/PLE stage belong
to the future enclosing controller; begin refuses absent control planes.

## Original numerical order

| Block | Dedicated serial source |
| --- | --- |
| Embed/PLE/HC | Existing original shared compute helpers and actual weights |
| Decode GDN | Main projection then serial chain, current to alternate bank, saved K/V/G/beta; no early convolution shift |
| Prompt GDN | Original front, full/interior-cut chain/back, prefix snapshot, convolution shift and bank publication |
| Main decode attention | Serial prep/pool/score/select/attention on actual State caches and position; no AttnStep/multi tables |
| MTP numerical helpers | Existing original serial path, with independent MTP position/cache; full request adoption remains |
| MoE | Original main moe_prefill=True resource plan and common numerical implementation |
| Final output | Original pending writeback, streams, mixer and optional head; logits=False suppresses head |
| Accepted commit | Short-prefix replay per linear layer, bank flip, one all-layer convolution shift, PLE history/tail, position |

`lie_cuda_window_shift_serial_*` are additive APIs with their own versioned
descriptor. The direct original contiguous old[L,T,C]/new[L,R,W] path passes
keep and pitches by value. It retains 256-channel blocks, four warps and padded
taps; every old/new load finishes before the in-place block stores. A single
launch updates all convolution layers. No DEVICE pointer/count/start tables or
three table-fill submissions are introduced. Existing concurrent shift APIs
and their original numerical kernel body remain unchanged.

Serial commit preflights all window geometry/loans before mutation and checks
every saved GDN window. A full acceptance skips replay. A prompt accepts all
rows and does not replay/flip GDN again: its forward already did so. PLE history
uses the exact concatenate-and-tail semantics before the PLE window shift.
The original immutable ple_last token loan supplies history even when MTP
absorption has reused pbuf.ids_host. Position follows last. Partial enqueue failure poisons the context/resources
and retains all actual loans; no rollback, CPU model arithmetic or re-execution
is silently substituted.

## Reactive lifetime and completion boundaries

These private methods create no inference worker, scheduler, queue, allocation
per primitive, host synchronization or completion event. They submit on the
existing model queue. The controller can retain one exclusive scratch loan
across successive windows, preserving ordered commit before next compute.
No new HOST frontier is inserted between original commit and next forward.
Original staging/sampling completion must precede HOST-buffer reuse. Actual
weights, State, buffers, flags and guard stay retained through final checked
completion/drain; resource tickets and counters alone never prove retirement.

Source success means queued numerical operations and corresponding HOST
metadata. The enclosing controller still must check original sampling/status
frontiers, mask/capture before commit, advance grammar after commit, preserve
fault/cancellation isolation and retire every consumer before releasing loans.
CUDA graph capture must exclude host-managed completion callbacks and retain
the exact original row/cur/context-bucket graph keys. None of those acceptance
claims follows from this private binding.

## Prepared controls and remaining work

The existing CPU window-shift metadata control source now also describes 72
serial geometries across layers/taps/accepted prefixes, absent tables, exact
source pitch, guard/loan overlap, overflow and unchanged output on refusal.
These controls are uncompiled/unrun and dereference no DEVICE numerical data.
They are not original-weight State/logit/token or GPU arithmetic evidence.

Remaining functional source: dedicated reactive owner/constructor/control
admission/checked cleanup; original token/PLE staging and read-ahead; complete
serial prefill/kept-state/request/sampling/grammar adoption; exact graph capture,
replay/warmup and startup settings. Then one grouped coherent build/focused
CTest/ASan/UBSan campaign, installed original SDK/tokenizer/LSE artifacts under
fresh coordinated admission, actual original-weight State/logit/token/grammar/
failure parity, and matched repeated original/native performance. Terminal
Bench remains last. Separate vision work and tensor parallelism are outside
this selected world1 MLX text block.

[Source-only checkpoint receipt](benchmarks/2026-10-07/serial-forward-source/verification.json).
