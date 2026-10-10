<!-- SPDX-License-Identifier: MIT -->
# C17 prefix state and RAM cache

Shared GDN source ownership update (2026-10-10): two private cycle records
borrow the same pending-row core, numerical Scratch and ordered CUDA stream.
The core still permits at most one unsettled queued acceptance. The collective
selects the two cycle records in succession only after checked retirement,
so State publication and prefix/KV formats retain their current behavior.
Each record's separate table and
status loans must remain owned until their own checked completion once
successor queueing is connected. Build and fault checks are deferred.
GDN acceptance now uses a private completion bridge, separate from the
sampling/numerical bridge; both feed one aggregate poll FD. After the ordered
commit/event is submitted, the collective can begin a successor on the same
stream while the old generation remains unsettled. The pending core permits
only one such old generation. HOST State and replay metadata are tentative
until the old GPU result is checked; failure poisons dependent work rather
than rolling back State. Persistent prefix/KV formats are unchanged.

FP8 and NVFP4 table owners retain encoded source mappings by shard. NVFP4
retains a second mapping for each shard's E4M3 block scales; the host gather
loans temporary encoded rows and publishes BF16 rows to the existing reactive
current-gather ticket. Source maps, scratch, output and pinned/device loans
keep the same retirement order as BF16 PLE. NVFP4 page locks are skipped.
No new model state or serving thread is introduced; source and lifecycle
checks remain deferred.
[Mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

BF16 PLE uses one retained component mapping per shard, including separate
mappings for shards sharing a file. Global IDs resolve to shard/local rows;
gather loans preserve duplicates and retire through the existing shared C17
pipeline. Serial/collective owners fill `PLE_HV` and enqueue its one copy to
`PLE_V` before releasing the row loan; pinned/device buffers survive pending
I/O, queued GPU copies, cancellation and checked close. The common forward
selects BF16 embedding through ABI3. This source is unbuilt and untested.
[Mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

SSD PLE storage owns checkpoint descriptors rather than whole-table mappings.
The cold `PLE_MAP` boundary opens those descriptors after constant checks;
the subsequent scale and `PLE` boundaries remain, with immediate no-read
startup completion for SSD. Close drains read-ahead/current consumers and the
gather pool before descriptor release; a failed Linux close never retries the
consumed numeric descriptor. RAM future lookup is disabled while current
gathers retain their asynchronous owner. Collective staging holds one current
segment per role, copies disjoint segment slices and records the staging event
only after the batch's final segment. Cancellation after earlier copies keeps
later I/O and pinned storage alive until retirement. Prefix/KV state formats
are unaffected by this table-storage selection. Source is unbuilt and checks
are deferred. [Mapping](ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

The optional PLE embedding scale is immutable model metadata, passed into
inference/capture descriptors. Its cold-loading HOST copy uses retained owner
storage, never a stack destination; failed synchronization keeps that storage
and source/temporary loans alive. Deferred table maps remain owned before
prefetch starts and survive scale failure until checked close. Prefix/KV
state, completion guards and reactive serving ownership retain their existing
contracts. This increment is unbuilt; lifetime checks remain deferred.
[Source mapping](ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

The native KV4 source stores two unsigned codes per byte, with each even channel
in the low nibble. State/cohort loans use 256-byte K and V rows, two 32-byte F16
scale rows, 256-byte index rows and 256-byte pooled rows per four positions.
Existing format identity prevents mixing KV4 and KV8 retained States. Growth,
copy, prefix ownership, commit, cancellation and shared reactive scheduling
keep their current flow; their byte extents follow the selected format.
The integrated build passes; KV4 lifecycle/numerical checks remain deferred
and do not inherit the retained KV8 results.
[Implementation and acceptance](ALGORITHM-PARITY.md#four-bit-kv-source-conversion).

Shared Triton FP32 math changes private HC numerical operations and unifies
existing exp/div wrappers. Persistent State/KV, prefix publication, scratch
retirement and reactive owners stay; numerical acceptance remains deferred.
[Scope](CUDA-TRITON-F32-SOURCE.md).

Selected HC raw slots retire all readers into registers before future refill;
each stream/kernel drains before scratch reuse. This changes no persistent
State/KV, prefix commit, capture owner, reactive credit, worker or borrowed
global-span lifetime. [Scope](CUDA-HC-DECODE-PAIRED-SOURCE.md).

Selected HC direct parameter/XS reads and complete dot producers change
private launch dataflow only. Persistent State/KV, prefix publication,
reactive credits and borrowed-span retirement stay.
[Current scope](CUDA-HC-DECODE-STAGING-SOURCE.md).

Original eligible HC decode borrows existing resident tiled weights with exact
unpadded parameters. Internal XS and rounded UP stay kernel-local; their public
global loans are empty for this selected branch. No persistent State/KV layout,
prefix frontier, reactive credit, commit, capture stream or worker changes.
Partial submissions still retain all used spans through completion/drain.
Shared original scratch allocation stays, and all consumers require a coherent
later rebuild of the extended HC source layout. [Scope](CUDA-HC-DECODE-TILED-SOURCE.md).

Prompt normalization owns immutable input copies and transformed message fields,
not model/KV State. Leading merge precedes tool-argument normalization; later
instruction role comes from the actual template probe. Source keeps input field
values/order and retires all views before creator close. No prompt-token/cache
identity is established until native rendering/encoding is integrated and
qualified. Existing reactive credit/commit/worker policy stays. Source remains
uncompiled/unselected. [Frontend ownership](PROMPT-MESSAGES-SOURCE.md).

Shared native text streams retain generated IDs and visible text with original
prefix/read windows; these are reply frontiers, separate from model/KV State.
EOS filtering precedes stream history extension, while stop-tail slicing uses
physical generated history before filtering. Refused add leaves logical reply
frontiers unchanged. Final returns a snapshot without advancing or sealing.
Vocabulary/stop owners are immutable; all loans/views retire before creator
close. No model cache, commit, fence or worker change. Source remains uncompiled/
unselected, with tests postponed. [Text ownership](TOKENIZER-STREAM-SOURCE.md).

Current MoE parallel weights publish within the existing final block barrier;
they add no State commit or fence. Borrowed row scratch, expert-plan fault and
deferred HC pair lifetimes stay; source/SDK acceptance remains postponed.
[Operator scope](CUDA-MOE.md).

Separate HC vector geometry keeps working residual/partial scratch outside
prefix State. Fixed pointers, guards, queue/capture lifetime and publication
ownership stay; no fence or new worker is added. Current source is unqualified.
[Numerical scope](CUDA-HC.md).

Current QMM helper/decode source alignment changes no model State or prefix
cache lifetime. Immutable numerical guards and the existing pinned memory-parent
setup registry remain. The original cluster architecture branch is restored;
source/SDK/numerical acceptance remains deferred. [Scope](CUDA-QMM-DECODE-V061.md).

## Kernel setup lifetime — unqualified source

The CUDA memory parent now owns bounded C17 setup metadata shared by its pinned
serial/twin/MTP/collective and graph consumers. Setup loans do not own State,
KV cache or numerical modules. Existing pins retain the parent; borrowers must
preserve its current context/module lifetime. No unique CUcontext probe is added.
A failed callback retains its entry/status and poisons further setup; snapshot
and checked retirement remain available. Parent close first refuses live consumers
and drains/closes its allocation pool, then frees setup metadata. Partial startup
is closable. No replay/State publication, fence, worker or inference completion
is supplied by setup success. Build/lifetime/SDK/model checks remain postponed.
[Exact ownership contract](KERNEL-SETUP.md).

## Original artifact source lifetime

The artifact owner is startup input, separate from model State and prefix cache.
Serial engine copies original markers; TokenizerInfo feeds the original compiler;
unchanged cubin descriptors remain borrowed through module close. Metadata mismatch
or partial read cannot publish a usable view. Failed input remains closable and
failed inference retirement keeps the package alive. No cache, persisted State,
reactive callback, worker or capture policy changes. All new checks are deferred.
[Contract](ORIGINAL-ARTIFACTS.md).

## Original graph context state — source only

Main/MTP cache entries retain graph records and references to one shared private
allocation identity. A pinned C17 context owns their lifecycle, borrowing the
memory parent's lazy capture queue. Missing-key warmup remains reactive; actual
capture records inside one creator call. Numerical enqueue overrides restore
after end/failure, while the immutable resource/completion queue remains compute.
Replay adds no new frontier or barrier. Initial/warm capture preserves original
outer/context device barriers and final graph-warm synchronization.

Default/private allocations cannot reuse each other's addresses. Referenced
private segments survive cache empty and retired temporaries. Cross-queue frees
and polling defer during capture; allocator origin retains transferred upload
cuts independently of their source packet. Partial capture/end/instantiate/
destruction preserves exact handles and parent references. Actual replay drains
before exec/raw graph destruction and reference release; context then unpins.
No persisted State changes. Uncompiled/untested, with checks explicitly deferred.
[State and failure contract](CUDA-GRAPH-CONTEXT.md).

## Native persistent weight arrays — source only

The complete native weight store retains independent GPU planes/parameters in
an admitted registry instead of allocating group arenas. Raw BF16 Reader cuts
transfer into that store without another copy; source/packet cleanup excludes
transferred allocations. The store pins their recorded queue/memory parent
through inference and checked retirement. Cold resources and compute work
retire before arrays; failed close preserves live entries and the store handle.
Per-group native unload remains refused; consumer pins forbid complete close.

One completed global RoPE upload transfers from preparation to `global.inv_freq`.
Decoder/MTP attention borrows that array, so closing preparation cannot release
their frequencies. Actual serial/graph/collective consumers select the native
parameter arrays in source. No persisted State format changes or completion
inference from counters is introduced. Uncompiled/untested, with checks deferred.
[Ownership and source scope](CUDA-RESIDENT-ARRAYS.md).

## Original capacity selection state — source only

Capacity plans borrow an immutable metadata geometry context through receipt
creation. The native benchmark retains its coefficient object in its own plan,
then recalculates admission from observed available memory before cold loading.
This does not acquire cache State, change a persisted prefix or infer physical
residency. Explicit context is a logical prompt-plus-reply window; native serial
resources use that window plus the original `depth+1` speculative slots.

Table-lock policy receives the selected budget and original total estimate,
after complete State construction and before graph warm. Mapped payload remains
reclaimable and is counted once in capacity estimates; actual retained virtual
map extents and checked locks stay with their mapping owners. Automatic GB10
workspace source preserves the admitted baseline window and page decision,
enlarges the receipt only when spare budget fits 4096 rows, then replans concrete
prompt/control/forecast owners before creation. The persistent baseline geometry
remains distinct from the enlarged receipt; failure starts no resource owner.
GPU parameter-array ownership is now integrated separately in source. Current source is
uncompiled/untested. [Contract](CUDA-CAPACITY.md).

## Native table mapping/lock state — source only

Native HostTable retains three component mappings per shard and each first-use
whole-file gather mapping. Each successful acquisition is retained before the
next step; partial construction and failed unmap keep their concrete handles.
Startup reads/locks borrow component views while inference gather uses whole
files. Checked close refuses every retained lock before unmapping any view.

Forward unlock advances `lie_table_page_locks.first` and decrements `held` only
after successful munlock; failure retains exactly `[first,first+held)` for retry.
Separate virtual component views preserve page-rounded lock ownership across
adjacent file components. Mapping lengths include leading page prefixes and
do not represent physical residency. No persisted KV/prefix format changes.
The new source is uncompiled/untested; physical/lifetime qualification remains
deferred until remaining functional conversion is complete.

## Weight ReadAhead preparation state — source only

GPU norm scalar copies and global RoPE uploads use embedded HOST destination/
source bytes. Uncertain submission or wait retains the whole preparation owner;
only concrete compute-queue retirement clears host_copy_pending. Global RoPE
has a distinct persistent GPU loan, unaffected by component temporary cleanup.
Legacy scope close retires it after frequency bind copies are queued; native
startup transfers it into the complete weight store and consumers share it
through that store's checked retirement.

The shared two-layer window alternates before_layer/after_layer. Its oldest
event retires before admitting a third layer; a new event records after full
layer/PLE work. Failed create/record/wait/destroy keeps exact partial handles
and the compute-parent pin. Close drains that queue before destroying handles;
it cannot infer GPU or Reader/worker completion from counters.

PLE GPU-to-HOST validation retains embedded destination buffers before copy
submission; only successful concrete stream retirement clears that retention.
Failed submission/wait keeps the preparation context through close retry.
Already-retired I64 views publish PLE checked state only after all exact
lengths, values and shard metadata match. This is original cold validation,
not an inference/serving HOST wait.

The reduced head rereads complete checkpoint tensors, selects three GPU
planes, then retires raw loans after selection submission and before packing.
Selected arrays remain allocation loans through packing. Original SmallIndex
or gather device assertions apply; no CPU gather replaces those kernels.

Queued cache blocks retain their origin stream and other recorded consumer
streams. Allocation retirement with record_stream usage becomes a pending
event free, not a reusable block. Each consumer FIFO polls its head and stops
at incomplete work; only concrete completion returns event tokens and allows
neighbor coalescing/reuse. Failed event insertion retains the allocation loan
and partially recorded handles for retry. Close refuses worker/allocation
borrows, drains owned queues and then retires events/segments.

Named CUDA source slots transition FREE → RETAINED → public LOAN. A failed
take keeps its partial allocation internally; close refuses public loans and
retires retained slots before parent unpin. GPU preparation owns source loans
and independent temporary planes through partial submission failures. Ordered
retirement submits no HOST wait. Source close unpins Reader only after active
host callbacks quiesce; callers must retain all borrowed parents through retry.

New bounded weight futures transition FREE → QUEUED → RUNNING → READY;
READY means the preparatory callback returned, not upload completion.
Keys transition queued → named take/consumer loan or drop. Removing a key
does not cancel a started read. Ordinary consumer release requires actual
completion; ordered release records submitted consumer uses in the shared
allocator and preserves actual GPU reads with events. Source retirement queries/drains the
concrete upload event/stream before returning pinned host allocations.
An uncertain upload/record, host release, GPU retirement or close retains its
concrete owner for retry. Metadata reservations persist until checked cleanup.

Cold close refuses consumer loans, cancels only undispatched runs, waits
already-started workers, then retires actual packets before unpinning Reader.
Wake/readiness/watchdog signals do not authorize early free. Serving State and
its inference worker count are unchanged by these unselected preparatory APIs.
The owner postponed builds/tests until functional integration; this state
machine is currently uncompiled/unqualified source.
[Exact scope](CUDA-WEIGHT-READ-AHEAD.md).

## Original checkpoint-reader ownership

Cold Reader slots retain pinned source blocks through actual per-slot copy
event completion. Reuse waits the same slot only. A possibly submitted copy
without a valid new event retains its block through concrete-stream drain;
failed waits/releases preserve the owner for close retry. Whole-range pageable
fallback is similarly retained after an uncertain blocking copy failure.

Host reads have a creator-held reader borrow and checked allocation loans.
Callbacks and loans survive failure until actual release; close refuses them
before freeing any reader metadata. Checkpoint descriptors refer to the
already-owned read-only inode, and source metadata outlives queued reads.
Actual embedding uploads keep both slots through complete weight loading.
No inference State or KV data is owned by this byte reader. Its failure cannot
publish a partly loaded resident weight store. [Contract](CUDA-SERIAL-LOADING.md).

## Selected complete-table startup ownership

Cold table I/O owns an exact future-queue ticket and temporary reader pool.
Ranges and mapped parents survive all invoked reads, including weight-loading
failure. Callback completion frees scratch; creator retirement consumes only
that named result, retries a retained failed release, stops the temporary pool
and observes its actual worker retirement. Every started operation is drained
before State. Cold page errors refuse State even when resident weights loaded.

After complete State, shared engine phase PAGES applies conditional best-effort
locks before GRAPHS. The pipeline owns component lock sets through model usage;
its borrower gate prevents early parent close. Failed rollback/unlock preserves
the concrete logical prefix for retry. Whole-file component mappings can share
rounded OS pages, so retained logical locks are not proof that each physical
page remains pinned after a failed partial unlock. No pin/fit or DEVICE State
qualification is inferred from synthetic mapped-file/fake-lock controls.

## Loaded MTP and outer weight-loading ownership

The catalogue retains checkpoint capability separately from effective loaded
presence. Depth0 State/workspace geometry excludes MTP, while positive-depth AR
keeps the primary MTP geometry for the independent no-draft twin contract.
The caller's checkpoint is never rewritten by selection.

Whole text loading holds the embedding in an unpublished global arena while
decoder/attached PLE groups load. Mixer then head fill their existing offsets;
only complete global success publishes group0. A failed later load keeps every
partial arena/staging buffer alive through checked stream drain and close.
Creator callbacks cannot acquire a consumer pin or retire the loading owner.
Synthetic deferred-copy controls cover this storage ownership, not GPU model
State or numerical parity. Complete cold-table ownership remains pending.

## Original table-page loading state

Table-page locks are separate from neural attention KV State and prefix reuse.
A caller-owned lock set retains the concrete component prefix through failed
rollback/unlock. Its ranges, mapping views and pinned FD survive until checked
retirement. Mapped-PLE close checks every group for outstanding locks before
unmapping any group. Standalone HOST controls do not qualify OS pinning or model
State; full overlapping cold-loader selection is still pending.

## Serial benchmark State projection

The actual serial client freezes returned and committed IDs, full internal
counts and original widths/keeps before returning its HOST result loan. State
position comes from the actual request owner, including the lazy twin. MTP may
retain an unreturned accepted suffix. Idle prefix-clear policy leaves neural KV
State intact. Cold owner controls pass locally; these HOST projections and
pending source flags do not prove full DEVICE State parity or completion.
[Current ownership and acceptance](CUDA-SERIAL-BENCH.md).

## Original full serial request ownership — source WIP

Engine owns complete serial State, optional graph cache, synthetic warm and
request facade. Four-prefix cache stays on primary; the lazy no-draft twin owns
independent State and shares exact queued model scratch/weights. Immutable copied
prompts/points and pending grammar/collector holds survive waiting. Actual reply
sampler/draft/decoder owners close after output loan return. Fully submitted
final main-buffer-only unused absorb transfers to retained model allocations;
no extra explicit sync. Sticky guard plus one same-queue readback preserves
faults across reset and next twin/primary consumer. Original consumer point or
checked cold drain supplies completion; tail-pending never does. Partial close
retains remaining exact owners. Uncompiled/unrun. [Scope](CUDA-SERIAL-REQUEST.md).

## Original outer decode State — source WIP

The actual outer owner retains current first/main/draft producers, whole-request
family admission and completed HOST output. Full kept samples determine State
position/committed prefix even when returned output is truncated. Serial append
and MTP full grammar/output order differ as in the original. End clock precedes
final unused absorption. Same-queue ordered scratch eligibility can retire while
draft/model/source allocations remain held through a later original consumer or
cold drain. Pending source does not prove completion. Callback reentry and early
close are refused. Uncompiled/unrun. [Ownership](CUDA-SERIAL-DECODE.md).

## Original serial absorb/draft State — source WIP

Actual kept IDs and prefill/main residuals feed original drafted rewind and MTP
append. Further head residual row/position/drafted counts preserve the chain.
Real sampler completion retires output/source; initial prefill remains pinned.
Count0 releases eligibility only and retains source until a strictly later actual
point or cold drain. Parent/main/profile/prefill lifetimes and family reservations
are explicit. Outer decode/final timing remain; uncompiled/unrun.
[State/ownership](CUDA-SERIAL-DRAFT.md).

## Original serial first/main consumers — source WIP

Actual consumers retain producer logits/guard through original sampler/mask/
capture. Speculative pruning precedes forward; direct prefix capture precedes
accepted commit and full grammar advance. First advance precedes final remember.
Family admission blocks unrelated advancement; parent close refuses the consumer.
HOST result and GPU producer loans are distinct. Draft residual ownership/final
absorb and outer request remain. Uncompiled/unrun. [Scope](CUDA-SERIAL-SAMPLE.md).

## Original serial request prefix cache — source WIP

Shared C17 source now owns four token-prefix keys, strict longest-prefix lookup,
ancestor/branch invalidation before overwriting State, duplicate replacement,
original marker/MIN_GAP and cache-backed prefill. Cache/resume/final references
pin snapshots; evicted resume survives until actual prefill release. Primary
reset/restore/overwrite refuses without branch invalidation while keys remain.
Queued clone consumers retain actual owners. No KV clone or SSD persistence.
Actual complete request consumers/fallback/startup/client remain; uncompiled/
unrun/unqualified. [State and lifetimes](CUDA-SERIAL-CACHE.md).

## Original serial prefill State — source WIP

Shared source now orchestrates fresh reset or same-State kept restore/resume-tail
MTP, exact prompt pieces/stops/Cut, pre-MTP copies, full commit and kept callbacks.
Final/resume references remain pinned; callbacks can transfer other snapshots to
finite request cache ownership without keeping every old snapshot. Final cloned
logits/residuals retain their owner through actual consumers/completion and
checked close. Prefix lookup/invalidation and request consumers remain; SSD is
separate optional/default-off. Uncompiled/unrun/unqualified.
[State, ownership and gates](CUDA-SERIAL-PREFILL.md).

## Original serial kept State — source WIP

Dedicated serial source retains one original rec bank/conv/PLE history/tail and
optional point residual; snapshots omit KV payload. Interior Cut preparation
precedes MTP, boundary copies follow full commit. Restore uses bank0/cur0 and
restores exact positions; distinct-State copy transfers accepted main/MTP KV,
scales/index keys and FLOOR complete pools before restore. Caller must preserve
prefix residency. Request-cache lookup/branch invalidation/resume and SSD remain
separate. Uncompiled/unrun/unqualified. [State and lifetimes](CUDA-SERIAL-KEPT.md).

## Current grammar collective/controller state — source WIP

Per-slot masks retain exact Streams/constraints; pre-forward windows are generation
checked. Original mask tails retire through the actual sampler's newer checked
completion, then masked capture/State commit precede grammar advance. Decode grammar
failures remain reply-local; original prompt _joined failures retain their uncaught
boundary. Reset destroys reply owners even with kept prefix State; compiler remains.
Close retires parent and then mask tickets before completion destruction. Uncompiled/
unrun/unqualified; concrete lifecycle/fault gates pending. [State](GRAMMAR-CONTROLLER.md).

## Original CUDA grammar mask state — source WIP

An admitted C17 owner retains private bit/index/mask/clone storage and mutable
DEVICE logits/immutable guard. BITS and optional ROWS preserve the separate
original transfer HOST frontiers using the existing completion. SUBMITTED
retains final GPU loans until a strictly newer checked/retired parent generation
on that same ordered bridge. No-mask windows submit nothing. Runtime faults
poison the owner; abort drains only its queue, never retires parent tickets or
rolls back mutated logits. Holds and failed drains prevent unsafe close.

Constraint window/advance and actual CUDA masking are now concrete shared
libraries in source, but collective/controller/client admission remains to be
connected. All new/preceding source runtime, lifetime and numerical qualification
is pending grouped checks. [Scope](CUDA-GRAMMAR-MASK.md).

## Original grammar reply state — source WIP

A shared C17 constraint owns one original optional XGrammar matcher, an owner
thread and bounded DFS scratch. An active matcher has already taken the pending
root. Original speculative accept/fill/rollback restores it after a successful
window, including rollback of terminal children which are not kept. Inactive
paths activate only after think_end; speculative activation is local to that
path and does not publish permanent active state. Original chosen-token advance
can mutate a prefix before failure; failed constraints remain closable and are
never replayed or silently replaced.

Stream preparation trims the actual draft list before forwarding. A matcher
error marks only that Stream failed; the collective caller still must drop its
held GDN rows and finish its physical slot. Window loans expire on the next
prepare/advance/close; retained constraints prevent compiler/reply destruction.
These new sources remain uncompiled/unrun; CUDA mask/controller/client and
original tokenizer identity qualification remain. [Scope](GRAMMAR-CONSTRAINT.md).

Original wider selected-row gather now reads the same immutable full source
through capture retirement, using original vectorized16 or generic scatter/
gather. Original chunk order, three HOST frontiers and capture-before-State
commit remain. Startup-bounded variable SDK metadata replaces the16-row cap;
no extra queue/event/worker or publication is introduced. New source remains
uncompiled/untested. [Current boundary](CUDA-LOGPROB-ROW-GATHER.md).

New raw-logprob numerical APIs borrow read-only source logits and private
temporary/output spans through checked retirement. They publish no model State,
collector row, accepted token or commit. Their whole key program protects live
aliases before submission; a partial failure retains all loans. The enclosing
C17 capture owner now completes chosen/scores/IDs HOST frontiers and collector
add BEFORE every selected request's State commit/grammar advance/emission.
It retains the actual accepted path's source indices/positions and serial prompt
masked row, without a new queue/event/worker. Slots hold registered collectors;
reset/forget unbind and checked close preserves failed loans. Partial collector
effects remain, and capture take itself commits/emits no model State/token.
This source is uncompiled/untested. [Boundary](CUDA-LOGPROB-CAPTURE.md).

Request output/context/committed/replay metadata now lives in shared C17 source.
Completed sampled IDs select acceptance; committed input prefixes and grammar
advance follow checked partial model State publication, and all eligible MTP
chains finish before new outputs emit. MTP absorption uses sampled physical
tokens; separate GDN held row indices only reconstruct recurrent State.
Failed request/capture loans survive checked close; callback reentry and new
State mutation while a request completion retains streams refuse. Metadata
replay is not model snapshot/restore or remembered-prefix reuse acceptance.
[Current request and lifetime contract](CUDA-REQUEST-ROUND.md).

Selected drafting keeps working MTP lengths separate through trim, compute
and fill submission. HOST lengths/`mtp_drafted` publish after checked completion/
table retirement; failures do not publish them. Main positions, PLE history
and pending GDN rows do not advance. Reset clears draft counts/invalidates
proposals. Results are unverified; acceptance/kept snapshots remain open.
[Numerical draft binding](CUDA-MTP-DRAFT.md).

The draft controller tracks candidate `mtp_len`/`mtp_drafted`, trims stale
drafts and exposes unverified proposal tokens. It does not commit model State,
RNG, accepted output or snapshots. Supplied copy continuations bypass sampling
after absorption only. Numerical owners must retire loans before reuse/close;
live CUDA binding, kept snapshots and rollback remain open. [Contract](DRAFT-POLICY.md).

Staged prompt absorption queues independent MTP fills and prompt commits
before completion, preserving main residual clones and immutable PLE history.
Accepted HOST positions publish at retired commit; failures publish neither
frontier. Reset retires saved rows/clears both positions. Kept snapshots,
resume-tail absorption and draft rollback remain open. [Contract](CUDA-MTP-ABSORB.md).

Private MTP compute borrows separate head caches/device positions and does not
advance main or MTP host frontiers. Caller selection must preserve original
absorb/draft/cut transitions. Cache growth retains the recorded MTP extent;
policy observes it and reset clears both host frontiers. Pending failures keep
State/cache/table loans through checked close. HOST wiring is not GPU State
acceptance. [MTP compute contract](CUDA-MTP-FORWARD.md).

The default reduced draft head/map are immutable loading loans. They publish
no State, `mtp_len`, accepted token, RNG, prefix or speculative-cut frontier.
Original MTP/warm/cut still require collective State integration and GPU checks.
[Default draft-head loading contract](CUDA-DRAFT-HEAD.md).

The new MTP input stage produces working residual `H` only. It neither advances
`mtp_len` nor changes attention/cache/REC/CONV, accepted positions or prefix
snapshots. Completed final status0 permits the next numerical stage, not State
acceptance. Collective MTP/warm/cut selection and CUDA arithmetic remain open.
[Input-stage contract](CUDA-MTP-INPUT.md).

The new MTP group is an immutable pinned loading loan. It changes no accepted
State, `mtp_len`, pending REC/CONV, snapshot or rollback frontier. MTP forward/
warm/cut still require actual State integration and CUDA qualification. HOST
controls establish loading/retirement only.
[MTP loading scope](benchmarks/2026-10-06/mtp-weights/verification.json).

Read-ahead forecasts now follow only selected unfinished prompt segments.
Forecasting changes no accepted State, priority counter or ngram history.
`begin_prefetched` computes the future lookup key after current-piece history
without publishing that history; original mixed I/O submission order is
preserved. Bounded cache refusal is harmless. A failure after submission retains
checked-close retirement. Focused HOST/sanitizer controls verify actual ordering
and retirement. `3f242791` now passes its eight-C17 SDK and actual C2 model/control
check, with 512/512 greedy IDs matching unchanged original and192 mixed layers.
Full GPU State/logit/pressure qualification remains open.
[Source-bound result](benchmarks/2026-10-06/collective-c2-gpu/verification.json).

The collective executor now mutates the original State group through ordered
cache relocation, selected REC banks, CONV windows and the global PLE tail.
Each active pending decode context must join the next decode cohort. Exact
HOST pointer/acceptance descriptors remain owned through actual completion.
Full-window AR acceptance publishes positions/history only after the commit
frontier; cancellation or partial failure abandons the mutable cohort and
checked close drains before retirement. IDLE reset retires pending state,
restores EOS history and shrinks grown caches to their initial capacity.
Prefix reuse, eviction and speculative prefix acceptance remain separate open
integration gates. [Collective lifecycle](CUDA-QWEN-COLLECTIVE.md).

Current request admission connects the shared original cache policy to these
States: full-prompt growth, LIFO slot ownership, live gate accounting and
oldest-first room/newest-first termination. Completed requests reset/shrink
once and release their slots. Physical capacity includes the original depth+1
reserve; the benchmark keeps its separate logical limit. Request metadata is
published only after successful growth followed by original prefill_begin
reset; no-room or partial-reset failure leaves result outputs unchanged.
Partial reset failure poisons the owner until checked close drains it. This
reset correction passes focused HOST/sanitizer checks and is included in the
`a0dd250a` C1 and `3f242791` C2 output matches. Those successful runs do not
qualify GPU reset-fault/pressure behavior or full internal State equivalence.
A waiting pending stream cannot be omitted from shared scratch
without retirement; full-cohort refusal remains. HOST controls qualify this
binding; full GPU state/pressure comparison remains open.

Collective scheduling metadata is owned by the inference core: each physical
slot's background/skipped-pass state resets on admission, and prompt completion
records its actual decode join order. Planning is read-only; original timing
estimates persist across requests on the same owner. No cache row, recurrent
state, pending acceptance or ngram history changes during planning. Numerical
state still requires the existing actual completion frontiers and full pending
cohort; this scheduling increment has no additional GPU state qualification.

READY sampling positions are read from the still-uncommitted State and its
selected segments: completed prompt length, or decode start+1+row within that
State's window. They are independent of output count and flattened batch row.
Acceptance still publishes State positions only at its actual frontier;
clients capture sampling positions before accept. Mixed and multi-row HOST
controls qualify this binding without numerical DEVICE arithmetic.

Historical component contracts follow.

The additive original physical State owner uses one CONV allocation, two
whole REC banks, independent per-linear HOST bank selectors and one global
PLE tail/I64 EOS history per sequence. Actual base cache families precede
the tail/always-present MTP scalar, then optional head caches. Every State
starts with min(window,256) cache rows and depth+1 replay scratch rows. Whole
group loans and active GDN/core frontiers refuse retirement before mutation.
Construction submits on the shared queue without a startup wait; it publishes
no accepted model token. Collective State mutation/growth/model integration
remain open. [Current physical owner](CUDA-QWEN-SLOTS.md).

Original round-table HOST sources remain pinned through actual numerical
completion; immutable DEVICE tables remain through acceptance/discard. Actual
commit completion retires count sources and DEVICE tables before pending-bank
publication. A partial allocation, invalid loan, copy/retirement/event failure
poisons and retains remaining resources through successful drain/retry. The
69 table-failure controls include both event frontiers and failed drain, with
no premature bank publication. Cached pinned backing remains owned until
checked close; cache counters alone never prove completion.
[Current GDN ownership](CUDA-QWEN-GDN.md).

Historical component qualifications follow. Their test counts and open-gate
statements apply to their recorded source checkpoints; the current GDN table
factory boundary is described above and in [the current owner contract](CUDA-QWEN-GDN.md).

The new shared model GDN owner holds original decode Scratch/window resources
while committed convolution/recurrent states remain caller-owned. Exact-row Y
is transient between front and back; it cannot alias any retained state. Ready
or active frontiers prevent close even after numerical consumers release their
external hold. Physical state layouts/banks remain unchanged; original five-slot
construction and collective model selection are still open. [Scope](CUDA-QWEN-GDN.md).

At this earlier source checkpoint, the additive separate-field GDN cycle
excluded every complete borrowed scratch/
projection/intermediate span from committed state loans, including backing
suffixes. Scratch parity and selected recurrent-state pointers remain separate;
acceptance published parity only after the second event completed. The current
queued-acceptance boundary is described above. Existing
state layouts/physical banks remain unchanged. Thirty focused HOST CTests pass;
the original collective five-state construction and fresh GPU qualification
remain open. [Current cycle boundary](GDN-FIELDS.md).

Current dynamic original-profile state physically owns the model's auxiliary
head cache even when drafting is off. Shared byte storage initializes the main
cache partition before that head and copies independent per-layer frontiers.
The head remains at committed length0 and never copies main accepted text.
Its payload/pool/accounting are real allocations; index0 loans obey existing
creator/queue/hold/growth lifetime rules. The first decode uses whole-prompt
admission without an extra room check; subsequent rounds keep position+8.
45 HOST CTests,72 original State/KV byte-and-operation comparisons and three
original round/_fill controls pass, including39 auxiliary creation/copy and47
cycle creation faults per mode. Fresh GPU qualification of these sources is
pending; the earlier actual65996ae7 cache accounting/control failure remains
retained. [HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).

The additive dynamic CUDA state owns shared C17 ordered storage/pool policy.
Initial256/8192-step growth copies accepted cache prefixes while preserving
history/position and recurrent/convolution/PLE banks. Grow only IDLE/no holds;
begin refuses unallocated space and never substitutes per-piece growth for
whole-prompt admission. Metadata snapshot exposes published capacity/version
and separate accounting/payload/allocated/reserved bytes; unpublished failed
construction reports capacity0. Partial allocations remain owned on failure.
The storage graph borrows exact actual extents against its fixed workspace
limit; capacity/table/cache loans survive until completion/failed draining.
The original pending cycle/read-ahead session/execution now select this owner
in the original-profile bench. Whole-prompt admission prepares prompt+8 once
at first credited dispatch; AR decode checks position+8 before each round,
both clipped at the physical limit. Prompt pieces must fit the admitted prompt
and never grow separately. Admission itself publishes no accepted token or
history. Partial failure poisons the session and preserves checked draining/
close; session/execution snapshots expose actual cache status.45 focused HOST
executions and three original control comparisons pass, including41 dynamic-
cycle creation failures per configuration. Fresh GPU/model evidence, original
physical banks/shared buffers and global memory policy remain.
[Scope](CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).

A fresh selected-path SDK now passes58 ARM64 HOST controls and compiles13
C17 units, including state/cycle/session/execution, without recompiling any
numerical CUDA member. The actual128K GPU diagnostic matches2090 fields and256
outputs, independently verifying4436 binary files. Both actual caches grow to
139264 rows; original also owns the dormant MTP head cache, so its13 groups
account187MiB more than C12 groups. Original255/native256 room checks expose
an extra native first-decode check. The model algorithm gate retains125;
physical ownership/control correction and broader GPU state/fault coverage
remain pending.
[SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json).
[Actual diagnostic differences](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

The additive ordered cache owner publishes capacity/version after all groups
are submitted in backend queue order. Old buffers retire after preceding
readers without an intervening device wait. Holds prevent relocation; failure
retains partial current/new allocations through drain and checked close. HOST
fixtures test a second relocation before the first completes and failure of
the final retirement drain. The preceding GPU-qualified executable remains
fixed-cache; the newly selected dynamic executable requires fresh GPU testing.
The unchanged
original CUDA byte-storage witness reaches262151 rows in both dtypes with
initial256/step8192. [Exact scope](CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

Original-profile prompt graphs now select the storage prefill layer and pass
a distinct local pending HOST output while retaining the incoming branch.
27 focused HOST executions pass78 graph cases and28 failure boundaries per
configuration. State holds, candidate/cache loans and checked failed retirement
stay intact. Current state still allocates final extent and fixed capacity must
agree at begin. A fresh C1/128K/KV8 model comparison now passes all2090 complete
fields and256 outputs, including final pending state and original observed
dispatch. Independent postflight verifies all4436 actual binary files and owned
process/container retirement. Dynamic growth/versions, physical bank/shared
buffer layout and broader GPU faults remain unqualified.
[Scope](CACHE-STORAGE.md#original-profile-model-graph-selection).

The additive actual-cache prefill block/deferred layer retains all six cache
planes and its DEVICE position through completion or checked failed draining.
The previous HC/MoE branch may reuse released numerical scratch but cannot
overwrite retained cache/position or immutable HOST metadata. A disjoint pending
descriptor remains unchanged on every refusal/submission failure. Prompt windows
do not commit accepted tokens, versions or recurrent banks. 33 focused HOST
executions and 2,076 original structural comparisons pass. Actual state still
allocates its final extent; the selected C1/128K/KV8 case passes, while dynamic
growth and broader GPU state/fault qualification remain.
[Scope](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

Storage-bound blocks/deferred layers now retain exact per-stream capacities,
tables, positions and cache loans while consuming a previous HC/MoE branch.
Its released scratch may be reused; retained loans may not alias it. Pending
HOST output cannot overwrite immutable metadata or DEVICE operands and stays
unchanged on every failure/refusal.24 focused HOST executions and612 original
comparisons pass. This does not publish an accepted token or cache version;
dynamic multi state/graph/session and new DEVICE fault behavior remain unqualified.
[Scope](CACHE-STORAGE.md).

The additive multi storage binding borrows immutable per-stream capacity,
cache, position and table loans through completion or failed draining. It
publishes no cache version or accepted frontier. The caller supplies an exact
sealed DEVICE capacity copy; HOST validation cannot establish DEVICE content.
15 focused HOST executions and522 original comparisons pass. Actual CUDA
state still allocates the final admitted extent; dynamic state/graph/session,
stream-ordered retirement and new DEVICE fault qualification remain.
[Scope and receipt](CACHE-STORAGE.md).

The additive QSA storage primitive can validate current key/pool/rotary loans
without changing fixed score stride or any accepted frontier.12 focused HOST
executions and432 original shape/launch comparisons pass. Model state still
allocates its final extent; selected C1/128K/KV8 prefill passes, while per-stream DEVICE bound
qualification, allocator/events and fresh model fault/state qualification remain.
[Actual scope](CACHE-STORAGE.md).

The shared [cache byte-storage owner](CACHE-STORAGE.md) publishes capacity/
version only after all per-layer relocations complete. It preserves retained
prefix bytes, refuses live holds, and poisons partial failure/cancellation
while retaining old/new allocations through checked drain/free retirement.
No accepted token/history/model frontier is changed. Six focused HOST CTest
executions and108 original byte/order/peak comparisons pass, including shrink,
same-size and empty resize. The actual CUDA state still allocates its final
extent; model selection, fixed workspace separation and fresh GPU/fault
qualification remain required.

Current read-ahead/gather/reserve ownership additionally passes20 ARM64 Release
and20 ASan/UBSan/LSan controls in the freshly compiled SDK. No accepted state
or cache frontier is inferred from that CPU/build evidence. The subsequent fresh
native/original C1/128K model witness passes2090 whole fields and final pending
metadata,255 accepted rounds and3060 current DEVICE table checks. Original
warmup bank labels are relabelled only; no original state reset occurs. Full
allocation/growth/batching/fault gates remain separate.
[Integration evidence](CUDA-QWEN-PATH.md).

Logical context is now distinct from physical cache reserve through additive
state/cycle/graph/session/execution APIs. The original bench profile admits
262144 logical positions and allocates262151 physical positions; the extra7
never authorize tokens or advance accepted history/frontier. Graph begin checks
both capacities before holds/table mutation; numerical/cache descriptors use
physical stride. Full-window acceptance followed by padding refusal passes
actual C owner/stub controls. Shared reactive retirement remains unchanged.
60 HOST executions/486 original comparisons pass. Fixed full-cache allocation
still differs from original256-row startup/8192-step growth; fresh model/GPU
state, broader allocation and performance remain open.
[Physical reserve contract](CACHE-EXTENT.md).

The [shared read-ahead owner](READ-AHEAD.md) retains sparse row-read futures
under their exact immutable key. Cache eligibility, running retirement and
consumer loans are separate. Eviction never revokes work; release/close retain
buffers through real completion and checked consumers. HOST qualification
does not update KV state or accepted PLE/token history.

The model-wide PLE pipeline now predicts exact next-piece IDs from accepted
raw history plus current input through shared generation/session contracts.
Prediction retains no caller token pointer and publishes no accepted state.
Future keys, cache eligibility, current consumer loans and GPU pinned staging
have separate lifetimes; borrowed model/index/direct queue/common wake remain
live through checked pipeline retirement. Successful commit alone advances
accepted history. Controlled HOST cancellation and deferred reader failure
preserve position7 with no output; actual GPU fault/state qualification remains
open for this new source. Current/future gathers now share each table's lazy
pool. The original also copies raw rows into pinned staging; complete HOST
bytes match its unchanged method. The selected gather now owns read-only file
maps and matches original per-file duplicate-preserving byte/job partitions.
Map views remain borrowed through actual reader/consumer/pool retirement;
failed unmap retains its creator-owned handle. Mapping creates no KV, accepted
history or cache-eligibility update.33 HOST executions/54 original comparisons
pass; transfer placement, broader memory/batching and fresh actual-model GPU
fault/state qualification remain gates. [Mapped gather contract](ROW-GATHER.md).

The original-cycle [multi graph](CUDA-QWEN-MULTI-GRAPH.md) freezes row/cache
descriptors and pinned table prefixes from current state loans at each decode
begin. Same-stream uploads precede numerical consumers. READY retirement permits
reuse with moved cache storage; partial upload or failed draining retains the
entire arena, pin and state hold. No accepted frontier/cache publication is
added. HOST lifetimes pass Debug/Release/ASanUBSanLSan. The source-bound C1
GPU witness passes complete fields, pending metadata and3060 current DEVICE
table checks. Mixed batching, cache growth and model fault/replay gates remain
open; no broader accepted-state contract is inferred from this single case.

The cycle's convolution acceptance method seals privately frozen counts into
a separate bounded DEVICE slice, preserving the original pending Tables.
`accept_begin` and convolution submission do not publish parity or prefixes;
after the complete commit and event are queued, `accept_seal` publishes them
for the ordered successor while retaining one unsettled GPU ticket. A
duplicate refuses; partial upload/kernel failure retains all loans and
COMMITTING metadata until actual drain/poison. Other PLE/KV/history writes
still precede the second event. GPU
cycle/commit and selected-model state qualification remain pending.

The shared [original window commit](CUDA-WINDOW-SHIFT.md) copies accepted
projection prefixes into convolution/PLE tail windows in place. It owns no
accepted-prefix counter, scratch parity, event or rollback. The caller freezes
acceptance before submission and retains exclusive window/control/source loans
through the actual commit frontier. Zero counts preserve all words; a nonzero
immutable guard suppresses all operand access. Model-specific publication and
prefill/decode transitions still require integration with the cycle owner.

The additive [CUDA cycle](CUDA-GDN-CYCLE.md) retains original two-bank,
per-layer scratch/projections and sealed selected-state tables until numerical
completion and acceptance/discard. READY → COMMITTING privately freezes accepted
counts before in-place convolution/PLE commit. After the complete ordered
commit and event enqueue, the core publishes prefix/parity with a separate
unsettled generation; the second checked event settles its GPU fault and
retires its loans. The admitted commit cannot be cancelled/discarded. Failure
poisons dependent rounds after successful drain and retirement,
without rollback or replay. These lifetimes are host-qualified with actual SDK
linking; the selected model still needs real GPU cycle and commit integration.

The [shared pending-row owner](PENDING-ROWS.md) retains accepted global prefixes
by stable stream ID and flips original scratch parity only at the completed
accepted frontier, including all-zero prefixes. Suppressed discard retains
preceding rows; completed execution/discard consumes preceding folds; uncertain
partial work poisons rather than rolls back or retries committed state.
Metadata pins forbid close while the numerical boundary retains table loans.
The boundary copies selected per-layer recurrent/convolution descriptors
independently of scratch parity. This host ownership is now implemented and
original Tables/keep metadata is qualified. The separate CUDA cycle implements
uploads/events; actual model selection/GPU owner qualification, acceptance commit
and final pending numerical state remain open.

The [original multi host packing](DGX-GDN-MULTI.md) emits per-layer selected
committed-state pointers, preceding scratch-bank pending indices and exact
accepted global prefixes. Its `1-cur` result is metadata, not a bank publication.
The C17 round folds previous accepted rows in place before current tree work;
partial failure needs poison/drain, not rollback. Event completion, stable stream
identity, both scratch banks and acceptance remain model-owner obligations. The
current model owner has not selected this path; final original pending state
and the full multi-round cancellation/retirement gate remain open. All34 private
GPU cases compare both complete recurrent/scratch banks, convolution history,
selected pointers and unused rows in bits. Immutable suppression and captured
reset/toggle replays pass all six numerical/sanitizer controls. This proves
operator behavior with caller-held loans; it does not implement owner acceptance
or recover an in-place fold after a partial model failure.

The [original prefill body restoration](DGX-GDN-PREFILL.md) preserves existing
readonly recurrent/convolution input and distinct candidate output ownership.
Its immutable guard suppresses all numerical reads/writes. Restoring register
prefetch adds no accepted-row bank, table sealing, cache policy or publication
path; current stream/event retirement and reactive loan contracts remain intact.
All24 private cases match complete original output/state/scratch bytes, including
guard suppression and reset replay. Fresh 128K comparison also matches all
548 equivalent-frontier fields, with complete raw bytes verified locally. Last
original pending-owner state remains outside that gate; restoring prefetch does
not implement accepted-row banks or publication.

The prepared [original GDN tree/replay numerical entry](DGX-GDN-TREE.md)
preserves delayed folding: previous accepted rows mutate committed states
before the current window; current tree states remain pending unless a chain
explicitly saves a final. Failure drain is not rollback of those in-place
updates. Immutable tables/host descriptors and exclusive mutable states remain
loaned through retirement. Original accepted-row banks, publication and model
integration are still open. The154-case private GPU comparison matches complete
committed/final states, pending folds and replay states in bits, including
empty-stream/broadcast cases. It does not extend preceding128K model evidence
to its last pending recurrent row or implement model-owner publication.

The prepared [host tree planner](DGX-TREE-PLAN.md) produces visiting/slot metadata
only. It owns no recurrent/cache state and commits no prefix. All parent loans
remain immutable through planning; future GPU plans/pointer tables and pending
accepted-row operands must remain pinned through completion. Original delayed
recurrent folding and complete model-state integration remain unimplemented.

The [deferred-flow graph candidate](DGX-DEFERRED-FLOW.md) owns preceding MoE
metadata as a transient activation loan, separate from KV/recurrent/PLE prefix
state. Waiting for PLE input preserves this loan; cancellation keeps the arena,
weights and state hold alive until explicit completion/retirement. No pending
branch is exported as committed state or resumable prefix-cache material.
These are locally tested C17 lifetime contracts; new GPU qualification is open.

The complete TensorFold adapter uses a separate C17 confirmed-window gate.
Early confirmed-token publication does not complete its numerical span: a
matching flow pin survives consumer frame release until `lie_round_complete`.
Cancellation drops queued output and prevents further dispatch, while terminal
observation and destruction still wait for that span to retire. This does not
transfer TensorFold model/cache state into LIE or add resumable serialization.
Provider calls and request futures must be quiescent before adapter destruction.
See [window and adapter ownership](ROUND.md).

The [shared generator](GENERATION.md) distinguishes accepted input position,
prefilled prompt IDs, sampled candidates, published output and the pending token
for the next forward. Only completed valid input windows are accepted. Stop
candidates are sampled but not published. Cancellation between acceptance and
publication suppresses output while the accepted input position can already have
advanced; cancelled requests must not publish/cache that prefix. Failed cleanup
retains execution and output reservations until quiescence. Native output frames
are value copies. This adds no resumable CUDA serialization or prefix restore.

The [C17 keyed sampler](SAMPLING.md) has immutable seed/settings and reusable
scratch, with no advancing RNG state. Its draw depends on completed logits,
absolute position and token ID, so discarded positions cannot consume accepted
draws. This does not serialize a resumable session: pending sampled input,
committed output and future penalty history remain distinct caller-owned state.
The prompt-derived SHA256 seed is not model/checkpoint identity. Selection alone
neither resolves a CUDA state transaction nor publishes a client token.

The [shared CUDA Qwen session](CUDA-QWEN-SESSION.md) constructs state from the
exact borrowed weight store's immutable catalogue and forbids external state
attachment. It owns graph, state, sparse staging and completion together. PLE
jobs and GPU consumers retain their loans through cancellation or failure;
READY follows both status and host-logit completion. Resolution accepts or
discards the entire input window. The accepted position is an absorbed-input
frontier, separate from the next sampled token and committed client output.
I/O/CUDA errors poison the session; checked close retains live resources.
In-process store binding adds no portable identity or CUDA RAM/SSD serialization.

The [CUDA completion bridge](CUDA-COMPLETION.md) owns notification/event
resources only. A notice or timer tick never advances state or releases a loan;
the creator queries actual device completion and handles failure. READY does
not imply callback retirement, so bridge close drains before its borrowed
state stream can be destroyed. The graph fixture now follows this order without
synchronizing the stream at its initial graph-completion boundary. Explicit
state acceptance and all output/I/O lifetime rules remain unchanged.

The [staged CUDA graph](CUDA-QWEN-GRAPH.md) holds one active state transaction,
propagates status through the full text graph and seals after the head. Residuals,
working storage and logits are temporary, outside accepted state. PLE tail and
recurrent/conv candidates use the private bank; cache writes append. READY plus
zero status permits output consumption, then graph retirement releases its hold
for explicit whole-window acceptance. Direct graph attachment checks geometry;
the shared session supplies the exact in-process store binding. Reused scratch does not
preserve MTP replay intermediates or add a portable RAM/SSD snapshot format.

The [CUDA text-session owner](CUDA-QWEN-STATE.md) now keeps recurrent/conv/PLE
candidates in separate banks and accepted KV/index prefixes immutable by the
producer contract. Completion precedes explicit all-window acceptance; failed
or cancelled windows retain the accepted frontier/history. External holds cover
PLE I/O and other-stream consumers. This adds no portable snapshot encoding,
RAM prefix reuse or optional SSD persistence for the new CUDA executor.

The [bounded I/O queue](IO.md) owns dispatch metadata, never model or token
state. PLE read descriptors borrow weights, IDs and staging; cancelled/failed
jobs retain those loans until taken and released. A borrowed result can survive
queue stop while an H2D consumer completes. Gather/history computation does not
publish an accepted frontier or add a persisted-state format. Sparse table I/O
is independent of optional, default-off SSD KV persistence.

[Cross-layer guards](CUDA-LAYER-GUARDS.md) are temporary immutable device status
loans. A failed preceding layer suppresses later numerical reads and candidate
writes while allowing fault bookkeeping. Attention control positions remain
valid and initialized. This neither commits nor rolls back the accepted token
frontier; all candidates and guards remain pinned through device completion,
including cancellation. Status zero alone, before completion, proves nothing.

The [shared CUDA weight owner](CUDA-MODEL-WEIGHTS.md) manages immutable model
inputs, not KV/recurrent prefix state. Consumer pins retain its arenas through
all stream/event completion, including cancellation; captured graphs do not own
their pointers. A poisoned load retains partial storage for explicit drained
retirement. Catalogue verification and packed arena identity do not establish
a portable persisted-state identity or a complete CUDA session format.

[PLE](CUDA-PLE.md) keeps raw token history and normalized convolution tail
immutable while preparing candidates. Explicit accepted-prefix calls materialize
both histories, including rollback with `keep=0`; the model owner must publish
them at one matching accepted frontier together with other layer states.
Failure or cancellation retains buffers until device/I/O completion. The n-gram
table is immutable model data on disk, distinct from optional SSD KV/state
persistence. No CUDA session serialization is added by this component.

[Embedding and final head](CUDA-MODEL-IO.md) produce temporary candidate
activations/logits; neither commits tokens nor mutates prefix/KV state. Their
weights are immutable model data. Head borrows residual/PSS from one matching
completed producer row range. Graphs and cancellation retain all borrowed
storage until drained; numerical faults invalidate the whole candidate.
This introduces no CUDA model serialization or optional SSD persistence.

The [complete attention layer](CUDA-ATTN-LAYER.md) treats residual/PSS output
and appended attention cache rows as one invalid-until-completed candidate.
Attention faults suppress downstream HC/MoE numerical reads and final writes;
MoE bookkeeping becomes invalid. Input residual and committed cache prefix stay
immutable. No frontier is committed, and no rollback/serialization is supplied.

The [original-weight attention branch](CUDA-ATTN-BLOCK.md) appends candidate
KV/raw-index rows and newly complete pooled blocks while preserving the
committed prefix. It changes no token frontier and performs no rollback.
Completion plus zero aggregate status is required before publication; cancelled
or failed submissions retain all buffers until drained. This is not yet a CUDA
model session format or RAM/SSD serialization implementation.

Bounded attention tiles share temporary QSA/attention storage and retain a
sticky device fault across reuse. Their temporary position never replaces the
state owner's committed position. Tiling keeps the full-window cache candidate,
completion and accept/discard boundary; no tile publishes an accepted prefix.

The DGX fork's [weight-input library](WEIGHTS.md) reads immutable model tensors;
its affine4 packing is not a KV/prefix-state representation. State ABI 1 and
the cache defaults below are unchanged. PLE file access remains separate from
optional SSD persistence of inference state.
The [CUDA affine32 operator](CUDA-QMM.md) owns no model/session or prefix state;
its temporary group sums and outputs remain caller-owned until stream completion.
The checkpoint index and typed model configuration likewise describe immutable
inputs; file stat checks and metadata hashes do not supply stable whole-weight
identity for persisted prefix-state compatibility.
The [grouped-expert plan](CUDA-EXPERTS.md) and packed expert weights are likewise
temporary dispatch scratch and immutable model input, respectively. Neither
belongs in a prefix checkpoint. The owner must retain picks, members, items,
counts, rank/hist and numerical buffers through completion/fault inspection;
cancellation cannot free an in-flight plan. No model-state or MTP rollback
capability is added by this operator port.
The [complete MoE branch](CUDA-MOE.md) additionally borrows router rows, logits,
probabilities and output. These are model weights or dispatch scratch, never
prefix state. CUDA Graph capture/replay does not capture ownership of their
allocations and does not create a resumable sequence checkpoint.

The [DeltaNet primitive](CUDA-GDN.md) keeps F32 recurrent and BF16 convolution
input states immutable and produces separate candidate buffers. A decode prefix
replay restores both from the same original state and saved K/V/decay/beta. Saved
projection/scratch is temporary execution data, not a portable prefix snapshot.
Publish candidates only after completion and caller fault/numerical validation;
cancellation or failed submission cannot retire in-flight storage early. This
is not yet connected to the C17 RAM cache or full-model MTP rollback.

The [projected DeltaNet branch](CUDA-GDN-BLOCK.md) keeps those state rules
while connecting original matrix weights. Stacked/packed projection weights and
expanded immutable gate parameters are model input, not prefix-state payloads.
The complete branch still leaves candidate validation/publication to its owner.

[HC writeback/readout](CUDA-HC.md) operates on working residual streams, PSS,
projection scratch and mixed activations. These are temporary graph data, not
KV/recurrent prefix payloads. Exact in-place residual writeback is explicit and
does not authorize mutation of a published checkpoint. Retain all borrowed
storage until completion, even after a failed or cancelled submission.
HC convention detection and F32 scale staging describe immutable model inputs.
The future CUDA model's numerical identity must include its chosen scale/delta
convention; this loading API adds no prefix-state format or restore capability.

The [linear layer](CUDA-LINEAR-LAYER.md) makes the original residual and GDN
input states immutable across the complete composition. Output residual/PSS and
GDN states are candidates: successful device completion and status zero are both
required before any use/publication. A cancelled/failed submission still retains
all storage. Numeric rejection never authorizes committing just one candidate
component. The status word, residuals and expert plans are execution data, not
persisted state. Shared cache/transaction integration remains pending.

[QSA selection](CUDA-QSA.md) produces temporary score-derived token lists,
lengths, sparse flags and status words. They are dispatch data, not persisted
KV/indexer state. A CUDA graph borrows their storage and reads the current
device position; it does not capture or commit a sequence frontier. Invalid
position/nonfinite score status must prevent downstream use and state commit.
The pool/score operator borrows raw indexer keys, a committed pooled prefix and
a candidate pooled suffix; only newly complete blocks can be written. Its image
rotary positions use absolute cache-token history, including the first token of
a partial block inherited across chunks. That history and the text offset must
be included in the eventual CUDA state owner. Status reset/replay does not roll
back dirty candidates or commit a frontier. Pool and every score/selection status
must be zero after completion before use; the guarded selector propagates
producer faults entirely on the GPU. SSD/state serialization is not added here.

The [attention preparation operator](CUDA-ATTENTION-PREP.md) writes only its
new Q/K/V/indexer candidate rows. Int8 KV storage requires the per-32 FP16 scales
and H32 basis identity as part of future CUDA cache state; raw indexer keys remain
BF16. A zero scale is valid, an infinite stored scale faults. The upstream-status
chain prevents partially valid heads from reaching QSA, but does not itself own
completion, cancellation retirement or cache commit. No RAM/SSD serialization
or policy changes are implied by this numerical cache writer.

The [attention reader and output gate](CUDA-ATTENTION.md) keep Q, cache values
and scales immutable. Selected IDs, partials, planner/chunk/aggregate statuses
and gated group sums are temporary execution data. A failing plan/chunk row
suppresses its output; merge/gate numeric rejection is per head and other
candidates can be dirty. The aggregate downstream gate prevents their use on
the same stream. Completion plus zero statuses remain mandatory for publication;
graph replay does not own buffers or roll back/commit a state frontier. No
change to RAM defaults or optional SSD persistence follows from this reader.

RAM prefix retention is **enabled by default**, with a lazy 4 GiB budget shared
by consumers of each core instance. HTTP and `synapse-lie-bench --suite core`
use the same implementation; separate processes do not share a RAM store.
`--prefix-cache-mib N` changes the budget; `0` explicitly disables retention for fresh-work comparisons. The normal
per-sequence KV/recurrent working state is still required when retention is off.
Only optional SSD persistence defaults off. SSD is not implemented yet: no
persistent-state directory is created, scanned, read or written by this cache.

The generic C17 `lie_state` component contract owns section validation, overflow
checks, host allocation, immutable payloads and capture/restore coordination.
`src/models/qwen_flash_state.c` owns Qwen AR component geometry independently
of the device platform. `src/prefix_cache.c` owns lookup, admission, lifetime,
LRU eviction and accounting. The transitional adapter only binds model fields
and performs completed host/HIP copies; it does **not** call Gufo's snapshot
serializer or store an opaque Gufo snapshot. Its explicitly selected access
variant changes three friend declarations in two independently fetched headers,
with separate source/build hashes. Active execution storage and forward math
remain delegated; this does not claim an autonomous C model executor.

## Implemented RAM contract

- Eight immutable checkpoint slots, bounded by the configured total bytes.
  Account the allocation containing descriptor and payload; allocator/driver
  overhead and active sessions are separate. Allocation is lazy. Evict idle LRU
  entries before capture, so retained plus in-progress capture fits the budget.
  Oversized checkpoints or a failed host allocation skip optional retention.
- Capture at most once per request, at its largest completed chunk boundary,
  or the entire prompt if shorter than a chunk. Match exact physical token IDs.
  Reuse the longest stored prefix; never trim a longer recurrent state. A short
  unaligned checkpoint serves only an exact hit, preserving chunk shapes on
  extensions. Similar strings or client conversation IDs are not cache keys.
- Each model open has a process-local domain. Same domain, context/chunk,
  component representation and shapes are checked before restore mutation.
  Because entries never leave the live model instance, they cannot cross model,
  device, build or process reopen. This is not a stable disk compatibility ID.
- A recipient is an empty independent sequence. Sampling, seed/RNG, penalties,
  output parsing and transport state belong to the new request. Only pre-decode
  confirmed text prefixes are captured. MTP/vision states are refused.
- The C model representation includes physical tokens, host logits, n-gram
  history, PLE history, convolution and recurrent state, attention K/V,
  chronological unpooled index keys and pooled block keys plus their frontier.
  Ring wrap is handled by the binding, not exposed in the core payload.
- The existing single device owner performs completed transfers. Owner-only
  entry mutation pins the selected checkpoint until the synchronous call ends;
  cancellation is latched and borrowed storage stays alive through completion.
  There are no extra engine threads. No HIP error may become a cache miss:
  failed mutating restore poisons the runtime and retires affected work.
- Cache policy is shared by every core client. `lie_core_options_init` selects
  the RAM default; explicitly setting `prefix_cache_bytes=0` disables it. A
  provider without component-state support refuses enabled cache at readiness;
  it does not silently ignore the requested policy. Pristine reference builds
  must use explicit RAM-off settings.

The `.157` headless, Debug and sanitizer fixtures exercise ownership, isolated
clones, budgets/eviction, incompatible domains, faulty providers, cancellation,
Chat/Responses usage and direct bench graphs. Device qualification passes the
[predeclared GPU protocol](STATE-GPU-PROTOCOL.md), with [full results](STATE-GPU-RESULT.md)
through 128K and C8. CPU results remain NOT-INFERENCE.

## Optional SSD persistence — required feature, explicit opt-in

The user requires an optional SSD save/restore facility in addition to in-memory
prefix reuse. The ordinary per-sequence attention KV already used by inference,
retaining a reusable frontier across requests, and persisting that frontier across
process restarts are distinct capabilities. RAM reuse is implemented as described above; restart persistence remains pending.

- SSD persistence is **disabled by default**. In-memory reuse must work without
  it. Disabled means no persistent-state directory creation, scanning, reading or
  writing; no implicit spill to disk when RAM becomes scarce.
- Enabling the persistent store requires an explicit server option. Expose its
  directory and disk quota, independently of the RAM-cache budget. CLI spelling
  and config schema are not frozen yet; there is no working SSD flag today.
- Use only a LIE-owned private directory (proposed default when enabled:
  `$HOME/.local/state/synapse-lie/sessions`), never discover or reuse DS4 caches.
  State is sensitive conversation-derived data; use private directory/file
  permissions. Persistence does not imply encryption at rest.
- Save/restore complete compatible hybrid state, not an attention-KV-only dump.
  Restart reuse, bounded staging/I/O, atomic writes, eviction and admission retain
  the lifecycle and validation gates below. SSD reads/writes must not block the
  HTTP loop; no per-token disk writes or unbounded background queue.
- Disabling persistence stops using the store; it must not implicitly delete
  existing files. Explicit cleanup may affect only eligible LIE-owned entries,
  never an in-flight/pinned payload or another application's state.
- Benchmark RAM reuse, SSD restore and recomputation separately. SSD support is
  a required capability, not a promise that restoring is always faster or that
  active-state paging/weight streaming is supported.

Required configuration semantics, with spelling to be frozen during implementation:

| Control | Required behavior |
|---|---|
| RAM prefix budget | Enabled by default, 4 GiB; explicit byte limit; zero disables retention; eligible idle entries can be evicted before admission refusal |
| SSD enable | Explicit opt-in, default off, independent of RAM retention |
| SSD directory and byte quota | Private LIE-owned path, validated quota; no implicit discovery of another engine's store |
| Capture/read staging and queue budgets | Bound resident bytes and concurrent I/O jobs; reserve space before capture/read and retain buffers until completion |

The implemented C cache manager is shared by HTTP, direct benchmark and future
chat/eval clients. SSD will consume the same C-owned components through a new
versioned disk codec, with bounded staging and explicit identity admission.
It must not reintroduce a backend-owned opaque serializer.

## Two distinct kinds

`prefix_checkpoint`: immutable model frontier at an exact list of processed
physical tokens. A new request gets its own sampler/RNG and parser state.

`resumable_session`: model frontier PLUS exact continuation state: sampler
configuration, RNG/draw state, penalties/history, accepted-but-not-emitted token
bytes/UTF-8 remainder, stop matcher/parser, tool-call state and turn metadata.
Predictor/controller state must be saved or reconstructed by a specified replay.
No exact resume claim if any of these are omitted.

Qwen Flash Next is hybrid. LIE must own and capture its token history, logits,
attention KV, recurrent/SSM and convolution state, positions and, when supported,
MTP carry/history/rollback and controller state. Sampling/RNG must be included
explicitly for resumable sessions. The implemented AR checkpoint uses the C-owned component contract above.
Future modality components require an explicit version and qualification. See
[BACKEND.md](BACKEND.md).

Gufo `SessionSnapshot` and external `SamplerState` were audited as coverage
references. Neither Gufo v14 nor DS4 native19 is an accepted LIE payload. The
current RAM representation has no file reader or byte import API.

MTP identity includes the predictor weights/configuration and arithmetic policy.
Only verified target tokens define the reusable frontier. Draft/rollback state
and acceptance-controller history must be captured or reconstructed explicitly;
accepted output waiting for network credit belongs to resumable-session state,
not a new request's prefix checkpoint. No unverified draft may enter a checkpoint.

Vision identity includes consumed-image content, preprocessing/encoder identity,
image placement and physical/rotary positions. Text tokens alone are insufficient:
two requests can have identical image placeholder tokens and different pixels.
The inspected Gufo snapshot requires matching images attached at restore and
does not serialize pixels. A resumable SSD session therefore needs bounded owned
image material or an explicit caller-supplied matching-input contract; persisting
the opaque model payload alone cannot promise autonomous multimodal restart.
Choose and qualify this contract before enabling image-state persistence.

## Proposed on-disk framing (must be frozen and tested before writer code)

Little-endian envelope with magic, envelope version, fixed header length,
kind, total length, metadata length, token count, payload length and checksum
algorithm. Bounded canonical metadata and LE int32 token array precede a
LIE-owned, versioned component payload with an explicit layout contract. It
needs its own stable identity and qualification, not reinterpretation of upstream
bytes or a dump of the in-process C struct. Unsupported cross-engine state is refused before mutation, unless
an explicit versioned migration is implemented and qualified. SHA-256 covers the
declared metadata + tokens + payload; lengths, coverage and identity must validate
before restore admission.

Compatibility identity must cover full weight/shard identities and quantization,
model config, tokenizer vocabulary/normalization, actual template/reasoning mode,
physical/rotary positions and RoPE settings, context/prefill/execution policy,
state dtype/representation, backend payload version and relevant arithmetic
build identity. No promise of cross-HIP/CUDA, quantization, capacity or build
portability. Model publisher terms remain separate from the state format.

## Write/restore lifecycle

1. Only the device owner selects a completed, confirmed frontier. No in-flight
   kernel may reference captured storage. Retain it until immutable host capture
   completes. Enqueue bounded disk work, not a full write on every token.
2. Write a same-directory exclusive temporary regular file; check ownership,
   reject symlinks/hardlinks, bound lengths and space. Flush data with fsync,
   atomic rename, fsync parent. Intended durability: acknowledged commit survives
   process restart and ordinary power loss subject to filesystem/device guarantees.
3. Read/validate the entire bounded candidate into controlled staging before GPU
   upload. Corruption, incompatible identity or missing file => clean miss then
   prefill. After a mutating restore is admitted, any failure is fatal to that
   session, NOT miss-and-forward. Record read/deserialize/transfer separately.
4. Account logical/allocated SSD bytes and staging memory. Idle-cache eviction
   cannot remove a payload still pinned by an in-flight reader/capture.
5. A longer recurrent state cannot be trimmed to an arbitrary common prefix.
   Reuse only exact checkpoint frontiers, otherwise select an earlier valid
   checkpoint plus replay or recompute. Tool/template boundaries use processed
   tokens, not similar visible strings.

## Required validation before enabling

Disabled mode with zero persistent-store I/O, RAM-only reuse independent of SSD,
explicit enable/path/quota validation, private permissions and no deletion on
disable; same-process and restart save/resume, isolated clones, exact future
continuation, AR and then MTP rollback, corrupt/truncated/oversized/foreign files,
atomic-write failure phases, interrupted workers, quota/eviction races and incompatible model,
template, context, dtype and payload versions. Benchmark restore wall time,
transfer and avoided prefill against recomputation; SSD is not assumed faster.
Active-state paging and weight streaming are explicitly outside this version.
For vision include different pixels with identical placeholder tokens,
preprocessing/encoder changes and missing restart inputs. For MTP include
different predictor identity, rejected drafts, rollback and queued accepted
output. Disabled capabilities refuse before restore mutation.

## Responses request state

Stateless Responses requests normalize into the same owned chat history, job
and flow. No new recurrent-state store or parallel model scheduler is created.
The UI independently retains the tool policy; the core owns a bounded normalized
copy, and the HTTP adapter releases its parsed input after admission.
A text stream may hold a bounded final response projection while its current
flow loan stays pinned through write completion. Typed response terminals do
not change the dispatch frontier, accounting or cancellation ownership.
