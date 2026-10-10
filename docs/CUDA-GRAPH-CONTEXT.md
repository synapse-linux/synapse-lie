<!-- SPDX-License-Identifier: MIT -->
# Original graph context and private pools — source only

This source increment follows `57c2bb25`. Configuration, compilation, HOST/
sanitizer, SDK/GPU/model and performance checks remain postponed by the owner's
repeated instruction until functional conversion is complete. Source wiring is
not installed-runtime or whole-engine parity acceptance.

References are frozen TensorFold `17c73e189f5e6a5304cda7ea37f086f9c49b4788`
Qwen `Graphs._capture`, `forward`, `mtp_forward`, `warm`; recipe
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`; and official PyTorch
`9186a08b2c12b534aa935ca92e3f94834939c06a` `graphs.py`, `CUDAGraph.cpp` and
the already retained caching allocator. Small graph references and complete
licenses/provenance are independently retained under
`third_party/pytorch-9186a08b2c-graphs`; they are not compiled dependencies.
New resource/context control is C17, independent of model and HTTP.
[Source-only checkpoint receipt](benchmarks/2026-10-08/original-graph-context-source/checkpoint.json).

## Actual context sequence

The serial primary creates one admitted graph context/private-pool identity
when graphs are enabled. Main and MTP keys share it; the lazy AR twin still has
no graphs. The CUDA memory parent admits compute, upload and lazy capture queue
metadata; the graph context pins that same parent. Capture creates no worker.

A missing key first performs the existing exact eager compute warmup on the
compute queue. Its reactive layer progression and existing completion bridge
remain. Once that work retires, one owner dispatch performs the original outer
device synchronize, lazy capture-stream acquisition, context device synchronize,
cache empty, private allocation routing and thread-local BeginCapture. The
original context contains the second pre-capture synchronization: the complete
outer-plus-context sequence therefore has three device barriers per successful
new capture, including the outer post-capture synchronize.

Only capturable numerical enqueue bindings switch to the capture queue, including
serial GDN's explicit resource enqueue override, main/MTP buffers and model
views. The immutable resource/memory/completion queue stays unchanged. Body work
records within that single dispatch. EndCapture removes private routing, records
node metadata and instantiates with original AutoFreeOnLaunch/UseNodePriority.
Like original keep_graph=False, the raw graph is destroyed after instantiation;
the executable and pool reference remain. Bindings restore on success or failure.
After a successful body/end, the outer device barrier precedes the first replay.
Replay submits on the ordinary compute queue and adds no per-replay barrier.
Original graph warm now also selects its final device-wide synchronization.

Python GC has no callable equivalent in C17: graph records and executables have
explicit retained owners, so their destruction cannot reenter a live capture.
The original Torch HOST-cache empty sees an allocator absent from this C path:
LIE's pinned HOST buffers are explicit live owners or already physically freed,
not retained idle HOST-cache blocks. No HOST allocation or random-generator
operation is introduced inside the selected static text compute. Installed
allocator/RNG/optional shape branches remain acceptance boundaries.

## Shared private allocation policy

The existing native C17 cache allocator now tags segments by private domain as
well as allocation queue and small/large class. Domains share the same finite
parent byte/block/segment admission and native rounding, best-fit, split and
coalesce policy. Default and private free lists do not borrow each other's
addresses. Sixteen admitted identity slots use generation-checked tickets;
identity slots cannot be reused while their old segments remain retained.

Begin retains one graph reference before CUDA capture; end removes routing
without releasing that reference. All main/MTP captures use the same identity.
Empty-cache cannot release a referenced private segment even when its temporary
allocations retired. Default large/small release precedes freeable private
small/large release. Last graph destruction releases the reference; exact live
allocations can still retain that freeable domain. A recoverable allocation
failure inside capture avoids forbidden cache/event draining; no captured free
or default-pool fallback is invented.

Event polling/waiting is suspended while capture is open. Cross-queue frees
defer event insertion; stream uses added solely during recording retire with
the capture, while older uses keep concrete event retirement. New preparation
worker borrows are refused inside a live capture. CUDA segment acquisition uses
the original temporary relaxed capture-mode guard and restores that mode even
after allocation failure. Actual default/static compute still uses its already
retained arrays; no synthetic private allocation is created just for counters.

Creator retirement resolves the stored origin queue. This also completes the
previous raw-cut transfer lifetime: a ReadAhead cut allocated on upload can
remain in the persistent weight store and later retire against that original
queue, with its recorded compute consumer intact. Retirement is ownership
transfer, not GPU completion. Actual replays must drain before destruction.

## Failed ownership and observability

Partial context/capture/instantiate/raw-graph destruction retains exact handles,
parent pins and private references. Abort queries the actual capture stream,
ends or re-queries invalidated capture before allocator/drain work, and retains
uncertain results for retry. Executables and any failed raw graph retire before
the corresponding private reference. Context closes only after every reference;
the memory parent later drains/closes all owned queues and cache segments.

Graph context snapshots report actual successful barrier/capture/replay returns,
retained references, capture/failed state and context HOST bytes. Allocator
private state is parent-wide and reports handles/references/scopes and actual
reserved private segment bytes. It is distinct from the context's own reference
count, and none of these counters proves model/GPU completion or memory fit.
Serial graph snapshots append this runtime state; every consumer must rebuild.
Graph plans include context and enlarged entry metadata; CUDA SDK opaque graph,
exec and stream storage remains excluded. HTTP and persisted State are unchanged.

Remaining functional work is installed tokenizer/template, Triton LSE and
XGrammar artifact integration. Grouped focused lifetime/failure/sanitizer,
capture/intermediate/model acceptance and repeated matched long-context PP/TG
remain deferred. No current performance or whole algorithmic parity is claimed.
