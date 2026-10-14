<!-- SPDX-License-Identifier: MIT -->
# Native resident GPU arrays — source only

This increment follows `b581f9c7`. It is uncompiled and untested. The owner's
repeated instruction postpones configuration, builds, HOST/sanitizer and SDK/
GPU/model checks until functional conversion is complete. It establishes source
ownership and consumer wiring, not whole-engine parity or a performance result.

The algorithm reference is the independently frozen TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, Qwen CUDA `weights.py` and
`reader.py`; recipe `4c0dea8ebe93a1d445d6a716b5a38995ff6e9362` is unchanged.
Derived preparation/source algorithms retain the existing Apache-2.0 notices;
the shared C17 ownership and ABI are first-party MIT. No upstream, Python or
HTTP type enters these contracts.

## Persistent ownership and acquisition order

The native weight store owns an admitted, finite registry of independent GPU
allocations. It pins the same queued model-wide memory parent as preparation,
source and inference. Group IDs and catalogue layouts remain metadata checks;
native group spans have no device pointer and allocate no arena. Legacy stores
still use their historical arenas and cannot be confused with native arrays.

Embedding words, scales and biases allocate individually before their original
Reader upload. Packed fragment/tiled matrices allocate each destination plane
at the corresponding GPU pack. HC scale, GDN and attention parameters, PLE
parameters, MTP norms/FC and draft head/map retain independent owners. Router
construction uses the original GPU BF16 cat of routed rows and the separately
dequantized shared row; expert packs and gate/up dimension3 stack retain their
original order. Numerical kernel bodies are unchanged by this increment.

DELTA norm preparation retains BF16-to-F32 cast, source retirement, distinct
destination acquisition, F32 add-one and intermediate retirement. Stage-specific
validators inspect only operands consumed by that stage, permitting the later
destination acquisition and earlier raw retirement. The combined facade still
validates the entire binding before its first submission. SCALE retains one
cast without an unused intermediate.

GDN's original BF16 norm and PLE's BF16 conv adopt the actual immutable Reader
allocation. A named ReadAhead cut transfers out of its packet through optional
`detach`; direct Reader allocations transfer out of their source slot. Neither
transfer copies, frees or waits. A cut's original upload event wait and consumer
record_stream were installed by `take`; its memory/queue parent remains pinned
by the persistent store. Packet/source close cannot free a transferred array.
Failure before successful transfer preserves the exact source loan and output.

Registry slots are retained before fallible GPU acquisition/transfer. Failed
startup publishes no ready group and keeps every successful allocation through
checked close. Cold resources retire first, then the compute queue, then each
still-live persistent array. Failed retirement retains the exact allocation and
weight handle for retry. Native per-group unload remains refused: this is one
complete store with shared dependencies. Consumer pins forbid close, and graphs
borrow immutable arrays through completed/failed draining of their own work.

## One global frequency array and actual inference bindings

RoPE keeps the original CPU F64 arange/negation/division/pow, separate F32 cast
and completed GPU upload after head/draft and before MTP. Completed frequencies
transfer from the preparation scope to `global.inv_freq` without another GPU
operation. Every decoder attention and MTP attention aliases that single array;
there is no native per-layer D2D frequency copy. Scalar libm versus installed
Torch CPU dispatch still needs the deferred numerical acceptance.

Native branch `parameter_arrays[0..3]` hold GDN conv/A_log/dt_bias/norm or
attention q/k/index-query/index-key scales. Attention slot4 borrows global RoPE.
PLE slots0..3 hold key/query/conv norms and conv weights. Checked metadata
projections select these actual arrays or the historical composite slices.
Serial GDN, original replay, graph construction, attention/index scoring and
collective PLE forward now use those projections in source. No extra inference
worker, queue or reactive scheduling claim is introduced.

These public weight structures and the appended optional ReadAhead callback
require rebuilding every source consumer together. Old binary objects are not
interchangeable. Zero initialization preserves the legacy preallocated profile.
Executor/HTTP and persisted prefix/cache formats are unchanged.

## Admission and observability

For the supported metadata domain, registry capacity is
`20 + 39*layers + 10*ple_count + (mtp ? 60 + 4*selected_draft : 0)`.
Global arrays comprise embedding3, head3, mixer13 and frequency1. Each decoder
has two HC sets of13, branch6, parameters4 and MoE3. PLE has6 matrix planes and4
parameters. MTP adds FC6, norms2, layer39 and mixer13; a selected draft adds3
head planes and1 ID map. Frequency aliases add no slot or byte charge.

The loading plan admits store plus registry HOST metadata separately from cold
context storage; it retains a conservative packed-layout resident bound plus
one128-byte frequency array. The original capacity estimator remains distinct.
Actual store `device_bytes`/peak count successful persistent requested extents,
including adopted raw cuts and frequencies once; they are not CUDA process
memory, allocator rounding, free memory, residency or successful-fit evidence.

`lie_cuda_qwen_weights_arrays_snapshot` reports native profile, allocated slots,
live array count/bytes, registry capacity, store/registry metadata and actual
bindings to a still-live global frequency allocation. Failed acquisition can
leave an empty slot; failed close can retain fewer live arrays. Preparation's
persistent-frequency counters become zero after successful transfer because
the weight store now owns that allocation. Counts never prove GPU completion.
These APIs add no HTTP metric and do not invent measured benchmark fields.

Original capture/private-pool behavior is now integrated in separate shared
source; creator retirement resolves allocation origin for transferred upload
cuts. [Runtime source](CUDA-GRAPH-CONTEXT.md). Remaining functional conversion
is installed tokenizer/Triton LSE/XGrammar artifact integration. Grouped
lifetime/sanitizer, physical resource, numerical/intermediate/launch and matched
long-context performance checks remain deferred; prior results qualify only
their recorded sources. Vision remains with its separate fork.
