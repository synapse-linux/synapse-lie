<!-- SPDX-License-Identifier: MIT -->
# Original indexed CUDA capacity policy — source only

This increment follows `c8253a19`. It is uncompiled and untested; configure,
build, HOST/sanitizer, SDK/GPU/model and matched performance campaigns remain
deferred by the owner's repeated instruction until functional conversion is
integrated. Source wiring is not numerical, physical memory-fit or performance
acceptance. The existing frozen TensorFold source, recipe, models and earlier
qualified evidence remain unchanged.

The algorithm reference is TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, `cuda/capacity.py`,
`cuda/geometry.py` and `families/qwen4_exp/cuda/engine.py`, recipe
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`. Derived implementations retain
Apache-2.0 and pre-0.6 MIT notices in `third_party/tensorfold-v061-path`.
New C17 ABI, finite representation, source ownership and admission boundaries
are first-party MIT. No Python/Torch/upstream type enters the shared core.

## Shared policy and model geometry

`capacity.h`/`src/capacity.c` supply the shared model/platform-independent
`make_plan`, `choose` and receipt policy. A borrowed immutable metadata callback
returns cache/workspace bytes at a slot count; it must be monotone and perform
no resource acquisition or model forward. The callback/context survive every
plan/receipt call. Checked arithmetic refuses results beyond the C17 uint64/U32
contract rather than silently wrapping Python's arbitrary-size integers.

Planning preserves original binary-search midpoints, initial startup refusal,
explicit-context native/nonfit refusal, default-context page retention and the
largest fitting restart window. Optional peer rows must have identical native,
requested and explicit settings; their fitting/largest windows use the rank
minimum. This metadata policy is not a tensor-parallel execution implementation.

`qwen_capacity.h`/`src/models/qwen_capacity.c` project original MLX world1
metadata. Header transforms skip disabled MTP and vision, count mapped n-gram
payload separately, pad U32/I32 code rows to 64, apply original F32 norm/A_log/
dt_bias sizes and duplicate the full estimated head when MTP is loaded. Weight
groups use the original first `layers.N.`/`blocks.N.` numeric substring, including
shared main/MTP group keys and significant leading zeroes; other tensors group
by their complete name. Temporary grouping metadata is bounded by the index
tensor limit and released before return. No weight payload, map, hash or SDK
query occurs.

Serial geometry uses the original indexed `gdn_geometry` with 64 estimated
verify rows and `KEEP_SERIAL+1=5`, even when actual serial buffers have a smaller
row bound. It includes both States' K/V arrays, retained recurrent/tail state,
MTP, prefill row coefficients, bounded sparse-attention chunks and compressed
index blocks. Multi-stream coefficient source uses original keep8/first256 and
shared rows; the currently selected native client remains serial/C1. Precision
changes row bytes using the original BF16 or quantized scale formula.

The receipt has these original meanings:

| Field | Estimate |
| --- | --- |
| `weight_bytes_estimate` | Sum of transformed resident headers |
| `loading_bytes_estimate` | Three times the largest transformed layer/group/tensor |
| `cache_workspace_bytes_estimate` | Geometry at logical window plus speculative reserve |
| `startup_peak_bytes_estimate` | Resident plus loading |
| `serving_peak_bytes_estimate` | Resident plus cache/workspace |
| `total_bytes_estimate` | Resident plus maximum of loading and cache/workspace |
| `mapped_table_bytes` | Reclaimable component payload, counted once |
| `full_mapped_working_set_bytes_estimate` | Total plus mapped payload |

## Selected native serial client

The SDK serial benchmark source selects this policy. `--context N` now means
the original logical prompt-plus-reply window. `depth+1` positions are added to
physical State capacity, including depth0's one reserve position. Both admission
geometry and actual full-State resources use that same physical capacity;
native/context limits still apply to the logical window. Earlier serial fixture
builds keep their recorded physical-context convention and legacy behavior.

Metadata-only planning uses the declared benchmark budget, or an explicitly
unobserved unlimited estimate when `--plan-only` omits it. Execution source
recalculates the choice against the minimum of declared and observed available
memory before loading weights. The existing shared CUDA observation exposes
its raw host/device counters with no extra device query. On unified memory,
MemAvailable supplies original reclaimable table-page room. Discrete memory
checks original host staging room: 2 GiB default reserve or the explicit original
host reserve. Observation snapshots and exact installed query semantics remain
part of final SDK acceptance.

The shared GPU pool receives the selected effective budget. Component/ReadAhead
owners retain their finite metadata/loan/segment bounds and checked retirement.
The sum of all possible run lifetimes remains in
`conservative_resource_bound_bytes`; it does not replace original startup fit.
For this native source branch, `accounted_bytes` is explicitly scoped as the
original model capacity estimate. It is neither allocator/RSS measurement nor
the complete conservative resource bound. Legacy flows retain their accounting.

The JSONL `capacity` record distinguishes metadata-only/unobserved planning
from the later memory-observed admission. After State and before graph warm,
the serial engine receives the exact selected receipt budget and total estimate
for best-effort table locking. The old client subtraction of table-reader
temporaries is omitted here: original staging and serving peaks already express
the distinct phases. Per-table lock payload and retained mapping owners remain
with the shared PLE pipeline.

Explicit prefill rows are supplied from `--chunk`, matching an original fixed
configuration. If omitted, the native serial client uses the shared parser for
`TENSORFOLD_PREFILL_ROWS`: blank selects an automatic baseline of 2048 rows;
a trimmed ASCII decimal from 256..16384 fixes the original row override. Explicit
`--chunk` takes precedence. Legacy clients keep their prior default of 256 rows
and ignore this new native selection. The explicit benchmark extension admits
1..65535 rows, with the same finite buffer contracts; the original environment
range stays 256..16384.

### Original idle prompt workspace source selection

`lie_qwen_capacity_prompt_choose` translates frozen `prompt_plan.choose` in
the shared model core. It consumes a baseline receipt/geometry at 2048 rows and typed
capability/configuration facts. Only SM12.1/world1/text/non-FP8/affine4-group32
with exact shape `(2560,512,10,640,4,320)` considers 4096 rows. Extra workspace
equals 2048 original per-row coefficients. If
`max(startup_peak,serving_peak+extra)<=budget`, it returns 4096 rows, complete
4096-row workspace bytes and a receipt with enlarged cache/workspace/serving/
total/full-mapped estimates. Otherwise it returns 2048 rows and the unchanged
receipt. It preserves logical window, physical slots, largest/resident windows
and mapped-page decision. It acquires no resource or SDK observation.

After memory admission, actual client source observes current device capability
only for automatic rows. An accepted expansion replans concrete serial scratch,
warm/graph/control envelopes and PLE forecast bounds before any weight/pipeline
resource construction, then restores the baseline capacity plan and publishes
the enlarged receipt. It does not shrink/refit the context or recompute the
original table-page decision. Serial State/twin share the selected prompt
buffers; subsequent prefill and read-ahead use those actual row bounds.
Explicit rows bypass both the chooser and capability observation.

Metadata-only planning stays at 2048 with `idle_workspace_decision_pending=true`
for automatic rows and performs no device call. The later memory-observed
`capacity` record publishes selected `prefill_rows`,
`prompt_workspace_bytes_estimate` and `idle_workspace_expanded`. Workspace 0
means no automatic expansion, not absence of ordinary prompt buffers.
Source is uncompiled/untested; physical buffer/capture/model acceptance remains.
No external draft model, vision, EXL3/NVFP4 or TP splitting estimate is selected by
this MLX world1 scope. Their separate implementations/owners retain their gates.

## Remaining work and acceptance

Independent GPU parameter/shared-frequency ownership is integrated in source;
the loading plan separately admits its persistent registry metadata. Original
capture context/private-pool source is now integrated and adds its finite
metadata/queue admission. Installed tokenizer/Triton LSE/XGrammar artifacts
remain functional work; installed capture/allocator acceptance is deferred.
Automatic original
idle prompt workspace is integrated in source and needs deferred acceptance.
After those functional blocks, grouped capacity boundaries/lifetimes/overflow,
HOST/sanitizer and installed SDK/original-model checks must qualify these
sources. Then repeated matched original/native cold/warm long-context PP/TG
must establish numerical and performance behavior. A 1M storage shape or this
estimated receipt does not establish actual model fit or quality.
