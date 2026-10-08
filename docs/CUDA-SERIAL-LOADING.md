<!-- SPDX-License-Identifier: MIT -->
# Original serial cold loading

The frozen original `qwen4_exp/cuda/engine.py`, `weights.py` and
`qwen4_exp/host_table.py` are authoritative at TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. This scope is text MLX world1.

The Reader algorithm reference is frozen `src/tensorfold/cuda/direct_read.py`.
Its original distribution is Apache-2.0 with retained MIT and third-party
notices; `third_party/tensorfold-v061-path/{LICENSE,NOTICE,LICENSES}` and its
815-file manifest remain authoritative and unchanged. New C17 ABI, ownership,
resource admission and error handling are first-party MIT. No vendor or
numerical source is changed by this checkpoint.

## Required original order

The unqualified native source block now connects the complete original
Reader/ReadAhead/GPU preparation sequence to the SDK serial client. Its shared
coordinator also selects GPU calibration, two-layer events, checked deferred
PLE startup and draft/global RoPE/MTP ordering.
Native deferred startup now selects separate shared words/scales/biases maps
per shard and first-use whole-file gather maps. Its page readers/locks borrow
the component views, with original forward rollback and exact retained intervals
on failed unlock. Earlier legacy/fixture mapping descriptions below retain their
historical scope and do not qualify this new source.
[Current native contract](CUDA-NATIVE-WEIGHT-LOADING.md),
[primitive scope](CUDA-WEIGHT-READ-AHEAD.md). Build/tests are deferred at the
owner's explicit request until remaining functional conversion is complete;
previous qualified controls do not qualify these changed sources.

The native SDK serial source also selects shared original capacity admission:
header-transformed resident weights, loading equal to three times the largest
group and original indexed cache/workspace geometry. The receipt admits
resident plus the maximum of startup staging and serving geometry. Reclaimable
mapped payload and conservative all-run owner bounds are separate. Before cold
loading, observed available memory refines the declared budget; the resulting
budget/total estimate reach engine page locking after State construction.
Native `--context` is logical, with `depth+1` extra physical slots. This is a
source integration, uncompiled/untested. Original automatic idle workspace is
also connected in shared source and native serial resource/prefill wiring. GPU
array ownership and grouped installed SDK/model acceptance remain.
[Capacity contract](CUDA-CAPACITY.md).

Depth determines whether MTP weights and draft-vocabulary selection are loaded,
including when a request later chooses AR. Depth0 omits MTP loading; positive
depth AR retains the primary MTP model and uses the lazy independent serial
twin. `lie_qwen_model_weights_bind_load` now makes this choice in the shared
core. `checkpoint_config()` preserves the copied checkpoint capability;
`config()` reports effective bound modules for all State/workspace consumers.
Depth0 skips MTP/draft binding and unused draft selection/artifact reads.

The earlier qualified bounded loader described below remains a separate
historical/fixture path; the current native path has its own untested source
contract above. Original outer weights order is embedding, each decoder with its attached PLE,
final mixer, main head, draft head/IDs and MTP. The shared
`lie_cuda_qwen_weights_load_text` now selects that outer component order for the
serial bench. It holds embedding's global arena unpublished through decoder
loading, then fills mixer/head at their existing offsets before publishing
group0. It admits the complete packed/temporary/staging envelope before reads.
Creator callbacks before named components support cancellation and the future
PLE page submission point; reentry cannot load, unload, pin or close the store.
Failure retains concrete partial storage through checked stream retirement.
Component readers/packing/uploads remain the existing bounded group path;
this outer ordering alone is not the complete original cold algorithm.

With prefetch enabled and mapped host tables, PLE construction starts table
reads while weights continue loading. The loading owner waits every submitted
read, also on failed loading, and propagates errors before complete Engine
State construction. Array order is all shard words, then scales, then biases:
buffered 16 MiB spans over eight readers, filling the host page cache without
uploading the whole tables. Sparse request read-ahead is separate.

After complete State construction, the engine deduplicates tables by identity,
sums payload bytes and computes `room=capacity_budget-total_bytes_estimate`.
Only if room covers the whole sum does it attempt best-effort page locking.
Each table rolls back earlier component locks if a later component is refused.
If no background reads were submitted, startup prefetches at this point before
locking. Graph warm, synthetic prompt warm/reset and prefix cache follow.

## Shared C core and actual acceptance

The original generic Reader byte flow is now C17 in `src/direct_reader.c`, with
an isolated CUDA allocation/copy/event backend in the resident weight owner.
Device reads use exactly two lazy `64 MiB+3*4096` pinned allocations and aligned
64 MiB logical pieces. Reuse waits only the previous event of that slot; each
successful CUDA copy creates/records a new event as in the original. Uncertain
copy/record failures retain the source through checked concrete-stream drain.
Only EINVAL from O_DIRECT open/read selects sticky buffered fallback; Linux
fallback allocates the entire logical range pageable and its copy is blocking.
No per-piece stream fence is added on the direct path.

Host reads preserve aligned expanded spans, optional pinning, unpinned
eight-byte alignment clones and pageable fallback. Creator-held borrows and
checked allocation loans retain the reader across foreign I/O callbacks.
Close refuses outstanding users; failed releases/drains retain concrete
allocations for retry. Independent read-only descriptors reopen the already-
owned inode through `/proc/self/fd`, rather than a replaceable checkpoint path.
Immutable extent/stat checks add the existing LIE source-lifetime guarantee.

`load_text_direct` selects that algorithm for the actual embedding's three raw
planes. The shared `load_text_tables` facade and serial benchmark now select
this entry. Embedding avoids the old full CPU matrix staging and immediate
stream drain; its original two slots persist through complete weight loading
and retire before successful return. Resident bytes remain identical to the
legacy loader. The metadata-only reader plan includes both complete slots and
the largest complete embedding-plane fallback before source access; the client
adds it to its admitted envelope and reports `weight_reader_plan`. This remains
a conservative C capacity envelope, not the original capacity estimator.

Focused HOST controls exercise actual O_DIRECT on a sparse synthetic extent
larger than two pieces, including EOF padding, EINTR, EINVAL before/after a
submitted copy, sticky fallback, ordinary read errors and failed copy/event/
release retirement. The real C resident-loading body runs against deferred
CUDA endpoints, comparing all published bytes against legacy loading, with
three plane copies/two slots and event/allocator failure retention. These are
byte-flow/lifetime controls, not original-weight GPU performance acceptance.
Actual command/source/failure scope is retained in `evidence/direct-reader-dev-r1`.

Other component loading remains bounded CPU byte preparation/upload. Original
weight ReadAhead grouping/side-stream GPU cuts, current/next layer queue/drop,
two-layer GPU event ring, GPU packing and fine component/RoPE preparation order
remain before complete cold-algorithm acceptance.

The actual serial bench now creates its notified sparse pipeline before weight
loading and enables complete-table startup. `lie_cuda_qwen_weights_load_text_tables`
starts each table at its PLE loading point, checks completed earlier operations
at subsequent outer loading boundaries and seals success/failure. The client
waits on the existing shared wake. Errors are consumed only after all started
reads and temporary workers retire; failed loading closes through the same
real retirement without abandoning a read at an arbitrary cleanup deadline.

Generic `lie_table_pages_io` owns queue admission, scratch and temporary pool
retirement; the PLE pipeline retains mapped parent/range ownership. Its metadata
shape plan agrees with actual range lengths, without planning allocation or
mapping/payload access. Every simultaneously live temporary buffer/pool/stack
is admitted before weight loading. After actual callback completion scratch is
freed; temporary worker close is advanced by the creator on real queue notices.
All those workers are gone before State. Original temporary pool exit happens
inside its background prefetch callback; C retirement is creator-driven.

`lie_cuda_qwen_serial_engine_create_tables` refuses incomplete/failed reads
before State. Its first PAGES step applies best-effort locks after complete
State and before graph/synthetic warm. The eligibility expression preserves
the original all-table byte sum and `budget-total_estimate` predicate; the
serial client's total estimate is its conservative C admitted envelope, not
yet the exact original max(startup_peak,serving_peak) capacity estimator.
Current mapped host objects are distinct per PLE ordinal, so table identity
already matches the original distinct constructed table objects.

Six focused HOST and six Debug ASan/UBSan controls pass. Tests exercise actual
synthetic mapped-file reads and the actual original-order resident loader with
deferred/inert numerical endpoints. Gated reads verify incomplete startup and
failed loading retain parents; other controls cover normal/read-error draining,
unrelated result preservation, failed borrowed-release retry, capacity lock
refusal, partial rollback and failed-close retry. Fake lock syscalls establish
no OS pinning/fit or GPU inference. `evidence/table-startup-dev-r1` records the
initial six-pass ordinary campaign, the final four affected controls after
adding release-retry validation, and the single six-test sanitizer campaign.

Earlier helper/loading controls below retain their historical scope.

`lie_table_pages_plan/prefetch/lock/unlock` in `src/table_pages.c` implement the
array operations independently of model, HTTP and CUDA. A supplied bounded
I/O dispatcher owns its workers. The helper creates no threads and allocates
nothing per call/job. Planning includes every descriptor and a 16 MiB scratch
buffer per possible active reader, up to `min(readers,jobs)`; the original
eight-reader policy needs at most 128 MiB of buffers plus descriptors.

Buffered reads use the already-owned read-only FD and exact component offsets
through ordinary `pread`, retaining the page-cache effect under RANDOM mapping
advice. File checks and exact completion are required. This strengthens original
path reopening/unchecked short reads: LIE retains pinned file identity and
rejects short/mutated reads. No dequantization, requantization or CPU forward
occurs. `lie_qwen_ple_host_page_ranges` projects original component order from
existing mappings, without duplicate maps or payload reads.

Generic lock helpers report system refusal as `OK/locked0`. Failed `munlock`
retains the concrete held prefix for retry. Mapping and mapped-PLE close refuse
outstanding locks before unmapping any retained group. The range array and all
borrowed mappings/FDs survive through checked unlock.

Four focused strict Clang HOST CTests pass, also in Debug ASan/UBSan with leak
detection and halt-on-error unchanged. Synthetic sparse-file controls cover
exact 16 MiB splitting, an actual bounded eight-reader pool, span byte counts,
drain after first-span failure and omitted/duplicated dispatcher jobs. Fake
HOST mlock/munlock controls cover refusal, failed rollback retention/retry and
parent close refusal. Existing weight/mapped PLE and actual serial-owner tests
also pass. These controls do not qualify OS pinning, memory fit, SDK, model
inference or throughput.

`evidence/table-pages-dev-r1` preserves actual commands/exits. The initial
build exit2 records a new Make target selected before CMake regeneration.
Both caches were then regenerated with compiler/sanitizer policy unchanged;
final affected builds and tests pass. A failed documentation patch is retained
separately and changed no source.

## Remaining whole-loader integration

The page lifecycle is now selected by the actual shared serial client. Original
weight read-ahead (eight readers, 128 MiB runs),
O_DIRECT 64 MiB pieces/two pinned staging pieces, at most two decoder layers
queued ahead of GPU work, fine-grained component read/pack order and RoPE
inverse placement are still separate requirements. Per-matrix/group drains in
the current bounded reader are not those original overlap boundaries.
Exact original capacity-estimator selection remains. Whole-file mappings share
virtual pages between adjacent component ranges, unlike original separate
array maps. A failed partial munlock can therefore affect a logically retained
component's rounded page. Original component-map or equivalent page-reference
ownership must be preserved before accepting physical lock/rollback parity.

Seven affected local controls pass, also in ASan/UBSan with leak/halt settings
unchanged. Actual synthetic-file pread traces verify the outer component order;
98 base and 159 MTP resident spans match the existing loader in a deferred-copy
HOST fixture. Thirty-nine named-stage cancellation/copy/drain faults retain
unpublished storage, including failed close/retry. Complete loading budgets
refuse before payload reads/allocations. Original checkpoint/loaded presence
and ignored unused selection have separate controls. These prove no GPU
arithmetic, physical fit, installed SDK or full-model algorithmic parity.
`evidence/text-loading-dev-r1` preserves actual commands/exits. Initial CTest
exit8 identifies an older bench fixture's implicit depth6 assumption; its
intended depth is now explicit and only that ordinary test is repeated.

Original installed tokenizer/LSE/XGrammar artifacts, broader hot-controller
fault controls, full original-weight State/logit/token/grammar/failure parity
and matched repeated performance remain mandatory under fresh coordination
and the original target-host lease. Terminal Bench remains last.
