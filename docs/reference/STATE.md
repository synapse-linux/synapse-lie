<!-- SPDX-License-Identifier: MIT -->
# C17 prefix state, RAM cache and optional SSD

## Qwen one-row projected convolution history

For the qualified gfx1151 ordinary decode geometry, the Q8 projection owns
the four-tap convolution for each QKV channel. It publishes the convolved
row and commits the same three raw-history planes in the existing session
buffer. The C17 projected plan then enqueues Q/K preparation, recurrence
and output without a second history update. It refuses state or convolution
snapshot rows. The caller restricts this route to one ordinary AR token, a
16K-or-smaller session and the original projection geometry. Its in-order
GPU stream carries the state between producer and recurrence. Serialized
state uses the existing history buffer and representation.

## Qwen multi-session MTP seed

The C17 length owner tracks whether a decode commit has established the
session's target frontier. Prompt updates, explicit policy reset and
restore clear this runtime bit. Switching between isolated and batched
draft policy preserves it. The guarded Q4 batch target uses an isolated
decode while a member of its cohort needs this seed. The bit is outside
the serialized estimator and snapshot layout. Restored contexts
re-establish it from a successful decode.

## Shared immutable HC mirrors — R648

Normal HC selection is fixed at model finish. The model validates its actual
F16 inventory and future session/scratch budget, prepares and drains all mirrors,
then seals the owner before capture. Consumers borrow immutable descriptors;
graphs and executors retain those borrows until successful resource retirement.
Partial preparation or close failure remains sticky and owned for cleanup.
An accepted consumer failure never retries native inference. Unsupported phases
and shapes use the native route without allocating or preparing in forward.
This adds no prompt snapshot, KV representation, cache identity or reactive
state transition. Normal original-model delivery qualification is still pending.

## Immutable Q2 weight panels

R558 adds private consumer selection at ordinary2048-token physical frontiers
through8192,including restored prefixes. Later contexts retain native while the
same immutable48views and executor/graph loan remain alive. No early free,
repreparation or snapshot mutation occurs at the boundary. C1candidate-only
selection is host-qualified;full-context GPU/AR/resource admission remains open.

R553's private model binding prepares/seals the48views once after normal executor
allocation and before inference/capture. Its executor keeps the loan through
successful execution-resource retirement;the original Model live-session guard
and close order retire session graphs first. Source validation distinguishes
physical K768 and logical FF640. Memory admission reserves full requested-context
session state and deferred scratch before considering additional mirror bytes.
R555 qualifies original-model launch/fit/successful retirement through256K.
Exact device high-water and real-device fault acceptance remain separate.
No snapshot or automatic-prefix-cache representation changes.

R556 adds a private C17 prepared-native control. It holds the same48sealed
mirrors and loan while deliberately using native consumers;the choice is fixed
at model finish,including after environment changes. This is not a production
cache or normal optimization policy. R557verifies the three-state GPU
comparison through8K,including actual48packs/selected consumers/loaded images,
complete outputs and successful retirement. Normal selection and longer-context
performance admission remain separate.

The private C17 Q2 panel owner is model weight state,not a KV/RAM/SSD prefix
cache. It changes no session snapshot bytes or cache identity. The source root
owns the immutable original weights;the panel child owns additional GPU storage.
The caller supplies a nonzero model generation,and source/owner/generation
identities cannot be rebound after sealing. Original weight immutability remains
a model contract;holding an allocation does not detect arbitrary external writes.

An executor/graph keeps its borrow ticket until all consumers on every queue
retire and every captured graph is destroyed. Dropping after enqueue alone is
invalid. Close drains the mirror queue and releases its resources before unpinning
the source root;the parent must close afterward. Faults retain the exact owner
and allocations for close-only retry. R552 host fixtures cover this contract;
R555 covers successful original-model lifecycle;real-device failure/retry
qualification remains pending.

## Adjacent HC normalized-view scratch

`lie/qwen_hc_q8_norm_view.h` owns the internal C17 borrowed-span contract and
single-use ticket for an adjacent HC producer/down/mix sequence. It is not a
KV/session cache and changes no snapshot bytes. All 16 pointer/extent identities
must match; consuming on success or mismatch clears the ticket. A failed
accepted producer publishes sticky failure for its adjacent consumer, which
returns an error instead of reading the omitted F32 output.

The down operation may read normalized F16 from the same arena that the later
mix operation overwrites with mixed F16. Exact alias is permitted only after
the down reads on the same ordered stream; partial overlap is refused. Exact
input/next-injection alias also retains its existing ordering. The shared stage
owner must still report the matching normalized half publication before use.
No lock, allocation, new worker, cross-request retained state or synchronization
is introduced. The qualified model envelope is ordinary C1 PP2048;
decode, MTP, batch, MTP-stage tracing, steering and unsupported shapes keep the native
materialized route. These numerical kernels preserve original F32 roundings.
R220/R221 use an internal diagnostic selector. The prepared normal shared
caller instead uses the C17 qualified-target policy, with no environment read
or additional session state. R224 qualifies that normal caller with actual
model launches, exact native output IDs and PP/AR guards; the normal build is
now selected for this envelope.
The source/caller audit retains both normalized-value consumers and the gated
MTP diagnostic reader. Activation observation receives the original block or
residual and never reads the omitted normalized buffer.

The shared C17 state/cache/store owner accepts model-supplied component
descriptors through `lie/state.h`. It owns immutable host state, capture/restore
admission, identity/scope keys and the bounded SSD worker. Family codecs own
payload layout and interpretation: Qwen's live KVC contract is
`lie/kvc_qwen_state.h`, built in `lie_qwen_kvc`; `lie_kvc` contains only the
generic interchange envelope. The old `lie/kvc_state.h` is a compatibility
include for existing Qwen consumers. It adds no second state manager.

Persistent Qwen token/logit/verification buffers and frontier/stat fields now
belong to the C17 `session_storage.h` host root. The existing state binding reads
and writes borrowed views of that root. Snapshot bytes, layout/version, validity
checks and restore publication order are preserved. Restore temporaries are
allocated before device mutation and moved without copying at the existing
commit point. This storage extraction leaves outer session/forward orchestration
and image/controller state transitional; CPU container checks are not model
restore qualification.

The prompt-copy host policy in `lie/qwen_prompt_lookup.h` owns a bounded C17
index and two checked runtime fields: accepted-copy resume and request start.
It can rebuild the index from committed tokens without allocating after open.
Those fields are not encoded in the selected v14 session snapshot and the
policy is not yet selected by inference. The separate v15 C17 host entry points
store both fields after the unchanged120-byte header. They refuse legacy v14;
legacy entry points refuse v15. Lookup-aware restore preserves the state and
rebuilds the index lazily; malformed fields fail before host mutation. Sync
starts a request before the fully-reused-prefix return, and successful device
reset clears the index. Provider allocation/codec selection and batch rollback
binding remain open; resetting fields silently during restore is forbidden.
Recording-leaf host checks do not qualify GPU/model restore or copied target
verification. A complete dependent-object rebuild is required by the new
internal optional-child layout.
Reset/Sync/Evaluate prefix/restart and publication decisions now run in the
C17 session controller. Divergent recurrent histories still restart; exact
prefixes remain unchanged and extensions feed only their tail. Failed forward
or post-forward host allocation keeps the frontier invalid until successful
Sync recovery. Snapshot/state bytes and the other session operations retain
their existing contracts; full hardware state qualification remains pending.

The GLM provider currently declares no prefix-state support. Shared core
admission refuses requested RAM/SSD cache before opening the store or creating
a numerical session; it does not select a Qwen codec or continue as a cache miss.
The [state-boundary checkpoint](../development/validation/refactor-state-boundary-2026-10-15.json)
verifies those refusals and 14 normal/sanitizer state contracts. These CPU
fixtures do not establish original-model restore or vision correctness.

## Resident GPU sessions

The common C17 owner keeps completed, valid device sequences in a bounded idle
pool. `max_active` bounds active plus idle device sessions; at C1 there is one
slot, not one allocation per request. An idle compatible slot is selected
before RAM/SSD lookup. The complete saved physical history must prefix the new
prompt. The existing bounded text-prefix rebase can preserve noncanonical
sampled BPE history when decoded bytes and control-token framing agree. Only
the new suffix is prefetched. Reused tokens count in `cached_tokens` and
`live_cached_tokens`; no snapshot upload time is fabricated.

An active sequence belongs to exactly one job. Retirement detaches it under
the cancellation gate before making it idle. Old consumers keep their immutable
input/output witnesses and cannot cancel the next request. A provider-owned
request reset preserves KV/logits while resetting sampler, grammar, EOS,
forced-token and request-policy state. The first inference closes its
configuration window. Cancellation, failure, incompatible scope and shutdown
never publish an unsafe idle slot. Idle close failures remain backend errors.
All idle sequences close before their model closes.

Selection prefers the longest reusable history. When a new allocation needs
room, it closes the oldest slot idle more than one hour, otherwise the smallest
checkpoint. Compatible stale state remains reusable. At C1, alternating A/B
cannot keep two GPU contexts: admitted finish checkpoints allow A to return
through RAM/SSD after B. With storage disabled, incompatible history is cold.
No custom session header, identity hash or owner-fork pressure class is used.

The initial strong provider binding is plain Qwen AR. Vision, MTP, steering,
request-supplied visible-text metadata and providers without the optional
`lie/live_session.h` capability retain the qualified fresh lifecycle. This
binding does not implement upstream memory rewind, tool-output-only live
routing, or the mapping from omitted hidden reasoning/canonicalized tool
transcripts to retained physical history. Such histories safely miss and use
normal full-history/cached preparation; do not claim complete upstream session
feature parity. The standard upstream single-slot lifetime is the reference:
[`antirez/ds4@fc80bd69` server documentation](https://github.com/antirez/ds4/blob/fc80bd695da76ee14bcb86820bf900a5cdfda806/docs/SERVER.md).

### Stable prefixes and retention utility

The existing C17 cache policy selects a stable chat anchor before the first
assistant turn and stores completed prefixes as cold checkpoints. This lets
independent conversations with the same static system/tool scaffolding reuse
work. Under storage pressure, utility combines decayed hits, token count and
bytes; cold/evict/shutdown reasons receive a factor2. Superseded continued
prefixes receive a penalty. This is cache retention policy, not agent execution
priority. Source reference: [official pinned kvstore](https://github.com/antirez/ds4/blob/fc80bd695da76ee14bcb86820bf900a5cdfda806/ds4_kvstore.c).

Cold capture now follows the full-prompt eligibility rule: prompts above
`cold_max_tokens` get no cold waypoint, and zero disables that waypoint. An
admitted chat anchor is preserved exactly; only the full-prompt fallback is
trimmed/aligned. Warm resident histories and image requests do not get a new
cold anchor. Periodic, complete-prompt and finish checkpoints remain separate.

`cache_policy.c` owns capture-frontier classification. `retention.c` owns the
immutable versioned utility rules, the shared superseded-prefix relation and
victim ranking. RAM and SSD supply their actual byte costs and compatibility
facts; protected entries are ineligible regardless of score. Scope, visibility
and context dominance are checked before a continued prefix is discounted.
To evolve utility, change the typed rules in this owner and qualify the result;
there is no per-client priority header or new persistent field. GPU resident
slot selection and execution scheduling remain separate policies. Retention
weights are advisory: the anchor bonus is not an unconditional permanent pin.
LIE retains its separate progressive complete-prompt/continued/finish capture
schedule; this delivery does not claim identical upstream checkpoint timing.
The [delivery receipt](../development/validation/refactor-kv-retention-2026-10-15.json)
records normal/sanitizer tests, original Qwen anchors1426/2834 and the unchanged
historical performance guard; model quality remains separately unassessed.

The former owner-fork header/provenance extension was withdrawn on October15.
Its prior LIECACH2/session-section files and qualification receipts are
historical, not this reader's metadata contract. Ordinary LIECACH1/KVC state,
model/media/steering scopes and existing utility/pressure policy are unchanged.
No existing cache file is modified by withdrawal.

## Matched capture and restore checks

`synapse-lie-bench --suite state --verify-capture` adds a third RAM arm to each
greedy/seeded/clone comparison: capture the checkpoint and continue in the same
sequence, without restoring it. Fresh, capture-only and restored arms visit
identical prefill frontiers. `--pp` may select a non-aligned checkpoint, including
the boundary between a cached chat prefix and its new suffix. Generated-frontier
controls keep decode replay separate from prefill timing.

Each step compares all F32 logits and confirmed output IDs. Failure records the
first differing step/arm, number of different logits, both argmax IDs and maximum
absolute delta. `capture_only_checked` and its hash identify the extra control.
This is a qualification tool; adding controls does not establish numerical
parity until original-model execution passes. Normal cache policy is unchanged.

## Numerical provider identity

The DGX Spark Qwen CUDA provider uses `qwen4exp-cuda-aligned-v2` for its
accepted-bank checkpoint layout. Its stable SSD identity binds the original
GGUF and CUDA device/runtime plus context/chunk and numerical dispatch policy.
The policy includes GDN/QSA projection fusion, packed expert/dense decode,
shared-expert fusion, packed gate/up and down prefill, and the FP8 prefill
budget. Changing prefill fusion from `both` to `decode` therefore invalidates
old matching-prefix SSD entries without changing the v2 payload format. The
loaded model's state domain isolates RAM entries. Decode-pending frontiers
remain ineligible for capture.

SSD identity includes `numerical=q2-format-only-v1` or `q2-optimized-<recipe-sha256>`.
The default F32 prefill attention policy appends `/attention-f32-<recipe-sha256>`;
turning it off retains the historical numerical identity. Old half-WMMA prefixes
cannot be restored into the F32 attention provider, even with identical weights.
Switching to the retained optimized provider, or changing its composition recipe,
cannot reuse a prefix calculated by a different numerical implementation. RAM
checkpoints remain confined to the loaded model's state domain. DS4KVC framing
and tensor layout do not change.

The same build can resolve the routed Q4 and GDN prompt profile differently
at process startup. The sorted SSD environment digest includes
`LIE_QWEN_Q4_*`, `LIE_QWEN_GDN_*`, `LIE_DIAG_QWEN_Q4_*` and the individual
`LIE_DIAG_QWEN_MIXED_GATE_ORDER`, `LIE_DIAG_QWEN_GDN_SSM_PANEL16` and
`LIE_DIAG_QWEN_LATE_GDN_PANEL16` settings. It distinguishes an absent
setting from an explicit zero. A single explicit profile field can change
the defaults of the other four. Keep startup settings fixed for the process
lifetime. A key change causes a conservative miss even if a particular
request does not use the affected path. Recompute the prefix on demand.
No cached payload is rewritten or deleted by the identity check.

The guarded gfx1151 Qwen decode recipe adds its own numerical identity
suffix. Finished checkpoints can include tokens produced during decode.
Each build therefore selects SSD entries with its matching recipe hash.
The source-contract test also checks the independent identity of the
full predictor replay build.

For admitted gfx1151 Q2 text layouts, a request with a larger prefill
chunk uses 2,048-token numerical tiles inside each scheduled prefill
call. The row staging owner verifies the original key and the exact
row IDs for each forward. It retains the staged rows until the final
copy completes or the owner cancels the ticket. The provider recipe
hash also identifies this numerical prefill policy.

On the optimized HIP provider, MTP models with a configured prefill
capacity of at least 2,048 record `/target-2k-on-v1` or
`/target-2k-off-v1` in the SSD policy. These distinguish the shared
target prefill setting for all widths and quantizations in that build.
The key describes the permitted path. A given call can still be ineligible.
Both values deliberately miss older entries that omitted the setting.
The first request may need to recompute the prefix. No file migration
or deletion is required. AR and sub-2K allocations retain their normal keys.

For gfx1151 Q2 the C1 Panel16 and deferred HC choices, including the
later-chunk options, also apply to wider allocations. The independent C8
diagnostic suffixes follow the same capacity rule. A per-request chunk
or an aligned tail can still execute exactly 2,048 rows. Runtime switches
must remain fixed for the lifetime of the process.

For gfx1151 Q2 C1 lazy MTP text, the automatic Panel16 and deferred
HC continuations cover full target prompt chunks ending at 10,240
and 12,288 tokens with a 262,273-position allocation and chunk
capacity 2,048. Each requires shared target prefill and its existing
late option. A single generated token or partial final block cannot
select either continuation. The provider records both choices when
the model is constructed. Keep overrides fixed while it is loaded.

Panel16 uses `/q2-prompt-panel16-v4` and deferred HC uses
`/q2-prompt-hc-v3`. Both can occur together. The key conservatively
distinguishes the configuration even for shorter requests that
never reach those blocks. Setting `LIE_DIAG_QWEN_Q2_MTP_12K_PANEL16=0`
or `LIE_DIAG_QWEN_Q2_MTP_12K_HC=0` independently restores the prior
v3 or v2 marker when the corresponding late path is enabled.
AR, C8, Q4, vision and other capacities retain their prior defaults.

For that C1 release profile only, `LIE_DIAG_QWEN_Q2_MTP_32K=1`
extends eligible full aligned continuations through 32,768 tokens.
The new markers are `/q2-prompt-panel16-v5` and `/q2-prompt-hc-v4`.
Each requires the corresponding 12K policy to be enabled. The
executor captures the two limits at construction. The SSD identity
must agree even when a short prompt never reaches the extended range.
The default limit remains 12,288.

The independent `LIE_DIAG_QWEN_Q2_MTP_FIRST_HC=1` trial changes the
first HC marker from `/q2-first-hc-v1` to `/q2-first-hc-v2` only for
that release profile. The target, prefill HC and short HC switches
must all admit the path. Only the full 2,048 rows at offset zero
are eligible. The native 4,096-position policy retains its old key.
The first-block and continuation options may be tested independently.

The [C8 restart check](../PROGRESS.md#q2-c8-ssd-restarts-on-december-16)
used 4K session capacity. The C8 identity includes the permitted switches
at this size. The Panel16 and deferred HC dispatches both require a 16K
session. Switching the policy still invalidated all eight prompts. Each
compatible restart reproduced every output ID but changed two users'
speculative counts. Output equality alone cannot qualify draft parity.

The [Q2 C1 restart check](../PROGRESS.md#q2-c1-ssd-restarts-on-december-16)
changes policy between processes on the same physical prompt. The text
key can stay the same while the stored identity no longer matches. Expect
a miss, recomputation and replacement of that entry. A subsequent process
with the same policy can restore the full prefix. The store worker's
read and the sequence restore have separate clocks.

## Reasoning prompt identity

Thinking mode, effort and retained assistant reasoning affect rendered prompt
tokens and therefore normal RAM/SSD prefix identity. This source also advances
the provider semantic identity to `reasoning-rendered-prefix-v1`; previously
frozen runtime states are not silently reused across the transition. Preserved
assistant thought is copied in shared-core history and retained Responses.
Generation output policy changes subsequent admission/budget only. Persisted
DS4KVC tensor/payload framing remains unchanged. CPU history and continuation
fixtures do not qualify original-weight restored numerical equivalence.

The core throughput ledger is observation state, outside model checkpoints and
RAM/SSD identities. It starts at core creation and is not restored from cache.
Successful RAM and SSD restores add reused tokens separately; neither restore
time nor restored tokens enters executed prefill throughput. Cancellation,
client delivery and later protocol rejection do not erase confirmed executor
work. It changes no DS4 payload or persisted framing.

The native C17 text renderer introduces no checkpoint fields or cache format.
Its CPU gate preserves the previous Qwen prompt bytes and refusal behavior.
Tokenization stays in the provider; original-weight token/cache/continuation
acceptance of the new binding remains pending. Rendering selection alone does
not authorize cache reuse across different model/template identities.

Scheduler policy, revision, trace identities and observation counters are
core-local control/diagnostic state, outside numerical checkpoints and cache
identity. Changing FAIR/SWEEP does not change the DS4 payload, invalidate a
prefix, preempt a call, or authorize reuse of incomplete state. Numerical
failure still poisons the instance; cancellation waits for safe owner retirement.

The model's immutable reserved prefill capacity remains part of its provider
state/cache identity. The captured descriptor's `prefill_chunk` records the job's
selected chunk. The core additionally binds each admitted job's selected
chunk into its semantic prompt scope when chunk differs from capacity. This
scope is shared by RAM and SSD lookup/capture and is composed with image and
steering identities. Changing the engine chunk cannot restore a prefix produced
with another chunk; switching back permits reuse of the original matching
scope. Revision is an observation counter, not numerical identity. The historical
capacity-equals-chunk path retains its exact prior scope. DS4 tensor payloads,
KVC framing and existing public state layouts are unchanged. Scoped text captures
reuse the existing typed semantic auxiliary trailer; tensor bytes remain unchanged.

Attention-dispatch observation belongs to the admitted model owner, not a
sequence checkpoint. Inline C17 staging requires no heap or device storage; its
borrowed pointer outlives the numerical model. The shared core retains a copied
view after cancellation, poison and shutdown. One nonzero process-local model
domain identifies the observation epoch; exact deltas cannot cross epochs or
processes. These counters never enter prefix identity, KV tensors, RAM/SSD
checkpoint framing or model numerical state.

Native C17 sampler history/probability owners keep request-local token windows,
generated counts and sampling workspace in RAM. Deep clones are independent;
exact moves rebind callback ownership. They do not enter model-prefix checkpoints,
KV tensors or DS4 RAM/SSD framing. Source and default-ON integration are currently
unverified; final lifetime/fault/continuation qualification is pending. Matching
private sampler/distribution consumers must rebuild together. See
[sampler storage](../development/C17-SAMPLING.md#native-sampler-buffer-ownership).

The selected static RoPE profile and the exact frequency/amplitude plan bind
SSD cache identity. Native policy identity is preserved; YaRN2/YaRN4 checkpoints
cannot be reused by native or differently scaled models. RAM stores belong to
one model runtime and likewise cannot cross profiles. DS4 tensor payload framing
does not change. See [context configuration](../guides/CONTEXT.md).

Automatic output budgets are resolved by the core after prompt preparation;
they do not alter prefix identity or DS4 tensor framing. A compatible cached
prompt must still leave room for the resolved output budget. An explicit budget
that exceeds the remaining context, or an automatic request with no output room,
refuses before sequence creation. See the [request contract](ABI.md).

Idle live-session retention is **enabled by default** and consumes the same
bounded device slots as active requests. HTTP and `synapse-lie-bench --suite
core` use the same implementation. Serialized host-RAM snapshots default to automatic, lazy sizing;
`--kv-cache-ram-mb N` overrides the budget and zero disables this store.
`--kv-live-session-cache off` is required for a true cold-session comparison.
The normal per-sequence KV/recurrent working state is still required while a
request is active.
Only optional SSD persistence defaults off. With SSD disabled, no persistent-state
directory is created, scanned, read or written. The implemented opt-in is described
in [SSD-PREFIX.md](SSD-PREFIX.md). Original-weight [SSD restart and C1 cache
comparisons pass through 128K](../archive/SSD-GPU-COMPLETION.md); raw-state HTTP/concurrent
SSD also passes [R5](../archive/CACHE-FEATURES-GPU.md). Device fault injection remains separate.

The generic C17 `lie_state` component contract owns section validation, overflow
checks, host allocation, immutable payloads and capture/restore coordination.
`src/models/qwen_flash_state.c` owns Qwen AR component geometry independently
of the device platform. `src/prefix_cache.c` owns lookup, admission, lifetime,
utility eviction and accounting. The transitional adapter only binds model fields
and performs completed host/HIP copies; it does **not** call Gufo's snapshot
serializer or store an opaque Gufo snapshot. Its explicitly selected access
variant includes field access and, with default `LIE_DS4_RUNTIME_CACHE=ON`,
complete raw index retention and eager pooled keys. Source/build hashes identify
this separately from the earlier friend-only control. Active execution storage and forward math
remain delegated; this does not claim an autonomous C model executor.

The opt-in gfx1151 Qwen greedy vocabulary binds its selected token and
retained Q8_1 activation to the live session position. A dense-logit reader
or checkpoint capture materializes the original F32 row from that activation.
The experimental `LIE_DIAG_Q8_SESSION_GREEDY_RAW=1` binding uses the
original Q8_0 output tensor and exact refinement scales in place of its
planar mirror. It requires the greedy provider, a singleton AR model
without MTP or vision, and the qualified original vocabulary geometry.
The C17 resource root owns the tensor and executor workspace. Deferred
materialization uses the native Q8_0 row. This selection keeps the existing
frontier and checkpoint representation.
The saved logits section uses the existing format. A component restore
installs the dense row and discards the deferred selection. The transient
activation mailbox stays outside the persisted payload.


The newer `1bff953` Point grammar/history/distribution GPU controls and seeded
profiles preserve these DS4 payload and cache identities. Their
[receipt](../development/validation/c17-sampling-point-gpu-2026-10-05.json)
is wire/generation qualification with prompt cache disabled, not new original-
weight RAM/SSD continuation, mixed-history lookup or state-fault evidence.

The matching composition/codec `20777005` AR/MTP gates preserve admitted model/
predictor stats and the existing DS4 payload/cache identities. Prompt retention
is disabled for these [controls](../development/validation/c17-binary64-point-gpu-2026-10-06.json);
they add no original-weight SSD BPE restore, mixed-history or state-fault claim.

The shared C17 binary64 codec owns no persistent or request-local state. It
borrows text and writes caller storage synchronously; exact arithmetic and
digits use bounded stack scratch. Immutable Ryu lookup tables do not enter
model-prefix state, KV checkpoints or DS4 RAM/SSD framing. No locale/FENV/RNG,
reactive frontier, worker or cache identity changes. Typed JSON containers and
complete JSON parsing now use the separate C17 contracts described below.
[Host checks](../development/validation/c17-binary64-host-2026-10-06.json)
do not qualify new original-weight continuation or SSD restore.

Each C17 JSON value root owns a bounded allocator domain, exact string/key bytes
and ordered child tables. Borrowed children remain stable across sibling growth;
replacing a payload or releasing a root retires its spans/views. Copies stage
before publication and moves retire sources only after success. Refusals retain
content; diagnostic allocation/peak counters may advance. Destruction and
serialization traverse iteratively. These trees are schema/message construction
state; they are not model-prefix state, KV tensors or DS4 RAM/SSD payloads.
Private C++ facade references and synchronized string projections borrow the
same C tree. Model/controller storage remains transitional. The
matching `5227bf4f` selected
[AR/MTP controls](../development/validation/c17-json-value-point-gpu-2026-10-06.json)
use prompt retention disabled and preserve existing state/cache identities;
they add no SSD restore, mixed-history, GPU state-fault or matched-cost claim.

Immutable reasoning/tool grammar composition now belongs to C17. Construction
copies source tables/names and imports ordered lexeme origins by program
identity; the C17 ordered predicate table retains the corresponding immutable
number/string/whitespace objects. Their numeric/DFA policies are also retained
in C. The construction-only predicate memo borrows immutable schema identities;
it is retired after compilation. Sealed tables and predicates allow concurrent
reads, while release requires retiring all grammar borrowers. These new
ownership paths have separate [host validation](../development/validation/c17-lexeme-host-2026-10-06.json)
and matching `688b74c5` selected
[AR/MTP controls](../development/validation/c17-lexeme-point-gpu-2026-10-06.json).
The GPU controls use prompt retention disabled; they add no SSD restore,
mixed-history, state-fault or matched-cost qualification. C++ facades, schema/regex
compilation and model/controller remain transitional; newer request-snapshot
ownership is described below.
Construction and imported templates are not model-prefix state, KV cache or
SSD payloads. Grammar stacks remain independently copied request state, including
speculative verification; no mutable reasoning/tool phase enters the model or
cache. The additive description view borrows source tables until program release.
[Host validation](../development/validation/c17-composition-host-2026-10-06.json)
does not qualify new original-weight continuation, correction or restore.

Default-ON request grammar stacks and lexeme bytes now remain owned C snapshots
through byte/token transitions and mask queries. Speculative sampler copies use
independent C17 duplication; correction/discard releases only the tentative copy.
Views remain borrowed/read-only until owner replacement/release, and copy refusal
preserves source and destination. Copying can outlive the program, but advancing
still requires a live matching program and predicate context. The allocator
context outlives all copies. Explicit legacy-vector import/export remains outside
the default-ON runtime path. These request snapshots are not KV/recurrent tensors
or DS4 RAM/SSD payloads. Matching new original-weight continuation, correction,
fault and resource/cost gates remain open. See
[ownership](../development/C17-SAMPLING.md#owned-request-grammar-snapshots).

[Root schema admission](../development/C17-SAMPLING.md#root-schema-admission)
uses construction-only identity scratch, freed before Visit or return. It
changes no request snapshot, KV/recurrent tensor, model identity or DS4 RAM/SSD
framing. Prompt/value/exception projections remain private adapters; existing
reactive cancellation and snapshot-copy lifetimes are preserved.

The compiled-schema C17 cache stores opaque grammar programs and copied schema
keys. It is independent of KV/recurrent state, prefix retention and SSD files;
its insertion/eviction never changes model cache identity or DS4 framing. Client
copies outlive eviction. No schema cache is persisted in model checkpoints.

The C17 Unicode context owns construction-only set/input storage. It performs
no model or checkpoint operation and changes no DS4 RAM/SSD payload or cache
identity. Sealed grammar programs copy their runtime tables independently of
that context. ICU/Unicode version diagnostics are not persisted model IDs.

Request-local [C17 sampler history](../development/C17-SAMPLING.md#request-history)
tracks prompt repetition and committed generated counts. It is rebuilt for each
request and is not serialized into DS4 model-prefix payloads. Model RAM/SSD cache
identity, predictor state and tensor framing remain unchanged. Copies retain
independent history. The selected Qwen request now stores its RNG word and
deferred token in C17 `lie_sampling_draw_state`; Gufo still owns the surrounding
sampling/grammar policy. Neither draw state nor grammar is serialized into a
DS4 model-prefix payload.
The selected scalar sampling controls and their validation now live in a C17
policy record. Grammar, DRY and bias references remain immutable loans in the
transitional provider facade; this transfer does not alter committed history,
RNG transitions, checkpoint bytes or the numerical draw order.
The subsequent selected request owner groups the C17 policy, history, DRY,
grammar snapshot and draw state behind `lie_request_sampler`. The grammar
program/vocabulary and bias remain immutable provider loans. A speculative
copy owns independent mutable history, grammar, DRY and deferred draw; failed
accept/reset leaves the logical state in place. Reporting-logit adjustment also
uses this owner, after the provider supplies its immutable grammar mask and
output row. The provider still selects distribution, mask lookup and the outer
decode cycle. The full-row `Sample` decision also uses the request owner:
deferred tokens are checked and consumed first, while a failed check preserves
the deferred token and RNG. Random draws advance the owned RNG only after a
valid distribution. Compact/residual sampling remains a separate provider
call; the reached MTP proposal verifier now draws through this same C17 owner,
while the provider still prepares its target distribution and controls
stop/rollback. None of this request state
is persisted in DS4 model-prefix snapshots or alters KV cache identity.

After the selected Qwen decode forward and optional rollback, the C17 session
owner publishes the accepted host token chain, hidden base, draft statistics
and adaptive MTP length state. Borrowed provider callbacks still accept the
ordinary token into the sampler, fill the caller's result, rewind the device
and defer a sampled correction in their original order. The provider still
prepares and verifies proposals and owns device execution; this publication
boundary does not qualify original-model output or retire `Session`.

The guarded gfx1151 Qwen vector target can test
`LIE_DIAG_QWEN_BATCH_COST_AWARE=1` (default off). Automatic greedy batches
with room for at least two positions per user let the existing model-local
C17 controller choose zero or one proposal. It uses per-session acceptance,
physical batch size, maximum position and elapsed group time including
predictor catch-up. A zero-proposal step still updates predictor KV. Count
it separately from an AR run with MTP disabled. Transition cycles and
partial groups supply no steady timing sample. Explicit batch diagnostics,
the second-draft experiment, clipped groups, C1 and random sampling keep
their existing width rules. The controller's timings stay local to the
loaded model. Session history and snapshot layouts remain unchanged.

The additional diagnostic `LIE_DIAG_QWEN_BATCH_KV_ONLY=1` requires cost
pricing above. A complete greedy group of 2–8 anchors with zero proposals
may keep just the predictor K/V and per-session indexer state. Each input
must have known retained target rows ending at the current target position.
The C17 gate admits only a stacked 2560-column Q8_0 projection with 12,288
query/gate and 1,024 K/V output rows. Unsupported groups retain full catch-up.
The target still evaluates each anchor. Proposal rounds still need a valid
predictor residual and verification by the target.

After compact catch-up no head or recursive step may consume the old residual.
An export with that residual absent requires a lagging predictor and enough
retained rows to reconstruct it. Its reserved payload is zero-filled. On
restore the diagnostic conservatively treats a lagging residual as absent.
The next proposing round rebuilds it from known rows. The trace marker
`LIE_QWEN_MTP_KV_ONLY` records selection only with batch witnesses enabled.
Check both width transitions, emitted IDs and acceptance before comparing
timings with witnesses disabled. This switch defaults off.

The guarded gfx1151 vector provider can opt into per-user greedy filtering
with `LIE_DIAG_QWEN_BATCH_FILTER=1` (default off). It requires automatic
single-draft selection, at least two active heads, greedy requests, and
neither cost pricing nor adaptive second drafts. After predictor catch-up
the HIP head returns its top probability on the actual candidate set and
checks the selected token against the remapped ID. C17 discards a proposal
below 0.60F before appending it. The target still consumes the original
anchor at the same position. Other users retain their own widths. The
round driver rechecks readiness before append. Invalid scores or inconsistent
IDs fail the operation. With batch witnesses enabled, `LIE_QWEN_MTP_FILTER`
records head count, head index, request slot, base, proposed ID, probability
bits and whether the target should verify the proposal. A retained proposal
still needs a target decision before it can count as an accepted token.

The gfx1151 original Q2 verifier can opt into a single Q8 output tile with
`LIE_DIAG_QWEN_BATCH_Q8_OUTPUT=1` (default off). Only target batches with
9–16 positions and Q8_0 SSM or attention output weights (K6144, M2560)
qualify. The caller stages the same Q8_1 rows on the same stream and borrows
the existing scratch for one 16-column WMMA tile. Partial tiles mask the
tail. The generic dense route remains the control. This selector leaves
prefill, ordinary AR, cache identity, proposal acceptance and rollback
unchanged.

The guarded gfx1151 original Q2 batch target has a separate, default-off
diagnostic `LIE_DIAG_QWEN_BATCH_HC_UP=1`. Only target calls with 9–16
positions can select the existing packed HC up projection (F16 weights,
10,240 outputs, 320 inputs). The helper takes complete aligned groups
of eight and preserves the generic reduction for tails and misalignment.
The predictor, prefill, ordinary eight-row decode and Q4 retain their
existing routes. No new state or snapshot format is introduced.

For the guarded Halo Q2 two-position greedy target, the diagnostic
`LIE_DIAG_QWEN_BATCH_FIRST_VIEW=1` exchanges live GDN and convolution
views with the complete first rollback row after rejection and a successful
stream drain. The next grouped launch binds these current pointers.
The session retains both allocations and the accounting is unchanged.
Later rows may contain partial updates and never exchange roles. PLE,
ngram history and the logit frontier still follow ordinary rollback.
Capture reads the current views. Before single-session graph use or freeing
row zero, the adapter copies a rotated frontier to the original addresses,
drains and restores the bindings. A failed transfer keeps the borrowed
allocation live and fails the transition. Reset and cache restore also use
the row retirement guard. No serialized pointers or new checkpoint fields
are introduced. The ordinary copy path remains the default.

The owned C17 compact/speculative probability component uses borrowed rows and
caller-owned scratch only. It retains no proposal, model state or pointers, and
changes no DS4 RAM/SSD format, cache identity or predictor/controller checkpoint.
Verification refusal does not publish its acceptance draw or a correction token.
Rollback, pending/deferred correction policy and confirmed model frontier remain
with the existing inference owner; selected deferred-token storage is C17.
Host probability checks do not qualify GPU restore.

Owned C17 byte-grammar snapshots are request-local and independently copied
while sampling or verifying speculation. Programs/mask-cache predicates are not
serialized in DS4 RAM/SSD model-prefix payloads. Failed expansion/advance or
canonicalization does not change the request's live state. The provider still
supplies typed predicate/container storage. Concrete
rule/primitive construction and productive/nullable/cycle validation now use
the C17 builder. Unicode registry/input and snapshot read/write planning/copies
now use shared C17 contracts, with ICU retained for set/property/conversion
semantics. Its private layout requires matching source, archive and application
rebuilds.
Original-weight grammar/correction/cache continuation remains pending.

C17 schema transformations borrow immutable typed JSON views and publish only
private staging results. Equality/pointer/pattern scratch retires on every path;
the provider retires its deque/container staging at the exception boundary.
Conjunction refusal leaves input trees and the published result unchanged.
Typed JSON payloads and child tables now belong to C17; predicate storage and
private reference/string projections remain transitional. These construction
objects add no inference state, DS4
payload, RAM/SSD identity, RNG transition or reactive frontier.

Finite-value normalization owns only private construction results and temporary
scratch. Ordered canonical objects preserve schema property order, followed by
permitted extra members; array order remains unchanged. Exclusion publishes no
value and refusal preserves the previous result. Literal and object/array
rules copy spans into the C builder. Nested visitor callbacks share one private
property/character counter object; partial successful increments are retired
with failed construction. Sixteen inline frames and bounded stack/quote/symbol/
required-name buffers retire on success and refusal. These objects add no model
or sampler checkpoint, DS4 RAM/SSD payload, cache identity or reactive frontier.
The newer source still requires matching provider/application rebuild and its
own original-weight continuation/resource/cost qualification.

C17 numeric policies own their copied canonical bounds and multiple, including
integer-grid reduction. Prefix checks own and retire private arithmetic scratch;
refusal changes neither the policy nor the caller's match/value outputs. These
policies are not serialized in DS4 model-prefix payloads and change no cache
identity. The JSON value bridge, JSON Schema compiler and Unicode-set/property
identity remain transitional; host exact-decimal checks do not qualify GPU
continuation or cost.

C17 string state retains exactly the five native uint32 fields used by the
provider: DFA/count/value/extra/mode. It keeps partial UTF8/escape/surrogate state
across tokens and independently clones mask keys; canonicalizing a mask key does
not change the live character count. Programs deep-copy DFA tables, derive and
prune their own graph, and release query scratch on all paths. Schema/regex
construction vectors are retired after sealing. Refusal leaves request state
and match unchanged. These transient objects are not DS4 model-prefix payloads.

The C17 vocabulary slice owns copied immutable bytes/trie and per-query interned
snapshot/transition storage. Query scratch retires on success and refusal.
Caller-synchronized shared mask caches own cloned canonical C state keys and
opaque retained payloads. Vector/shared_ptr projection remains adapter glue;
retained snapshots survive cache eviction. Canonical keys never mutate live
request counters. Hashes are internal accelerators, not DS4 RAM/SSD identities.
No model state serialization or reactive frontier changes in this slice.

Regex construction now owns C17 expression DAGs, nullable context bits,
derivative memo tables and temporary Unicode partition/BFS graphs. A sealed
program deep-copies its data and survives compiler release; refusal preserves
published output and programs. Internal successful memo entries may remain after
a refused construction call. No compiler tables enter DS4 RAM/SSD checkpoints
or change model-prefix scope or the reactive frontier. Parser AST and iterative
assertion expansion scratch are now owned and retired in C17; UTF16 input and
opaque set callbacks are borrowed for one synchronous call. The Unicode context
owns full-set registry, range translations and UTF8 buffers through ICU C APIs;
ICU remains the property/set/conversion dependency. JSON Schema compilation and
provider container storage remain transitional. The C17 builder owns concrete
rule/primitive construction and iterative validation, while schema dispatch/
reference memo and provider composition templates remain transitional.
Structural transformations and finite-value/container algorithms now use C17.
Snapshot bridge planning, validation and payload copies now use C17.

Finalized grammar programs copy their C tables before construction owners retire.
Predicate/table and allocator contexts outlive programs and states; composition
retains imported primitives before source retirement. Removal of private C++
template copies changes no persisted/request/KV format. See
[ownership](../development/C17-SAMPLING.md#immutable-grammar-table-ownership).

Per-compilation derived values and transformation/normalization staging now
retain native JSON roots in a shared C17 collection. The compiler borrows root
views until compilation retires; transformation results transfer their exact
roots to owning facades before the collection retires. Collection growth never
moves a root or child. Cumulative admission and collection-heap budgets are
separate from each root's existing domain budget. These temporary roots do not
enter request snapshots or DS4 RAM/SSD checkpoints. See
[derived value ownership](../development/C17-SAMPLING.md#derived-schema-value-ownership).

Direct native arena copies accept a NULL JSON-value source as logical JSON null
and publish an independently owned explicit root or child. Typed const lazy-null
inputs are borrowed without materialization or ownership changes. Root transfer,
mutation targets and raw schema-node reader/writer callbacks still require actual
non-NULL nodes. The null-copy correction passes combined HOST regression controls;
no persisted request, model or RAM/SSD checkpoint layout changes.

The C17 compilation workflow publishes its native prompt and immutable program
only after initial-state validation succeeds. They have independent ownership;
both require release. Input and builder retirement preserves the published
prompt/program. Predicate contexts outlive the program and its states; paired
allocator contexts outlive both outputs. Reasoning/tools share an immutable
prompt owner. Refusal retires workflow staging but may leave earlier builder or
visitor mutations, so the entire failed compilation must retire. These prompt
objects do not enter DS4 RAM/SSD checkpoints or change reactive request state.
See [publication lifetimes](../development/C17-SAMPLING.md#schema-compilation-and-prompt-publication).

## MTP development boundary

The [MTP binding](../development/MTP.md) captures DS4 predictor K/V, full raw
index and completed pooled keys, plus Gufo-required residual/kept target hidden
rows and adaptive-controller state in the shared typed auxiliary trailer. Only
completed verified frontiers are admitted; pending speculation, missing hidden
history and incompatible draft limits refuse before transfer. Controller,
geometry, token/ngram history and positions are validated before GPU upload.
Successful restore commits predictor/trunk positions and hidden-base together,
resets per-request statistics, and preserves the destination sampler/RNG.

Serialized RAM snapshots default to automatic sizing, described below. Live
device sessions remain enabled independently. SSD is opt-in; identity pins descriptors from
the **actual readers used by the admitted model**, then hashes target and predictor
files in order with draft limit, concurrency and provider arithmetic policy.
Pathname replacement cannot bind a different metadata reader to SSD.
Preload/postload stat witnesses reject file replacement or modification during
loading; immutable-file checks continue through SSD hashing. No weight hashing
occurs in RAM-only mode. Without complete MTP state, automatic RAM retention
reports `unsupported-state`; an explicit RAM/SSD request still refuses readiness. Original-weight cache continuation and
GPU numerical behavior remain unqualified. Combined image state now follows
the prepared scope/MRoPE binding described below.

## VISION development boundary

This branch exposes [VISION inference inputs/output](../development/VISION.md),
and its live complete-history provider now binds semantic image identity and
MRoPE positions to shared RAM/SSD lookup and restore. `LIE_STATE_CACHE_SCOPE`
is a model-neutral U8[32] component (layer zero), containing the full prepared
image-prompt SHA-256 when steering is unused. Legacy unsteered text state has no
scope section and uses the zero key; steered text has an explicit policy scope.
KVC scope resides after the AUXILIARY boundary; the DS4 tensor payload remains
unchanged. Old AR files/names retain their existing framing.

The independent [C17 steering policy](../development/STEERING.md#session-policy-and-transactional-history)
derives bank/scale/history scopes and can compose them with semantic image
identity. Its versioned 192-byte metadata codec and staged restore are tested
through the shared RAM/SSD envelope with synthetic host state. The optional
layer-zero U8[192] `LIE_STATE_STEERING_POLICY` role requires a cache-scope section
and, for KVC, resides after the auxiliary boundary. Its contents and combined
scope must be validated before model transfer; layout validation alone is
insufficient. The DS4 tensor body and leading client extension remain unchanged.
The owned C17 model-state binding now couples policy history and actual model
positions in provider capture/restore source. The underlying model codec validates
the unchanged model prefix, while policy/scales/combined scope are admitted
before transfer. Matching initial prefix histories are required; mixed or switched-off
histories cannot be reused as initially unsteered state. Inactive unused directions
preserve legacy framing. Shared-worker scoped lookup and live-job capture have
host qualification. The core refreshes scope after every completed changed-policy
forward, preserving the separate image identity and refusing uniform-history
reuse of mixed state. Actual GPU continuation remains pending. Existing opens
without a bank retain their RAM/SSD path.
Scheduled jobs select token-key candidates bounded by the first unapplied
physical step. Position-zero settings are applied before lookup; a longer
uniform cached prompt cannot skip a future change. Captures retain actual
mixed-history scopes. The initial lookup does not yet seek a mixed-history
checkpoint beyond that first boundary. No state framing or DS4 tensor body
changes for schedule metadata, which is a copied client control rather than
model state.
HTTP creation-time plans and the shared choices factory use these same rules.
Each child has independent model state, steering history and cache scope;
changing one choice does not change another or relabel its completed prefix.
Stored choice references preserve control snapshots after the foreground closes,
with retention charged to the record budget when a direction bank is present.
See the [format and restore contract](../development/STEERING.md#state-metadata-and-staged-restore).

Lookup, deduplication, supersession and protected prefixes all compare scope.
SSD indexes read only a bounded provisional scope; complete file digest/layout
validation and scope revalidation still precede returning a usable state.
Text-prefix restore reconstructs the saved physical tokens and tokenizes only
the suffix before checking the prompt frontier. A saved spelling can contain
more tokens than a fresh tokenizer pass. Scope validation precedes reconstruction;
geometry validation still precedes upload. Scheduled steering uses token-prefix
lookup and disables reconstruction to preserve its physical token indices.
Image jobs never use text-prefix reconstruction. Original images must be
resupplied after restart; neither pixels nor embeddings are persisted. Changing
future images conservatively prevents earlier-prefix reuse. The live Qwen
binding checks prepared positions/scope before upload and preserves the fresh
destination sampler. Default RAM is enabled for admitted complete-state vision;
only SSD defaults off. Original-weight vision qualification remains open.

## Multi-model requirement

RAM and optional SSD prefix caching must serve every supported model family
through the same C17 core. Qwen is the first implemented component binding and
KVC payload codec; its geometry must not become a requirement of the cache.

- The shared core owns lookup, priorities, eviction, budgets, immutable lifetime,
  optional lossless packing, persistence, cancellation and metrics. HTTP, bench
  and future chat/eval clients consume that same implementation.
- Each model binding describes its complete reusable frontier: ordinary K/V,
  recurrent or hybrid state, positions and any required auxiliary history.
  Model-defined components use versioned roles/representations; models without
  PLE, n-grams or pooled indices must not allocate or invent those components.
- Each interoperable model payload has its own C codec/mapping under
  `src/models/`. The KVC envelope and file I/O remain shared; model dispatch and
  identity checks belong at the loaded-model boundary, outside cache policy and
  HTTP. A KVC model id alone never selects a trusted live binding. Preserve each
  supported upstream payload exactly instead of encoding other models as Qwen.
- Active device KV layout and numerical compression remain model/provider
  capabilities. Shared checkpoint packing does not promise the same compression
  ratio or representation for every architecture or device. A new model must
  declare its state support before cache readiness.

Supporting several models does not authorize sharing checkpoints between
different weights, tokenizers, positional configurations or incompatible
representations. Validate identity and layout before any device mutation;
unsupported model payloads may remain opaque for offline copying but cannot be
restored. Live device sessions stay enabled by default; serialized RAM snapshots
use automatic sizing and SSD stays explicit opt-in.

Before extending live KVC integration, preserve these boundaries in model
selection, identity binding and auxiliary-history capture. Qualification of a
second family must exercise the same RAM/SSD policy and lifecycle with a
different component layout, refusal of incompatible identities/versions, and
independent cold-versus-restored logits/tokens on each supported device path.
Synthetic layout fixtures can validate the generic boundary but do not establish
inference support for another family. No second-family live KVC support is
claimed by the current Qwen implementation.

## Automatic RAM budget (October21)

The shared C17 core defaults to `LIE_CACHE_RAM_AUTO`. Bench and server accept
`--kv-cache-ram-mb auto`; YAML uses `kv_cache.ram_mb: auto`. Explicit integer
MiB remains an override; zero disables serialized snapshots without disabling
resident device sessions. No fixed4GiB host-cache default remains.

The provider supplies the complete state layout before capture. The largest
observed complete state includes token history, recurrent layers and admitted
predictor/vision/steering components, plus retained text metadata. Desired
retention is three such states per admitted device session: prompt, completed
history and transfer workspace. This is a policy target, not an allocation or
an eager copy for every token of configured capacity. It grows as actual
frontiers grow; original chunk scheduling and cache identity remain unchanged.

Effective payload budget is bounded by observed host `MemAvailable` plus
reclaimable owned retention, minus the existing2GiB staging reserve. Standard
Linux cgroup-v2 finite `memory.max` ancestors further bound it using
`memory.current`, owned retention credit and `min(2GiB, limit/10)` headroom.
Existing excess usage is subtracted before granting credit. Unknown memory,
unreadable/ambiguous cgroups or unsupported layouts admit no automatic
retention. The standard `/sys/fs/cgroup` mount is required. This observation
is not an atomic system-wide memory reservation: other allocations can race,
allocator overhead/RSS and independent SSD staging remain separate.

The synchronous core owner refreshes on lookup/capture/insert, evicts optional
entries under pressure and allocates lazily. Payload plus capture/expansion
workspace uses the effective budget; the existing index is separately bounded
to16MiB. An unknown budget skips retention, not inference. A provider lacking
complete state reports `unsupported-state` in automatic mode; explicit RAM or
SSD still fails closed. A provider read/write failure continues to poison the
request/core rather than becoming an ordinary cache miss.

`lie_prefix_cache_info` appends requested/desired bytes, largest complete-state
bytes, observed frontier, context capacity and budget status. HTTP telemetry
and core bench samples publish them; `budget_mode=auto` and a null requested
numeric budget distinguish automatic policy from manual0/off. Existing
cache0 historical measurements retain their counts and timing definitions.
CPU fixtures cover grow/shrink/unknown/unsupported and exact restored token
streams. Separately, [original-Qwen R131/R132](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/AUTO-RAM-CACHE.md) qualify C1 AR/MTP full and partial prefix hits through8K
with262273 capacity, actual dynamic budgets, exact output witnesses and
reported PP/TG/whole-job latency. This does not qualify actual256K, vision,
multi-session or GLM complete state, and is not a numerical-kernel speed gain.

## Implemented RAM contract

The [KVC runtime binding](KVC.md#runtime-payload-and-ssd-binding) selects exact
DS4 Qwen text-AR payloads by default. Generic `lie_state` allocation and policy
remain model-neutral; the Qwen C codec describes its wire offsets and the loaded
provider binds model geometry and identity. Native aligned components remain an
explicit build-time control. CPU fixtures cover both; [GPU checks](../archive/KVC-GPU-RESULT.md) establish exact restore
through 128K with a reported memory/latency increase. Foreign unbound records are
not live states.

- A dynamically growing immutable checkpoint index, separately bounded to
  `min(cache budget, 16 MiB)`; payloads remain bounded by the configured total bytes.
  Account the allocation containing descriptor and payload; allocator/driver
  overhead and active sessions are separate. Allocation is lazy. Evict the lowest-utility
  eligible entries before capture; retained, in-progress capture and explicit
  codec buffers must fit the budget. LRU remains a compile-time alternative.
  Oversized checkpoints or a failed host allocation skip optional retention.
- Default policy captures cold/continued/complete-prompt/retirement/shutdown frontiers and can
  match rendered byte prefixes while retokenizing only the suffix. Exact saved
  physical history is preserved. `--cache-policy legacy` retains the earlier
  single aligned physical-prefix capture schedule. See
  [policy settings and qualification](CACHE-DS4-POLICY.md).
  Generated captures preserve the longest prefix reusable by the original
  prompt when both checkpoints cannot fit, without permanently pinning it.
  [Admission rules and qualification](../development/CACHE-PROMPT-RETENTION.md).
- Each model open has a process-local domain. Same domain, context/chunk,
  component representation and shapes are checked before restore mutation.
  Because entries never leave the live model instance, they cannot cross model,
  device, build or process reopen. This is not a stable disk compatibility ID.
- A recipient is an empty independent sequence. Sampling, seed/RNG, penalties,
  output parsing and transport state belong to the new request. Completed prompt and generated-token
  frontiers may be captured; request-local sampling state is not resumed. Complete MTP checkpoints use the
  extension above; vision and joint MTP/vision also bind prepared positions and
  the semantic image scope before device mutation.
- The C model representation includes physical tokens, host logits, n-gram
  history, PLE history, convolution and recurrent state, attention K/V,
  chronological unpooled index keys and pooled block keys plus their frontier.
  Ring wrap is handled by the binding, not exposed in the core payload.
- The existing single device owner performs completed transfers. Owner-only
  entry mutation pins the selected checkpoint until the synchronous call ends;
  cancellation is latched and borrowed storage stays alive through completion.
  There are no extra engine threads. No HIP error may become a cache miss:
  failed mutating restore poisons the runtime and retires affected work.
- Cache policy is shared by every core client. `lie_core_options_init` enables
  live sessions and leaves serialized RAM snapshots off. Setting
  `prefix_cache_bytes=0` affects snapshots only; `live_session_cache=false`
  disables idle device-session reuse. A
  provider without component-state support refuses enabled cache at readiness;
  it does not silently ignore the requested policy. Pristine reference builds
  must use explicit RAM-off settings.

The `.157` headless, Debug and sanitizer fixtures exercise ownership, isolated
clones, budgets/eviction, incompatible domains, faulty providers, cancellation,
Chat/Responses usage and direct bench graphs. Device qualification passes the
[predeclared GPU protocol](../development/protocols/STATE-GPU-PROTOCOL.md), with [full results](../archive/STATE-GPU-RESULT.md)
through 128K and C8. CPU results remain NOT-INFERENCE.

## Optional SSD persistence — explicit opt-in

The C17 store and raw-v1/compressed-v2 component codecs are implemented in the shared core.
Enable with `--prefix-ssd-dir ABSOLUTE-DIRECTORY`, `--prefix-ssd-quota-mib N`
and `--prefix-ssd-staging-mib N`, supported by server and `--suite core`.
Serialized RAM snapshots remain independently configurable and now default to
automatic sizing; explicit zero keeps them off.
Live device sessions remain enabled unless explicitly disabled. There is no
implicit disk spill.

One bounded I/O worker, one operation slot, an explicit staging reservation,
private paths, exclusive ownership, quotas, atomic commits and full identity /
checksum validation preserve the owner-thread restore boundary. Immutable RAM
states use reference pinning for asynchronous writes; completed reads remain
reserved until upload/release. Neither HTTP nor the numerical worker performs
serving-time disk syscalls. Startup identity and index admission occur before
READY. The [exact format, accounting, tests and remaining device gates](SSD-PREFIX.md)
are authoritative. Active KV paging and PLE/weight streaming are separate features.

## Retention policy and compression boundary

The shared C17 core now implements these independent default-ON CMake options:

| Option | Enabled behavior | OFF behavior |
|---|---|---|
| `LIE_CACHE_UTILITY` | Decaying reuse, tokens per retained byte, anchor/continuation weighting | LRU |
| `LIE_CHECKPOINT_COMPRESSION` | Bounded lossless byte-plane/Zstandard checkpoint packing, raw fallback | Raw checkpoints; no codec dependencies |

Utility now follows the six-hour wall-clock DS4 score and purpose weighting;
SSD creation/use timestamps and saturating hit counts persist in native v3.
Dynamic index memory is accounted separately. Compile-time
`LIE_DS4_CACHE_POLICY` is default ON alongside utility and compression; runtime
`--cache-policy legacy` selects the previous capture schedule. Full contracts,
CLI options and CPU/GPU status are in [CACHE-DS4-POLICY.md](CACHE-DS4-POLICY.md).

Packing operates only on a uniquely owned immutable aligned state. Exact DS4/KVC
payloads and semantic-scope bindings are excluded so their representation stays
unchanged. The original AR RAM/SSD chunk-namespace probes preserve raw DS4
payloads and pass full-prefix/output equality
([functional receipt](../development/validation/prefill-cache-original-point-2026-10-07.json)).
For an eligible aligned payload, physical tokens stay
uncompressed; all remaining bytes, including floating-point bit patterns, use
independent 1 MiB Zstandard/raw blocks. Four-byte words are reversibly split
into byte planes before level-1 compression, without interpreting their values.
Static codec contexts keep all explicit workspace inside admission. The removed
LZ4 codec 1 is rejected; existing raw and Zstandard codec 2 files remain
readable. Payloads below 64 KiB stay raw. At least 50%
saving of the complete retained allocation (descriptor plus stored payload) is
required. Three deterministic samples totaling at most 48 KiB reject low-benefit
inputs before allocating or scanning the full candidate. This is a conservative
heuristic: it may skip compressible inputs; passing it does not bypass the final
size gate. Insufficient budget, allocation failure or an inadequate saving leaves
the original unchanged. The earlier 12.5% gate is retained only in dated R5/R6
measurement capsules, not in the current admission policy. The budget includes the source, candidate
and explicit codec scratch; allocator internals/overhead and device memory are
separate. Restore reserves the complete expanded payload and may evict other
entries first. A checkpoint that cannot fit with its restore workspace is not
promoted from SSD into RAM. No fixed compression ratio is promised.

Captures and RAM expansion remain completed calls on the single device owner;
packing does not add a thread or GPU overlap. These CPU passes can increase
capture/restore latency and delay peers. SSD import packing runs on the existing
bounded I/O worker, checks cancellation between blocks, and stays inside its
staging reservation. Serving credits, bounded queues and cancellation ownership
remain in the core. Measure C1 timings and C2 responsiveness separately; the
presence of a codec does not prove a reactive speedup.

Upstream [DS4's disk eviction score](https://github.com/antirez/ds4/blob/main/ds4_kvstore.c),
reviewed 2026-10-02, also weighs reuse, saved tokens per byte, checkpoint purpose
and superseded continuations. Its header's `quant_bits` identifies routed expert
weight quantization; it is not KV precision. LIE now implements its utility formula and progressive policy; binary format
and cross-quantization interoperability remain separate pending work.

The Qwen3.8 path in [DS4's model engine](https://github.com/antirez/ds4/blob/main/ds4.c#L59813-L59929),
reviewed 2026-10-02, writes live K/V and pooled block keys as 16-bit tensors,
recurrent/history/index data as 32-bit tensors, plus tokens and logits. Its
`qwen4_session_save_payload` uses bounded tensor copies, not a generic compressed
stream. LIE already retains live text-state rows with these numerical precisions;
it additionally keeps only the unpooled index tail. The two binary formats are
not interchangeable. DS4 Qwen support must not be conflated with the separate
DeepSeek learned-compressor path, and LIE's Zstandard codec is not a port of an
antirez compression algorithm. Qwen active K/V and block keys remain F16,
with the required F32 recurrent/other components. Checkpoint packing does not
reduce the active device allocation. Low-bit active KV still needs a distinct
model representation, matching attention/prefill/batch kernels and long-context
quality/performance qualification; it is not implemented by the lossless codec.

CPU fixtures cover exact special floating bits, mixed/raw blocks, valid-checksum
malformed frames, budgets, pins, utility aging/eviction, core restore and SSD
restart. These are NOT-INFERENCE. [R6](../archive/CACHE-COMPRESSION-GPU.md) additionally
qualifies exact original-weight compressed SSD restart at 128K, while measuring
an unfavorable 15–16% saving/latency tradeoff. Its old admission threshold is
preserved in the evidence; the stricter current benefit gate is qualified
separately. Active KV precision remains unchanged.


## Requested DS4 representation parity — clarification, 2026-10-02

The required target is DS4-compatible state representation in both RAM and SSD.
The owner subsequently clarified that high-ratio compression may be deferred
when absent from antirez's implementation. For the reviewed Qwen path below,
an additional high-ratio codec is therefore outside the current task; a large
memory reduction is not an acceptance gate for format parity. An unrelated
lossy Q4/Q8 checkpoint codec would not establish DS4 format compatibility.

The reviewed upstream RAM path `ds4_session_save_snapshot` calls the same
`ds4_session_save_payload` dispatcher used for persistence; its Qwen branch is
`qwen4_session_save_payload`. The inspected Qwen path stores live F16 K/V and
F32 recurrent components. It does not add a high-ratio compressed stream.
References: [RAM snapshot](https://github.com/antirez/ds4/blob/main/ds4.c#L61007-L61074),
[family dispatch](https://github.com/antirez/ds4/blob/main/ds4.c#L60043-L60060),
[Qwen payload](https://github.com/antirez/ds4/blob/main/ds4.c#L59813-L59929).
These are read-only upstream-main observations dated 2026-10-02, not a pinned
cross-runtime interoperability qualification or an audit of every fork.

The existing LIE v1/v2/v3 envelope remains its own format. Identical scalar
precisions do not mean binary interoperability. KVC import/export still needs
a model-specific converter and independent qualification. A future compression
extension should identify the corresponding antirez function/version before
claiming parity; it does not block current format and cache-policy work.
No DS4-owned source, cache, model, service or evidence has been changed.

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
[BACKEND.md](../BACKEND.md).

Gufo `SessionSnapshot` and external `SamplerState` were audited as coverage
references. Neither Gufo v14 nor DS4 native19 is an accepted LIE payload. The
version 1 C codec imports only its own validated component representation, never
one of these opaque upstream payloads.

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

## Version 1 disk framing

The [frozen component envelope](SSD-PREFIX.md#legacy-identity-and-version-1-framing)
uses a 160-byte little-endian header, a bounded table of 64-byte section records,
and the complete immutable payload. SHA-256 covers all framing and payload bytes
with the checksum field zeroed. A separate complete model/build/execution identity
is checked before the new live model domain is assigned. Layout validation and a
nonmutating provider geometry check precede upload. No cross-backend portability
or exact sampler/session continuation is claimed.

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

## Required validation before device acceptance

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

## Joint MTP/vision state

The Qwen joint layout uses one `LIE_STATE_AUXILIARY` boundary: the existing
100-byte MTP controller, residual/kept hidden rows, then U8[32] `CACHE_SCOPE`.
The DS4 base and MTP-only/vision-only framing retain their existing meanings.
Joint finish/check require independently prepared MRoPE positions and semantic
scope; the ordinary text and vision-only entry points reject a joint state.
Predictor catch-up requires retained hidden rows covering every missing position.
The adapter commits trunk, predictor, controller and vision layout only after
completed transfers. Cancellation/failure cannot publish a usable frontier.

## Response history is separate from KV retention

`lie_records` retains normalized request history, validated output, a bounded
semantic event journal and target-token witnesses in C17. This supports stored
Chat/Responses, continuation, background cancellation and stream replay for any
provider using the neutral contracts. Its independent record-count, RAM-byte
and TTL bounds use `--response-store-*`; no record is persisted to SSD.
The byte quota reserves worst-case output and job witness capacity before
attachment. Deleted/expired records become invisible immediately; existing
reactor pins remain charged until released. Worker scratch and numerical
sequence state are released at device retirement; immutable witnesses remain
until the final job reference. This store is separate from model weights,
active KV state and the RAM/SSD reusable prefix cache.

Final output can close reactive demand before numerical sequence teardown
publishes `retired`. The retained consumer accepts CLOSED demand and continues
until semantic TURN_END; it neither treats that interval as a collection error
nor declares the response complete early. This rule also applies after the
creating background stream disconnects. Invalid credit operations remain errors.

## Spark lossless packed weight residency

The original GGUF remains read-only and is separate from request/KV state.
When both numerical phases select a packed expert loader, the weight owner
can retain only that lossless packed representation. Typed original metadata
remains available, but raw device spans are empty and cannot be used as a
fallback. Mixed-phase ownership retains both representations and charges both.
The runtime rejects incompatible phase policies before creating its state or
graphs. Weight loans outlive all request graphs and consumers; checked close
retains unreleased allocations after a retirement failure. No KV/SSD policy
or reactive submission-owner count changes with this optimization.

SP07 dense Q8 packing is additive to that expert replacement: the original
dense GGUF span and the exact code/F16-scale decode sidecar coexist. The C17
owner admits their combined bytes, packs on its ordered CUDA queue before
runtime graphs borrow either view, and retires each allocation after dependent
work. A failed retirement retains the allocation for checked retry. This
changes no request State, KV cache, PLE/SSD ownership or reactive thread count.

SP08's selected joint Q8 prefix is a third, separately admitted storage class.
It is packed after the raw bundle uploads, before dependent runtime graphs
borrow it, and retired before the raw bundle parent. A retirement failure
retains the sidecar and owner for checked retry. The two joined projections
borrow that sidecar only for decode; original F32 rates and prefill retain
their own typed views. No State or reactive ownership changes.

## Optional initial sampling anchors — November 15, 2026

R1180 separates callback counts from stored-record budgets: selected traces and
initial anchors may observe up to16777216 callbacks after rebuild, while trace
record, byte and scratch limits remain unchanged. The explicit bounded selected
opener copies its immutable budget into the private writer and policy sidecar.
Readers check that recorded budget; they do not upgrade historical4194304-event
captures. No RNG, history, KV/session, checkpoint or state ABI is changed.
[HOST qualification and remaining HTTP/model limits](../development/validation/mini-sampling-source-budget-r1180-2026-11-16.json).

The separate bounded first-target offline reader binds complete trace data to
exact physical inputs and caller-expected RAM frontiers. It owns private copied
row/history/RNG evidence, not a model/session/cache object. Comparing cold,
partial-RAM and exact-repeat rows does not mutate state or qualify a cache fix.
No serialized KV representation, restore path or native state ABI is changed.
[HOST data/client controls and remaining GPU gate](../development/validation/mini-initial-target-data-review-r1134-2026-11-15.json).

The initial-target diagnostic records actual first-observed target RNG words,
configured seed, position and raw-bit fingerprints in an exclusive private
sidecar. It never consumes RNG or changes sampler/history/KV state. This is not
serialized request state, an exact-session resume mechanism or a way to recover
an unrecorded random-device word from a historical request. It records no full
logit/history arrays or complete entropy timeline. A usable initial anchor needs
independent physical-prompt/job/condition and final producer/inventory binding.

The server installs the composed observer before admitted jobs, retains both
writer contexts through owner shutdown/join and closes the wrapper before its
forwarded trace. A retained owner failure retains the contexts until process
exit. Default-off HOST lifetime/HTTP qualification does not establish actual
original-model equivalence, numerical state reproduction or a quality fix.
[Explicit scope and source binding](../development/validation/mini-initial-target-anchors-server-r1124-2026-11-15.json).

## Native state diagnostics and optional reports — October 15, 2026

The native state qualification records bounded `first_frontier` top-logit
observations and `decode_stop` records with the provider-observed terminal ID.
These are diagnostics, not extra timing samples or inferred EOS outcomes.
`tools/bench-report.py` now validates and retains them in `diagnostics`, while
keeping the same pair accounting and failed/incomplete-run refusal. Older
files without diagnostic events remain readable. Completed partial final
chunks are supported by the native writer's provider/state admission; the
optional report no longer applies a separate modulo rule. The
[checkpoint](../development/validation/refactor-state-report-2026-10-15.json)
records the three resolved report failures, new EOS/invalid-record checks and
unchanged native measurement/state code. No original-model or performance
qualification is implied.

## Matrix resource ownership — October 16, 2026

The selected Qwen BLAS/Lt context and exact-shape plan cache now live in the
C17 matrix runtime. Plans belong to the execution owner, not a request, KV
checkpoint or persistent codec. Graphs borrow the plan's resources; the caller
must retire those consumers before checked close. Failures retain unfinished
resource storage for retry, with submissions disabled. Host metadata has
explicit accounting; vendor-internal allocation bytes are not inferred.

The current model adapter still uses explicit legacy destructor release after
its existing device frees and before stream destruction. This preserves its
old failure policy and does not close the final Model/Session lifetime debt.
No new queue drain, persistent state format, KV policy, reactive loan or
scheduling rule is introduced by the matrix ownership transfer.

Q8_1 vector staging now shares one owned quantizer for dense and routed-vector
callers, including routed plane strides. This transfers numerical/layout/launch
ownership only. The existing two input slots, scratch arena, route-group storage
and graph completion lifetime remain with their current owners. No persistent
codec, KV state, scheduler, slot alternation or reactive loan rule changes.
The generic quantizer preserves its enqueue-only error contract; the caller's
HIP error query still occurs at the original point.


## HC extraction candidate state — October 16, 2026

`lie/qwen_hc_state.h` centralizes the existing HC epilogue flags, normalization
representation, inject partial count and borrowed deferred normalization
identity. Eligible deferred rows remain2048/4096/8192. Publication clears the
previous identity before rejecting invalid pointers/rows. Matching requires
identical residual/gamma pointers and row count, and an available scale buffer.
Consumers keep a local snapshot through both ordered down and up/inject enqueue
steps; clearing the published identity does not free or modify GPU storage.

The selected executor's Combine and batched/MTP scratch paths reference this
same state. Taking a pending half-output epilogue clears both pending flags
before trying its fused/fallback kernel; F32/shared-expert ready flags retain
their original consumption points. Batched scratch switching retains its
original three resets, without adding other clears or stream waits. This is
borrowed host policy, not final model/scratch/graph allocation ownership or a
persistent codec change. CPU/sanitizer checks pass; numerical/model GPU checks
remain pending. Reactive cancellation/output loans retain their current owner.

### Deferred MoE-to-next-injection handoff — October 21, 2026

`lie_qwen_hc_deferred_inject_ticket` describes an already enqueued injection
for the adjacent attention mixer. It is separate from the materialized-norm
ticket: the consumer still reads the F32 residual and deferred scales, and
must not substitute the existing F16 projection copy. Its identity includes
residual, gamma, scales, row count, injection weights and partial-output buffer.
Publication first clears the old identity. A take consumes the ticket on both
match and mismatch. The ticket is local to one forward, never session, cache,
snapshot or graph-persistent state. It neither owns nor frees device memory.

The candidate producer requires ordinary AR prefill with exactly 2048 rows,
an adjacent layer inside the current forward, no next-layer PLE modification,
no FFN steering and the existing raw F16 down/up plus F32 injection route.
MTP, speculative verification, batched execution and unsupported rows retain
their existing callers. The consumer additionally checks the deferred norm
identity, three-part injection and the existing deferred epilogue route. On a
match it skips only the separately enqueued injection; down/up projections
and their state transitions are preserved. Cancellation or an early return
destroys the local ticket with the forward.

`lie_qwen_hc_moe_next_binding` holds eleven borrowed device spans. Shape,
capacity, alignment and overflow checks precede enqueue. Overlap is rejected
except for the exact current/next injection-buffer alias: the kernel consumes
each row's old partials before replacing that same row. A rejected binding
permits the original producer. An accepted enqueue does not permit replay on
an already mutated residual; the caller retains its HIP/stream error checks.

The shared half-MoE body preserves the original F32 residual/scales, F16
projection output and both distinct F32 normalization rounding orders. R197
qualifies complete component outputs and graph continuations; R198 checks the
actual C17 identity/binding gates under ASan/UBSan and binds the same kernel
body to the shared bench/server executor. R199 verifies model launches and
R200 confirms matched prefill benefit. R201/R202 select this handoff automatically
for optimized gfx1151 ordinary2048-row prefill: the same qualified module,
normal-default launch proof and exact outputs through8K. The internal
`LIE_DIAG_HC_MOE_NEXT=0` override retains a native diagnostic control. Other
targets/phases/row counts keep native callers; no MTP or HTTP quality claim.

## Attention/indexer extraction candidate views — October 16, 2026

The attention/indexer C ABI carries borrowed device positions, masks, cache
views and scalar split scratch; it does not assume ownership of KV, model,
session, graph or reactive output loans. Original physical positions continue
to address KV/ring/masks, and the owned DeviceRope view retains image-axis and
frequency metadata. Graph-replayed positions are not read or frozen on the
host. Scalar split partials remain `(max, sum, unnormalized accumulator)` with
the original merge order; no online-softmax or mask compaction rewrite occurs.

The C17 launch plans are ephemeral value objects and contain no device pointer,
checkpoint payload or shared mutable counter. Both clients link the same owners.
Final numerical/graph/model/MTP/vision qualification is deferred by owner direction
to the end of phase E implementation; current checks are CPU/source/link only.

### Packed F16 indexer candidate

The opt-in gfx1151 provider reserves 34,611,200 bytes immediately
after the full native score array. Both spans share the existing
executor allocation and ordered stream. Bounds overwrite scores
temporarily; the exact top-k mask is the output. The arena layout
is 32-byte aligned. The C17 selector and binding check physical
frontier, slice geometry, capacity and nonoverlap before enqueue.
The extra space belongs to executor scratch. Session state, graph
replay and snapshot payload contain no references to it.


## Recurrent extraction candidate state — October 16, 2026

PLE/GDN bindings borrow existing convolution histories, recurrence banks,
prepared Q/K, output and speculative rollback slots. C17 plans transfer no
ownership and contain no persistent state or mutable device counter. Scratch
history remains after `rows * channels` convolution elements; saved-history
convolution and row-split selection retain the original order. GDN rollback
row0 stores the full matrix bank; later rows store the original K/value/rate
payload. Keep1..7 restores retain their original arithmetic and address layout.

Batched descriptors preserve size/alignment/member offsets and seven null
rollback slots on default initialization. Requests retain disjoint state/scratch;
queued operations and graphs borrow them until completion. Model/session/root
allocation, cancellation and reactive output loans remain with their current
owners. No KV codec, scheduling, cache retention or snapshot policy changes.
CPU/source/link checks pass; numerical rollback/graph and original-model feature
acceptance waits for final E qualification.


## Routed extraction candidate views — October 16, 2026

Routed bindings borrow compact expert buckets, token/slot maps, input/scale
planes and original output storage. C17 launch plans contain no device pointer,
mutable route count, state checkpoint or owning allocation. Compaction retains
16-row padding, original atomic assignment order and -1 padding initialization.
Actual IDs/counts remain device data governed by the model binding contract;
no host readback or synchronization is added. The owned IQ2 magnitude/sign
codebooks retain original bits; no weight file, persistent codec or cache
identity changes. Output consumers/graphs retain all views until completion.
Scratch/route/model-root allocation and reactive cancellation/output ownership
remain with existing owners pending final C17 root transfer and qualification.


## Token/selection extraction candidate views — October 16, 2026

Embedding, normalization, router/MoE and MTP-hidden contracts borrow existing
model rows, device token/row indices, route outputs, residual and hidden banks.
Their C17 plans carry immutable geometry only, and transfer no model/session/
checkpoint ownership. MTP hidden input follows the device row at replay time;
callers retain the selected branch's source span and output through completion.
The generic candidate layout is the original8-byte F32/I32 pair. Two caller-
owned ID workspaces alternate according to the original pass parity; all
original logit and score spans remain borrowed. No buffer is allocated, freed
or committed by selection planning/enqueue. Queued/graph consumers retain their
loans until completion. Sampling RNG/history, Model/Session and broader graph/
root ownership remain transitional and require their own final E transfer and
qualification; these source changes do not alter KV formats or reactive policy.


## Routed vector decoder extraction candidate scratch — October 16, 2026

The decoder borrows original36-byte Q8_1 blocks, token/expert IDs and outputs.
C17 plans describe scratch bytes and ordered kernels only; they own no queued
buffer or persistent model/session state. Gated1-row needs no group scratch;
rows2..8 retain token-slot masks per anchor, and larger Q4 batches retain the
leading device group count followed by72-byte records. The old temporary pool
still loans packed input plus group storage in the same allocation/order and
must retain queued/graph users under its existing lifetime. That pool/context,
process-global hints and final C17 model/root retirement remain open.

The private typed adapter aliases the globally defined C17 group record, with
compile-time type identity and host size/alignment/offset checks. Fixed Q2's
quantizer view remains one row/ten planes with the original logical/physical
strides. Group kernels still produce their device lists and atomic append order;
no CPU compaction or new synchronization occurs. Numerical graph/model/rollback
qualification is deferred to final E acceptance; no KV codec, reactor policy,
output-loan or persistent checkpoint change is claimed by this extraction.

## Expert route metadata owner — October 16, 2026

`lie_qwen_route_state` belongs to one executor. It borrows the original pinned
counts/map storage, and records map spans, maximum bucket size and tile policy.
The adapter retains its original count-ready event synchronization before C17
preparation and the single ordered upload afterward. The no-matrix and failed-
event paths retain the original subset of state resets. No asynchronous reader
or reactive lifecycle is added. Per-call MMQ limits are copied values; another
executor cannot overwrite the state of an already prepared launch.

Host count/map storage and queued device consumers still belong to the
transitional executor. Its full graph, scratch, stream, model/session and
checked-close transfer remains open, together with matrix MMQ retirement.
Final E GPU/model qualification must cover changed-input capture/replay,
mixed/sparse routes and distinct sessions; CPU map equality alone is insufficient.

## Shared MMQ policy value lifetime — October 16, 2026

MMQ device/tile/grid descriptors are per-call C17 values. They borrow no model,
device buffer or asynchronous observation. Qwen still queries the same device
at its original wrapper boundaries, then consumes explicit plans in its
existing numerical enqueue. Stream-K fixup storage remains borrowed from the
old pool, with unchanged allocation, zeroing, main-launch, last-error and
fixup-launch order. This source increment does not retire that pool/context or
make its final close checked. GLM's existing checked buffer/submission lifetime
and route tickets are unchanged; only duplicate LDS arithmetic is centralized.

## Shared matrix-fragment numerical lifetime — October 16, 2026

The owned fragment header creates no host model/session state, handle,
allocator, scratch loan, event, stream or callback. Fragment values retain
their original per-thread register/shared-memory interpretation and copy
alignment rules. The same header is parsed at global scope before each private
numerical namespace imports aliases, preventing accidental namespace-owned
copies or dependence on an upstream model enum. Every pushed architecture or
diagnostic macro is restored. No queued lifetime, cache, reactive transition or
retirement policy changes in this extraction; MMQ decoders/quantizers and the
remaining model/resource owners are still separate unfinished work.


## Explicit temporary GPU arena lifetime — October 16, 2026

The selected Qwen Executor holds one explicit C17 `lie_gpu_scratch` root bound
to its device, stream and creator thread. Temporary C++ tickets borrow aligned
LIFO loans; their release does not wait for or certify GPU completion. The
arena is not serialized session/KV state and is not shared through a global
device registry. GLM's existing fixed session workspaces are unchanged.

Growth retains the original drain/free/allocate sequence and refuses live
loans. Failed close retains the root for retry, forbids new allocations and
still allows outstanding loans to release. Graphs and future submissions must
retire before final close; the C17 arena owner cannot infer graph reachability.
Final model/session root ownership and checked graph/matrix/stream retirement
remain open. The transitional destructor's visible abort is not a completed
failure-recovery contract. CPU fake-address tests are not GPU lifetime evidence.


## C17 graph resource lifetime — October 16, 2026

The selected session stores an opaque C17 graph owner instead of C++ warmup and
executable containers. Executables retain their original shape keys and stable
operand addresses; replacing host metadata does not change device Control,
MTP frontier, KV/recurrent state, masks or numerical reductions. Prefix/suffix
PLE execution keeps the original optional synchronization boundary.

Partial capture/instantiation/destruction failures keep exact handles. A failed
owner refuses new runs; its retirement may be retried. A failed rollback graph
invalidation returns before any captured row is freed or its pointer cleared.
The original warm shape remains after selective trim, so a later admitted grow
captures new addresses without another eager warmup. Complete invalidation
clears both handles and warmup metadata only after their successful destruction.

Vision still owns its existing stable DeviceRope descriptor and transfer order.
If descriptor identity changes, checked graph invalidation propagates failure
instead of dropping failed handles. Vision Prepare, device allocation ownership
and final model/session close remain separate E work. A checked graph close
must finish before freeing any borrowed session/model/stream storage. The
transitional destructor still fails visibly if it cannot retire that owner;
it is not a recoverable final root. No GPU lifetime qualification is implied.

## Checked device and pinned storage — October 16, 2026

Selected Qwen executor scratch buffers, session recurrent/KV/indexer/PLE/Control
storage, rollback rows, batch staging and resident device weights are registered
with C17 owners. Typed pointers remain borrowed views. No numerical layout,
conversion, KV precision, physical frontier or serialized checkpoint changes.
Temporary pinned constructor allocations are registered immediately, before
later constructor steps can fail. Weight staging/conversion scheduling remains
unchanged; its separate upstream staging owner has not yet been retired.

The optimized gfx1151 Qwen HC-down tile12 reader uses the C17 GPU weight
mirror owner for 97 immutable F16 matrix views. Model preparation
requires one text session in AR, a consistent original Antirez Q2 or Q4
routed tensor profile and sufficient GPU memory. If any eligibility
check fails, the executor uses the native reader. Each view charges 6,657,280 bytes
for the maximum payload, directory and preparation scratch. Publication
requires completion of classification, row-offset assignment and packing
on the mirror stream. The original source stays pinned while a mirror owner
or any executor loan exists. The executor drops its loan after checked
retirement of device resources. The model retires the mirror before closing
the original resource root. The packed arena and directory are model-resident
resources with no serialized session or KV representation. Only an ordinary
one-row F16 HC-down scalar dispatch can borrow the packed weights.

The HC-up reader uses a second mirror owner with the same budget,
publication and graph-retirement rules. Its four-byte row directory
and packed arena reserve 6,594,560 bytes per matrix. It checks memory
headroom after HC-down preparation. Only the ordinary one-row F16
mixer can borrow the HC-up view. The mirror has no serialized state
representation.

Rollback trim first retires graphs with the original predicate. Each row's
borrowed pointers are cleared only after successful release; a partially
completed trim retains later rows and its conservative depth/byte bookkeeping.
A retry skips the already-cleared addresses and completes bookkeeping without
double-free. Reset preserves its zero sizes/order and propagates zero failures.

Executor close retires pending row reads, then uses the C17 checked numerical/
allocation close composer instead of dropping failed matrix resources. Final
recoverable model/session ownership, DeviceInput/encoder resources, vision
Prepare and sampler/RNG state remain E work. Neither source extraction nor
CPU fake-address tests establish device lifetime or model numerical acceptance.

## Vision descriptor and asynchronous source retirement — October 16, 2026

The selected DeviceInput now borrows descriptor/position views from C17 instead
of owning raw HIP allocations. The device descriptor remains stable across
position-buffer growth. Admitted image grids, integer positions/delta, transfer
order and successful device allocation/free order are preserved. Text-only
empty layout remains lazy and adds no device allocation. Existing embedding
reuse still requires the same nonempty prompt identity and encoder.

C17 owns the temporary host position array and persistent host descriptor.
Their storage remains alive when a copy partially enqueues then fails, or its
completion fails. Failed growth release retains the old allocation/capacity;
the original growth path already checked that free, while its destructor had
ignored release failures. This change centralizes retention rather than claiming
that original checked growth discarded its pointer on failure.

The committed layout projection is updated only after successful completion.
After graph retirement, checked input retirement drains outstanding borrowed
sources, releases device storage and keeps retired metadata until final close.
Encoder/Embedding storage and the final model/session close pipeline remain
separate E work. CPU fake delayed-copy fixtures prove the ownership contract,
not the failure behavior of a particular HIP driver or complete vision serving.

Selected encoder projections and strided attention now enter C17 matrix policy
and cache/lifetime ownership instead of an owning HipblasLtGemm object. Each
encoder still borrows its existing BLAS handle and queue; plan keys retain exact
rows/m/k and canonical BF16 storage. Failed Lt support is retried according to
the existing runtime cache behavior and can use the original BLAS fallback;
retirement failures retain resources and refuse execution. Plan descriptors
retire before the Lt handle, after queue completion. No KV, image placement,
weight conversion, encoder kernel arithmetic or serialized state changes.
Encoder/Embedding allocations, BLAS/stream owners and final recoverable
model/session close remain separate unfinished work.

## MTP proposal vocabulary candidate — October 18, 2026

The optional reduced-head vocabulary is a C17-owned child of the Qwen session
host. Its special/rare table is derived from committed physical token IDs;
it owns no neural weights and consumes no RNG. Successful device reset and
snapshot host publication clear the derived map and advance a runtime epoch.
A failed device reset retains the old map with the invalid session. Later
preparation reconstructs the same first-use order from the restored tokens.
The epoch forces the numerical bridge to clear and rebuild its copied device
rows before choosing them. No pointer, map or epoch is serialized; ordinary
prefix snapshots keep their existing format. This does not qualify exact
generation/RNG resume across changed proposal policies.

The derived map's pending-head tag is also runtime-only. It proves only that
the row map and subset mode are unchanged, not that a predictor/parent is valid.
The existing C17 cycle still validates that parent and position independently.
The tag is cleared before replacement work; an empty replay cannot mark a head
as freshly projected. Failed work does not publish a new tag. The shared reset
and snapshot-commit invalidation clears it with the map. No new RNG draw or
serialized field is introduced.

Device row and ID buffers belong to the existing session GPU resource owner.
The checked native close/drain precedes host-child destruction, including a
retained failed close. The GPU fixture qualifies the three independent logit
leaves only; original-model head selection and restore acceptance remain open
in the [partial receipt](../development/validation/refactor-e09-v-mtp-vocab-2026-10-18.json).
The [later current-route receipt](../development/validation/refactor-e09-v-mtp-vocab-head-2026-10-18.json)
adds bounded original-model head selection, greedy prefix restore,
sampled correction replay, C2/cancellation and bench/HTTP parity. Exact
sampled snapshot resume across proposal policies and actual device-fault
retirement remain unqualified.


### Conditional MTP penalty workspace (source integration, qualification pending)

Greedy repeat/frequency/presence verification prepares at most seven conditional
history rows under an isolated tentative sampler. Its accepted anchor is already
in the history; only preceding drafts are added to subsequent rows. Committed
history, grammar and RNG remain unchanged. The original snapshot contains none
of this shared transient workspace. C17 owns bounded pinned/device packet growth
through the executor resource root; root accounting includes old/new overlap.
C17 drains after upload/launch/download even on error, retains both submission
and drain statuses, and prevents reuse after failed drain until checked root
retirement. Grammar, DRY and logit-bias policy fallback remains explicit.

## Opt-in Qwen predictor cache replay

`LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE` distinguishes predictor K/V position
from carried residual validity. Known hidden rows may fill K/V without a full
predictor forward. Such a fill invalidates the residual. Recursive forward and
head projection require a completed full predictor forward. Position-changing
rewind, reset and failed mutation cannot retain a valid residual. Snapshot v5
records and validates the residual flag; v4 is rejected before transfer. The
candidate numerical identity includes its recipe hash. This is an internal
candidate, with separate original-weight state and performance admission.


Full predictor-cache candidate feed contract (R195):
`lie_qwen_session_execution.mtp_prefill_cache` is an immutable executor fact.
When MTP is enabled and physical history is nonempty, it requires catch-up with
the first token of the next chunk before target forward, even during prefill.
A catch-up error prevents target/history advancement and leaves host validity
false for explicit recovery. An exactly reused prefix performs neither action.
The default false capability preserves the legacy decode-only predictor.


Temporary prompt checkpoints use the same complete `lie_state` description and
transfer validation as RAM prefix snapshots, without entering a persistent
cache index or changing the state/wire version. A replay-only handle retains
physical IDs, model lifetime and semantic/prefill identity; it does not pretend
to contain recurrent/KV tensors. Replay is chunked through the device owner,
including normal asynchronous preparation and cancellation. Capture is before
decode; no tensor-only rewind of Qwen hybrid state is assumed. See the
[original DS4 bench contract](../development/DS4-BENCH-CACHE-PARITY-2026-10-20.md).

## Private service-aware row requests (October 22)

Qualification-only per-ticket expansion resets on slot/generation reuse. The
reader chooses queued priority/generation before comparing its global issued
batch count with the selected request's limit. Only an eligible slow completed
batch with remaining unissued work may expand the exact work shape; a failed
clock sample cannot trigger expansion. A completed batch returns one issued
credit exactly once. Cancellation drops unissued rows without inventing credit
returns and cannot publish completion until issued output writes retire.
Already-issued reads are not preempted by demand. No API caller overlaps
exclusive close; failed joins retain the owner for an explicit close retry.
This private CPU-qualified state machine has no production-default or measured
performance admission yet.

R226 additionally verifies this private state machine through512original-model
jobs: all64large completions per candidate process return issued credits to0,
no clock error, and two external process/group/KFD scans pass after checked
retirement. Numerical/output/state gates pass, but the mixed service-credit
performance result is not admitted. The ordinary32-reader product is unchanged.

## Private per-request encoded-row retention (October 23)

A qualified private submit copies its publication limit into the same retained
reader request before worker dispatch. A different submit cannot alter that
limit. Cache lookup remains valid above the bound;only missed-row publication
changes. Normal untagged requests retain native publication. The original
FREE/READING/FINALIZING/READY and staging states/transitions are unchanged.
Cancellation still retires actual issued writes before collection;stage release
detaches its output borrow while independently owned storage drains. No global
live-policy setter or additional thread/lock is introduced. R273connects the
private shared C17model owner: policy is configured once before any sequence,
ticket or reader submission; accepted requests copy their scoped hint.
Lookahead inherits copied scope,chooses at its own frontier and refuses scope
mismatch on promotion without losing the hint. A later sequence registration
cannot rewrite issued work;new non-C1work falls back. The minimum distinct-row
guard uses the existing dedup plan. Source/CPU/static client qualification does
not establish GPUperformance,concurrent-model acceptance or normal admission.
