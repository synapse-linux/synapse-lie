# DS4 cache policy in the shared core

October 20 clarification: the original **`ds4-bench`** uses temporary snapshots
or prefix replay, independently of the server's persistent cache policy.
The shared-core walk now has the
[same checkpoint/replay contract](../development/DS4-BENCH-CACHE-PARITY-2026-10-20.md),
with a 1 GiB default payload limit and no manually sized serving RAM quota.
This does not change KVC compatibility or the remaining gates below.

Implementation checkpoint, 2026-10-15. This is C17 policy shared by HTTP,
`--suite core` and future clients. The numerical executor remains the explicit
Gufo adapter. The historical native files described here are not DS4 KVC.
The default runtime now selects the [DS4 payload binding](KVC.md#runtime-payload-and-ssd-binding),
with separate qualification. Existing
GPU reports qualify their recorded builds, not this new policy automatically.

## Implemented behavior

| Capability | Current implementation |
|---|---|
| Persistent utility | Creation/use timestamps and hit counts survive SSD restart; six-hour half-life; purpose and superseded-prefix weighting |
| Progressive checkpoints | Cold prefix, stable chat anchor, periodic prefill/decode frontier, stable serving-input prefix or complete explicit/physical prompt, normal retirement and graceful shutdown |
| Prompt preservation | Generated captures preserve stable and exact complete-input anchors when present; optional retention is skipped if the protected set cannot coexist |
| Prefix reuse | Longest compatible canonical token prefix in RAM, SSD and resident sessions; text metadata never rewrites the prepared prompt |
| Extension metadata | Bounded owned text/trailer bytes and key-kind flags in RAM and SSD; client supplies protocol serialization |
| Dynamic index | RAM and SSD tables grow geometrically inside explicit index bounds |
| Quota change | An exclusively owned private SSD store evicts entries when reopened with a smaller quota |
| Context growth | Smaller saved context may restore into a larger context after component/geometry validation; original-weight SSD restore from capacity 131072 into 262144 passes |
| Reactive operation | One device owner and one SSD worker; a row awaiting checkpoint I/O yields while eligible peers continue |

The policy defaults follow the reviewed official
[ds4_kvstore.c](https://github.com/antirez/ds4/blob/fc80bd695da76ee14bcb86820bf900a5cdfda806/ds4_kvstore.c)
contract: minimum 512 tokens, cold maximum 30000, continued interval 10000,
boundary trim 32 and alignment 2048. The aligned continued interval is 10240.
Utility is `(1 + decayed_hits) * tokens / stored_bytes`, with factor 2 for
cold/evict/shutdown anchors. A superseded continued checkpoint has factor
`0.05 + 0.45 * h / (h + 1)`, where `h` is the decayed hit count. Text keys and
visible-key kind must match; a larger-context incoming checkpoint does not
supersede a smaller, more widely reusable checkpoint in either tier. Logical file bytes
score SSD entries, while both logical and allocated bytes enforce disk quota.

LIE uses bounded recoverable allocation failures and its existing asynchronous
store. `evict` means normal sequence retirement here. Periodic captures operate
on the completed live frontier, including confirmed generated tokens, and never
rewind recurrent state. Normal completion can become visible before the final
SSD write is durable; STOPPED requires the writer to drain. Client cancellation
skips a new capture. A graceful core stop captures a valid completed frontier
before retiring an active sequence.

With the progressive policy enabled and at least the minimum admitted token
count, the core also captures an input frontier before decode, even if an
earlier cold checkpoint was captured. For text/chat input without images or an
explicit protocol-owned cache text key, it uses the configured trim/alignment
to retain a prefix before the potentially retokenized tail, only if ordinary
prefill reaches that frontier. It does not add a numerical cache-only cut or a
short unaligned fallback when alignment falls below the minimum. This applies
independently of the cold-prompt length limit. Later captures protect the
longest exact checkpoint up to that frontier in RAM and SSD. The complete input
is also captured best effort. Generated captures protect it as a second exact
anchor, skipping optional retention if the distinct anchors plus the new record
cannot fit. If the input itself cannot coexist with the stable prefix, retain
the earlier fallback. Protection is capture-local, not a permanent pin.
Physical-token requests, explicit visible keys and images keep their complete
prompt frontier; explicit temporary checkpoints retain their separate schedule.
`--cache-capture-finish off` disables generation-end captures; it does not disable
this input checkpoint. Restore selects the longest compatible physical token
prefix, never an approximate text match. The
[R1067 HOST qualification](../development/validation/mini-stable-prompt-checkpoint-host-r1067-2026-11-14.json)
and its [R1071 exact-repeat completion](../development/validation/mini-stable-and-complete-cache-host-r1071-2026-11-14.json)
do not establish original-weight numerical or performance results.
The subsequent R1073 diagnostic failed numerical and exact-repeat checks; its
[complete reconciliation](../development/validation/mini-cache-failed-diagnostic-reconciliation-r1076-2026-11-14.json)
and [R1077 HOST correction](../development/validation/mini-cache-native-boundaries-retention-host-r1077-2026-11-14.json)
remain separate from the required fresh original-weight qualification.
That [fresh R1079 RAM qualification](../development/validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json)
now passes 32 derived calls,24bit-identical initial rows/24equal output streams,
and eight reuse checks across AR/MTP. Complete repeated prompts execute zero
prefill; the independent HOST replay and288collected hashes pass. This does
not qualify original Mini task quality, new SSD model state or canonical PP/TG.
The historical
[SSD text-restart cases](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md#ssd-text-reconstruction-across-processes)
qualified the former reconstruction of saved tokenization longer than fresh BPE.
That behavior is superseded by the October 20 canonical-token invariant; those
measurements do not qualify this correction automatically.
The selected [scheduled steering cases](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md#scheduled-steering-with-ssd)
also qualify token-key refusal of divergent spelling and restore of a compatible
prefix up to the first unapplied physical step. Later mixed-history lookup
remains unimplemented.

## Controls and accounting

`LIE_DS4_CACHE_POLICY`, `LIE_CACHE_UTILITY` and
`LIE_CHECKPOINT_COMPRESSION` are independent default-ON build switches.
The first disables admission of the progressive policy when compiled OFF;
its ON build can select the previous capture schedule with `--cache-policy legacy`.
Utility OFF selects LRU. Compression OFF removes the optional codec dependencies.
SSD persistence remains disabled unless its directory and limits are explicit.

Both the server and `synapse-lie-bench --suite core` accept:

```
--cache-policy ds4|legacy
--cache-text-prefix on|off
--cache-capture-finish on|off
--cache-min-tokens 512
--cache-cold-max-tokens 30000
--cache-continued-tokens 10000
--cache-trim-tokens 32
--cache-align-tokens 2048
```

Zero continued interval disables periodic captures; zero cold maximum disables
the cold waypoint. Cold eligibility uses the entire prompt length; an overlong
prompt is not capped to create a cold checkpoint. A valid stable chat anchor
is exact, without additional trim/alignment. Those adjustments apply only to
the full-prompt fallback. These changes replace the former uncapped-zero and
trimmed-anchor behavior. Zero trim/alignment disables that boundary adjustment.
Policy selection does not enable a zero-budget RAM pool or an unconfigured SSD
store. With both tiers disabled, the core skips prompt rendering and checkpoint
splits entirely. Text keys are bounded to 8 MiB and extension trailers to 1 MiB, with
admission copies included in the 32 MiB request arena. Rendering additionally
reserves at most 8 MiB + 1 byte and `(context + 1) * sizeof(size_t)` for offsets
per active job; these buffers live until the last job reference is released.

RAM payload/descriptor/extension allocation and restore workspace remain under
`prefix_cache_bytes`. Its separate index allocation has a cap of
`min(prefix_cache_bytes, 16 MiB)`. SSD retains a separate index cap equal to its
configured staging cap, in addition to the one-operation staging reservation.
Index bytes include SSD entry records and cached text/extensions. Index-budget
exhaustion at startup refuses admission; it does not silently drop files from
quota accounting. Allocator internals, filesystem metadata and thread stacks
remain outside these explicit byte pools.

`/actuator/llm.cache.checkpoint_policy` reports effective settings; RAM and SSD
expose `index_bytes` / `index_budget_bytes`. Core benchmark identities include
all policy settings. Explicit cache-build comparisons are required when settings
differ. Prepared physical IDs are immutable during cache selection, irrespective
of text-prefix settings. Equal rendered bytes are not sufficient for reuse.
`--cache-text-prefix off` disables text metadata lookup while exact token-prefix
retention remains available. Capture complete IDs with `lie_job_prompt_tokens`
and record prefill frontiers when comparing cached and cold execution. A miss
for a different token spelling is expected, not a state-restoration defect.

## Native file version 3

The native LIE v1/v2 payload envelope remains readable. Store writes use v3 with
an appended 64-byte `LIECACH1` metadata header, then exact text and trailer
bytes. Offsets within that header are: hits u32 at 8, reserved zero at 12,
last-use u64 at 16, creation u64 at 24, reason u32 at 32, flags u32 at 36,
text length u32 at 40, trailer length u32 at 44, reserved zeros at 48..63.
All integers are little-endian. Native SHA-256 covers immutable metadata,
text and trailer; hit/use bytes 8..23 are zeroed when hashing. An SSD hit updates
only those 16 advisory bytes, avoiding a full tensor rehash. A process restart
retains completed updates; individual hit updates are not fsynced and do not
promise power-loss atomicity. Payload commits retain file/rename/directory fsync.
Failed extension replacement preserves the previously committed file. The
native index retains one metadata record per physical checkpoint; a new
text/trailer/key kind replaces that record. Key-kind checks also apply to
token lookup, so a physical match cannot bypass visible-key separation.

## Qualification and remaining parity

The state benchmark also supports RAM-only `--capture-decode 1..256` to
compare completed generated frontiers with independently replayed greedy
references. Request sampler/RNG state remains fresh after restore.

CPU evidence under persistent `evidence/ds4-policy-*` includes the complete
33-test ASan/UBSan/LeakSanitizer suite, optional-feature OFF core suite, 81-entry
SSD restart/quota handling, BPE-boundary divergence, context growth, metadata
corruption rejection, failed extension rewrite, progressive captures and shutdown.
These are NOT-INFERENCE. Initial build/test failures are preserved, including
LeakSanitizer under ptrace and a wrong Python interpreter lacking Matplotlib;
the successful complete run explicitly uses `/usr/bin/python3`.

[Original-weight measurements](../archive/CACHE-DS4-GPU.md) qualify generated-frontier
capture, context growth and policy comparisons. At 128K with 4 GiB RAM,
progressive/final captures evict useful waypoints and significantly worsen
identical-prompt latency. This is a retention tradeoff, not faster prefill.
The previous schedule remains available with `--cache-policy legacy`.
The subsequent [prompt-retention repair](../development/CACHE-PROMPT-RETENTION.md) adds the
complete prompt and protects it from generated captures when both cannot fit.
It has separate qualification; the historical GPU result is not rewritten.

The [C17 KVC codec](KVC.md) now implements envelope I/O and complete Qwen
wire serialization with independent synthetic byte fixtures. Runtime model-state
conversion now has a C17 host mapper, with domain-zero projection and explicit
auxiliary-history requirements for export. The new complete-history provider captures every required text-AR wire component
directly and binds it to the loaded model. [Paired LIE GPU checks](../archive/KVC-GPU-RESULT.md)
pass through 128K with a reported latency tradeoff; independent DS4-produced
interoperability remains a separate gate.

Remaining gates: live DS4 KVC/payload import/export and numerical qualification; cross-quantization reuse; and frontend
serialization of DS4-specific tool/visible-thinking/session extensions. The core
can retain opaque extensions but does not manufacture those protocol histories.
Cross-quantization reuse remains refused by full weight identity.

Owner scope clarification, 2026-10-02: high-ratio compression is deferred where
it is absent from the reviewed antirez implementation. The reviewed Qwen path
uses F16/F32 state without an additional high-ratio codec, so inventing one is
outside the current parity task. DS4-compatible RAM/SSD representation and KVC
import/export remain required. Existing optional lossless packing and its
benefit gate retain their current behavior; this clarification adds no memory
saving claim or new codec acceptance gate.

The inspected DS4 Qwen payload contains full raw index history, pooled keys,
eight n-gram slots and position tuples. The legacy LIE/Gufo representation retains
an unpooled index tail, two n-gram slots and lazily produces pooled keys after
the sparse boundary. The new KVC provider retains complete history, materializes
pooled keys early and derives all eight n-gram slots from physical tokens.
An envelope rename cannot translate that numerical representation. Implementing
KVC import/export needs a model-specific converter and independent device
qualification; emitting LIE tensors under a KVC header would be incompatible.
Neither this policy nor DS4's store adds a high-ratio active Qwen KV codec.
The existing lossless packing benefit gate and F16/F32 model representation
remain described in [STATE.md](STATE.md).

## Policy ownership and evolution

The common C17 core selects capture frontiers in `src/cache_policy.c`, using
the model provider only to locate a chat anchor in physical token history.
`src/retention.c` supplies the versioned, immutable default utility rules,
superseded-prefix relation and victim comparator to both `src/prefix_cache.c`
and `src/store.c`. A pinned/protected entry never becomes a victim because of
its score. Allocation, storage accounting and durable I/O stay with each tier.

This is retention priority for reusable work, not an agent identity or queue
priority. Stable context may include system/tool scaffolding and static user
turns preceding the first assistant; it is not an arbitrary higher weight for
every system token. Future weighting belongs in the typed retention rules,
with separate policy qualification, without new branches in HTTP or kernels.
No model mathematics, kernel selection or persistent record layout changes.
