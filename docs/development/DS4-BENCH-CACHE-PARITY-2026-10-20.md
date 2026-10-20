<!-- SPDX-License-Identifier: MIT -->
# Original DS4 benchmark and cache contract

The reference is **the original `ds4-bench` executable**, not LIE's deprecated
`ds4-walk` alias. DS4 was inspected read-only at
`0aaea5a238fb41a35106a551e73c8409dfb751ac`, under
`.157:/home/paperboy/ds4-launcher/llm/antirez-main`. No DS4 source, binary,
service, cache, model or evidence was changed. This is an independent C17
implementation of observed behavior; no DS4 source was imported.

Reviewed source:

- [ds4_bench.c](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4_bench.c):
  `bench_snapshot_max_bytes` and frontier loop at lines 810–1035.
  SHA256 `f8cc29d57c1e37748273274611b85cad8fd71d1896e0f7c00a109f20ade57ad0`.
- [ds4.c](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4.c):
  `ds4_session_payload_bytes`, `ds4_session_save_snapshot`,
  `ds4_session_load_snapshot` and `ds4_session_sync_internal`'s Qwen branch.
- [ds4_server.c](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4_server.c):
  resident-slot creation at 15966–15981 and live-prefix selection at
  11674–11689. Persistent `kv_cache_open` requires a disk directory.
- [ds4_kvstore.c](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4_kvstore.c):
  persistent checkpoint policy, distinct from benchmark scratch.
  SHA256 `e8d9849f979470d500c5f3370a59bd5b10283eb694cae042f6103e8d1bebe2dc`.

## Separate lifetimes

**Active KV/model state** belongs to the session and admitted context. DS4
does not require an additional user-supplied RAM-cache quota for it. A compatible
extension reuses the complete live physical history. Qwen resets/replays when
that history does not prefix the new input: trimming KV alone cannot rewind
its convolution, recurrent and PLE state.

**Benchmark scratch** saves the completed corpus prompt before TG. The original
bench defaults to a 1 GiB payload limit, allocates the actual state size, and
replays when snapshots are disabled, unsupported or oversized. Allocation or
transfer failure stops the run; it does not silently become a replay success.
No new snapshot is needed at the final frontier. This scratch is independent
of a serving RAM-cache quota or an SSD quota.

**Persistent cache** is the optional disk checkpoint store with its own quota
and policy. LIE additionally offers serialized RAM prefix caching; this is
separate from resident sessions and benchmark scratch.

## Shared-core corpus walk

The former `core-corpus-walk-v1` depended on a manually sized serving RAM cache.
That was not the original DS4 benchmark restoration contract. The default
`corpus-walk-core` now uses `core-corpus-walk-v2`:

| Behavior | Original DS4 | LIE core |
|---|---|---|
| Default frontiers | 2048..131072, step2048 | Same |
| Generation | 128 greedy tokens, EOS ignored | Same |
| Default allocation | max frontier + TG + 1 | Same, within admitted bounds |
| PP numerator | New physical tokens | Same |
| Pre-decode state | Complete prompt checkpoint | Core-owned checkpoint |
| Snapshot limit | 1 GiB payload, no preallocation | Same |
| Disabled/unsupported/oversized snapshot | Prefix replay outside PP/TG | Same |
| Save/upload failure | Fail, no silent replay retry | Same |
| Final point | No new snapshot | Same |
| Serving RAM quota | Not used for scratch | Independent, including zero |

`lie_core_submit_checkpoint` uses the ordinary owner/flow/admission path.
Clients never call the provider. `lie_job_prompt_checkpoint` acquires a
reference only after successful retirement. Handles bind model lifetime,
physical IDs, semantic scope, context and prefill choice; foreign/divergent
handles are errors. The existing provider supplies all admitted components,
including MTP state. No kernel, quantization, tensor/wire format or request ABI
changes.

LIE restores before the next measured suffix rather than directly after the
previous TG. Its state API restores into a fresh sequence; DS4 restores the
retained session. These ownership/resource implementations differ and must
not be described as byte-identical runtime execution. Replay yields through
ordinary prepared-prefill owner turns. Client latency and physical-work
counters include it, while the PP numerator includes only new tokens.

PP/TG use whole owner-phase monotonic elapsed windows, including readiness and
orchestration, rather than sums of executor calls. Separate per-call timers
remain in `job` records. Replay tokens/time, capture/restore time and actual
payload bytes remain explicit. Historical direct/v1 timings are not rewritten.

`--restore auto` is the default. `--restore replay` forces prefix replay.
`LIE_BENCH_SNAPSHOT_MAX_BYTES`, `LIE_BENCH_FORCE_SNAPSHOT` and
`LIE_BENCH_DISABLE_SNAPSHOT` are the LIE equivalents of the original controls.
Invalid limits warn and use 1 GiB. `--restore cold` preserves the full-prefix
diagnostic; `--restore cache` selects the previous quota-dependent path.

The core suite still takes pre-tokenized physical IDs and C1. This does not
claim support for every DS4 CLI feature, distributed mode, protocol history or
KVC interchange. Other parity gates remain in
[CACHE-DS4-POLICY](../reference/CACHE-DS4-POLICY.md).

## Validation

CPU fixtures exercise AR/MTP snapshot/replay equivalence, partial intervals,
the 1 GiB refusal before allocation, transfer failures, model/token isolation,
reference lifetime after core destruction, and cancellation with asynchronous
replay pending. A deterministic clock separates 200 ns replay from 300 ns new
prefill, while physical-work totals retain both. ASan/UBSan and focused
resident/owner/retirement checks are recorded with actual failures under
`evidence/ds4-bench-core-parity-20261020/`.

The fixtures above are NOT-INFERENCE. R88 subsequently completed original-Q2
AR/MTP GPU walks at128 frontiers through256K, PP2048/TG128, with YaRN2 and
explicit forced temporary snapshots. Saved/new same-mode output IDs agree
through8K; main AR/MTP output IDs agree at all128 frontiers. All68 hashes,
remote/local review and external release verification pass. This qualifies the
measured forced-snapshot path, not every default-limit replay/provider/DS4 CLI
case or model quality. See the [complete benchmark](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-core-256k/README.md).
The PP discontinuities at18K and244K require separate attribution; no speedup
from the checkpoint refactoring is claimed.
