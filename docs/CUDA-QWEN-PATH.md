<!-- SPDX-License-Identifier: MIT -->
# Mapped PLE and physical cache reserve: selected model qualification

Local C17 state/session/execution now support retired slot reset/recycle/rebind,
selected by resident original-profile bench trials.45 focused HOST CTests and
12 unchanged-original reset/shrink controls pass with ASan/UBSan/LSan. Shared
MemoryGate arithmetic separately passes6 tests/6144 original operations.
These sources have no fresh remote SDK/model/performance qualification.
[Reusable slot contract](REUSABLE-SLOTS.md), [shared gate](MEMORY-GATE.md).

Current source corrects auxiliary head-cache ownership/accounting and the
extra first-decode room check exposed by the65996ae7 diagnostic. Shared C17
storage owns partitioned initialization and independent frontiers; the head
remains empty in AR.45 HOST CTests,72 unchanged-original State/KV byte-operation
comparisons and three original round/_fill controls pass with sanitizers.
The numerical CUDA bodies remain unchanged. Its fresh source-bound SDK passes
58 ARM64 HOST tests,13 C17 units and actual bench linking: four archives change,
85 remain identical. The128K R3 diagnostic matches2102 fields and all256
outputs,13 owned groups and255 room checks per backend, but retains strict
gate125 for C1/original3 versions after warmup. It reruns only original and
reuses unchanged native R2 evidence; full independent byte postflight is
pending. Timings are diagnostic and unusable for performance comparison.
[Current HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).
[Current SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-sdk-qualified.json).
[Retained strict diagnostic](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-model-diagnostic.json).

The original-profile bench source now selects the dynamic pool/state/storage
graph through its pending cycle and shared read-ahead session/execution.
Whole-prompt admission runs once at first credited dispatch, inside generation
timing, then each AR round checks room; prompt pieces do not grow separately.
All45 focused HOST executions and three unchanged-original Python control
comparisons pass. A fresh source-bound SDK now passes58 ARM64 HOST controls,
compiles13 C17 units and links the bench, with all numerical CUDA members
retained unchanged. A distinct fresh128K GPU diagnostic matches all2090 fields
and256 outputs, independently verifying4436 binary files; its cache accounting
gate fails125. Original AR owns13 cache groups including the dormant MTP head
against C12, and makes255 room checks against C256. The preceding SDK/model
results below retain their fixed-cache source identity. Next is correction of
these actual ownership/control differences and fresh qualification;
global memory policy, shared buffers/banks/transfers/batching and timing remain.
[Exact new scope](CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).
[New SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json).
[Diagnostic matches and retained failure](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

The current C17 original-profile graph additionally selects the actual-cache
prefill entry and passes27 focused HOST executions,78 graph cases and28
failure boundaries per configuration. New numerical CUDA dispatch now compiles
in a separate source-bound SDK. A fresh selected-prefill 128K GPU model
campaign now passes all2090 complete fields and256 logits/samples/outputs.
The mapped-PLE/reserve
SDK/model records below remain immutable evidence for their recorded source
checkpoint, not qualification of the new prefill code. Actual state still
allocates final cache extent and whole allocator/buffer/transfer/batch/timing
gates remain. [Current graph selection](CACHE-STORAGE.md#original-profile-model-graph-selection).

The current original-cycle path shares the C17 keyed-future owner, mapped
per-file duplicate-preserving row gather and lazy gather pool. State, graph,
session and execution use the same logical/physical cache extent contract:
262144 logical positions, seven reserve positions, 262151 physical positions
and QSA stride65538. This page records the source-bound integration checks.
The original TensorFold v0.6.1 tree and preceding qualified evidence stay frozen.

## Current selected-prefill SDK

`native-qwen-prefill-build-r1` completes28 Release and28 ASan/UBSan/LSan ARM64
tests; its SDK arm fails1/controller125 because a builder guard incorrectly
requires `--fmad=false` for original control/QSA targets. The actual original
flags are preserved. `native-qwen-prefill-build-r2`/capsulec6ca940c792e3f0a
pins the four numerical flags files, verifies the exact completed R1 source/
configuration/results and completes0 without rerunning source-identical HOST
controls. Sixteen C17/four CUDA units compile, including the actual bench
object. Thirteen archives change, one is added,74 remain identical and89
artifacts are bound. Retained mixed-archive members remain unchanged.

The current compiled source has581 files and manifest
61397d63da84bdf0f123c4d56b40ca44db8866280afd24a145f4ead43093d862.
SDK result00f858839ff34121bfe0110cbefc423317e108e3ebef185dcb2c18a60a22d482
and [receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-sdk-qualified.json)
aa4941ef96342b3533210d0e7d4fef157f101e63bd93fb70157a531d75e45915
bind30 verified raw records. Original failing SDK/source capsule and offline
receipt preparation failure1 are retained. Both exact SDK supervisors are
absent; their SSH exits125/0, removed owned containers and unchanged source/
artifacts/reference STOP/config/free-GPU postflight are recorded. SDK lease
closure is separate from any later fresh admission.

Build arms expose no GPU device and execute no model forward. A new actual
model campaign `native-qwen-prefill-model-r1`/capsule920f677490628c8a completes0
with prompt131072/output256/logical262144/chunk2048/KV8/C1/IO16/MTP off.
Observer/trace/runtime controls and fresh complete fields/outputs/dispatch
pass in the case below. Instrumented capture is excluded from performance timing.
Actual state still allocates final capacity; dynamic CUDA allocation/growth,
memory gate/shared buffers/transfers/batching and whole performance remain.
Offline SDK assembly: `evidence/qwen-prefill-sdk-receipt-r2/assemble.py`.

## Current selected-prefill model qualified

The later [ordered-cache preparation](CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage)
adds a HOST-qualified queue ownership mode and an original-only CUDA storage
witness. It does not change this model executable or select dynamic native
cache allocation; this model case remains bound to the frozen SDK below.

All five `native-qwen-prefill-model-r1` arms pass0 with fresh native and fresh
unchanged-original model runs. At physical prompt131072/output256/logical
262144/chunk2048/KV8/C1/IO16, temperature0/top-k20/top-p0.95/seed1234/MTP off,
all2090 complete fields/2,829,270,416 bytes,256 full-vocabulary logits/device
samples/output IDs and final pending state agree. The complete field manifest
retains SHA256a68da8d0fe18ac45bd52d3e114b53660f9585cfe15306531eaa99c4c3a2f2018.
All19200 prompt pool/score/select/attention records agree, including one pool
per piece and per-window context. All3060 sealed DEVICE table checks and24
sampled decode numerical traces agree; their matched manifest remains
3cb27e224198c1e2b46ca279828e497ca56acdad09eadd3daad63d2c68d5b86d.

Model result e9e679dbdcc9b8257f982d6ac7a9a5fb43c429ab0c16505528c5907609eaff5b
binds current compiled manifest61397d63 and SDK result00f85883. Native input
actually selects the new storage-prefill entry; frozen diagnostic observers
remain unchanged except an additive wrapper for the three new entry points.
Mapped gather/read-ahead remain selected:63 future hits,256 direct misses and
16 gather workers, separately from one future and one direct I/O worker.
These are I/O counts, not total runtime thread counts or a reactive speedup.

`native-qwen-prefill-verify-r1`/capsuled94fecab9705a4b2 independently rehashes
all4436 numerical binary files, including256 samples, all46 metadata records,
source manifests and retained artifacts. It verifies all owned child/supervisor/
container identities absent without numerical reexecution. Model supervisor
862783/start95096278 and verifier874077/start95162275 are absent; both exact
local launcher handles complete0. Reference STOP/configuration, free GPU and
original device66306/inode35395086 lease postflight pass. GPU native/original
peaks73/76C, minimum firmware margins13/11C, zero violations.

[Qualified receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-model-qualified.json)
722a2d55d988977b008fc82ef6823cefab252f1cabfc76f94472e28c185325c9.
Raw local metadata is `evidence/qwen-prefill-model-read-r1`; independent proof
is `evidence/qwen-prefill-verify-read-r1`; offline assembly is
`evidence/qwen-prefill-model-receipt-r1/assemble.py`. Complete diagnostic waits,
readbacks and CUPTI tracing invalidate its PP/TG timings.

This qualifies the selected C1/128K/KV8 numerical/observed-dispatch case.
Actual native cache still reserves262151 rows at creation, while original
starts256 and grows8192 at a time. Original shared35/7/2083-row buffers,
physical conv/PLE banks, stream-ordered allocator/memory gate/kept-prefix
eviction, whole PLE transfer placement and converged row batching remain to
be selected and qualified. Generic HOST storage completion fences are not
proof of equivalent Torch/CUDA allocator scheduling. Broader GPU shapes/faults,
actual1M context/fit, whole algorithm and matched uninstrumented performance
remain open; no production HTTP/MTP/vision claim follows.

## ARM64 SDK

`native-qwen-path-build-r1` completes with exit0 on the dedicated `.158`, under
EX|NB lease device66306/inode35395086. Twenty Release and twenty ASan/UBSan/LSan
HOST tests pass, with leak detection enabled. All23 current C17 units compile,
including the actual bench object. Fourteen archives change, five core archives
are added, 68 archives remain identical, and retained numerical members of
mixed archives are verified unchanged. No numerical CUDA unit is recompiled.
The actual bench links successfully; 88 candidate artifacts are SHA-bound.

The compiled source contains557 files, manifest SHA256
`c13e96aba11067ab416c21638439ab241c11ac4acdfbe7cc85e40536bee59942`.
Control capsule`05b6fa5c4b75ad07` binds three build tools; four explicit source
capsules bind79 files. SDK result SHA256
`fcfcda27e8122a52e80e34bd0a9109c1c3eec19cdfb1d7f16a6ccdfabdc386c1`.
[Qualified receipt](benchmarks/2026-10-06/read-ahead/qwen-path-sdk-qualified.json)
SHA256`20f48f14678f7e8cf89a89d48f00efe719fcd27505115c6ce37633587b0a6ba8`.
Seventeen local raw metadata/log files are independently verified against the
remote collection. Supervisor590442/start93778314 is missing, actual SSH exit0
is retained, and all owned containers are removed. Sources/artifacts/reference
STOP/configuration/free-GPU postflight passes and the lease is released.

This campaign exposes no GPU device and runs no model forward. The existing
numerical SDK is retained; command receipts record legacy flags/link/device-link
inputs, without separately hashing every legacy input file. ARM64 tests qualify
ownership/contracts; compilation does not qualify actual model performance.

## Fresh actual-model comparison qualified

The qualified model campaign uses physical prompt131072, output256, logical
capacity262144, chunk2048, KV8, C1, IO16, temperature0, top-k20, top-p0.95 and
seed1234, without MTP. It runs a fresh native model arm and an unchanged original
arm, rather than reusing a preceding native witness. Diagnostic readbacks and
CUPTI traces exclude its timings from performance evidence.

Required coverage remains all2090 complete numerical fields, all256 full-vocab
logits/device samples/output IDs, final pending metadata, 19200 complete prompt
dispatch records, 3060 sealed DEVICE table checks and24 actual attention launch
traces. The1944 preceding fields must retain their preceding exact hashes. Native
plan and gather events must select reserve7, stride65538 and the mapped original
per-file-balanced gather. No whole-engine acceptance follows from this C1 case.

`native-qwen-path-model-r2`/capsule`b6e33f9b79302576` completes0. All five arms
pass, including fresh native and fresh unchanged original model runs. Every
one of2090 complete fields/2,829,270,416 bytes agrees, with all256 full-vocab
logits/device samples/output IDs and final pending state included. The full
field inventory is also byte-identical to the preceding2090-field qualification;
no preceding value or coverage is lost. Field-manifest SHA256
`a68da8d0fe18ac45bd52d3e114b53660f9585cfe15306531eaa99c4c3a2f2018`.
All19200 prompt dispatch records and24 actual numerical attention launch traces
agree; all3060 sealed DEVICE table checks pass. Matched-trace SHA256
`3cb27e224198c1e2b46ca279828e497ca56acdad09eadd3daad63d2c68d5b86d`.

The selected native model actually uses mapped gather and read-ahead:63 future
hits,256 direct misses,319 submissions and no duplicates/evictions at the
reported snapshot. Sixteen gather workers start, alongside one future and one
direct I/O worker; these are I/O counts, not the total CUDA/Python runtime thread
count. Copied/staged bytes are210123200, including duplicate rows. Read-only
file-map virtual bytes36601221826 are reported separately from resident RAM.
Native/original admitted reserve and score stride match262151/65538; original
actual caches still grow while native allocates its full extent.

Model result SHA256
`998b66dccf3a80e432fd77274e6f58e0b61e81566566099964b50cfa2447b2c4`.
[Qualified selected-model receipt](benchmarks/2026-10-06/read-ahead/qwen-path-model-qualified-r2.json)
SHA256`b37655cd9fdc006ca571be61ff16a3a6c6044298bb6877ea2e931bc1e9b12295`.
All46 local raw metadata/log files are SHA-verified. Supervisor649670/
start93922708 is missing, actual SSH launcher reaped0 and all owned containers
removed. Source/artifact/reference STOP/configuration/free-GPU postflight passes
and the lease is released. Native/original GPU peaks74/76C; minimum firmware
margins11/11C and no policy violations. No fan/power/profile tuning occurs.

This closes the selected current-source C1 numerical/dispatch/reserve-stride
witness. Full memory/growth/batching/transfer and whole algorithm acceptance
remain open. Diagnostic waits/readbacks/traces make every timing unusable for
PP/TG or reactive gains.

`native-qwen-path-model-r1`/capsule`8092cf154c6064f3` retires125; observer build,
trace control and runtime control pass0, native diagnostic exits90. The controller
omitted creation of its own native capture directory. It produces no qualified
field comparison. Its actual exits, raw logs, source capsule and failed binary
remain retained. A new immutable attempt creates the directory and preserves
every check, adding source-line/expression diagnostics; no numerical kernel or
production inference code changes for this correction.
[Retired failure receipt](benchmarks/2026-10-06/read-ahead/qwen-path-model-failed-r1.json)
preserves the actual90/125 exits. R2 independently verifies R1's absent output
directory, retired supervisor, unchanged failed binary and successful postflight.

## Remaining algorithm gates

Original cache startup256 and growth8192, per-layer relocation/version refresh,
shared decode35/state7/prompt2083-row buffers, physical allocation/bank layout,
whole PLE transfer placement, broader converged batching and wider shape/failure
cases remain open. Matched uninstrumented performance follows those gates.
This checkpoint provides no new throughput, reactive speedup, production HTTP
model qualification, MTP/vision coverage or1M actual-model claim.
