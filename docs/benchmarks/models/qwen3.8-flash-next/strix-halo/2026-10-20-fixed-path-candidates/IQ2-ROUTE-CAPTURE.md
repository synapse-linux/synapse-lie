<!-- SPDX-License-Identifier: MIT -->
# Real mixed IQ2 route envelope — original-model capture verified

R345 locates the paired-wave model regression inside the changed BN64 kernel.
Its actual tail descriptor grids are84..354(mean209.375), below the512/438
standalone timing cohorts. Counts, expert-local offsets and the preceding
wide128 work were not retained. These are scope differences, not a proven
occupancy/cache cause. R346 prepares the missing metadata capture.

The private executable wraps the existing C17 `lie_qwen_route_prepare` at
link time. `Executor::RouteHints` already waits for `counts_ready_` before
calling this encoder. The wrapper calls it exactly once, then serializes its
existing512host counts, exact descriptor array and published route state.
There is no provider source change, extra GPU readback/event/synchronization,
new numerical kernel, weight/activation capture or product default change.
Only C1/2048tokens/512experts/10used/mixed maps are recorded;48events maximum.
The native refusal and all nonmatching calls pass through unchanged. Capture
failure or overflow fails the diagnostic instead of emitting incomplete proof.
The private serializer is C17, bounded131072bytes/event, with no allocation.

Four focused CTests pass, including ASan/UBSan/LSan, seven asymmetric original
encoder/replay cases,48actual wrapper events per mode and deliberate record/
stream/log corruptions. The independent Python encoder checks every count,
state field and ordered descriptor; original C17 replay is also exercised.
Local GPU visibility is masked, nice10/j2, peak81.5Cunder98C. These are CPU
fixtures and link checks, not real-model correctness/performance evidence.

The actual model `RouteHints` disassembly calls the private wrapper exactly
once. All original link inputs remain byte-identical and the complete HIP
fatbin equals R334:
`a2b56bb530c954250b8c111013c99086ea0a54aa7fbe52d9a5b91f8fb0d9d956`.
Private binary SHA256:
`879040510a22ed75cb4fc7eefbc0ae4c76efa13bd2c78be4580dd58da4053c88`.
It is not selected as a normal product. The original bench/server/captured
binaries and all archives remain unchanged.

## Diagnostic result and component reproduction

- [x] Freeze and complete one original Qwen Q2 C1 PP2048/TG1 request, same physical IDs,
  cap262273/YaRN2/chunk2048/RAM0/liveOFF/SSD0/noMTP. Capture timing is invalid
  for performance; retain native output and complete loaded images.
- [x] Verify48maps, count totals, expert-major order and exact offsets against
  independent CPU encoding, original C17 replay and saved R345tail grids.
- [ ] Reproduce actual wide-before-tail operator sequences and distribution
  before inferring a cause or trying another IQ2 variant. Fixed-path P01/P05
  work and the ordinary-AR guard remain open.

R347 completes this single diagnostic and all owned retirement. Any later
window requires fresh boot/registry/KFD/model/resource gates; no future grant.
[Preparation receipt](../../../../../development/validation/qwen-iq2-route-capture-preparation-2026-10-25.json).

## R347 measured workload, not throughput

One original Qwen Q2 request completes at2048physical tokens/TG1. All48maps
pass the frozen independent Python encoder and48original C17 CPU replays;
35collected hashes verify. The existing native first output and complete loaded
images pass. Every wide128 and tail64 grid, and all48wide-before-tail sequences,
also match the retained R345normal trace. No output-ID/task-quality or speed
qualification beyond this diagnostic's explicit scope is claimed.

| Captured property | Real PP2048 workload |
| --- | ---: |
| Route slots over48MoE ordinals | 983040 |
| Wide128 descriptors | 7023 |
| Tail64 descriptors | 10050 |
| Tail64 mean descriptors per ordinal | 209.375(range84..354) |
| Tail64 useful rows | 134719(13.704%of all routed rows) |
| Tail64 mean useful rows per descriptor | 13.405of64 |
| Tail descriptors with1..16useful rows | 7205of10050(71.692%) |
| Tail descriptors with nonzero expert-local offset | 782(7.781%) |
| Active experts per ordinal | 100..429of512 |
| Largest expert count | 2046of2048tokens |

The uniform component cohort used40rows in every512tail descriptors. Its
nonuniform cohort had438descriptors and about35.33useful rows per descriptor.
Neither reproduced this heavily skewed real tiny-tail distribution or the
preceding wide128 spans. The actual maps are now retained rather than inferred
from the grid. Source-order reproduction remains necessary before another
component result can justify a model comparison.

The20.945%ratio of useful rows to allocated64-row tail capacity is logical
accounting, **not GPU occupancy or a measured wasted-compute fraction**.
The native compute already skips wholly dead16-row WMMA tiles. Summed over
these descriptors it needs14943live16-row steps against40200full64-row steps;
that difference must not be sold as a new WMMA optimization. The retained
negative dead-epilogue/paired-wave experiments must be re-audited with this
actual envelope before being retried, rather than silently treated as universal
vetoes or replayed with the old uniform workload. BN64 paired-wave staysOFF.

Counts, states and descriptor order are real. Gather indices, activation/weight
payloads, physical transactions and cache residency were not captured. A later
synthetic replay can match counts/offsets and wide-before-tail ordering, not
claim bit-for-bit reproduction of unknown input-gather locality. This run's
host serialization invalidates its throughput; no new PP/TG is published.

[All48exact counts/state/maps](IQ2-REAL-ROUTE-ENVELOPE.json),
[per-ordinal summary](IQ2-REAL-ROUTE-SUMMARY.csv),
[all64tail-live bins](IQ2-REAL-ROUTE-TAIL-HISTOGRAM.csv),
[result/closure receipt](../../../../../development/validation/qwen-iq2-real-route-capture-2026-10-25.json).

Strong `8c86a862fa618501c89fdfdbf9ef0d28c234a1a269876e76d82f77c2b30c4087`;
release `53bdf5f04c9e9124034f172cd5b1910ed94a9e4eeba6a2da14558ccce7e22de1`.
Independent external checks pass two empty owned PID/start/group scans, KFD,
ports, boot/model/source storage and exact registry release. Waived leases
remain[]/owner-waived-five-fds; no acquired/released/reacquired lock claim.
Normal R334bench/server/captured binaries and all archives remain unchanged.
