<!-- SPDX-License-Identifier: MIT -->
# Real mixed IQ2 route envelope — private capture preparation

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

## Pending diagnostic and component reproduction

- [ ] Freeze one original Qwen Q2 C1 PP2048/TG1 request, same physical IDs,
  cap262273/YaRN2/chunk2048/RAM0/liveOFF/SSD0/noMTP. Capture timing is invalid
  for performance; retain native output and complete loaded images.
- [ ] Verify48maps, count totals, expert-major order and exact offsets against
  independent CPU encoding, original C17 replay and saved R345tail grids.
- [ ] Reproduce actual wide-before-tail operator sequences and distribution
  before inferring a cause or trying another IQ2 variant. Fixed-path P01/P05
  work and the ordinary-AR guard remain open.

No GPU stage/admission follows from this preparation. A later window requires
fresh boot/registry/KFD/model/resource gates and complete owned retirement.
[Preparation receipt](../../../../../development/validation/qwen-iq2-route-capture-preparation-2026-10-25.json).
