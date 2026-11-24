<!-- SPDX-License-Identifier: MIT -->
# R638: private wave-owned K staging implemented and compiled

The shared HIP attention body now has a private specialization that changes K
packet writers and replaces only its loop-entry block barrier with wave
synchronization. It preserves four-query packing, K/V reuse, masks, tails,
tile order, data types and floating-point expressions. The post-K block barrier
and all remaining shared-buffer barriers stay in place.

The production selector does not request this specialization. The ordinary AR
and MTP paths are unchanged; normal R627 remains selected. No new GPU numerical
or performance result is claimed by this preparation block.

## Actual compiled result

| Property | Native early-V | Candidate early-V | Native late-V | Candidate late-V |
|---|---:|---:|---:|---:|
| VGPR used | 231 | 234 | 223 | 226 |
| Static LDS bytes | 29,744 | 29,744 | 29,744 | 29,744 |
| Scratch bytes | 0 | 0 | 0 | 0 |
| Static block-barrier sites | 7 | 6 | 7 | 6 |
| Static WMMA sites | 14 | 14 | 14 | 14 |
| Complete-function instruction packets | 5,014 | 5,054 | 5,015 | 5,057 |

Both complete functions, including every return block, are audited. All seven
functions and ABI/resource metadata in the rebuilt native attention image are
byte-exact to the retained parent. The GPU qualifier links the **retained**
native object, not the rebuilt sibling. Its final executable contains both
complete expected images exactly once.

The candidate saves one block-barrier site but adds static instructions and
three used VGPRs. These are competing costs, not a measured speedup or an
occupancy verdict. Physical bandwidth and lane coalescing remain unmeasured.
The emitted device IR contains one wavefront release fence, wave-barrier
intrinsic and acquire fence in that order per variant, plus six retained block
barrier intrinsics. This compiler check does not replace runtime qualification.

## Actual CPU tests

| Check | Executed result |
|---|---|
| C17 launch/span plan | PASS, 76,680,365 checks |
| Same plan with ASan/UBSan/LSan | PASS, 76,680,365 checks |
| Shared fixture/reader, normal and host sanitizer | PASS, both cross-language FP64 self-tests and 49 rejecting controls per mode |
| Existing one-query reader compatibility | PASS, 47 rejecting controls |
| Wave-staging run-envelope reader | PASS, 45 rejecting controls; missing arrays cannot qualify |
| Existing run-envelope reader compatibility | PASS, 43 rejecting controls |

The exact-to-parent reader rejects a one-ULP output change and a signed-zero
change. Both GPU arms retain four actual queries per CTA; the log uses `arm`
for the inherited native=4/candidate=1 identifiers, rather than mislabelling
the candidate as a one-query kernel. The full-array format and existing FP64
witness bounds are reused without duplicating the numerical fixture.

CTest shortened long successful JSON output in its JUnit file. The complete
unchanged `LastTest.log` is separately retained and checked; no truncated JSON
is treated as a complete oracle report. Local sampled CPU peak is 85.250 C,
under the 98 C local guard. All build/test/audit commands exited 0, GPU masked.
The first publication manifest included its own still-open telemetry files.
That draft receipt/source is retained; the corrected manifest excludes active
publication telemetry. Numerical/build/test artifacts and exits are unchanged.

## Required actual GPU follow-up

- [x] Implement the private kernel in the shared body with a distinct symbol.
- [x] Compile C17/C++20 for gfx1151 and audit complete functions/resources.
- [x] Preserve native functions and freeze the matched native/candidate client.
- [x] Prove full-output and run-envelope readers reject intended defects.
- [ ] Run the 23-case GPU fixture: full outputs, sparse/partial/empty work,
  last-group ownership, immutable inputs, guards and three changed-input graphs.
- [ ] Verify both complete loaded images and replay the independent CPU review.
- [ ] Measure all eight complete-operator cells at 8K/32K/128K/256K, retaining
  both timing orders and every warmup/slow sample.
- [ ] If eligible, qualify the original model with PP2048/TG128 corpus walks.

Numerical class is **exact-to-parent**. Missing GPU results are pending, not a
pass. No new GPU admission or future grant is created by this record. R636 is
still the latest actual model test/release; MTP remains paused and the broader
2300 PP / 37 ordinary-AR objective remains open.

[Preparation receipt](../../../../../development/validation/qwen-attention-wave-staging-preparation-r638-2026-10-31.json).
[Prior integer ownership proof](ATTENTION-CURRENT-ISA-LAYOUT-R637.md).
