<!-- SPDX-License-Identifier: MIT -->
# R733: shared-core model binding for the qualified chunk specialization

The private complete-chunk candidate is now linked through the same C17 model
entry used by bench, server and the captured bench frontend. The existing R718
executor object is unchanged. All 38 selected GPU images remain exact; the
qualified R728/R730 image is imported as the 39th image without numerical
recompilation. All three frontends contain the same complete HIP fatbin.
This is source, link and host qualification. It does not establish new model
GPU execution, token rates or task quality. Normal R718 remains selected.

## Reference, caller and scope

The reference is the actually selected R718 tagged attention, qualified by the
complete R720 original-model curve. The candidate is the exact device object
qualified by [R730](ATTENTION-CHUNK2048-R730.md), with its mixed operator results
retained. No source-format conversion, arithmetic change or fitted context
cutoff is introduced.

The original executor already constructs `lie_qwen_attention_model_request`
with the explicit `ordinary_indexer_prefill` semantic flag and submits through
`lie_qwen_attention_tagged_model_submit_automatic`. The private C17 composition
retains that symbol and shares the original request/view owner. It refuses
non-ordinary-prefill requests, partial rows, incompatible dimensions, invalid
spans, aliasing and context overflow before calling either numerical entry.
Both eligible comparison arms materialize the same parent/candidate handle
objects and propagate errors without retry. AR, MTP, vision, dense first-chunk
attention and unsupported shapes preserve their existing callers.

The internal `LIE_DIAG_ATTENTION_CHUNK2048` selector exists only in this private
comparison composition. There is no new public option or normal default.
Source paths are `tools/qualification/attention-chunk2048-model-submit.c`,
`attention-chunk2048-model.h`, and the host-only residency bridge. Numerical
work stays in the unchanged HIP object.

## Actual checks

| Check | Actual result |
|---|---|
| Local shared C17 model entry | 16 normal/sanitized executions across selector values and handle cases pass |
| Local LeakSanitizer | Initial ptrace failure retained; exact same binary passes outside ptrace with leak checking enabled |
| Remote CTest | 18/18 pass, including normal/ASan/UBSan/LSan and actual linked early/late handle-address interception |
| Existing linker inputs | All 105 exact original R718 inputs checked before and after the build; no writes to them |
| Original model archive | Only its shared C17 automatic-entry object replaced; original executor and every other member exact |
| Device import | Qualified parent and candidate objects retained; no numerical TU rebuilt |
| Linked images | All three frontends contain all 38 exact selected images plus the exact candidate image |
| Independent post-release audit | All 797 artifact hashes, all local mirrored linker inputs, all image counters, original archive members and all 18 CTest records pass |
| CTest reader controls | Missing/duplicate/failed/misidentified/misnumbered records and wrong summary rejected |
| New model inference and PP/TG | Pending the separate R735 frozen model comparison |

The first two masked builds remain failed: R731's actual linked interceptor
lacked its real C17/control dependencies; R732's package omitted one required
C17 source. R733 corrects the package before building. Its compile/link/test
commands all exit 0, but the frozen final reviewer exits 1 because it expects
one space in CTest's padded `Test  #1` records. The independent post-release
audit reads the same bytes with a strict whitespace-aware record parser; it
checks every test identity and rejects six mutations. The original window and
its reviewer remain failed. No build or test is rerun merely to turn the old
receipt green.

## Full model comparison

The prepared comparison uses the same exact private binary and path in both
arms, original Qwen Q2 physical IDs, C1 ordinary AR/no MTP, PP2048/chunk2048,
TG128, all 128 frontiers from 2K through 256K, capacity 262273 and Yarn2.
RAM0/liveOFF/SSD0 and the existing restore/temporary-snapshot measurement policy
are unchanged. Two separate 256K/TG1 traces precede two complete process warmup
walks and four complete measured ABBA walks. Every full output-ID stream,
actual early/late function, unrelated kernel count/geometry and loaded target
image must pass review. Profiling is separate from throughput measurement.

The model test is necessary before promotion. The small operator gains and
losses, static instruction reduction and host tests alone are insufficient.
No minimum gain floor or context-fitted selector is introduced. The broader
PP2300/ordinary-AR37 objective remains open; MTP optimization stays paused.
