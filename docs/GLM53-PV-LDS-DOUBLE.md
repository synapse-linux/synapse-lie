<!-- SPDX-License-Identifier: MIT -->
# GLM sparse-PV double-buffered LDS source screen

The saved 16K original-model trace assigns 8.056 seconds to sparse PV, and
the later same-window `.157` comparison found a single-sample prefill gain
with the 64-head shared-value layout. That layout still synchronizes twice
per 16-key tile: once after staging probabilities and gathered values into
LDS, then again after WMMA reads those values. Every sparse query visits
2,051 selected slots, so it executes 129 tiles and 258 source-level
workgroup barriers per PV CTA.

`LIE_GLM53_PV_LDS_DOUBLE` is a default-OFF option requiring the existing
64-head and packed-probability options. It alternates two LDS planes for
probabilities and values. After staging tile `i`, the remaining barrier
publishes that plane before WMMA. Threads can then write tile `i+1` into
the other plane while other waves finish reading tile `i`. The barrier for
tile `i+1` also guarantees all reads of tile `i` have finished before its
plane is reused for tile `i+2`. The F16 values, scores, selected IDs,
per-head F32 WMMA accumulation order and final division are unchanged in
source. This is a synchronization argument, **not a GPU numerical result**.

| Frozen gfx1151 head64 body | Control | Double LDS |
| --- | ---: | ---: |
| Static barriers in PV loop | 2 | 1 |
| Source barriers per 129-tile sparse query | 258 | 129 |
| Static F16 WMMA operations | 8 | 8 |
| VGPR per thread | 136 | 137 |
| SGPR per thread | 23 | 23 |
| LDS per CTA | 27,648 B | 55,296 B |
| Private bytes / reported spills | 0 / 0 | 0 / 0 |
| PV body code | 14,712 B | 14,772 B |

Both VGPR counts round to the same 144-register allocation class on
gfx1151. The 128-KiB WGP LDS budget can hold two 55,296-byte CTAs before
granularity and other resource limits; the earlier head64 register bound
also permits at most two 512-thread CTAs per WGP. Thus the source screen
does not show a necessary occupancy loss, but it cannot establish actual
occupancy or time. The candidate adds some address arithmetic and wait
instructions while removing one static `s_barrier`. The earlier
[next-value register-prefetch trial](GLM53-PV-PREFETCH.md) regressed in an
original-model run; this candidate changes LDS bank ownership and barrier
placement instead, so it needs its own direct measurement.

With GPU visibility masked, both control and candidate gfx1151 builds exit
zero. The control PV function is byte-identical to the retained head64
source-import body; query narrowing and QK/statistics are byte-identical
between the two new arms. The candidate's PV function alone changes.
Focused `glm53_batch_layout` CTest passes 1/1. No GPU kernel, original model,
PP/TG or long-context rate has been run for this candidate.

When a separately coordinated GPU window is available, run the existing
sparse DSA fixture as a diagnostic and retain its scores, selected IDs,
outputs and split-state comparisons, including failures. Do not use that
fixture as a veto on the performance sample: compare PV component times on
identical 16K-shaped inputs, with the same selected IDs and both launch
orders, then run the unchanged-physical-ID 16K/TG128 model comparison. The
measured component and request timings decide performance promotion; output
and numerical differences remain visible diagnostics. If a request fails or
does not reach TG128, retain its actual exit and timing as incomplete rather
than treating it as a completed rate. Consider 128K only if the 16K result
supports the path or if long-context attribution is needed.

[Complete local receipt](../evidence/glm53-pv-lds-double-local-r1/receipt.json),
[three-function code-object comparison](../evidence/glm53-pv-lds-double-local-r1/code-audit.json),
[retained head64 result](GLM53-PV-HEAD64.md).
