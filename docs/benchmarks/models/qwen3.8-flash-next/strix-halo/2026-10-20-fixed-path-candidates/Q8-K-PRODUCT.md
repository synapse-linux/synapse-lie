<!-- SPDX-License-Identifier: MIT -->
# Automatic Q8 input decode — R165/R166/R167

The qualified Q8 K-product route is now automatic in normal gfx1151 builds for
the two original-Q8 singleton ordinary-AR input shapes. No diagnostic environment
selector is required. Other shapes, prefill, MTP, speculative and batch callers
retain their native routes. The earlier R164 comparison owns the measured
AR gain of 0.747–0.779% through 8K, with all 16 adjacent pairs favorable.

Normal binary: `build/q2-q8-k-product-r165/synapse-lie-bench`.
SHA256: `a63415bf1d5167268c8765e973e1d39f7f278ed35263064a91a3a5971ab43777`.
Normal flags: `LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1` and
`LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC=0`. The enabled capability is scoped to
configured `gfx1151`. The internal selector is absent during normal execution;
`LIE_DIAG_Q8_K_COOPERATIVE=0` retains a diagnostic native override.
No public option, C17 structure, cache format or numerical algorithm changes.

All 1,234 compiled GPU function bodies match R163, including the R162-qualified
candidate. All 1,037 complete kernel metadata dictionaries also match: arguments,
kernarg layout, LDS, registers, private storage, wave and workgroup limits.
Function count includes helper functions; it is not the kernel metadata count.
The candidate retains 64 threads, 2,560 bytes LDS and original per-lane FMA and
reduction order. C17 observer/eligibility functions and archive members match;
bench and server link the same common archives and complete HIP module.
Masked server help establishes binding, not HTTP/model-serving qualification.

## First normal-default delivery — R166

Eight original-model jobs pass exact inputs/output IDs and accounting:
4 corpus-walk points at 2/4/6/8K, 2 MTP cold/hot automatic-RAM requests and 2
separate 2K/TG1 launch profiles. The normal AR profile contains 48 cooperative
calls (36 SSM, 12 attention), no native target calls, no cooperative prefill
calls and the unchanged prefill dispatch-count map. MTP contains zero cooperative
calls and retains native HC prefill. All four C17 host snapshots pass.

The unprofiled delivery timings were unexpectedly slower and are retained:

|Physical context|PP t/s|AR t/s|
|---|---:|---:|
|2048|1669.084|22.3953|
|4096|1269.209|23.5219|
|6144|1296.291|25.0504|
|8192|1257.454|26.4338|

These observations initially blocked performance promotion. The separate
profile target was 8.693190 ms versus R164 candidate 8.690297 ms; total decode
kernel time was 33.048238 versus 32.994557 ms. These almost equal kernel costs
do not establish the cause of the unprofiled slowdown. No sample is discarded.
The generic correctness review passing is not a performance verdict.

## Paired normal-versus-diagnostic delivery — R167

A fresh four-walk A/B/B/A comparison uses the qualified R163 diagnostic binary
with selector 1 against normal R165 with selector absent. Both execute the same
cooperative arithmetic. Each cell has two samples per binary. Physical IDs,
capacity 262273, PP2048/chunk2048/TG128, C1 AR, RAM0/liveOFF/SSD0, exact automatic
checkpoints and buffered row I/O are unchanged. All 16 jobs and output streams
pass. No warmup, input substitution or benchmark-contract change was introduced.

|Context|Diagnostic PP|Normal PP|PP difference|Diagnostic AR|Normal AR|AR difference|
|---|---:|---:|---:|---:|---:|---:|
|2048|1507.386|1666.776|+10.574%|28.2257|28.2687|+0.152%|
|4096|1444.125|1569.357|+8.672%|28.0888|28.2760|+0.666%|
|6144|1400.270|1543.997|+10.264%|28.2753|28.2734|-0.007%|
|8192|1526.047|1525.166|-0.058%|28.2817|28.2673|-0.051%|

This is a build/default-delivery comparison, not a second algorithmic gain.
Normal AR is 28.27 t/s at every frontier, without the marked R166 slowdown.
The diagnostic control also shows delayed prefill samples (for example, 2K
1379.163 then 1661.894 t/s). Normal-versus-diagnostic AR differences at 6K and
8K are -0.0067% and -0.0508%; 8K PP is -0.0577%. These small negative cells
remain reported rather than rounded away. No universal no-regression or
statistical-significance claim follows from two samples per build/frontier.
Every timing sample remains in the portable record. The R166 slowdown cause
remains open; R167 tests whether it is reproducible as a normal-build penalty.
The R164 gain is retained separately and is not multiplied by delivery variation.
No measured bandwidth ceiling or occupancy improvement is claimed.

## Verification, failures and boundaries

Base/native-signature source checks pass. Reviewer negative controls reject
11 malformed R166 records and 6 malformed R167 records. Both runners reject
12 invalid scope controls and pass actual in-memory stage-inventory roundtrips.
A stale two-binary inventory was corrected before freeze. The metadata check
initially confused device function and kernel counts; its actual exit 1 is
retained and the corrected full-dictionary comparison passes. Earlier local
source-expectation/build-receipt failures remain recorded; none ran remote work.

R166 launcher/workload/review exit 0, 51 artifact hashes and
identical independent local replay pass. R167 launcher/workload/review exit 0,
49 hashes and identical local replay pass. Each external verifier
finds two empty owned PID/start/group scans, empty KFD, unchanged model metadata
and matching registry release. Standing original-FD/GLM-off waivers apply;
no held-five-FD claim. No remote build/install/tuning/model hash/conversion,
foreign cleanup, new deployment or future grant.

R166 plan `3d20a81024c84e63689cb4c814f070a519480cc21825cdfb6118aa3a855282d7`; strong
`e43f3ec4ed909933d93c426ae4d7faf57634407df715237d0abc9c5308acd387`; release
`519b08b0f3dd9709b496b045f43a9ab8aaeda592f373660e7b17eaf9c49aafd2`.
R167 plan `5bc5988bc53c40a60aa8cc0fecb677689f92891680474fb9417e2719cdb0f22a`; strong
`78fbd27936cc1e6ded69e15ef8530bd543423b16df4a89e50c5a5c6a01496229`; release
`14284c3a1881ee7c988111dac86e712925bd96a9439368ed4bd95ed8dfae54ee`.

MTP optimization remains paused; its checks here are functional compatibility.
Task quality, HTTP serving, the new composition at 256K/concurrency and the
2300 PP / 37 AR objectives remain open. This closes the Q8 automatic-default
item, not the broader optimization roadmap.

[Portable qualification](../../../../../development/validation/qwen-q8-k-product-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r165-q8-k-product/`,
`r166-q8-k-product/` and `r167-q8-default-paired/`.
