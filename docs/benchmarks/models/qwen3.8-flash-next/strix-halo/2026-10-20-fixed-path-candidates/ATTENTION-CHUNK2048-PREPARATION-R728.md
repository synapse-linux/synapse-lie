<!-- SPDX-License-Identifier: MIT -->
# R728: private complete-chunk attention specialization

Subsequent [R729/R730 actual GPU qualification](ATTENTION-CHUNK2048-R730.md)
closes numerical/graph/operator gates with mixed timings. Original-model
qualification remains open. The following preparation checkpoint is historical.

Implementation, actual HIP compilation and three CTests pass. The original
frozen build still exits1 in its static audit, which incorrectly counts13
hidden AMD runtime fields as C parameters. Independent post-release audit of
these same compiled bytes verifies ten explicit arguments and all13hidden
fields against the selected parent. No numerical rebuild or retrospective
build-window pass is claimed. **GPU numerics, changed-input graphs and operator
performance of this new specialization remain untested.** NormalR718 remains
selected;MTP optimization stays paused.

## Motivation and single axis

[Selected R720 phase reanalysis](CURRENT-PHASE-COSTS-R727.md) classifies every
trace row with zero unknown duration. Tagged attention is the largest individual
long-context prefill kernel. The actual selected body already hoists P fragments
and loads four compact tags together; those are not new optimization proposals.
The current ordinary-prefill C17 model gate already selects complete2048-token
chunks, yet the device body still receives dynamic n_tokens/first_query_group.

R728 specializes only those two values to2048/0. This is an L1/L12 parameter
specialization, not a new attention algorithm, query grouping or context cutoff.
The composer reversibly reproduces the exact selected MIT numerical header,
parentSHA256`c3bae420e92678a22b568549f3e45887040ffd0566cbbaff9512a40ab5c72384`.
Only the kernel name and parameter aliases differ. All mask/tag compaction,
query/key/value conversion, key order, score/softmax/PV arithmetic, seven barrier
sites and tail semantics remain. No format,precision,weight or cache change.

## Caller and fallback

Private C17 `lie_diag_attention_chunk2048_plan_make` delegates bounds,alignment,
overflow/alias and geometry to the existing shared borrowed-view owner. Only
rows2048 with all query groups select the new instance. Partial rows and
last-only calls invoke the unchanged selected tagged entry; enqueue errors
propagate without retry. The private HIP entry retains the original ten-argument
ABI and stream. There is no normal-model,HTTP or MTP caller for the new object.
Future normal integration must retain the core's explicit ordinary-prefill
semantic-phase guard,not infer phase solely from row count.

Reference: `kernels/hip/qwen_flash/attention_wmma.hpp:WmmaCausalAttentionKernel`
with the current tagged macro composition. Candidate: generated
`WmmaTaggedChunk2048Kernel`, launched only by
`tools/qualification/attention-chunk2048-entry.inc`.
The actual current R718 control object is imported without recompilation;
its complete embedded image matches R720's actually loaded expected image.
An initial local package check incorrectly compared against R654's image set
and exited1 before SSH;it is retained and the actual R718 identity is used.

## Actual checks

| Check | Evidence |
|---|---|
| Local source-entry calls,normal and ASan/UBSan/LSan |120permode;12specialized/108unchanged fallback;27malformed views refused per mode;errors preserved |
| Reversible composer |4passing tests;changed parent refused;body after the alias edit byte-identical |
| Actual remote masked CTest |3/3pass:normal entry,sanitized entry,composition |
| Actual private HIP build |configure/build/CTest commands all exit0;one numerical TU;selected control not rebuilt |
| Imported control |whole selected image exact;both early/late functions and complete metadata recorded |
| Actual compiled specialization |early6429→6414packets,33860→33516bytes;late6429→6414,33852→33508bytes |
| Static resources |early219/late215usedVGPR unchanged;29744LDSbytes,328-byte full kernarg frame,zero scratch/spills |
| Numerical structure |14staticWMMA/sevenbarrier sites in each arm and phase |
| Actual GPU numerics/operator/model throughput |not executed for this candidate |

Fewer static packets do not prove lower dynamic time,occupancy or throughput.
The first local sanitizer execution fails because LeakSanitizer cannot work
under ptrace;the exact same binary passes outside that sandbox with leak checks
still enabled. That failure and its real exit remain. A subsequent CPU audit
also rejects a stale CTest summary string;its correction checks all three actual
passed test records and the current installed CTest output,without rerunning
compilation or weakening a numerical oracle.

Frozen build plan`237d06658ae045e900934c82156c7602f21d91f9af7ed149962166fafebac58a`;
strong`438f5d50db4496b904e0e253a2a5a8562017ffb5867498c44b0f25880a5ae89d`;
release`4d1bc11409fb1c1a1e7a11fe37c0e36db2ac421fa05a34c07e31ac0db15c3716`at2026-11-05T10:56:57.842943+00:00.
All606 artifact hashes and two external retirement
scans pass. The failed original workload remains exit1. Owned identities/groups
absent,KFDempty,boot/model metadata/registry links verified. Owner-waived
leases=[]/ports=[];no waived-lock or portcheck claim,no futuregrant. No model
payload hash/conversion,inference,installation,tuning,foreign cleanup or default
change. The compilation and CTests run with GPU visibility masked.

## Concrete remaining qualification

- [x] Current selected-phase attribution,source pricing and distinct hypothesis.
- [x] Reversible numerical composition and shared C17 view/geometry boundary.
- [x] Source-entry/sanitizer/refusal tests,actual HIP build and CTest.
- [x] Complete selected control image,actual function/ABI/resource audit.
- [ ] Link exact current parent and candidate objects into the actual synthetic
      qualifier,without numerical recompilation;retain the old strict oracle.
- [ ] Full-output exact bits/FP64/guards/masks/tails,actual loaded images and
      changed-input graphs of both specialized phases,plus unchanged fallback.
- [ ] Matched complete-operator timings on original masks and identical-mask
      controls at8K/32K/128K/256K,all warmups/samples/orders retained.
- [ ] Only supported operator evidence warrants a shared C17 model caller and
      canonical PP2048/TG128 C1AR corpus-walk;then qualify normal admission.

The broader2300PP/37ordinaryAR goal remains open. This preparation does not
claim a GPU numerical pass, a measured speed improvement or a future window.
