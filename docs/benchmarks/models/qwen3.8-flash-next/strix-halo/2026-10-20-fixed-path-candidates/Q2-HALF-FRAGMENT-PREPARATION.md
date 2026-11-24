<!-- SPDX-License-Identifier: MIT -->
# Q2-down half-wave palette delivery — R333 CPU preparation

The private implementation compiles and passes six focused CPU tests with
ASan/UBSan/LSan. This document retains its preparation; the later
[R333 GPU result](Q2-HALF-FRAGMENT.md) passes full numerical/image gates but
observes+0.297%/+0.159% complete uniform/skew latency with order interaction.
It stays private without a model caller or normal selector. The window has
strongly closed and released; MTP stays paused.

The R329 current PP2048 diagnostic charges151.556532ms/48calls to the selected
Q2-down scaled-half kernel. Its C17 launch binds original Q2_K/type10,
M2560/K640/BM128/BN48/BK2,512experts and256threads in wave32. The stored padded
row is252bytes,330301440bytes for all512experts. Stored bytes and source-level
address requests are not measured DRAM traffic, occupancy or bandwidth limits.

The selected parent already builds a four-entry rounded palette per sixteen
weights. Both half-waves reconstruct both K16 operands. The candidate lets
each half-wave reconstruct one K16 operand and exchanges the rounded32bit
words, following the retained wave32 WMMA duplication contract. It uses the
parent's F32 affine/F16 rounding intrinsics and ordered K16 products. No new
weight format, precision type, global fetch schedule, barrier or epilogue is
introduced. The later full GPU bit-equivalence gate passes; that alone does
not establish a performance benefit.

This adapts the earlier MIT Q2 half-wave mechanism to the current scaled
palette path. The historical packed-Q2 per-value affine and IQ2 R178 negative
have different reconstruction contracts; neither is a current typed timing.
The within-wave IQ2 experiment regressed0.989%/1.310%, so conversion-count
reduction alone is explicitly insufficient evidence for promotion here.

The CPU proof checks4096packed-code/palette patterns and256lane-word owners,
and rejects three wrong peer/order maps. It proves coordinate/byte selection,
not hardware permlane execution or FMA equivalence. The retained C17 gate and
borrowed binding checks remain shared; no extra core policy or model forward
is copied. The qualification fixture reuses full arrays, independent FP64,
nonpadded/tail/unaligned cases, changed-input graphs and refusal checks.
The new private graph gate requires exactly two distinct numerical function
names/identities and the C17 plan's exact grid/block, before changed-input
replays. It compiles; actual execution is pending. Rebuilding that host gate
preserves both numerical bodies and complete ABI/resources. The first ISA
rerun refused existing extraction directories; its failure remains, and the
successful rerun uses separate outputs without deleting previous evidence.

|Static property|Selected native|Private candidate|
|---|---:|---:|
|ELF-bounded instruction packets|2641|2660|
|Function bytes|15056|15016|
|VGPR|96|97|
|SGPR|38|40|
|LDS bytes|18560|18560|
|Private bytes|0|0|
|v_perm|64|32|
|permlanex16|6|22|
|WMMA packets|12|12|
|Barrier packets, all static branches|8|8|

The byte-checked disassembly covers the whole ELF function and excludes
trailing alignment. Static packets are not dynamic counts. Source-addressed
weight-code/affine LDS bytes per CTA halve163840/81920to81920/40960; broadcast
and bank transactions are unmeasured. Extra exchanges/selection and register
costs remain visible. No speedup follows from these competing static changes.

All42physically retained native device bodies and complete ABI/resources are
identical in the linked qualifier; exactly one private device function is
added. Its kernel arguments and matrix/barrier counts retain the native
contract. The normal numerical object is reused, not rebuilt. The new branch
is private-macro-only and removing it recovers the exact previous source text.
The post-main capture wrapper is reused and preserves the complete HIP fatbin;
the later GPU scope also verifies both actual loaded images. The build alone
did not establish that runtime binding. GPU-masked local preparation peaks
84.625C, below the98C local guard. No .155GPU benchmark or second .157 job runs.

The independent CPU reviewer is now prepared and fault-tested. Six numerical
helper bodies remain AST-identical to the retained R172 checker: complete
guarded arrays, original encoded-Q2/F16 reconstruction, independent FP64 and
the conditioned alternating timing contract. The new orchestration also binds
the two exact audited function names, grid20x657x1/block256, distinct expected
code-object hashes and captured loaded storage. It independently checks that
the three graph replays carry changed input witnesses. A nonzero asymmetric
encoded oracle passes; equal-but-corrupt outputs, wrong graph/code bindings,
truncated archives and the other injected failures are rejected. Seventeen
helper controls and30whole-protocol controls pass, with actual child exits0.
The protocol fixture uses eight output dimensions only to bound CPU work;
production numerical validation remains M2560 and has not run. This is checker
qualification, not device correctness or a measured benefit. Its masked CPU
run peaks94.25C, below98C. No kernel or qualified product binary is rebuilt.

The local single-fixture method is also ready. The actual five-file stage
roundtrip and GPU-masked binary identity check pass, along with29scope/archive
refusals. Live boot/receipt/KFD/model/memory/thermal and owned-group functions
remain unchanged from the retained synthetic keeper. The proposed bounds are
900seconds for one fixture,1800seconds for the whole scope and100C on .157;
its CPU-only preparation peaks65.5C. There is no frozen plan or admission:
freezing first requires R332's verified release and exact independent replay.
All arrays remain hash-bound on .157 with full CPU replay; metadata and actual
loaded code images are collected, without a second local raw-array copy.

- [x] Current shape/cost intake, one delivery axis and explicit prior negatives.
- [x] Private implementation;4096palette patterns/256owners/three map refusals.
- [x] Six normal/sanitized CPU gates, complete native-body/ABI preservation,
  byte-bounded ISA/resource audit and identical capture-wrapper HIP bytes.
- [x] Independent full-array/encoded-FP64 reviewer, actual-image/function/grid
  contract and47rejecting CPU fault controls; GPU evidence remains pending.
- [x] Bounded local method, real five-file stage/masked preflight and29guard
  refusals; no frozen plan before verified R332 retirement and release.
- [x] Fresh GPU admission after R332 closure;33full arrays/1056FP64/three
  changed-input graphs/112refusals, actual images and complete alternating
  operator timing.27hashes/exact CPU replay/external closure pass.
- [x] Resolve this instance's admission: no demonstrated mean benefit in
  either distribution, so retain the exact numerical prototype unselected.
- [ ] Broader P03 useful shared model delivery and PP2048/TG128 envelope;
  this private negative/neutral timing does not close that family objective.

No family completion, model performance, task quality or default promotion.
[Portable preparation record](../../../../../development/validation/qwen-q2-half-fragment-preparation-2026-10-25.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r333-q2-half-fragment/`.
