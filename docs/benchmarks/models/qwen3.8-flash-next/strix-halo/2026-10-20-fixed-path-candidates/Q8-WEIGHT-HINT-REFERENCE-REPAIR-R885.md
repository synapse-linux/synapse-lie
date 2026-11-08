<!-- SPDX-License-Identifier: MIT -->
# Normal Q8 historical-source reference repair: R885

The actual R874 build compiles the public numerical/C17 objects but fails one
of38 CTests: `q8-cu-attention-caller`, actual CTest exit8. The test inverses
attention and Q8-CU edits against R654. It omitted three later qualified MTP
views; the runtime source itself is correct and remains unchanged.

The exact composed executor SHA256 is
`e9339144a816740dcd1ba14b028dd8c4d1842b6f60ec4f04bd9c7bf625c263c6`.
Attention/CU inversion gives
`450ce6136d91828bc154340d12cf7be18d3b2d149f826c5d14d0a2286dc9b478`.
Projecting exactly the three R788/R790 MTP view fixes into their historical
form recovers the unchanged expected R654 hash:
`61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7`.
The draft-prefix/table coordinates include their old explicit matrix-plan
invalidations; reversing assignment lines alone is insufficient. Failed
exploratory assertions remain failures, not accepted source projections.

The new test-only helper requires exactly three declared coordinates, refuses
partial/duplicated coordinates and preserves untouched legacy input. Only
`historical_reference` is hashed. Current executor/header compiler output and
the `.native` comparison output still use their original variables, including
the qualified MTP fixes. Runtime, kernel math, historical hash and Harbor are
unchanged. The existing attention CTest also gains six partial and three
duplicate negative controls; the suite still has38 test names.

Actual read-only CMake projection queries on .157 exit0, CPU peaks76.125C,
with no target file writes, GPU/build/model access or registry change. The
actual helper and JSON bytes are pinned; only its JSON I/O path is rebound to
an anonymous descriptor for this query. A separate local source verifier exits0,
peak74C<98C, and proves the exact historical hash and compiler-output separation.
These are source/projection checks, not a completed38-CTest rebuild.

- [x] Exact failure cause and unchanged retained historical hash reproduced.
- [x] Actual CMake helper positive query and independent source verifier0.
- [x] Test-only exact-coordinate correction; nine actual CMake refusal cases
  added to the existing test.
- [x] Fresh actual R886 build:38 CTests including all nine refusals,three
  linked clients and independently verified39 images/unchanged members.
  [Complete actual outcome](Q8-WEIGHT-HINT-NORMAL-BUILD-R886.md).
- [ ] Actual normal AR/MTP dispatch and canonical PP2048/TG128 delivery guards.

R874 remains a failed, strongly retired build; it is never restarted or
promoted. A retry must pin its failed-but-retired receipts and fresh live
boot/registry/KFD/model/SDK/resource/thermal gates. Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r885-normal-q8-reference-diagnosis/`.
