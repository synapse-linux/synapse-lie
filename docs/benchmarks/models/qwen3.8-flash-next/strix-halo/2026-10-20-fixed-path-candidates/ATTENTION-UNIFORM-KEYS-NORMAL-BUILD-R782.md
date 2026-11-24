<!-- SPDX-License-Identifier: MIT -->
# R782: normal build failure retained; sibling include path corrected

The masked normal-source build was admitted on `.157` at
2026-11-06T03:38:57.426164+00:00 and failed compilation. The canonical
provider-source check and actual public CMake configuration exit 0. The first
HIP compilation exits 1: generated `attention-uniform-keys-body.hpp` cannot
find `scalar.hpp`. No numerical object, CTest, frontend link or model request
completed in this window. The failed window remains failed.

The normal integration omitted the canonical sibling-header directory when
moving the generated body outside `kernels/hip/qwen_flash`. The already
qualified component CMake recipe has that directory explicitly. The correction
adds only `${root}/kernels/hip/qwen_flash` to the normal numeric target's
include search list. Its exact inverse reproduces the frozen failed CMake
source. Numerical source, arithmetic flags, normal wrapper, C17 owner and
executor stay unchanged.

The saved actual compile database and generated body reproduce the missing
literal headers on CPU. Adding only the canonical sibling directory resolves
all five literal quoted includes, including the conditionally used headers.
This source-location check does not interpret preprocessor branches or claim
HIP compilation. The generated numerical body still hashes to the exact
R777/R780 value. The 14 previously passed host/sanitizer programs exercised
the C17 owner and enqueue recorder; they deliberately did not compile HIP.
Their results remain valid in that stated scope and are not relabeled as a
target numerical build.

All 7,075 collected artifact hashes verify. Independent external retirement
passes two scans with owned PID/start/groups absent, KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Release is
2026-11-06T03:39:25.837035+00:00. Owner-waived leases=[]/ports=[] remain;
no waived lock/port check or future grant is claimed. No GPU/model forward,
model payload hash, installation, tuning, deployment or foreign cleanup ran.

An earlier read-only SSH connection timeout255/local1 is retained; the
unchanged preflight retry succeeded before admission. The method checks
refuse48 invalid scope/stage mutations. The actual 7,013-file source package
was extracted and hash-checked locally, including1,014 pristine source files.
None of these preparation checks is a CTest or model-performance result.

Next: a fresh bounded normal-build scope pinned to this release, with the
include-only correction, then actual HIP/function/resource checks,18 CTests
and three links. Do not restart or edit R782. R757 remains selected; the
R780 +0.466166% PP positive is retained for delivery, with all losses visible.
MTP optimization and the broader2300 PP /37 AR target remain open.

Plan `3f2bdc0bc0b04ac40ce92716c15ce70aca4a7db1d7e6165c8b8d91d57cadbbff`.
Strong `454a81d0be37e0fb09e8cf9559607593470be176ac8ea2965668c044742e1de7`.
Release `6fe336323f6b09b219e165c12e81362af4817267e030c45a09ce41900f03390d`.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r782-attention-uniform-keys-normal-build/`;
`failure-diagnosis.json`, `include-path-correction.json`,
`header-resolution-regression.json`, original command logs, failed receipts
and full hash-bound source/build archive. Raw source trees and build artifacts
remain outside Git. [Source integration](ATTENTION-UNIFORM-KEYS-NORMAL-PREPARATION-R781.md).
