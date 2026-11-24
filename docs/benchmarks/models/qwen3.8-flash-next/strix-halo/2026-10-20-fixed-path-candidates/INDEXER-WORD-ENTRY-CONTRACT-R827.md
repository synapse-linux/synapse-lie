<!-- SPDX-License-Identifier: MIT -->
# Indexer word-publication enqueue contract: R827

Continuation: [R830–R832](INDEXER-WORD-ACTUAL-BUILD-R832.md) records the actual
HIP build,seven CTests,corrected static gate and remaining device/timing work.

The private R826 numerical source is unchanged. Its enqueue-only suffix is
extracted verbatim and compiled as C++20 with the actual shared C17 indexer
span/shape validator. A recorder replaces only the HIP launch macro; it checks
the exact kernel tag, grid/block, shared bytes, stream and all eight numerical
arguments. No GPU kernel or model forward is executed by this host fixture.

Normal and ASan/UBSan/LSan1 each pass 41 accepted and 32 refused bindings.
Coverage includes null, misaligned, short, overlapping and overflowing spans,
row bounds, budget/ratio/capacity limits, first-token overflow and a valid call
after every refusal. Four deliberately wrong entry bodies fail with actual
exit7: removed validation, changed grid, swapped ratio/budget and wrong kernel.
All expected failures retain their original stderr and nonzero command codes.
The complete preparation exits0 in 2.260829s, peak 59.75C.

The two source tools now support explicit exact reuse for repeated CMake
configuration. Reuse requires exact regular-file bytes and preserves inode
and mtime; it never overwrites. Five malformed/reuse controls correctly exit1.
The default remains no-overwrite. The generated HIP hash stays
`2c65f62718aa3a13da3f45381543a4214a2ff354a62849323cecf72c3d9e0e89`; only the composition CLI changed after R826,
so this new whole-tool source identity is recorded separately.

The focused standalone CMake project registers five tests, including both
real C/C++ entry modes; assertions remain enabled in release configurations.
No CMake/CTest executable exists locally, so none is counted as executed.
Actual HIP compilation, device launch/error propagation, complete numerical
score/mask/rank arrays, changed-input graphs and balanced full-operator timing
remain open. The recorder does not qualify model selection or device numerics.

The existing R822 GPU scope and all 17 frozen source pins are unchanged.
R757 remains selected, MTP optimization paused. After R822 releases, a new
predecessor-bound private HIP build and static resource/image gate can precede
the complete GPU qualification. No extra GPU admission or future grant exists.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r827-indexer-word-entry-contracts/`
contains the source recipe, actual command codes, ordinary/sanitizer outputs,
negative-control stderr, thermal record, analysis and final checks. Original
R824/R825 preparation failures remain preserved in their separate directories.
