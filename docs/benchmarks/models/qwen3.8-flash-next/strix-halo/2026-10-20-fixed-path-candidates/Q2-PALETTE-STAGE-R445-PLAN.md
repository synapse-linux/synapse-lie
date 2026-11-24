<!-- SPDX-License-Identifier: MIT -->
# Cooperative Q2 palette — R445 complete-operator scope

Frozen run `lie-q2-palette-stage-20261027-r445`, SHA256
`5e83c38837932316a8a1aa83af358753c30d9cef9f107e3c4c4419125edae00f`.
The exact original R420 numerical object and R444 private object are linked
without recompilation. Both full composed images/function extents match the
audited modules. Normal R420/R421 and paused MTP remain unchanged.

One reconstruction-owner axis differs: compute the four existing rounded half
palette values once per affine group in the cooperative producer, using the
same eight-byte LDS slot. F32 coefficient rounding, identical fmaf/RN values,
original codes/scales/activations, lookahead, WMMA order, masks, inverse scatter
and epilogue remain. No new quantization, precision narrowing, model layout,
allocation or mirror. No speed is inferred from512versus1024source evaluations.

The original encoded-Q2/F16 complete-array and FP64 helpers, timing parser and
argument parser remain AST-identical. The new scope separately requires the
actual native-to-candidate graph edge, complete loaded modules, unchanged
operands, three changed-input replays and all12borrowed arguments per function.
Two CPU reader groups (legacy controls plus new scope/image/dependency controls)
pass; the eight R444normal/sanitized entry/index/dispatch tests also pass.

## Numerical and timing contract

Exactly33complete guarded half-output pairs and1056encoded FP64 witnesses at
original Q2_K M2560/logicalK640/physicalK768,512experts,BM128/BN48/BK2,wave32.
Sparse/empty/skewed expert counts, tile boundaries, nonpadded descriptors,
unaligned half output and complete independent zero-input outputs remain.
Retain the entire3,806,766,372-byte uncompressed archive, losslessly compressed;
compressed size is measured after execution.

Uniform40rows/expert and sparse/skewed distributions each use eight AB/BA
rounds, the first two declared warmups and six measured pairs. Each arm has
two equal conditioning calls and eight complete eager-stream calls; wall time
includes enqueue and stream synchronization. Complete outputs are checked
after every timing pair. Copies, oracles, archival, graph capture and loaded
image capture remain outside timing. Keep warmups and slow samples; no minimum
gain threshold. This measures a complete synthetic operator, not model PP/TG.

## Bounded ownership

Eight frozen staged files, one GPU-masked build-info, one fixture<=900s,
CPU review<=600s, whole<=1800s,CPU<=100C,16GiB RAM/disk floors. R443 strong,
release, exact CPU replay and external retirement verify. Fresh read-only
registry/KFD/boot/model-stat/RAM/disk/thermal gates pass and repeat before
stage/admission. Eighteen ownership/failure helpers remain exact;57method and
16fresh-state refusals plus actual child exit7 preservation pass.

Local Python was initially misselected by CMake; its exit8/trace remains.
Pinning the existing system interpreter with NumPy fixes the reader tests,
without installation. An earlier local reader syntax exit1/source is retained.
No GPU/stage occurred in either local failure. Remote masked CPU runtime
verification confirms the already-installed Python/NumPy required by review.

Standing leases=[]/owner-waived-five-fds; no waived-lock operation/future grant.
No model inference/hash/conversion/mutation, remote build/install/tuning,
service change or foreign cleanup. Keep hashes, two owned scans, strong/release,
external verification and independent full-array CPU replay. Only a qualified
positive may proceed to common model entry and canonical PP2048/TG128 corpus
walks/ordinary-AR guards. Original-F32/task quality remain separate open gates.

[Source/CPU/ISA preparation](Q2-PALETTE-STAGE-R444.md).
