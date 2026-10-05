<!-- SPDX-License-Identifier: MIT -->
# Mapped PLE and physical cache reserve: selected model qualification

The current original-cycle path shares the C17 keyed-future owner, mapped
per-file duplicate-preserving row gather and lazy gather pool. State, graph,
session and execution use the same logical/physical cache extent contract:
262144 logical positions, seven reserve positions, 262151 physical positions
and QSA stride65538. This page records the source-bound integration checks.
The original TensorFold v0.6.1 tree and preceding qualified evidence stay frozen.

## ARM64 SDK

`native-qwen-path-build-r1` completes with exit0 on the dedicated `.158`, under
EX|NB lease device66306/inode35395086. Twenty Release and twenty ASan/UBSan/LSan
HOST tests pass, with leak detection enabled. All23 current C17 units compile,
including the actual bench object. Fourteen archives change, five core archives
are added, 68 archives remain identical, and retained numerical members of
mixed archives are verified unchanged. No numerical CUDA unit is recompiled.
The actual bench links successfully; 88 candidate artifacts are SHA-bound.

The compiled source contains557 files, manifest SHA256
`c13e96aba11067ab416c21638439ab241c11ac4acdfbe7cc85e40536bee59942`.
Control capsule`05b6fa5c4b75ad07` binds three build tools; four explicit source
capsules bind79 files. SDK result SHA256
`fcfcda27e8122a52e80e34bd0a9109c1c3eec19cdfb1d7f16a6ccdfabdc386c1`.
[Qualified receipt](benchmarks/2026-10-06/read-ahead/qwen-path-sdk-qualified.json)
SHA256`20f48f14678f7e8cf89a89d48f00efe719fcd27505115c6ce37633587b0a6ba8`.
Seventeen local raw metadata/log files are independently verified against the
remote collection. Supervisor590442/start93778314 is missing, actual SSH exit0
is retained, and all owned containers are removed. Sources/artifacts/reference
STOP/configuration/free-GPU postflight passes and the lease is released.

This campaign exposes no GPU device and runs no model forward. The existing
numerical SDK is retained; command receipts record legacy flags/link/device-link
inputs, without separately hashing every legacy input file. ARM64 tests qualify
ownership/contracts; compilation does not qualify actual model performance.

## Fresh actual-model comparison

The prepared model campaign uses physical prompt131072, output256, logical
capacity262144, chunk2048, KV8, C1, IO16, temperature0, top-k20, top-p0.95 and
seed1234, without MTP. It runs a fresh native model arm and an unchanged original
arm, rather than reusing a preceding native witness. Diagnostic readbacks and
CUPTI traces exclude its timings from performance evidence.

Required coverage remains all2090 complete numerical fields, all256 full-vocab
logits/device samples/output IDs, final pending metadata, 19200 complete prompt
dispatch records, 3060 sealed DEVICE table checks and24 actual attention launch
traces. The1944 preceding fields must retain their preceding exact hashes. Native
plan and gather events must select reserve7, stride65538 and the mapped original
per-file-balanced gather. No whole-engine acceptance follows from this C1 case.

`native-qwen-path-model-r1`/capsule`8092cf154c6064f3` retires125; observer build,
trace control and runtime control pass0, native diagnostic exits90. The controller
omitted creation of its own native capture directory. It produces no qualified
field comparison. Its actual exits, raw logs, source capsule and failed binary
remain retained. A new immutable attempt creates the directory and preserves
every check, adding source-line/expression diagnostics; no numerical kernel or
production inference code changes for this correction.

## Remaining algorithm gates

Original cache startup256 and growth8192, per-layer relocation/version refresh,
shared decode35/state7/prompt2083-row buffers, physical allocation/bank layout,
whole PLE transfer placement, broader converged batching and wider shape/failure
cases remain open. Matched uninstrumented performance follows those gates.
This checkpoint provides no new throughput, reactive speedup, production HTTP
model qualification, MTP/vision coverage or1M actual-model claim.
