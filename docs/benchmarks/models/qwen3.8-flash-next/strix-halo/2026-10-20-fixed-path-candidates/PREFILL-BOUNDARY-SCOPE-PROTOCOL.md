<!-- SPDX-License-Identifier: MIT -->
# Prepared-prefill trace scope: actual GPU qualification

R266 qualifies the private observation method on gfx1151. It runs no original
model and supplies no throughput result. R265's failed attempt remains failed;
R266 uses a fresh frozen plan, correct selected-region invocation and explicit
C17 state edges. The ROCm installation, original model and production numerical
kernels are unchanged.

|Gate|Actual R266 result|
|---|---|
|Synthetic prefill regions selected|2K,64K,256K labels|
|Synthetic region excluded|4K label|
|Numerical kernels recorded|3|
|Copy transports recorded|6 correlated HIP copy kernels,0 DMA events|
|Deliberately outside kernels recorded|0|
|Complete output arrays independently checked|8 x257 elements,including tail|
|Saved-data negative controls|12 rejected,plus36 prior CPU controls|
|Fixture,remote review,launcher,collector,CPU replay|all exit0|
|Collected artifact hashes|24/24 verified|

These context values are **artificial frontier labels** in a tiny protocol
fixture,not full model contexts. The fixture still executes and retains all
four outside regions and the unselected region; the profiler excludes their
kernels. This verifies observation filtering without hiding their oracle.
The 1,028-byte fixture copies use HIP copyBuffer kernels. It does not establish
which transport the model's larger embedding upload uses: actual model traces
must classify that independently. Missing DMA CSV is accepted only when every
copy API has exactly one recognized correlated GPU transport; otherwise the
checker fails. Unknown kernels and incomplete markers are also failures.

## Preserved failure and supported correction

R265 aborts at its first profiler pause,with Context ID not found. Its parent
reaches the 50-second timeout and incomplete observer/output files remain;
actual case,launcher and collector exit1. All18hashes and external retirement
still verify. No numerical or model pass is inferred from its partial trace.

The installed CLI documents `--selected-regions`. The official
[ROCm7.2.0 tool source](https://github.com/ROCm/rocm-systems/blob/rocm-7.2.0/projects/rocprofiler-sdk/source/lib/rocprofiler-sdk-tool/tool.cpp)
shows the selected-regions startup and separate marker-control callback.
R266 applies that option and invokes pause/resume only on real C17 state
changes. It also prevents core dumps for its own bounded child; this is not a
host setting or an installed-tool patch. The original failure and its exact
source lookup hash are retained separately.

The actual GPU fixture,independent remote review and unchanged local replay
pass. Twelve deliberate corruptions of these actual saved traces/arrays fail:
wrong/short tail,missing or unknown copy,wrong copy correlation,outside kernel,
out-of-scope interval,wrong geometry,missing HIP API and wrong observer state.
Normal19-scenario state/lifetime fixtures,ASan/UBSan/LSan and focused CTest
also pass. No extra GPU synchronization is added by the model observer; only
the tiny numerical oracle has its explicit readback synchronization.

## Closure and next attribution

R266 plan SHA256
`db0b3e7d97e3c0cf34da95f6fb636ad990d982a6a89e2ff671d31201f55fbdbf`.
Strong closure SHA256
`3c521db758a0fcccd19f6e7b4557c7e1f6b399d2021d6b22fce62c36d4882287`;
release SHA256
`fbf32cbd40076e85e4c3fb0c8a3937ad5d941642a9bc619c818be690c999e2ce`.
Two independent external scans find owned groups/PID identities absent and
KFD empty; exact registry,boot and original model metadata match. Observed
CPU/GPU peaks38.125/37Cstay below100C. Standing FD/GLM-off waivers apply;
no lock claim,remaining owned job,reservation or future grant.

[Portable qualification,all arrays,raw CSV rows,exact command and frozen checker](../../../../../development/validation/qwen-prefill-scope-protocol-qualification-2026-10-23.json).

R267 relinks only the now-qualified C17 observer into both retained model
clients. GPU-masked build-info and identical whole HIP module checks pass:
normalR223/privateR260numerics and all I/O/resource policies stay intact.
[Exact model-observer build](../../../../../development/validation/qwen-prefill-boundary-model256k-build-2026-10-23.json).

The subsequent R267 gate observes native and private full256K
PP2048/TG128 walks at eight prepared frontiers,using identical physical IDs,
cache0/carried-prefix snapshots,and no MTP. Match reader wait,stage copy,actual
H2D API and device transport in the same pass. Account for host/profiler clock
offset explicitly; the marker is an inner prepared subrange,not an assertion
that it equals the outer core PP clock. This gate is now completed:
[actual model256K attribution, preserved frozen failure and CPU recovery](PREFILL-PREPARED-256K.md).
No following model window is frozen or admitted.
All16 optimization families and2300PP/37AR targets remain open;MTPpaused.
