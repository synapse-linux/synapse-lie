<!-- SPDX-License-Identifier: MIT -->
# Selected-build sustained AR and prefill costs — R606

Two actual original-Q2 model traces on the selected R584 captured binary pass.
Same physical corpus, C1 AR, PP/chunk2048, TG128, no MTP, capacity262273/yarn2,
RAM/live/SSD cache off. Each context is one cold original-prefix request; 8K
includes four2048input chunks. Profiler times are diagnostics, not comparable
unprofiled PP/TG benchmarks, a speedup, task quality or a hardware ceiling.

## Actual decode-step attribution

Each of256steps is independently bound to one n1 Embed,48router and36GDN
calls. Every model kernel is classified; phase union/gap/sum closes exactly.

| Context | Kernel ms/step | Empty ms/step | First-step kernel ms | Remaining127 mean kernel ms |
|---|---:|---:|---:|---:|
| 2K | 33.9423 | 3.1651 | 34.0172 | 33.9418 |
| 8K | 33.9437 | 3.1864 | 33.9582 | 33.9436 |

The empty column includes gaps between kernels and steps; almost all observed
gap is inside a step. The earlier one-step intake does not characterize this
complete request. This comparison does not identify a scheduler fix or prove
that all observed empty time exists without instrumentation.

## Prefill costs per2048input chunk

| Family | At2K ms/chunk | Across8K ms/chunk |
|---|---:|---:|
| routed experts and preparation | 376.330 | 376.882 |
| dense Q8/F16 matrix projection | 309.515 | 313.295 |
| HC projection and mixing | 303.165 | 304.051 |
| GDN and PLE recurrent state | 122.814 | 121.656 |
| attention and indexer | 44.447 | 108.189 |

The largest individual kernel is the selected Q8 SSM input projection:
155.273/158.258ms per2048chunk,36calls/chunk. Its original weights are Q8_0;
the matrix operand computation uses the established F16 reconstruction and
unchanged ordered F32 accumulation/SSM epilogue. It is not an F16 model file.
Routed Q2 is149.937/149.578ms and routed IQ2 feature work130.385/129.702ms.
Dense and HC together remain a major requested fixed-path prefill target.

## Used registers are not reserved registers

Full ELF body audits bind the three largest prefill functions to the exact
profiled executable's36static images. Only the native vector module was also
captured as loaded storage; no extra loaded-prefill-module claim is made.

The selected SSM body uses211VGPR by compiler metadata and references registers
only through v210. Its kernel descriptor reserves248VGPR and both actual traces
also report248. The original220used-VGPR SSM body reserves248as well. Thus the
old used-count reduction did not prove a lower actual register reservation.
The selected body retains49,152bytes LDS and zero scratch. Actual occupancy
and the cause of any timing difference remain unmeasured.

A separate GPU-masked local assembly diagnostic, with the installed pinned compiler
and normal flags, emits next_free_vgpr241 and NumVGPRsForWavesPerEU241 alongside
NumVgprs211. Encoding rounds that reservation to248. The compiler explicitly
[separates used registers from its waves-per-EU reservation](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/AMDGPUAsmPrinter.cpp#L988-L999).
This is evidence of compiler policy, not a proven compiler/runtime bug. Neither
the descriptor nor selected binary was patched. Reported compiler occupancy4
is a compile-time estimate, not a measured hardware occupancy result.

The next source hypothesis is a distinct native128x128/BK2,WM4/WN2 prefill
tile, preserving BN128weight reuse, the paired-row epilogue and accepted Q8 B
address path. It may reduce both LDS and live accumulators. Extra activation
traffic and complete fused-state cost must be priced and measured. The earlier
128x64small-tile negative does not qualify or reject this shape. This new tile
is not implemented or admitted by this report. No unchanged Q8 AR retry follows.

Both model commands, masked preflight, frozen review and driver exit0. All44
artifact hashes and exact local CPU replay pass. Two external retirement scans
precede CPU replay and verify owned PID/start/groups absent, KFD empty, unchanged
model metadata and exact registry/release links. Locks and ports are waived;
none are claimed checked. No own GPU job/future grant remains. CPU100C remote,
CPU98C local; no model payload hash, remote build, installation or tuning.

[All families](SELECTED-SUSTAINED-PROFILE-R606-FAMILIES.csv),
[all kernels](SELECTED-SUSTAINED-PROFILE-R606-KERNELS.csv),
[all256steps](SELECTED-SUSTAINED-PROFILE-R606-STEPS.csv).
[Receipt](../../../../../development/validation/qwen-selected-sustained-profile-2026-10-30.json).
