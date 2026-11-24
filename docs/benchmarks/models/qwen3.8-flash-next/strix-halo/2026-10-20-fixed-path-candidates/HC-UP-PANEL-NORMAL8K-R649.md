<!-- SPDX-License-Identifier: MIT -->
# R649: actual automatic normal HC delivery, 2K–8K

Eight original-model commands, both masked preflights, frozen independent
review, owned keeper and exact unchanged saved CPU review pass. This measures
saved normal R627 against automatic normal R648, with no HC feature override.
All 169 collected/pinned artifact hashes and two external scans pass.

Matched unprofiled PP: 1611.046034 -> 1614.190070 tok/s (+0.195155%).
AB +0.172775%, BA +0.217525%.
Ordinary AR: 27.764801 -> 27.768221 tok/s (+0.012318%).
Decode dispatch is unchanged: the AR delta is a guard, not an isolated gain.
Accept automatic normal delivery and retain its small prefill benefit.
No minimum gain floor, timing-selected context cutoff or task-quality claim.
MTP optimization remains paused. Overall 2300 PP / 37 ordinary AR remains open.

## Protocol and every measured frontier

Actual original Qwen Q2 GGUF, exact physical corpus, shared C17 core client.
C1 AR/noMTP, PP2048/chunk2048/TG128; 2K/4K/6K/8K frontiers.
Capacity262273/Yarn2, RAM0/liveOFF/SSD0; automatic temporary snapshots
restore the preceding prefix. Snapshot capture/restore is retained separately
and excluded from new-suffix PP/TG. Rates divide tokens by summed phase time.
Two separate 8K/TG1 profiles, two full process warmups, four measured ABBA walks.
The capture wrapper runs only after measurement; normal selection needs no
HC diagnostic environment variable. No GPU numerical body was changed here.

| Context | R627 PP | Automatic HC PP | PP change | PP AB | PP BA | R627 AR | Automatic HC AR | AR change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1706.881386 | 1708.457166 | +0.092319% | +0.009745% | +0.174918% | 27.769748 | 27.762412 | -0.026417% |
| 4096 | 1602.358826 | 1604.629839 | +0.141729% | +0.297763% | -0.014203% | 27.760400 | 27.768949 | +0.030796% |
| 6144 | 1573.188810 | 1577.231476 | +0.256973% | +0.137467% | +0.376421% | 27.775365 | 27.781735 | +0.022934% |
| 8192 | 1569.209429 | 1573.612489 | +0.280591% | +0.235676% | +0.325467% | 27.753703 | 27.759800 | +0.021971% |

## Every complete walk and raw sample

| Process | PP tok/s | AR tok/s | Role |
|---|---:|---:|---|
| control-warmup | 1614.758976 | 27.762279 | warmup, excluded |
| candidate-warmup | 1614.708798 | 27.751978 | warmup, excluded |
| control-a | 1611.763954 | 27.786970 | measured |
| candidate-a | 1614.548686 | 27.789983 | measured |
| candidate-b | 1613.831614 | 27.746494 | measured |
| control-b | 1610.328754 | 27.742668 | measured |

[All 24 samples](HC-UP-PANEL-NORMAL8K-R649-SAMPLES.csv) retain exact
integer nanoseconds: eight predeclared warmup points and sixteen measured.
All 26 physical-prefix requests and complete output vectors pass, including
24 complete 128-ID streams and both single-token diagnostic outputs.
No sample is dropped, rescaled or replaced by historical measurements.

## Actual preparation, memory and dispatch

Read-only metadata and each case identify 96 original F16 HC-up tensors,
M10240/K320. The candidate preserves every original 16-bit value in a
lossless panel layout; it adds 629145600 bytes (600 MiB), with original weights
still resident. Source/shape/target/headroom checks, sticky failure and
shared C17 borrow/drain/retirement remain active. No F32/F16 narrowing.
Control R627 allocates zero HC mirrors and launches zero HC packs.
The candidate prepares 96 mirrors before first embedding; no pack/allocation
occurs inside inference. It launches 46 deferred + 48 view consumers per chunk:
376 panel calls/profile, versus 376 native calls in control. No opposite
target or HC panel call appears in ordinary decode. Other call counts/geometry
match. The two selected native images in control and all three panel/packer
images in candidate are verified as complete exact images in each case.
This is not a complete live-module inventory claim.

| Case | Candidate HC preparation ms | Additional HC bytes | HC GPU packs |
|---|---:|---:|---:|
| profile-control-8192 | not instrumented | 0 | 0 |
| profile-candidate-8192 | 20.509350 | 629145600 | 96 |
| control-warmup | not instrumented | 0 | 0 |
| candidate-warmup | 21.992120 | 629145600 | 96 |
| control-a | not instrumented | 0 | 0 |
| candidate-a | 22.201313 | 629145600 | 96 |
| candidate-b | 22.114614 | 629145600 | 96 |
| control-b | not instrumented | 0 | 0 |

Candidate preparation includes allocation/pack/drain and is model-load cost
outside request PP/TG. R627 has no corresponding HC-specific timer; an absent
record is not a measured zero total model-load latency.

## Separate diagnostic pair and exact timing closure

| Profile quantity | Native ms | Automatic HC ms | Delta ms |
|---|---:|---:|---:|
| HC target kernel sum | 337.105862 | 330.018862 | -7.087000 |
| All prefill kernel sum | 5104.947601 | 5102.733970 | -2.213631 |
| Prefill device span | 5134.174549 | 5132.085150 | -2.089399 |
| Model-load GPU pack sum | 0.000000 | 6.060328 | +6.060328 |

All paired kernel deltas sum to -2.213631ms; closure residual 0ns.
The complete per-kernel ledger remains in the bound result receipt. This
single ordered profile pair is diagnostic, not model-throughput evidence or
proof of cache/TLB/occupancy/bandwidth cause. No unmeasured ceiling is used.

## Scope, closure and selected artifacts

Run `lie-hc-up-panel-normal8k-20261031-r649`; plan SHA256 `737196e11d89e96b3268e8bd3cd5daadc40db9250ea3d84146eb67c106a13de6`.
Strong SHA256 `f7f6338a523ea9b72a96001016d5677254d00351a22fa017d80c1061f52b9905`.
Release SHA256 `7065945ef845350286eff67dbecb7670009602e56db304e7fe0937e28a792329` at `2026-10-31T09:10:24.201995+00:00`.
Keeper/launcher exit0; elapsed 263.207953s.
Two external scans verify owned PID/start/groups absent, empty KFD, unchanged
boot/model stat and exact release tail. Scans precede CPU replay; no later
fresh scan is claimed. Owner-waived leases=[]/ports=[]: no waived operation,
port availability check, peer notice or future grant is claimed.
Lossless archive: 1963000 bytes, SHA256 `b9f0414a30b387849e82da4ef1ac3fea9da1643bbb2c82d99607706066545048`.
Raw traces/code images/archive remain retained outside Git. Both benchmark
binaries are excluded from transport and hash-verified against retained copies.

Same numerical-body full256K evidence is R647, including all negative cells;
this fresh normal-delivery performance comparison is 2K–8K only. A fresh
normal256K curve and task-quality/Terminal Bench are not claimed.

[Bound result/evidence receipt](../../../../../development/validation/qwen-hc-up-panel-normal8k-r649-2026-10-31.json).
[Frozen scope](HC-UP-PANEL-NORMAL8K-R649-PLAN.md).
[Full256K exact-body model comparison](HC-UP-PANEL-MODEL256K-R647.md).

- bench: `build/hc-up-panel-normal-r648/synapse-lie-bench`, SHA256 `72acd8d6267d699579eab0dbe3503d6ce377375ff1f5b2a5ef6cd98f332c5cf2`.
- server: `build/hc-up-panel-normal-r648/synapse-lie-server`, SHA256 `853d329a36b23279f056f8d470074fddd34b6d106cdadce0125c3f2cfe5fde25`.
- captured: `build/hc-up-panel-normal-r648/synapse-lie-bench-captured`, SHA256 `056dd3e93555e37409962a367b802be9fae4b8e66185fc1f564773cbe73de94d`.
