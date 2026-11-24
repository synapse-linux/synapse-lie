<!-- SPDX-License-Identifier: MIT -->
# R639: actual wave-owned K staging GPU comparison

The complete 23-record GPU fixture and independent review pass. All101,117,952
output elements are identical bit for bit. Both complete loaded images,three
changed-input graphs,30artifact hashes,two external retirement scans and exact
saved CPUreview pass. Actual fixture/review/driver exit0;no GPUcommand rerun.

Retain the bit-exact private candidate for original-model qualification. Actual-mask latency improves at8K/128K/256K but regresses at32K; identical-mask counterevidence remains. NormalR627 stays selected; no global default,minimum gain floor or timing-fitted cutoff.

## Complete operator latency

Same frozen resident Q/K/V/masks in both arms,2048rows per timed cell. Each
cell retains four warmups and two ABBA blocks:four measured samples per arm.
Device-event times include the complete compaction,K/V,softmax and output
kernel. Transfers,reference evaluation and archive writing are outside timing.
Negative latency change means faster;these are milliseconds,not model tok/s.

| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster adjacent pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.418849 | 10.361830 | -0.547270% | -0.366090% | -0.727291% | 4/4 |
| 8192 | identical | 6.009929 | 6.022399 | +0.207488% | +0.321776% | +0.092948% | 1/4 |
| 32768 | retained-actual-ordinal0 | 14.280211 | 14.388659 | +0.759427% | +0.803841% | +0.714992% | 0/4 |
| 32768 | identical | 5.987170 | 5.985590 | -0.026396% | -0.123970% | +0.071120% | 2/4 |
| 131072 | retained-actual-ordinal0 | 17.451243 | 17.374304 | -0.440880% | -0.405742% | -0.475973% | 4/4 |
| 131072 | identical | 6.159006 | 6.175165 | +0.262372% | +0.229185% | +0.295486% | 0/4 |
| 262144 | retained-actual-ordinal0 | 16.517966 | 16.450067 | -0.411060% | -0.404833% | -0.417285% | 3/4 |
| 262144 | identical | 6.276653 | 6.355141 | +1.250473% | +2.297486% | +0.211983% | 1/4 |

AB and BA are separate adjacent-order strata across both ABBA blocks;all
four individual pair deltas and each arm range/wall mean are retained in the
machine-readable receipt. There is no pooled mean across different mask/depth
workloads and no omitted negative cell. [All96samples](ATTENTION-WAVE-STAGING-R639-SAMPLES.csv).

## Numerical and implementation scope

Native four-query packing,K/V reuse,tile order,masks/tails and floating-point
expressions are unchanged. Only K packet ownership and its loop-entry wave
synchronization change. The post-K and other shared-buffer barriers remain.
Static block-barrier sites fall7to6;usedVGPR increases3,extra instruction
packets remain,and LDS/scratch are unchanged. The experiment isolates this
staging axis;it does not isolate barrier cost from register/address/coalescing
effects or measure physical DRAM bandwidth/occupancy. No precision narrowing
is introduced. Existing native WMMA operand conversions remain baseline behavior.

Maximum native/candidate error to the retained C++FP64 witnesses is 0.00013523372541990319 / 0.00013523372541990319.
The independent Python formula verifies every saved witness within1e-11.
This establishes the frozen component contract,not original-F32 fidelity,
original-model throughput,ordinary-AR gain or Terminal Bench/task quality.

## Decision and next model gate

Prepare shared-core private model integration over the existing late-V dispatch regime (start_pos>=65536),preserving native control and all earlier prefixes. This is an existing architectural boundary,not an8K/32K timing-fitted cutoff. Keep early-V positive/negative evidence and identical-mask regressions;trace actual model selection and compare complete PP2048/chunk2048/TG128 C1AR corpus walks before any normal admission. MTP remains paused.

The late-V follow-up remains private and must price actual model mask
distributions,including reuse-heavy cases that regressed here. No timing-fitted
context cutoff is introduced. Small positive results remain eligible;the
opposing evidence prevents a global component-level default claim.

## Closure and preserved preparation errors

Run `lie-q2-attention-wave-staging-20261031-r639`, plan SHA256 `f450f44031586b6da046acc12f32253e1dc942e35b6e1d9a835d3aada2c0ae56`.
Strong SHA256 `89cc7f0d5ff83ec814c52d278b4ccaedb9882cca1402e4f1bbda3356ca1501f7`; release SHA256 `5d358030a34ff46fb02eecde2a22c6b043a139f95862c6ac146dfe996b582e62` at `2026-10-31T00:40:40.438345+00:00`.
Actual driver 30.225s. Sampled remote CPU/GPU peaks66.000/62.000C;limit100C.
Two external scans verify owned PID/start/groups absent,KFDempty,unchanged
boot/model metadata and exact registry/release links. Scans precede CPUreplay;
no later scan claimed. Owner-waived leases=[]/ports=[];no waived check or
future grant. No own GPUjob remains. NormalR627selected,MTPpaused.

The initial combined CPUmethod test and a receipt-collision retry exited1
before remote admission;their exact logs/sources remain. Separately completed
scope/fresh-state tests then passed56/16rejecting controls. No GPUwork,
numerical bound or timing measurement was repeated or changed for those errors.

The full1,086,929,404-byte array archive is retained locally/remotely and in the 392,491,470-byte lossless compressed archive.
Compressed archive SHA256 `e869b91537bd70e5d0f137f30a774198f4e9ce904d3b33e2eeb82d319dd2bc8f`.
Executable/device images/full arrays stay in retained local evidence;their
hashes,small logs,all samples and the full result receipt are source-controlled.

[Result receipt](../../../../../development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json).
[Frozen scope and initial failures](ATTENTION-WAVE-STAGING-COMPONENT-R639-PLAN.md).
