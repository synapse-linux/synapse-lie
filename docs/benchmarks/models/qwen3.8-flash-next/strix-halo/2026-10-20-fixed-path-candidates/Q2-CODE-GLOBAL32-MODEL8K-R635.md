<!-- SPDX-License-Identifier: MIT -->
# R635: original-Q2 global32 shared-core model comparison

All eight commands, two masked preflights, frozen independent review, 147
artifact hashes, exact post-release CPU replay and two external scans pass.
Retain the small positive aggregate PP in both orders for full-context
qualification; the normal R627 product remains selected and MTP remains paused.
There is no minimum gain floor. The 6K/8K losses and warmup samples remain.

One binary and executable path, original read-only Qwen Q2 weights, shared
C17/core/executor corpus walk, C1 AR/noMTP, PP2048/chunk2048/TG128,2/4/6/8K.
Context capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto with the existing
temporary-prefix snapshots. No model repacking, new mirror, precision narrowing
or quantization. Only the private prefill global32 option differs; normal SSM
R627 is active in both arms. All decoder dispatch/other prefill geometry match.
Two separate8K/TG1profiles and two full process warmups precede four unprofiled
control/candidate/candidate/control walks. Profiles are not throughput evidence.

## Complete measured rates

| Context | Native PP t/s | Global32 PP t/s | PP change | Native AR t/s | Global32 AR t/s |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1703.151813 | 1707.395290 | +0.249154% | 27.730520 | 27.767578 |
| 4096 | 1599.518152 | 1599.885999 | +0.022997% | 27.748106 | 27.777047 |
| 6144 | 1574.570094 | 1573.590018 | -0.062244% | 27.745663 | 27.783126 |
| 8192 | 1570.282816 | 1570.057483 | -0.014350% | 27.747220 | 27.775247 |

Equal-token aggregate PP **1610.139406 to 1610.863090
tok/s (+0.044945%)**. Aggregate AR 27.742875
to 27.775748 (+0.118491%); dispatch is unchanged,
so this is a guard and no causal decode acceleration is claimed.

| Order | PP change | AR guard change |
|---|---:|---:|
| AB | +0.074204% | +0.014722% |
| BA | +0.015721% | +0.222183% |

| Complete walk | PP t/s | AR t/s |
|---|---:|---:|
| control-warmup | 1616.628310 | 27.768189 |
| candidate-warmup | 1613.176189 | 27.795445 |
| control-a | 1610.618994 | 27.781974 |
| candidate-a | 1611.814139 | 27.786064 |
| candidate-b | 1609.913162 | 27.765440 |
| control-b | 1609.660103 | 27.703887 |

[All24warmup/measured context samples](Q2-CODE-GLOBAL32-MODEL8K-R635-SAMPLES.csv)
are retained. Each context has only two measured observations per arm. The
aggregate is positive in both orders, but only5/8context/order pairs improve;
2K is positive in both, while 4K/6K/8K each have opposing pair signs. No stable
all-context speedup or noninferiority is established. Keep the small positive
for a matched full256K qualification; do not derive a context cutoff from four
means or discard it solely for being small. Neither the full curve nor normal
product delivery is closed by this private8Kcomparison.

## Actual selection, numerical and residency checks

All26physical input frontiers and all24full128-IDwalk outputs plus twoTG1
outputs match. Each profile has192native/global32Q2down launches,48per2048chunk;
only that exact kernel name is normalized. Every other prefill geometry and the
ordinary AR counts match. Complete native and candidate loaded image bytes are
checked in BOTH arms, including OFF. This proves those required modules are
resident; no complete inventory of every runtime module is claimed.

Bench/server/captured clients share the same C17 phase owner and fatbin.
All36selected GPU images remain exact. The private candidate has exactly the
R631complete function/data/metadata; adding the host residency query changes
only CUID/hash/debug image sections. That full-image difference is explicit,
and each newly loaded image is checked against its actual build. The entry
borrows the original buffers/stream and propagates load/enqueue errors without
native retry. No task-quality or HTTP-serving run is claimed.

The diagnostic Q2 target sum changes
-0.338784ms across four
chunks; every signed family delta is retained in the receipt. Whole diagnostic
kernel/span/gap/overlap accounting closes with zero residual. This single traced
pair does not establish the cause of the separate throughput delta.

## Preserved failures and closure

R632 CPU compilation/qualification passes three focused CTests, including
ASan/UBSan. The initial full-image equality assertion correctly rejects changed
CUID/debug sections; the subsequent audit proves exact numerical sections,
function and metadata. A build reader also initially requires an inlined helper
symbol, then a resume reader assumes an old command count; actual exit1logs and
source bytes remain. Corrected readers verify actual C ABI relocations and
complete shared archives. No failing exit is rewritten as success.

R633 fails its streaming inventory before admission: zero GPU/model requests,
zero owned jobs, no registry event; exact strong receipt remains. R634 completes
both profiles and control warmup with model exit0, then its case reviewer exits1
because method preparation confuses bench event counts with Q2 dispatch counts.
It stops before ABBA and strongly closes/releases. Its66hashes, two clean external
scans and independent CPU diagnosis remain. The failing frozen result stays
failed; the corrected event contract is tested on those saved outputs before
R635. Current method checks include44scope refusals,six actual streaming-tar
refusals and19fresh-state refusals; these CPU controls are not GPU runs.

R635 driver 266.797s,exit0. Sampled CPU/GPU peaks
81.000/78.000C,
CPUlimit100C. Strong SHA256 `71eec48e1ebfb36274baaa83ccb411d7c07f91f31697e536d2828bcd5e65b1cb`; release SHA256
`e8b409f6e82c4d2f778e0333ea74bccf9e54bd8cfbd5e29f62d9a7ecf9bce07a` at `2026-10-30T21:27:20.650569+00:00`. Two external scans find owned
PID/start/groups absent,KFDempty,unchanged boot/modelstat,exact registry/receipt
links. Scans precede CPUreplay; no later scan is claimed. Leases=[]/ports=[]are
owner-waived; no waived operation, peer notice or future grant is claimed.
No own GPUjob/waiter/reservation remains.

[Result receipt](../../../../../development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json).
[R631complete numerical comparison](Q2-CODE-ADDRESS-COMPONENT-R631.md).
