<!-- SPDX-License-Identifier: MIT -->
# R628: normal automatic SSM layout delivery accepted

**Select the R627 normal bench/server products for qualified gfx1151 prefill.**
R584 remains the saved control and buffer/native fallback;MTP stays paused.
All eight model commands,remote review,148hashes,exact saved CPU replay and
two external scans pass. No private wrapper or environment enablement is needed.

Original Qwen Q2,shared-core corpus walk,C1 AR/noMTP,PP2048/chunk2048/TG128,
2/4/6/8K,capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto with the existing
temporary-prefix method. Two separate8K/TG1profiles and two full process warmups
precede four unprofiled control/candidate/candidate/control walks.

| Context | Control PP | Normal PP | PP change | Control AR | Normal AR |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1699.461447 | 1707.511590 | +0.473688% | 27.752604 | 27.765800 |
| 4096 | 1594.905843 | 1599.919883 | +0.314378% | 27.768746 | 27.781730 |
| 6144 | 1568.964748 | 1572.916193 | +0.251850% | 27.768087 | 27.781517 |
| 8192 | 1564.606952 | 1570.337609 | +0.366268% | 27.767280 | 27.778696 |

Equal-token aggregate PP **1605.188567 to 1610.794658 tok/s (+0.349248%)**.
PP order pairs +0.210969/+0.487686%;all eight observed context/order pairs improve.
AR 27.764178 to 27.776934 tok/s (+0.045947%),
with opposite order signs -0.122634/+0.214450%. Its dispatch is unchanged;no causal decode gain is claimed.

| Walk | PP tok/s | AR tok/s |
|---|---:|---:|
| control-a | 1606.482567 | 27.817362 |
| candidate-a | 1609.871748 | 27.783248 |
| candidate-b | 1611.718626 | 27.770623 |
| control-b | 1603.896650 | 27.711197 |

[All24warmup/measured samples](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-SAMPLES.csv) remain;
no sample,context or order is dropped and no minimum-gain cutoff is imposed.
Both arms use normal products with both private SSM overrides explicitly OFF.
Actual profiles verify144selected projections and144unchanged boundaries per
arm,full loaded modules,all other reached geometry and ordinary AR counts.
All physical prefixes and full reference ID streams match;this is not Terminal Bench quality.

The separate diagnostic target sum changes -21.347645ms,whole kernel sum -14.320475ms,
and span -11.177671ms. The signed ledger closes with zero residual.
[Every signed diagnostic interval](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-PROFILE.json)
is retained separately from throughput. No physical bank-conflict,DRAM or occupancy cause is established.

R627 source/build checks preserve the complete accepted numerical function,
all25native numerical functions,35other GPUimages and all unrelated archive
members. Bench/server/captured clients share one C17 owner and fatbin.
The normal delivery is newly measured through8K. The accepted numerical body
has the separate [R623full256Kcomparison](SSM-LDS-COLOUR-MODEL256K-R623.md),
PP+0.641131%with both orders positive. Do not relabel it as a new R627normal256Krun;
its control drift and contrary instrumented pair remain visible.

CPU/GPU peaks 82.125/77.000C;CPU limit100C. Driver 294.009s,exit0.
Strong SHA256`0cc0ac591b0d973452c4e225f5b036b176ea00a731bd20256143e76f4c5be777`;release SHA256`48f1188a390e0c4f9a79ead8ce5ea9fb3a44ab66207e5c2c6f1a010d4da0aff6`.
Released`2026-10-30T19:17:33.232892+00:00`. External scans precede CPU replay;no later scan is claimed.
Leases=[]/ports=[]are owner-waived;no waived check is claimed. No own GPUwork or future grant remains.

Reprice the actual selected R627prefill profiles by reached role/kernel,then investigate the next largest measured fixed/routed cost;retain R626HCaddress negative,MTPpaused. No unchanged SSM/full256Kretry.

[Result/decision receipt](../../../../../development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json).
[148hashes and external closure](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r628-ssm-lds-layout-normal8k/verification.json).
[Exact frozen CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r628-ssm-lds-layout-normal8k/independent-exact-CPU-replay.json).
