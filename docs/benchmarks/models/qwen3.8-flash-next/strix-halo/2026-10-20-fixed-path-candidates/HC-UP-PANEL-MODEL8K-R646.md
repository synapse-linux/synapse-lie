<!-- SPDX-License-Identifier: MIT -->
# R646: actual original-Q2 HC panel model comparison, 2K–8K

All eight original-model commands, frozen independent review, driver and exact
saved CPU replay pass. All174artifact hashes and two external retirement scans
pass. This is actual original-Q2 inference through the shared C17 owner, not
a CPU fixture or projected operator gain. Both complete native/private consumer
images and the packer are observed byte-exact in both comparison arms.

Matched unprofiled PP is 1611.193613 to 1615.210931 tok/s
(+0.249338%). AB +0.220791%, BA +0.277878%.
All four PP means and all eight PP pairs improve. Retain this small benefit for
the complete context follow-up; no arbitrary gain floor discards it.
Ordinary AR is 27.763933 to 27.769488 tok/s
(+0.020009%), an unchanged-dispatch guard, not a decode gain.
Normal R627 remains selected pending full-context and normal-delivery gates.
MTP optimization remains paused. No task-quality assessment is included.

## Every matched frontier

C1 AR/noMTP, PP2048/chunk2048/TG128, exact same original physical corpus.
Same executable/path, only prepared-native versus panel. Capacity262273 and
Yarn2 retain the historical full-context protocol. RAM/live/SSD prefix caches
are off; existing automatic snapshots restore the preceding exact prefix.
Snapshot capture/restore is separately recorded and excluded from new-suffix
PP/TG. Aggregate rates divide total tokens by total measured phase time.
They are not arithmetic means of the four context rates.

| Context | Native PP | Panel PP | PP change | PP AB | PP BA | Native AR | Panel AR | AR change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1707.475929 | 1711.777925 | +0.251951% | +0.274222% | +0.229743% | 27.768246 | 27.775726 | +0.026936% |
| 4096 | 1599.765208 | 1604.310439 | +0.284119% | +0.272794% | +0.295444% | 27.758063 | 27.762605 | +0.016362% |
| 6144 | 1574.604315 | 1578.638354 | +0.256194% | +0.247870% | +0.264516% | 27.786137 | 27.794278 | +0.029298% |
| 8192 | 1570.352295 | 1573.587032 | +0.205988% | +0.093849% | +0.318314% | 27.743321 | 27.745391 | +0.007461% |

## Complete walks and every sample

| Process | PP tok/s | AR tok/s | Role |
|---|---:|---:|---|
| control-warmup | 1613.057390 | 27.792136 | warmup, excluded from measured means |
| candidate-warmup | 1614.893972 | 27.791381 | warmup, excluded from measured means |
| control-a | 1611.867603 | 27.783404 | measured |
| candidate-a | 1615.426457 | 27.782059 | measured |
| candidate-b | 1614.995463 | 27.756928 | measured |
| control-b | 1610.520186 | 27.744489 | measured |

[All24warmup/measured samples](HC-UP-PANEL-MODEL8K-R646-SAMPLES.csv) retain
every original nanosecond value;16 are measured and8 are declared warmups.
All26physical-prefix requests and all full output vectors pass, including
24complete128-ID streams plus the two single-token diagnostic profile outputs.
No sample is dropped, rescaled or selected by timing.

## Actual inventory, preparation, launches and timing closure

The bounded read-only GGUF metadata census and every case confirm96 original
F16 HC-up tensors at M10240/K320,6553600bytes each. The model constructor
validates source spans/types and fits sessions/scratch/reserve before allocating
629145600additionalbytes(600MiB). No F32/BF16 narrowing or new quantization.
Both arms prepare96mirrors once/model and keep the original weights resident.
The96format-eligible sources are distinct from94selected consumer calls/chunk;
no claim that all96sources are consumed by this measured route is made.

| Case | Consumer | Preparation ms, allocation/pack/drain included |
|---|---|---:|
| profile-control-8192 | native | 20.015079 |
| profile-candidate-8192 | panel | 20.551504 |
| control-warmup | native | 22.127201 |
| candidate-warmup | panel | 22.227660 |
| control-a | native | 22.227946 |
| candidate-a | panel | 22.404690 |
| candidate-b | panel | 22.216295 |
| control-b | native | 22.487779 |

Preparation is model-load cost outside per-request PP/TG; it is disclosed
rather than treated as free. The two separate traces each contain exactly96
GPU packs before the first embedding. No mirror allocation/pack occurs in
forward. Each of four2048chunks has46deferred and48normalized-view consumers:
376native calls in OFF,376panel calls in ON,zero opposite calls,zero panel
calls in ordinary decode. All other prefill counts/geometry and decode counts
match. Actual retirement and all complete outputs pass.

| Diagnostic profile | Native ms | Panel ms | Delta ms |
|---|---:|---:|---:|
| HC up/mix kernel sum | 338.174195 | 330.031576 | -8.142619 |
| All prefill kernel sum | 5107.410238 | 5100.067352 | -7.342886 |
| Prefill device span | 5135.730123 | 5129.280330 | -6.449793 |
| GPU pack kernel sum, model preparation | 6.036437 | 6.040361 | +0.003924 |

The HC kernel sum falls8.142619ms over four chunks; other kernel deltas sum
to+0.799733ms, yielding the complete prefill kernel delta-7.342886ms.
The+0.893093msgap delta closes the device-span delta-6.449793ms exactly.
This is a separate diagnostic pair, not the unprofiled PP speedup or proof
of a cache/TLB/bandwidth/occupancy cause. No hardware ceiling is inferred.
Observed maxima: CPU78.75C, GPU78.00C; no tuning.

## Closure and remaining gate

Run`lie-hc-up-panel-model8k-20261031-r646`,planSHA256`1750e2accaf98626cfc1f8f62ffbb85d2ed41489e32c69f43a121724dab49b69`.
All eight commands/review/driver exit0;driver elapsed291.365676s.
StrongSHA256`cc4d4182c87cfe90f69479dabe9b1e81c803ddc8fda8599c43467c2547ea64d8`;
releaseSHA256`a9ac877dc25fdfbfebefd559c65d0306df8208ea2ce117a99cd663c6515f8ebf`at`2026-10-31T06:00:25.729490+00:00`.
Two external scans verify ownedPID/start/groups absent,KFDempty,unchanged
boot/model metadata and exact release tail. Scans precede CPUreplay; no later
fresh scan is claimed. Owner-waivedleases=[]/ports=[]; no waived operation,
port availability check,peer notice or future grant is claimed.

Lossless post-retirement archive:1816498bytes;
174artifact hashes are verified using collected files and the pinned local
benchmark binary (excluded from transport and retained on both hosts).
`c02824e095f4983d4be3ac7387d54cb04c53e71ad184b539f93a32c7ecaeb748`.
Original bytes stay local/remotely retained. Raw traces,code images and
archives are excluded from Git. The initial CPU inventory-test syntax error
and source are retained; it preceded any stage and changed no GPU code.
No failed model request occurred.

- [x] Execute original model,prove actual fit/preparation/launches and outputs.
- [x] Measure both orders/all2K-8Kpoints;retain the small prefill benefit.
- [x] Collect/hash,external retirement,exact unchanged saved CPU replay.
- [ ] Extend this exact candidate to the complete2K-256Kenvelope.
- [ ] Qualify any normal/shared automatic delivery before changing R627.
Overall P05 and the2300PP/37ordinaryAR objective remain open.

[Bound evidence/result receipt](../../../../../development/validation/qwen-hc-up-panel-model8k-r646-2026-10-31.json).
[Frozen scope](HC-UP-PANEL-MODEL8K-R646-PLAN.md).
[Shared R645 implementation](HC-UP-PANEL-MODEL-INTEGRATION-R645.md).
