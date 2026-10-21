<!-- SPDX-License-Identifier: MIT -->
# Normal HC epilogue integration — R151–R154

The normal benchmark uses the automatic qualified ordinary-prefill HC epilogue, with all private diagnostic variables unset. Eight fresh-process ABBA/BAAB walks complete32AR jobs; two cold/hot8K MTP commands and two separate2K/TG1 profiles add six functional/launch jobs. Exact physical IDs and output witnesses, frozen review and independent identical replay pass. This is a bounded phase/shape qualification, not task quality, full-context performance or server HTTP qualification.

## Canonical performance comparison

Both arms use the same original Qwen Q2, physical2/4/6/8K, PP2048/chunk2048/TG128/C1 AR, capacity262273/YaRN2, RAM0/liveOFF/SSD0, exact temporary checkpoints and buffered row I/O. R136 is the unchanged parent. Each cell aggregates four samples by tokens/summed elapsed time. No warmups or samples are excluded.

|Context|Parent PP tok/s|Product PP tok/s|PP change|Parent AR tok/s|Product AR tok/s|AR change|
|---:|---:|---:|---:|---:|---:|---:|
|2048|1662.905|1663.035|+0.0078%|28.068|28.075|+0.0266%|
|4096|1566.936|1568.752|+0.1159%|28.082|28.080|-0.0080%|
|6144|1539.761|1541.435|+0.1088%|28.082|28.085|+0.0107%|
|8192|1520.317|1524.128|+0.2507%|28.077|28.078|+0.0022%|

All four PP samples and all adjacent control/candidate pair deltas:

- 2048: parent 1667.282, 1660.950, 1662.262, 1661.141; product 1666.371, 1664.831, 1663.268, 1657.695; adjacent changes -0.0546%, +0.2336%, +0.0606%, -0.2074%.
- 4096: parent 1573.284, 1564.548, 1565.555, 1564.392; product 1571.232, 1569.306, 1566.463, 1568.013; adjacent changes -0.1304%, +0.3041%, +0.0580%, +0.2314%.
- 6144: parent 1542.412, 1540.236, 1537.035, 1539.370; product 1545.245, 1542.301, 1537.399, 1540.817; adjacent changes +0.1837%, +0.1340%, +0.0237%, +0.0940%.
- 8192: parent 1525.756, 1518.818, 1518.130, 1518.590; product 1527.548, 1526.398, 1522.349, 1520.240; adjacent changes +0.1175%, +0.4991%, +0.2780%, +0.1087%.

The earlier synthetic complete down/SiLU/narrow operator improves latency1.861% over12balanced pairs,11favorable; the separate original-model diagnostic chain is82.271->81.582ms in one pair. Those component/profile results are not whole-model PP percentages. Intermittent row-readiness stalls remain a separate documented limitation; no sample is removed or universally attributed to that mechanism here. Ordinary AR dispatch is unchanged.

## Scoped admission

Retain the small positive optimization in normal gfx1151 ordinary2048-row prefill.
All four adjacent pairs favor the product at6K and8K; three favor it at4K.
The2K+0.007831% difference is inconclusive. No minimum-gain threshold is used.
The exact component and actual-chain savings support the bounded admission;
these four samples do not establish universal acceleration or resolve every
readiness tail. MTP optimization remains paused and no MTP performance claim
is made. Ordinary AR dispatch stays native; its observed rate variation is a
regression guard. Broader contexts and HTTP composition need their own evidence.

## Shared source and actual execution

The final selected source composes the actual attention/FFN ForwardBody callers into the shared executor. C17 requires ordinary non-MTP/non-speculative prefill,2048rows, original F16 raw down/up, qualified shape10240/320/fourstreams and sufficient half staging. Other shapes/devices, decode and all MTP sessions retain their native route. The original PrepareHalfInput/cache identity, activatedF32 output, RN-half output and downstream up/mix/injection are preserved. Accepted enqueue errors propagate without fallback. No numerical algorithm or model weight changes.

The normal benchmark and server link61identical common archives and an identical complete HIP module. All1232parent GPU-function instances remain byte-identical; exactly one added entry matches the already qualified component function. Server masked startup is checked; model-serving HTTP is not assessed. The default AR trace must reach96fused calls, no native down calls, and exactly the expected other prefill counts. The default MTP trace retains native HC-down and has zero fused calls. Normal C17 host snapshots publish the distinct HC observed-route bit only for the two eligible prefill roles; they remain host observations, separately backed by GPU traces.

## Preserved failure and correction

R152 control-a exits0, candidate-a exits1 after the new route is refused by a stale qwen_kernel_plan.c.o still linked from the copied provider archive. The root archive had been updated but was not the selected owner. Stop-on-first-failure prevents model review;27hashes and independent retirement verify. No valid candidate throughput is taken from this attempt. R153 replaces both archive copies from the actual selected C17 object and adds an archive-order fixture plus actual benchmark linker-map/native-symbol evidence before R154. The device entry and numerical source are unchanged. Initial local configure/link-driver and LeakSanitizer sandbox failures remain retained; none is relabelled as successful.

## Retirement and evidence

Plan `470a6c211162972f0b65534202b63d0073a7bd1a74a33639de728e761d45df2d`; strong `46d0cdcee16e893af44e03b90a5db664dda0b2f01f3af1082854f27e8c37b5d1`; release `01e026bd68b129ee8b210bd7007f2797e4305db6194b5844d078ab63c633b7df`. All116artifact hashes and independent external owned-PID/start/group scans pass; KFD empty, model metadata unchanged and registry tail exact. Standing owner original-five-FD/GLM-off waivers apply, without a held/released-FD claim. No remote build/install/tuning/model hash/mutation, foreign cleanup or future grant.

[Machine-readable record](../../../../../development/validation/qwen-hc-down-chain-product-2026-10-21.json). Raw plans, failures, commands, source/build receipts, all samples, profiles and closure are retained in `evidence/q2-ar-prefill-recovery-20261019/r151-hc-down-chain-product`, `r151b-hc-down-chain-observation`, `r152-hc-down-chain-product`, `r153-hc-product-observer-link` and `r154-hc-down-chain-product`. Larger dense/expert/readiness work and the2300PP/37AR objectives remain open.
