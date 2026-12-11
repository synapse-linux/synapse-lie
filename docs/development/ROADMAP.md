<!-- SPDX-License-Identifier: MIT -->
# Synapse LIE development roadmap

[Requirements and acceptance](ECO-REQUIREMENTS.md) · [Source registry](ECO-SOURCES.md) ·
[Milestone contracts and activation commands](ECO-MILESTONES.md) ·
[Evidence and progress](../PROGRESS.md)

This index integrates the December 8, 2026 ECO snapshot and the December 10
owner decisions. Each ECO ID resolves to a requirement, evidence gap, sources,
dependencies and acceptance criteria. The milestone order is a planning aid.
Follow the actual dependencies and obtain the corresponding owner activation
for each milestone. P00 records the plan. It does not qualify an implementation.

## Current work / Resume here

| Field | Verified state at the December 11 G01 checkpoint |
| --- | --- |
| Next ID and expected result | G01.B/D. Finish the admitted Spark 256K replay with automatic checkpoint capture. Measure Halo short MTP with the same-order F32 wave reduction. Qualify the remaining Spark serving cases and Point. |
| Exit gate | The targeted short MTP repair is one part of G01. The [full contract](ECO-MILESTONES.md#g01d--qualification-and-reporting) also requires remaining Halo regressions, live scheduler and cache behavior, the Spark SP gates, Point and consistent reports. |
| Documentation branch and worktree | `feature/eco-p00-roadmap` in `worktrees/eco-p00-roadmap`. Technical base `develop@cec2086cbe439bb87bfbb957100b1a3b3da8781e`. P00 is `b4d56d1473f14a6cf3bdfd189a25feeff9ab417b`. Read all current HEADs before resuming. |
| Last tested source and binaries | `worktrees/g01-halo-first-chunk`, `feature/g01-halo-first-chunk@3eec6e2731b0f66cb1e929b8110f91ba001cb74f`, original-model Q2/Q4 C1 and separate TG1 traces, GPU bench SHA256 `3c5497b0034ad433f0afbe5bad7d8ae5dbf4a365831355273f0c591e4289e88b`. `worktrees/g01-cold-prefill`, `feature/g01-cold-prefill@f5c24ff40`, sanitized host suites and repeat checks for FIFO, seven active peers, cancellation, reuse, rejected restore and async fences. Host suites use synthetic providers. |
| Combined candidate | `worktrees/g01-halo-serving`, `feature/g01-halo-serving@77c9273b248efc19d5b77d1a69e1aafa1d1e18bb` combines the short MTP repair and the three scheduler commits. The provider was built inside the worktree and both masked client identities passed. See `evidence/g01-halo-serving-build-20261210/`. The `build/g01-halo-serving-app-r2/synapse-lie-server` SHA256 is `2e2e11e0b7fef1432d74a34fd9d2723e60605e1ce3517417ebbabed8c52f2fe4`. |
| Comparison and logs | Halo r2 fully released after exit 0 from all 20 GPU commands. Plan `17baa2cecc8a3dcf10a22c4845ac5621d097c82a59f2ae005cde481ac51a6136`, release `23a6ad15d2bbb32137a3635fce7f71397bc48ab551907c3be40e8203305045e5`. Frozen review failed a trace counter and the offline geometry replay passed. Local folder `worktrees/g01-halo-first-chunk/evidence/g01-halo-first-chunk-model2k-20261210-r2/`. No fresh reservation from this release. |
| Live scheduler evidence | `evidence/g01-halo-serving-staggered-20261210-r2/` in the serving worktree. Six original Q2 AR/MTP cohorts pass. Cold-exclusive has zero new decode dispatches during the two late cold prompts, against seven for FAIR and three for SWEEP. All modes reach eight decode rows and refuse the ninth request. Exact output-ID matches within AR and within MTP. Review, all 279 artifact hashes, release and external closure pass. R1 retains the KFD retirement monitor failure. |
| Live RAM and Q4 evidence | `evidence/g01-halo-serving-cache-q4-20261210-r1/` in the serving worktree. Q2 AR/MTP full RAM hit restores 1,917 tokens with zero prefill calls. Partial restores 1,853 and computes 77 without exclusivity. Miss becomes cold. Q4 AR/MTP six-plus-two traces pass. Review and all 159 hashes verify. Release `8cff4a9ff8e60aa59a438fa575995e1ba886eb675ccaf48975de00288a5ab0e0`. |
| Halo policy timing | `evidence/g01-halo-serving-metrics-20261210-r1/` in the serving worktree. Uninstrumented Q2/Q4 AR/MTP, three measured staggered cohorts per policy. Cold TTFT decreases 24–29% against FAIR and peer SSE gaps increase. All 135 artifact hashes and independent release pass. |
| Halo native token gaps | Hash-verified decode returns reconcile with HTTP completion counts in eight staggered trace cells. In the Q2 AR cohort, peer ITL p99 is 660 ms FAIR, 2252 ms cold-exclusive and 1246 ms SWEEP, with 555–570 intervals per cell. Preserve the separate repeated client-SSE measures. See `evidence/g01-halo-serving-itl-offline-20261210-r1/` in the serving worktree. |
| Spark C17 comparison | `evidence/g01-spark-core-q2-model2k-20261210-r1/` in the roadmap worktree. Same-client, fixed2048 ABBA compares `7382bac21` and `8a64f5f38`. PP median 2400.42 → 1121.46, 10/32 matching output IDs. Four model commands passed. The candidate omits CUDA host-dispatch events and the frozen reviewer exits 1. Offline timing/ID review, 23 file hashes and external lock release pass. |
| Spark device attribution | `evidence/g01-spark-core-q2-trace2k-20261210-r1/` in this worktree confirms the first routed IQ2 gap. `evidence/g01-spark-iq2-fixed2048-trace2k-20261210-r1/` in the Spark intake worktree confirms K128/K32 dispatch and 918.685 → 158.303 ms. Both windows and collectors passed. |
| Halo disconnect | `evidence/g01-halo-serving-disconnect-20261210-r3/` in the serving worktree. Original Q2 AR/MTP safely retire the second cold chunk on disconnect, resume all six peers and accept the next prompt. Review, 99 hashes and independent closure pass. Preserve the first missed trigger and R2 trace overflow. |
| Spark IQ2 intake | `feature/g01-spark-iq2-prefill@68a47c4b3` improves paired PP by 70.98%/71.72% against its control with 32/32 exact IDs. Both arms use lossy staging that had been forbidden in an earlier native branch. `b4e6d6e84` restores original weights, measures 1794.73 PP / 28.876 TG, and retains exact IDs against its immediate paired control. |
| Negative results and gaps | [Retained evidence reconciliation](validation/G01-RETAINED-BASELINES-2026-12-10.md) records remaining Halo short MTP losses and Q4 AR variability under the full allocation. Spark SP12 and SP16–SP18 are open. Point SSH attempts return `No route to host`. Final qualification remains open. |
| Pages preview | `worktrees/g01-pages-preview`, branch `docs/g01-pages-preview@9c9696d26`. The manual separates Spark phase rates and whole-walk cost. Firefox renders both the Halo Q4 C8 and Spark combined-preset tables at desktop and mobile widths. `python3 tools/qualification/verify-g01-pages.py ../g01-pages-preview` verifies the data, README, report and preview. See `evidence/g01-pages-halo-q4-c8-20261211-r1/` and `evidence/g01-pages-spark-combined-preset-20261211-r1/`. |
| Mixed SSD | `evidence/g01-halo-serving-mixed-ssd-20261210-r2/` in the serving worktree. Original Q2 AR/MTP with five active peers and a cold miss. Full SSD restore 1,918 with zero prefill, partial restores 1,854 and computes 72 with no cold ownership. Review, all 111 hashes and external release `1a61179d41a4…` pass. R1 retains the startup identity timeout. |
| Live resident KV | `evidence/g01-halo-serving-mixed-live-20261210-r2/` in the serving worktree. Original Q2 AR continues with 1,933 live tokens and 23 computed. The MTP negative control presents the same input IDs and computes cold because the adapter suppresses live retention with drafts. Both commands, 102 hashes, the frozen review and release `d440d523ef21…` pass. |
| Halo short dense finalizer | `6a144ea6b` measured the dense F32 leaf, then `868fa36c6` selects it by default only for the short MTP case. Rebuilt same-binary Q2 1518.05 → 1586.27 PP and Q4 1598.77 → 1665.60 PP, all IDs and MTP counts intact. Four TG1 traces, 141 hashes and external release pass. Bench SHA256 `2d2a8497f37fe48efef2fe4b9bfa60bad278ba4f19c032666d3d17805b4921af`. |
| Halo allocation and serving | Q4 AR alpha vs `868fa36c6` through 32K, plan `8b46a889dea9…`, passed all 43 artifact checks with exact output IDs. At 2K PP is 1582.70 → 1495.21. From 16K to 32K both pairs favor the current build. The combined serving branch is `f5750b7eb` with a successful masked build. Quality r1 returns three expected Q2 AR control answers, then the runner stops for missing child-identity evidence. Release passes. Quality r2 passes all 24 outputs in recall, arithmetic and typed tool-call checks. All 99 artifact hashes and independent release pass. |
| Halo long MTP diagnostic | `94b38d6d5` explicit large-allocation first-chunk candidate passes exact IDs and speculative counts through 8K. First-chunk device time falls 216.47 → 164.01 ms Q2 and 214.08 → 162.47 ms Q4. Later PP samples vary. All 94 hashes and independent release pass. Selector stays diagnostic. |
| Halo 256K qualification | `868fa36c6` original Q2/Q4 C1 AR/MTP replays the release protocol. All four commands, 38 hashes, frozen review and release pass. Every one of 512 streams is exact. One current sample per mode. Q2 MTP PP stays within 0.71% of release across the curve. Q4 AR median frontier PP falls 9.78%. Plan `5c448abedc76…` in `worktrees/g01-halo-first-chunk/evidence/g01-halo-default-c1-walk256k-20261210-r1/`. |
| Halo Q4 AR retests | `g01-halo-q4-ar-reclaim64k-20261210-r1` repeats archived alpha and `868fa36c6` in ABBA. At 64K PP is 906.80 → 902.69, +0.98% and -1.94% by order. The deeper ABBA `g01-halo-q4-ar-reclaim128k-20261210-r1` verifies 47 hashes and all output IDs. Fresh 96K PP 1272.71 → 1269.84, incremental 128K PP 803.43 → 820.44. The 16 incremental frontiers have opposite median changes by order (+3.20% and -5.81%). Both windows are released. A stable long-band regression and the role of reclaim remain unresolved. |
| Halo integrated Q4 AR fixed-2K repeat | Original alpha versus `fb3c37da5`, physical PP2048/chunk2048/TG128, full allocation, same YaRN2 and flags. Three measured pairs give +15.70%, −6.46% and +26.19% PP. All outputs match, all 83 hashes and both release scans verify. The repeatable-loss test fails. Each measured command reads 71.7–74.8 GB. The resident-process control below addresses steady execution. [Evidence, rates and variation](validation/G01-RETAINED-BASELINES-2026-12-10.md#q4-ar-integrated-fixed-2k-repeat). |
| Halo Q4 AR resident process | Same alpha and integrated build, physical PP2048, full allocation, same YaRN2, public core timer, no cache and six steady samples per arm. PP 1,579.97 → 1,584.23, TG 28.565 → 28.642. Paired PP changes +0.10% and +0.15%. All 16 outputs, 51 hashes and independent retirement verify. The earlier variance is unresolved for one-request walks. [Inputs, dispersion and timing scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#q4-ar-fixed-2k-repeat-with-a-resident-model). |
| Scheduler recovery cases | In `worktrees/g01-cold-prefill`, `8a537fab7` proves fatal second-chunk retirement with six ready peers and one queued prompt. `3cad3a5eb` proves cold fallback after a nonmutating SSD read error. `e8b5909c0` verifies cancellation retains cold exclusivity through an in-flight region fence, then resumes a peer before the next FIFO request. Focused normal and ASan/UBSan tests pass. The three tests are integrated into `feature/g01-halo-serving@53bd7de65`. |
| Slow TCP client | `evidence/g01-halo-serving-slow-client-20261210-r1/` in the serving worktree. Original Q2 AR/MTP stop decode on the unread socket after 65/158 tokens. A distinct four-chunk cold prompt completes, the slow client cancels on disconnect and the next request passes. All 34 hashes and independent release pass. |
| Spark Q2 down | `8d0cc364c` passes exact synthetic BF16 and model ABBA. Original-weight PP 1798.45 → 1923.87 with all 32 IDs preserved against that control, and separate trace 168.299 → 94.909 ms for routed down. Confirmed no FP8 kernels in either trace. The native PP gap remains open. |
| Spark original Q8 warp | `ebf7222e9` adds the measured fixed2048 warp geometry as opt-in. Five real synthetic shapes pass bitwise comparison. Original Q2 PP 1924.19 → 1952.71 in matched ABBA. Both pairs preserve every output ID and the speed gain falls below this scope's 2% materiality threshold. |
| Spark output diagnostics | At identical physical history (2,048 prompt plus ten AR IDs), native logits for IDs 2574/3766 tie at 22.875. The current build scores 22.625/23.625. Broad cuBLAS scores 22.750/23.875 and remains off. All three diagnostic calls and external release pass in `evidence/g01-spark-token11-exact-logits-20261210-r1/` in the Spark worktree. Layer attribution and the native PP gap remain open. |
| Spark prepared GDN Q8 | `62e547505` passes the full synthetic oracle and preserves output IDs but loses 1952.29 → 1751.12 PP. The separate trace observes 121.482 → 62.891 ms for the selected projections and 4.046 → 296.200 ms in CUDA library loads during the device span. Option stays off. `2d10a7cb1` moves code preparation before READY. Matched PP 1951.54 → 2056.09, all 32 IDs per pair, stable TG. Separate trace verifies a kernel-only capture and zero vendor prefill before embedding. Timed CUDA library load drops to 4.115 ms. Option remains opt-in. |
| Spark residual localization | The archived native and shared artifacts reproduce their exact scored output with 49 residual boundaries. Every last-prefill row matches. Tenth AR row matches through layer 0 and differs at layer 1 (10,017 / 10,240 values, relative L2 0.1710). The separate PLE trace finds 2,557 of 2,560 differing BF16 table values and 92,074 of 92,160 differing incoming tail values. |
| Spark PLE order | `76d831b0a` restores newest-first hash lags at the boundary with chronological CUDA State. Two fixtures reproduce the prior error. Four CTests pass five times in normal and sanitizer builds. The model ABBA restores all 32 native IDs in both arms using the correction. Paired PP 2073.99 → 2054.66 and TG 28.765 → 28.883, within the frozen 5% guards. Four commands, all 25 hashes and external release pass. |
| Spark F16 HC prefill | `16a46f79f` restores the F16 complete-tile consumer under a scoped option. Normal and sanitizer contracts pass. GPU synthetic oracle preserves 26,214,400 BF16 words. Matched original-Q2 ABBA improves PP 2066.74 → 2167.46, with all four outputs native-exact. Separate trace verifies 96 selected calls, 101.501 → 50.678 ms. All windows independently release. |
| Spark original Q8 GDN output | `1c971bb32` verifies both synthetic geometries, the specific dispatch and original Q2 ABBA. PP 2164.78 → 2206.90, all 32 native IDs, stable TG. All windows pass independent release. Native fixed2048 PP 2400.42 remains the matched target. Next focused candidate is the measured exact-subset F16 HC-down operation. |
| Point | The latest December 11 read-only check again exits 255 before SSH authentication with `No route to host`. The neighbor on wlan0 is FAILED. The probe uses the historical `pop` account. When reachable, confirm the exact gfx1150 model and baseline scope. See `evidence/g01-point-readonly-connectivity-20261211-r3/`. |
| Spark F16 HC-down exact subset | `c29c9b52c` passes exhaustive F16 host inspection and the numerical GPU fixtures, including 7,864,320 exact F32 words, graph replay and loan guards. In original-Q2 ABBA PP rises 2210.55 → 2243.43 with stable TG and all 32 native IDs. All 20 stage hashes verify after release. Offline scope correction retains the sealed mislabeled reviewer text. The separate TG1 trace verifies 96 projections at 49.254 → 34.242 ms and four raw profiles. |
| Spark Q8 QSA | `ff94a388e` restores the measured M2048/N13952/K2560 prefill leaf on the original group-major Q8 pack. Host and masked build pass. The synthetic oracle matches all 28,573,696 output words. Matched original-Q2 PP 2265.76 → 2272.71, +0.44% and +0.17% by pair below the 1% gate. All 32 native IDs and external release verify. The candidate stays opt-in. The separate TG1 trace verifies twelve launches at 36.143 → 22.037 ms. Four raw profiles and all 16 stage hashes verify after release. |
| Spark direct typed GDN prefill | `6422f3ec0` passes host contracts, two GPU fixture arms and original-Q2 ABBA. Fixed2048 PP 2259.70 → 2291.20 (+1.292% and +1.495%), all 32 native IDs and stable TG. Separate TG1 traces verify 36 → 0 intermediate packs and 36 typed front/back pairs. Fixture, timing and trace windows close independently. Option remains opt-in. |
| Halo short MTP four-head test | `0c6cf778b` passes the masked build and two Q2/Q4 ABBA cohorts. The second pair improves 0.294% Q2 and 0.005% Q4. Slow first controls make aggregate gains unrepresentative. Output IDs and draft/accept counts match and separate trace sums fall by about 2 ms. All 93 stage hashes and independent release pass. Selector stays diagnostic. |
| Halo warmed full-allocation MTP | The same `94b38d6d5` binary with one excluded walk per model improves first-chunk PP 1517.27 → 1586.58 Q2 and 1586.23 → 1656.90 Q4 in both pairs. All outputs and speculation counts through 8K are exact. 74 hashes and independent release pass. `2f9f9bf90` selects the measured default at 262273 capacity. The masked build and three host contracts pass. |
| Halo full-allocation MTP default | Both canonical 256K walks, separate first-chunk traces and review exit 0. All 256 token streams match the release and the previous candidate. PP at 2K is 1592.96 Q2 and 1573.43 Q4. Later median frontier PP relative to the previous candidate is −7.12% Q2 and −0.58% Q4. One walk per mode. All 42 hashes and independent release pass. Scope `ea3c2d6b7c1a…` in `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-long-default-mtp256k-20261210-r1/`. |
| Halo repeat isolating the first-chunk switch | Plan `3f017e7ff22705495b3617c021b7d0cd95dfa88a805d170f0d2186ea47891fd2` completes eight phases with 60 verified hashes and independent release. Same-binary Q2 first-block PP 1512.23 → 1580.88, paired gains +4.26% and +4.82%. Beyond 8K through 32K all paired deltas stay within 0.50%. All IDs and speculation counts match. Trace 218.47 → 163.87 ms. The slower unpaired 256K result fails to reproduce under the switch through 32K. |
| Halo combined final C1 matrix | `fb3c37da5` integrates the first-chunk selector and the independently tested scheduler. The four physical Q2/Q4 AR/MTP walks through 256K pass and match every one of 512 release outputs. Median frontier PP changes +5.27%, -0.61%, -0.14%, +3.85% respectively. All 38 hashes and independent release pass. Plan `f122357ff51f4241b654edbf2b0f46bfd41cbc0364171d87e520f1d081f2064a` in `worktrees/g01-halo-first-chunk/evidence/g01-halo-serving-final-c1-walk256k-20261210-r1/`. |
| Halo Q4 MTP integrated repeat | After excluded warmups, the prior and integrated build measure 1,660.25 → 1,656.52 PP at 2K, paired changes -0.27% and -0.18%, and exact outputs and draft counts. The earlier 44% loss fails to reproduce under the warmed protocol. One prior-build warmup and the first prior-build 4–8K arm are slow. No reclaim scan accompanies those intervals. All 61 artifact hashes and independent release pass. Plan `8d17e580aab4e9bc1157c266dcb509ff80571db219dbfa721e6108705fad3c61`. |
| Halo Q4 MTP interval observation | Same 2K–8K ABBA with read-only per-process and GPU samples. Paired PP differences stay within 0.33% at each frontier. The prior 744–794 PP outlier does not recur. All output and speculative counters match, all 67 hashes and both release scans pass. The measurements do not identify the cause of the earlier outlier. Plan `80a128cc93aac744845d5ad91598501c59f7b7667c5e606dd31331c1523f9a18`. |
| Spark guarded QSA output | `6606f2bc7` verifies 5,242,880 exact BF16 words and fault-aware graph replay. Eight model requests preserve all 32 native IDs. Median PP 2297.72 → 2304.43 with two losing pairs. The separate trace shortens the 12 output kernels from 16.565 → 11.260 ms while the profiled span grows. All releases and raw profile hashes verify. Keep the candidate opt-in. |
| Spark SP16 quality comparison | The four historical physical inputs match both the R38 plan and the original manifest. R1 verifies retirement with zero model calls after the historical CLI rejects `--thinking`. All eight R2 model commands exit 0. Local replay verifies 43 hashes and identical native/candidate IDs and finish conditions in all four cases. Both arms have two 512-token truncations, one complete forecast response and an exact quote without the requested rewrite. The sealed R2 report exited 1 on an undefined digest. Independent release and both empty retirement scans pass. See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-sp16-retained-quality-20261210-r2/`. |
| Spark GDN memory policy | `74019b14b` passes three repeated host tests, masked builds and original Q2 device verification. Wide budget selects 72 prepared GDN Q8 projections. 54,221 MiB selects 72 original-Q8 projections in the same shapes and preserves all 32 IDs. 50,219 MiB refuses the mandatory plan before loading weights. All 29 artifact hashes and independent release pass. Evidence `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-gdn-memory-model2k-20261210-r1/`. |
| Spark integrated release candidate | `worktrees/g01-spark-serving`, `feature/g01-spark-serving@aae707dd0` combines the separately committed scheduler with the measured release preset. Eight CTests pass three repeats each in normal and sanitizer builds. Build `290d93fe5d81…` verifies all preset choices, bench, server, kernel diagnostic and report. GPU-masked build and independent release pass. |
| Spark SP18 initial C1 and C2 outcomes | R1 completes three C1 samples, median PP 2311.56, TG 28.94. Native exporter refuses real CUDA state; `1abefb5f0` fixes Python and C parsers, and native normal/ASan exporters reproduce JSON, CSV, SVG and PNG from the original C1 logs. R2 C2 stops on unequal IDs at index 2 across identical requests with 31 batched calls/62 rows plus two single calls. C4/C8 did not run. Both windows close and release. |
| Spark cohort divergence before sampling | Direct C1 chooses 248045 at token three and both synchronized C2 peers choose 71093. Logit plan `50f270cbd58fc4f90d8738b39d5acfed836b368dc4e518ee7aff328836771d12` copies accepted BF16 vectors at the identical frontier. C2 peers are bit-identical. C1 versus C2 differs in 247,962 of 248,320 words, relative L2 1.2971 and maximum 31.9375. Both diagnostics and 17+17 artifact checks release independently. Trace the first divergent layer next. |
| Spark layer witness | R3 captures both original Q2 C1/C2 cases and reproduces all three prior accepted BF16 logit vectors. Final prefill residuals and decode embeddings agree. The first changed residual is after decoder layer 0: 10,217/10,240 words differ, relative L2 0.81437. Both C2 peers remain bitwise equal at every decode boundary. Both model commands and review exit 0. All 19 collected artifacts and independent release verify. R1's incomplete C1 trial and R2's build failure remain in the evidence. No product implementation changed. |
| Spark dispatch report safety | `feature/g01-spark-serving@969f900ba` corrects missing HC-complete, HC-F16-subset and QSA-prefill labels in the formatter shared by both benchmark clients. The retained prior exact-logit run emitted invalid `(null)` path names. UBSan reproduces index 23 outside the 23-entry table on the old formatter. Three focused CTests pass five times in normal and sanitizer builds. The numerical source and selected kernels are unchanged. Masked product build and real-model report replay remain pending. |
| Spark layer-zero attribution | Plan `58fe201577bb8cb80eb8e66bd37a17321f16cba0b07786228a35fcead89f9c53` reproduces all 50 prior boundaries and all three BF16 logit vectors. HC readout agrees bitwise. GDN branch output differs at 2,557/2,560 words. Both C2 peers agree exactly. Complete CUDA reports with the registered HC paths verify the formatter fix on original weights. Review and independent release pass. |
| Spark bank attribution | The diagnostic preserves C1 byte-for-byte, restores its third output ID 248045 in both C2 peers and drops the layer-zero GDN mismatch from 2,557 to 2 BF16 words. Aggregate logit relative L2 remains 0.05672. All 19 artifacts and independent release pass. Plan `7b40ece5d8bc81939c8817542432e5493a2bd2c95a478a550ceeb74e8afb3373`. |
| Spark transactional cohort candidate | `feature/g01-spark-serving@8173907ff` binds source and alternate GDN banks to each request's State and publishes the frontier after the GPU commit event. Sixteen normal and sixteen ASan/UBSan tests pass three times each. The independent CUDA build and original Q2 C1/C2 trials pass. All nine streams of 32 IDs match the native reference. Every C2 run records 31 two-row decode batches and two single calls. |
| Spark QSA active width | C4 R1 fails in a QSA capacity-loan preflight when the active cohort is narrower than its allocation. `2f51b7ab4` lends and uploads the exact active extent. The oversized-allocation and undersized refusal fixtures and four related tests pass three times in normal and sanitizer builds. The masked build and release pass. Product bench SHA256 `3ade35b3ae872aba5a364ec42af21931b598c113203500a968677c6e10d8827a`. |
| Spark C1–C8 replay | Original Q2 PP2048/chunk2048/TG32 on `2f51b7ab4`. Three samples per width, all 45 streams exactly match the native reference and release verifies all 28 collected files. C1 is 2303.93 PP and 28.986 TG. The separate held-loan probe exits 1 before borrowing payload because the fixed throughput prompt begins with a stop token under natural EOS. A sealed SP16 prompt with 512 natural outputs is available for the repeat. |
| Spark long scope and cancellation | Historical six-frontier replay on the same weights and physical prompts preserves all 768 IDs with chunk2048 and TG128. At 131,072 tokens PP/TG are 1764.10/26.65; at 262,015 they are 1367.81/25.85. One sample per frontier. The separate natural-stop C2 probe borrows one output, runs seven cohort batches, lets the peer complete 32 tokens, and retires the held request at eight tokens. Both independent releases pass. [Bound data](validation/g01-spark-qualification-2026-12-10.json). |
| Spark staggered HTTP | Original Q2 AR on `2f51b7ab4` fails during the first full short-position collective under the HTTP server. `97af9ce2d` corrects the dense score storage aliases. `8b62dd334` separately fixes retirement on a terminal provider error. The two failures reproduce in focused CPU tests and both fixes pass repeat normal and ASan/UBSan checks. The corrected diagnostic server build passes with SHA256 `2aefeae6bf271f049301e9973c4e86e7bd5239d78badb353801845c3396b4d19`. [Evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-staggered-http-decode-membership). |
| Spark corrected HTTP replay | `97af9ce2d` completes all 12 original Q2 AR requests, exact directed output IDs, the C1 → C2 → C1 → C2 → C1 membership sequence, two separate four-chunk cold prefills with zero decode starts, 46 full C8 batches and HTTP 429 for the ninth slot. Review, 670 lossless trace events, 24 file hashes and release pass. The current branch tip `8b62dd334` adds terminal-error retirement with focused host verification. |
| Spark uninstrumented build | `8b62dd334` builds with GPUs masked and verifies all selected preset options, both client identities and two release scans. Bench SHA256 `4ed311e118f96ae2c20cefd0303e285e5982d2f2a842ca2f32a830b0ddba2237`. Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp16-integrated-build-20261210-r1/`. |
| Spark integrated SP16 quality | Four original Q2 C1 AR prompts with 2,048 physical IDs and natural stops. The uninstrumented candidate matches the original native receipt for all 1,513 generated IDs and four finish conditions. The same two truncated answers and incomplete rewrite are preserved. All 28 hashes and independent release pass. [Quality review](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-sp12-and-retained-sp16-inputs). |
| Spark fixed2048 ABBA | Same original Q2, C1 AR, PP2048/chunk2048/TG32. Native `7382bac21` vs integrated `8b62dd334` measures 2397.39 → 2292.13 PP (−4.39%) and 29.291 → 28.539 TG (−2.57%). All four output-ID streams are exact. The frozen review exits 1 on the missing candidate dispatch event. Offline timing review, 23 hashes and independent release pass. [Matched replay](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-uninstrumented-fixed2048-replay). |
| Spark fixed2048 device attribution | The matched native and integrated device traces preserve all 32 IDs. The two QSA Q8 leaves add 19.99 ms to the prefill kernel time. The F32 router and joined GDN add 19.78 ms across 31 decode forwards. [Device trace](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-fixed2048-matched-cuda-attribution). |
| Spark paired QSA result | Same-source original-Q2 ABBA improves PP 2310.42 → 2344.10 (+1.46%), with all four output streams exact and TG within the 1% loss limit. Both full-array oracles and three guarded fault states pass. A separate trace confirms 12 launches of each expected leaf. The frozen symbol parser exits 1 after successful inference, and offline review of the two hash-verified traces passes. [Paired QSA evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-paired-exact-qsa-prefill). |
| Spark continuation and promotion | 8K/16K/32K original-Q2 ABBA improves incremental PP by 2.55%, 2.30% and 2.45%, with at most 0.05% median TG loss and all 1,536 IDs exact. Independent release verifies 26 hashes. `1bc584084` enables both QSA kernels in the release preset. |
| Spark exact GDN/PLE weight views | The historical native reference rejects inexact BF16 transforms at the weight owner. The integrated `8b62dd334` used the rounded converter. `0e02a42e2` restores the exact gate. Four focused normal and sanitizer checks pass three times each. [Scope and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-gdn-and-ple-weight-views). |
| Spark rebuilt preset quality | `feature/g01-spark-serving@1bc584084` builds masked. `synapse-lie-bench` SHA256 `78aaaf8cadf14d3acb353abd3c3d2fd0c0915b431a48f035385981e4f09600c9`. All four real original-Q2 SP16 prompts match the native 1,513 IDs and four finish conditions. All 28 hashes and independent retirement pass. The new binary is qualified for this natural-stop scope. The reported throughput comes from the earlier paired ABBA. |
| Spark exact F32 decode integration | `e9f17acad` binds the certified compact view to the C17 weight owner and single-row native router and joined GDN calls. Seven focused CTests pass three times with and without ASan/UBSan. The masked OFF/ON build passes on `7876501c2`. The first GPU oracle passes all 48 frames and 108 rejecting controls, then its runner stops at a JSONL parser error before model loading. Both preceding windows release independently. [Source scope and tests](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-decode-integration). |
| Spark exact F32 measured result | Original Q2 fixed2048 C1 AR TG32, same-source OFF/ON. TG 28.534 → 29.046 (+1.80%) and PP 2343.16 → 2331.89 (−0.48%). Both orders meet frozen bounds and all 128 IDs agree. The unprofiled arms complete before the profiler interruption. The independent single-model follow-up trace executes 1,488 router and 1,116 joined GDN projections. Local oracle and raw trace hash checks pass. The release preset remains off for this diagnostic. |
| Spark exact F32 retained quality | The measured ON binary matches all 1,513 output IDs and four finish reasons of the native Q2 reference. Two responses reach the token cap and the same memo rewrite remains incomplete. The local review verifies 28 hashes. The independent release passes with registry SHA256 `07eec47d9994ece238c778dc7440ff2bcf5e080a722fbb5deca0ec3ad0b0b8d4`. [Quality scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-decode-integration). |
| Spark exact F32 constrained memory | Original Q2 fixed2048 C1. At a 1,494 MiB host cap, the raw route replaces the 143,523,840-byte sidecar, all 32 IDs stay exact and both arms dispatch 72 prepared GDN prefill calls. The 54,429 MiB device-cap metadata plan also retains GDN and drops the sidecar. Actual forward under that device cap was outside the test. Independent release passes with registry SHA256 `5f355e2e2773f2eccfd3e42a83dc6dc789485e5c2d0c24ae2095a23194cdcac3`. [Pressure scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-decode-integration). |
| Spark workspace boundary | A trace observes the 725,614,592-byte prefill allocation. At 55,114 MiB the raw F32 run succeeds and the compact run returns a forward resource error. At 55,202 MiB the compact run succeeds. The two successful runs match all reference IDs and retain 72 prepared GDN calls each. Both windows pass release. Latest registry SHA256 `5caf8d3b4598fa232ae1868ad62da7f8405726fdcc85b85b34f301652dfe26d6`. The preset remains off pending workspace-aware admission. [Evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-decode-integration). |
| Spark residual prefill attribution | Native → current diagnostic spans 807.20 → 832.56 ms on the same original Q2 input and 32 output IDs. The 96 F16 HC injection calls change from 22.27 ms on the native leaf to 27.61 ms on the current scalar route. The two traces are single observations of different binaries. Restore the native leaf before a paired fixed2048 comparison. [Evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-decode-integration). |
| Spark restored HC injection | `feature/g01-spark-serving@2377ba06e` restores the native F16 leaf for M2048 prefill. Four normal and sanitizer host contracts pass three times. Same-source Q2 C1 AR ABBA measures 2334.54 → 2352.78 PP (+0.78%) and 28.476 → 28.457 TG. All 128 IDs match and 96 selected calls execute only during prefill. The independent CUDA oracle matches 9,768 words across 18 frames. [Source and paired data](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-f16-hc-injection-prefill). |
| Spark HC release selection | The measured ON executable matches 1,513 native Q2 output IDs and four finish reasons. The retained task limitations persist. The release preset enables the measured prefill shape. Both GPU windows release independently. Latest registry SHA256 `9de34ed9a188cde13bb49186ff3227b4764fbe4ba78eae51d67c6097f7c7de4c`. |
| Spark parallel HC prefill | `41bb5d70b` restores the grouped and single-branch write/normalization paths. On original Q2 C1 AR at fixed PP2048/TG32, same-source PP improves 2356.55 → 2375.68 (+0.81%), with TG 28.470 → 28.495. All 128 IDs, 92 exact GPU oracle cases, 1,513 quality IDs and four finish reasons match. The separate trace confirms 46 grouped and 48 single-branch calls during prefill. `f4b10a599` selects the measured configuration in the release preset. Independent release passed with registry `6387a1e0bc215a2301a7e28b1da8db8d67939d56b243d277bca1b471973df647` before the native comparison. [Scope and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-parallel-hc-write-and-normalization). |
| Spark fixed-2K native replay | Original Antirez Q2 C1 AR, ABBA then BAAB, four samples per arm. Native `7382bac21` → integrated `41bb5d70b` at 2398.05 → 2372.27 PP (−1.07%) and 29.144 → 28.482 TG (−2.27%). PP ranges overlap and TG is lower in all four pairs. All eight 32-ID streams match. The unprofiled comparison and independent release pass with 41 hashes and registry `d928b4a3ba34ab878f864e7aab66f3e41c469b5aff074db221d3cb66e45db0bb`. [Protocol and ranges](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-retained-native-versus-integrated-at-fixed-2k). |
| Spark workspace correction | `feature/g01-spark-serving@d87b05bce` lets the actual serial or cohort layout reclaim the certified F32 cache under pressure. The runtime clears its owned captures, retires the cache, releases free pool segments and uses original F32 for later forwards. Eight focused host CTests pass three times in normal and sanitizer modes. The first LeakSanitizer attempt cannot run under the sandbox tracer. A retry with leak detection enabled passes. CUDA build r1 stops before source extraction after a full-tree archive was caught. Its independent release passes with exit 125 and registry `4309169b23468fdc97f64debddae4562c02370a9fc684e4b955f8d2ae2128605`. Reduced 45 MB build r2 succeeds and independently releases. Plan `8861a1930c63e10f888f5f6492b49016d04b1a8736c9332a70dab9a344ee1870`, release registry `44b2582ba7001161243e6e3a34a1cbf679dad2f8e60e97e377691f50a90996f3`. |
| Spark workspace correction replay | Four trials of original Q2 fixed2048 C1 AR TG32 preserve all output IDs. At 55,114 MiB the raw control, a runtime which retires the admitted 143,523,840-byte cache, and its replacement use 336 raw projection enqueues each. At 55,202 MiB the cache remains and 336 compact enqueues are counted. The 72 prepared GDN prefill enqueues remain in each case. Independent release and 21 artifact hashes pass. Plan `49700188db086edb6631dd8e952aefbf7b92f6f42e7afe10d7329bda7dbe78b8`, registry `f225059753d3f78c7c92836effcc6a17872bf1699594f5be4a2f84ed29c81d50`. [Scope and limits](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-workspace-reclaim). |
| Spark workspace correction qualification | Same-source original-Q2 fixed2048 C1 AR TG32 ABBA passes the frozen timing bounds. PP 2353.46 → 2369.44 and TG 28.390 → 29.041 (+2.29%). All 128 timed IDs plus 1,513 retained quality IDs and four finish reasons match. All 47 collected hashes and independent release pass. Plan `7752f5c9930e207bc924b9d9b82d668c01bb2f2f8eda105bf8835b4d5df05b03`, registry `dbed5a27fb5be233309fd34e9b070aa94cee56267614ca2878b9f9c62c18c38f`. `1908d8a84` selects the measured option in the Spark release preset, guards original Q2 C1 and preserves the raw path on optional allocation refusal. The new refusal case passes three times in normal and sanitizer modes. [Range, quality and scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-exact-f32-workspace-reclaim). |
| Spark rebuilt preset native replay | `1908d8a84` builds masked without overriding the preset selection. Native `7382bac21` → guarded preset gives 2386.49 → 2374.31 PP (−0.51%) and 29.213 → 28.940 TG (−0.93%). Original Antirez Q2 C1 AR at fixed PP2048/TG32, four samples per arm. PP ranges overlap and retain an unusually slow native arm. TG is lower in all four pairs. All eight output streams match. Independent release and 41 hashes verify. Plan `d59b8632c493e279b456af8ff68dfb83c857f2a170f590dc5212547b60a72104`, release registry `e29c1509a1ef046c88e7d7b2679c2e594afd6aed3d0e5da451f88060b538b141`. [Protocol and ranges](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-guarded-release-preset-versus-native-at-fixed-2k). |
| Spark shared Q8 prefill attribution | The unmodified guarded preset `1908d8a84` runs one original-Q2 PP2048/chunk2048/TG32 trace. The offline review verifies both SQLite hashes, all physical inputs and all 32 output IDs. Native gate/up and SwiGLU take 13.486 ms including the two same-stream copies per layer, versus 17.368 ms for the selected preset. The independent shared-down cell is 6.742 versus 10.342 ms. Plan `86a705575467502399124d922315ed35d2bb8f8cf9151547c2cf1aae7210b3d2`, release registry `32efdfea45ba31e1a95dff229899c4b764d8c8d092a0e12785a19e99d239c00d`. Nine strong-collection hashes pass and two release scans are empty. [Bound attribution](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-shared-q8-prefill-with-device-copy-accounting). |
| Spark direct-loan Q8 leaf | `feature/g01-spark-serving@8784858ae` builds with GPUs masked. One synthetic direct/staged CUDA comparison passes for 3,276,800 packed words, 2,621,440 logits and 1,310,720 activations. It verifies CUDA graph replay, the sticky output guard and nine rejecting inputs. The trace sees the same historical GEMM launch in both paths and only the staged control's two device copies. Eight strong hashes and two empty retirement scans pass. No model job remains on the development Spark. [Scope and identities](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-joined-q8-direct-loan-oracle). |
| Spark joined Q8 runtime and pressure | `feature/g01-spark-serving@ce604b52d` binds the candidate in a paired ON/OFF build with GPUs masked. The C17 runtime refunds the optional 300 MiB operand cache under mandatory workspace pressure. At 55,114 MiB Q2 runs with 48 transient enqueues on both the original and replacement runtimes. At 55,650 MiB it uses 48 resident enqueues. All four fixed2048 C1 AR TG32 streams are exact and use 72 prepared GDN calls each. Six normal and six ASan/UBSan tests run three times. Fifteen stage hashes, 20 collected hashes and independent retirement pass. [Plans and results](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-joined-q8-runtime-and-memory-pressure). |
| Spark joined Q8 unprofiled comparison | Same-source public bench with original Q2 fixed2048, chunk2048, C1 AR TG32. ABBA and BAAB measure median PP 2377.95 → 2398.07 (+0.85%) and TG 28.999 → 29.012 (+0.04%). One −0.05% PP pair falls outside the frozen all-pairs requirement. The compiled candidate remains opt-in. All 256 IDs match and 41 collected hashes pass. [Timing protocol and range](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-joined-q8-repeated-public-bench). |
| Spark joined Q8 device dispatch | Original Q2 in the public bench shows 48 joined GEMMs and 48 SwiGLU kernels in prefill. All 48 preparations precede the prompt embedding and no pair-sized device copy appears during prefill. The joined operation takes 11.500 ms versus 17.368 ms in the separate trace. Shared down still takes 11.008 ms and retains its separate kernel. Nine sealed hashes, local SQLite replay, 32 IDs and independent release pass. [Trace and scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-joined-q8-repeated-public-bench). |
| Spark packed Q8 shared down | `feature/g01-spark-serving@dd0a76796` adds an opt-in fixed M2048/N2560/K640 leaf using the original packed Q8 view and BF16 loan. Four host CTests pass three times in normal and sanitizer modes. The CUDA oracle matches all 5,242,880 BF16 entries, including the guard and replay cases. A separate public trace matches 32 original Q2 IDs, verifies 12 hashes and records 48 packed down kernels at 6.947 ms. The previous joined-pair trace recorded 11.008 ms for the general projection. The oracle and trace release independently. [Build, oracle and trace](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-packed-q8-shared-down-at-fixed-2k). |
| Spark packed shared-down timing | Same-source original-Q2 fixed-2K ABBA and BAAB with joined gate/up in both arms. PP median 2400.26 → 2404.29 (+0.17%), TG 29.018 → 28.963 (−0.19%), all 256 output IDs match. Both order medians and all pair bounds pass. The first control is unusually slow (2236.20 PP), so preserve all samples. All 41 hashes and external release verify. The release preset remains off for this leaf. [Rates and limits](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-packed-q8-shared-down-at-fixed-2k). |
| Spark combined Q8 quality | Four original Q2 prompts at 2048 physical tokens repeat the native quality receipts. All 1,513 output IDs and four finish reasons match. The two responses that hit the generation cap and the incomplete memo rewrite are retained. The initial checker looked at the previous scope label and exited before admission. The corrected probe, all four model commands, 28 hashes and independent release pass. [Cases and lineage](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-packed-q8-shared-down-at-fixed-2k). |
| Spark combined Q8 versus native | `7382bac21` → `dd0a76796` on identical original-Q2 PP2048/chunk2048/C1 AR TG32, 4K allocation and cache off. Four samples per arm yield PP 2410.07 → 2409.57 (−0.02%) and TG 29.153 → 28.968 (−0.63%). Both frozen bounds pass. TG is lower in all four pairings. All 256 IDs match, all 41 hashes verify, and two independent release scans are empty. The result qualifies only this fixed-2K case. [Matched rates and sample spread](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-q8-versus-native-at-fixed-2k). |
| Spark combined Q8 through 256K | Same original Q2 raw corpus, 262,144 allocated positions, native RoPE, chunk2048 C1 AR TG128 and one walk per arm. At 128K, PP 1957.54 → 1828.17 (−6.61%). At 262,015 positions, PP 1761.52 → 1411.63 (−19.86%) and TG 26.23 → 26.02. All 768 IDs and all six prefill-logit hashes match. The replay delay is separately 63.24 → 66.25 s at the last frontier. Both commands, 18 hashes and independent release pass. [Matched frontier results and limits](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-q8-versus-native-through-256k). |
| Spark deep QSA attribution | The actual AArch64 call sites show the retained native refinement branch and the candidate's generic scorer and selector. The native branch is compiled for aligned 256-row tiles at 131,328–262,144 positions. It calls the tile32x128 carrier, retained vector4 compaction and rescore. The losing range overlaps this envelope. The call sites establish eligibility. Measure operator cost and verify state arena bindings to establish the contribution. Evidence `worktrees/g01-spark-serving/evidence/g01-spark-native-combined-q8-walk256k-20261211-r1/attention-call-sites.stdout` and `native-refine-regime.stdout` in the same scope. |
| Spark deep QSA restoration | `feature/g01-spark-serving@94775a8d1` restores seven byte-identical native CUDA source files behind `LIE_SPARK_QSA_REFINE_PREFILL`, default OFF. The C17 planner binds one extra score-tail loan for admitted Q2 C1 KV8, aligned full tiles from 131,328 positions. Five CPU contracts pass three runs each in normal and sanitizer modes. Evidence `worktrees/g01-spark-serving/evidence/g01-spark-deep-qsa-refine-host-20261211-r1/`. Masked R1 fails at link on the missing scalar packed fallback and retires cleanly. The follow-up commit links the unchanged fallback. Masked R2 passes and independently releases. Both arms build from `94775a8d1` with QSA refinement as the only switch and both shared Q8 features enabled. The source and binaries are verified in `evidence/g01-spark-deep-qsa-refine-build-20261211-r2/` in that worktree. |
| Spark deep QSA ABBA | Same-source `94775a8d1` with QSA OFF/ON reaches median PP 1,409.14 → 1,757.29 at 262,015 physical tokens, with +24.65% and +24.77% in the two pairs. All 1,536 paired IDs and 12 prefill-logit hashes are exact. All 26 hashes and both release scans verify. The 128K PP gap remains 6.54% versus the earlier native observation. [Rates and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-deep-qsa-refinement-through-256k). |
| Spark deep QSA original device witness | Same original Q2 reaches 262,015 physical positions from empty. All 128 output IDs and the prefill-logit hash agree with the matched campaign. Each refinement kernel launches 6,132 times during prefill. The sealed reviewer counted only timed decode embeddings and exited 1. Replay of the hash-verified SQLite and independent release pass. [Dispatch scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-deep-qsa-refinement-through-256k). |
| Spark QSA 128K attribution lead | Disassembly of the hashed historical benchmark confirms refinement starts at 131,328 positions. The binary also links the native full-warp width policy and register selector for the earlier depth range. Those paths require a matched 128K trace before assigning the remaining 6.54% PP gap. [Historical dispatch paths](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-deep-qsa-refinement-through-256k). |
| Spark 128K device comparison | Plan `d08f0aa172c3f9ab1b7b2b999466cd88a7edc9d357062792682c35ccc795af80` verifies 512 output IDs, four prefill-logit hashes, four raw profile files, all 19 stage hashes and independent release. The QSA scorer grows from 4.152 to 6.133 s and the selector from 1.021 to 1.502 s. This accounts for 2.461 s of the 2.675 s difference in the profiled append window. [Device attribution](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-128k-device-attribution). |
| Spark release preset QSA qualified | Build `1a59965f119bb2c58b396e06d96d50d2ca2738668a4ee65bcd5e2101c9891177` verifies the masked clients at `0d9fdf585`. The six-frontier Q2 C1 AR ABBA passes all frozen criteria, exact native outputs and logits, 26 hashes and external release. At 262,015 positions PP rises from 1,393.65 to 1,738.34 tok/s in the matched preset. `ccad66c5c` enables refinement in the Spark release preset within the qualified runtime guards. [Measurements and limits](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-release-preset-qsa-comparison). |
| Spark original Q4 C1 guard | Both same-source builds load and execute original Q4 at physical PP2048, chunk2048 and TG32. They agree on all 32 IDs. PP is 141.40 / 142.35 tok/s with one sample per build and ungrouped routed prefill. Independent review, 18 hashes and release pass. [Guard and limits](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-c1-device-guard). |
| Spark original Q4 device attribution | The same Q4 input, candidate and 32 generated IDs give 9,605.62 ms for routed Q4_K gate/up and 4,010.96 ms for routed MXFP4 down, together 95.27% of the kernel total. Shared Q8 projections use 78.93 ms. The R1 keeper abort with missing descendant tracking and first incomplete release scan remain recorded. R2 exits 0 and passes all 11 hashes and independent release. [Profiling scope](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-original-q4-c1-device-guard). |
| Halo late-eighth and all-cold cohorts | Both original Q2 AR and MTP cases pass with eight decode rows, FIFO ownership and HTTP 429 for the ninth request. The first AR traces lose 59 and 61 events. The repeated AR cases with an isolated lossless witness record 262 and 302 events, preserve all 1,536 IDs and pass 103 artifact hashes and independent release. [Trace and replay](validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-seven-decoders-and-eight-cold-prompts). |
| Halo original 8K C8 release comparison | The historical frontend relinked against `fb3c37da5` matches the integrated HIP image. Both Q2 and Q4 four-run campaigns reproduce all 64 release streams with physical 8K per user, chunk2048 and TG128. All 37 hashes per plan and independent releases verify. Q2 aggregate TG is within 0.24% of release. Q4 AR TG is −2.87% with one low sample, and Q4 MTP PP is −0.80%. [Results and bounds](validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-original-8k-c8-release-protocol). |
| Spark deep QSA CUDA oracle | `6de05533d` passes exact ID/status, odd-pitch fallback, fault, recovery and graph replay checks on fixed BF16 operands. The initial Nsight range-end shutdown exits 143. The corrected four captures pass and release. Local SQLite replay sees generic 7.800 ms and refined 3.321 ms at 261,888. These are isolated stage sums. Original-model dispatch capture remains pending. |
| Spark Q4 boundary | The archived native build qualifies the original Q2 trunk. The December Q4 integration has a separate original Q4_K/MXFP4 dispatch. Four focused host tests pass three times under normal and sanitizer modes on the combined branch. A same-source physical-2048 Q4 GPU guard is prepared, with Q2-only and lossy FP8 paths excluded. No original Q4 GPU evidence has been produced for this step. Evidence `worktrees/g01-spark-serving/evidence/g01-spark-original-q4-guard-host-20261211-r1/`. |
| SP12 precision policy | The current shared C17 policy inherits `b4e6d6e84`. It defaults to zero FP8 staging budget and rejects lossy Q8-to-FP8 derived weights. The existing policy fixture passes three repeats in normal and sanitizer modes. Keep the old mixed-precision samples and SP12 partial status. Recover original-weight throughput with the native path and qualify formats separately. Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp12-precision-policy-host-20261211-r1/`. |
| Spark QSA native scorer and selector | `1c6e4702c` restores independently gated native leaves. Fixed operands pass 40 exact CUDA graph replays. The timing R1 exits before inference on a missing timer import and releases. Matched R2 reaches 1,813.72 → 1,933.28 PP at 128K, with exact archived IDs and logits, and releases. The separate trace records 3,072 native scorer and 3,072 native selector calls. `feature/g01-spark-serving@604e2a104` in `worktrees/g01-spark-serving` selects exactly the measured combination in its release preset. [Scope and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-128k-device-attribution). |
| Spark deep-QSA task quality | R1 stops before inference at the `libllhttp.so` load and releases. R2 uses the same `0d9fdf585` server builds and fixtures with the verified archived library. Both arms pass all three tasks at 243,062–243,402 physical input tokens. All 103 generated IDs and finish reasons match. The local review and two independent release scans pass. [Scope and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-128k-device-attribution). |
| Spark native 128K task quality | Same-source `1c6e4702c` servers vary only the two native leaf options. Both arms pass all three tasks at 113,745–114,085 physical tokens, with identical 119 generated IDs and finish reasons. Local regrading, 17 stage hashes and independent release pass. Plan `7d4e6445a4cb27409b78572779dec8d2c8e77323721badf5257f379fe9536a9c`. [Scope and evidence](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-matched-128k-device-attribution). |
| Spark combined preset through 256K | Native versus the combined preset ABBA passes the PP/TG bounds. At the final frontier PP 1,766.03 → 1,738.12, TG 26.06 → 26.10. All 3,072 generated IDs and 24 hashes match the archive. All 26 stage hashes, offline review and independent release pass. Whole-walk median 292.77 → 305.63 s. Snapshot capture accounts for 10.90 s of the additional time. [Phase rates and checkpoint gap](validation/G01-RETAINED-BASELINES-2026-12-10.md#spark-combined-preset-versus-native-through-256k). |
| Spark checkpoint capture transport | `feature/g01-spark-serving@063b005dd` restores page preparation and CUDA batch copy as opt-in diagnostics on the current byte layout. Five focused CTests pass in normal and sanitizer modes. The matched original-Q2 64K comparison reduces capture median from 11.521 s to 0.203 s with page preparation alone. Whole command time falls from 92.200 s to 81.305 s. All 4,096 output IDs and 32 prefill-logit hashes match the archive. All eight commands, 41 artifact hashes, offline review and independent release pass. Plan `843ac923e09ef4f334e49f4b77cb106bb0ddfa075be7ef5b089e2e1a7aa37e60`. The automatic selector and integrated 256K repeat remain open. |
| Spark automatic checkpoint capture | `feature/g01-spark-serving@77ab92b56` selects page preparation for the measured original-Q2 C1 payload and shape envelope. Six focused tests and the masked CUDA build pass. Candidate bench SHA256 `634097e3591bbf5b1eec9e433ec0e3adfac3a8a4e6809c8e195e06d6d351a02b`. The `.158` keeper admitted plan `0f9b99600ea40c04b624541111012ba0a7e2cfe826d164b5e5acb80b743c2352` for the six-frontier ABBA without capture overrides. |
| Halo short MTP device gap | In the same window, retained and integrated original Q2/Q4 runs use the exact physical 2K prompt. Separate GPU traces reproduce +129.92 ms Q2 and +129.02 ms Q4 in the prefill device interval. The replaced attention leaf contributes +122.17 and +120.06 ms. Both builds repeat their own streams. The historical precision path remains outside the F32 correctness contract. All 98 hashes and release scans pass. [Paired scope and variation](validation/G01-RETAINED-BASELINES-2026-12-10.md#same-window-short-mtp-attribution-against-the-retained-binary). |
| Halo complete-tile F32 | The standalone oracle matches 37,748,736 words across three patterns. The original Q2/Q4, same-binary PP pairs improve +0.04%/+0.24% and +0.25%/+0.34%. All IDs and speculation counts match. Trace attention improves by 3.40 ms and 3.10 ms. `feature/g01-halo-serving@57132a7b4` confirms automatic selection only for first-chunk MTP with capacity 4,096 and the expected first ID. The AR and YaRN2 long-allocation controls have zero candidate launches. [Evidence and remaining gap](validation/G01-RETAINED-BASELINES-2026-12-10.md#same-window-short-mtp-attribution-against-the-retained-binary). |
| Halo same-order F32 score reduction | The gfx1151 synthetic DPP oracle matches all 37,748,736 finite words against the full-tile default. The ISA exchanges 30 static `ds_bpermute_b32` instructions for six cross-row and 24 row-XOR operations. Both kernels use 94 VGPR, 11,456 LDS bytes and no private segment. These are static counts. Plan `694a47ed75b0273166519ea0c3a8163562b7ddde0eb7c292537807dd2b280cf3` and `.157` release `ceb2ca87ec07171cf2b3dad2e6fdf6bbc8b069941d6bc43017e49fcafe74f284` pass. The product-path comparison is pending. |
| Halo Q4 C8 order-balanced follow-up | Plan `58153ba128d389f7c331a8e8fabd7706d582d15b7ec64bb84a7f572d34fabafd` compares the pinned release and integrated binaries in one Halo window. All eight commands, 64 archived output streams and 66 artifact hashes pass. AR aggregate TG 73.02 → 72.99, MTP PP 1,190.67 → 1,190.31. The prior declines fail to reproduce. Both scans are empty after release `3e9761033cbd3372c65784a3c9e2c58c8a357d0f9989b5633b9008b40600b7f5`. [Confirmed comparison](validation/G01-RETAINED-BASELINES-2026-12-10.md#same-window-q4-c8-confirmation). |
| Fleet and optional G01 delegation | On idle Halo, R4 uses a temporary loopback LIE server and original Q2 to review the matched Spark summary. Its three assertions pass independently. The scope closes and Halo returns to the Q4 benchmark. The reference Spark has working noninteractive sudo but no identified existing LIE endpoint. The development Spark remains assigned to G01 testing. [Task and readiness receipts](validation/G01-RETAINED-BASELINES-2026-12-10.md#optional-delegation-during-g01). |
| First action on restart | Inspect the live Spark keeper for `g01-spark-checkpoint-auto-native-walk256k-20261211-r1` before any new admission. After retirement, collect with `python3 evidence/g01-spark-checkpoint-auto-native-walk256k-20261211-r1/verify-remote.py evidence/g01-spark-checkpoint-auto-native-walk256k-20261211-r1` and replay its `offline-review.py` from `worktrees/g01-spark-serving`. In the Halo serving worktree check the masked build and model plan under `evidence/g01-halo-dense-dpp-*`. Point's current neighbor state is still `FAILED`. Keep SP12 and SP16–SP18 open. Review [COORDINATION.md](../COORDINATION.md). |

To resume after compaction, read applicable instructions, this section and the
active contract. Record real branch, HEAD, diff, tests, process identity,
reservations and completed effects before deciding whether to reuse or repeat
work. Update the table after each significant result and before handoff.
A paused goal uses `/goal resume` once the blocker clears. A new thread uses
the command for the same incomplete milestone. Independent review checks
actual dispatch, raw receipts, mismatched workloads, omitted negatives and
pending effects against its contract. A real blocker requires the minimum
missing information or resource and the exact recovery action. It never
supplies acceptance evidence.

## Canonical mapping and sequence

| Goal | Priority | Original ECO | Specialist ownership and additions |
| --- | --- | ---: | --- |
| [G01](ECO-MILESTONES.md#g01--p0--performance-recovery-scheduler-and-documentation) | P0 | 7 | [Spark SP01–SP18](../DGX-SPARK.md), [Strix benchmark archive](../benchmarks/models/qwen3.8-flash-next/README.md), [reactive inference](../INFERENCE-REACTIVE.md). Adds exclusive cold scheduling and Point qualification children. |
| [G02](ECO-MILESTONES.md#g02--p1--codex-as-a-local-primary-agent) | P1 | 3 | [HTTP](../reference/HTTP.md) and [Responses](../reference/OPENAI-REACTIVE.md). Adds local Codex end-to-end integration. |
| [G03](ECO-MILESTONES.md#g03--p1--primary-agents-delegations-and-exclusive-benchmarks) | P1 | 0 | POOL-A through POOL-F. [Discovery](../reference/agent/DISCOVERY.md), [coordination](../COORDINATION.md) and LA14/LA16 where they apply. |
| [G04](ECO-MILESTONES.md#g04--p1--batching-exact-reuse-and-observability) | P1 | 5 | [Reactive inference](../INFERENCE-REACTIVE.md), [state](../reference/STATE.md) and [metrics](../reference/METRICS.md). |
| [G05](ECO-MILESTONES.md#g05--p1--original-memory-restart-and-compaction) | P1 | 7 | [Agent plan](SYNAPSE-LIE-AGENT-PLAN.md#fasi-di-implementazione), LA15 for checkpoint/branch work within LA14–LA16, [context](../reference/agent/CONTEXT.md) and [durable agent state](../reference/agent/STATE.md). |
| [G06](ECO-MILESTONES.md#g06--p1--qwen4-reference) | P1 | 1 | [Backend plan](../BACKEND.md) and [model build/usage](../guides/USAGE.md). |
| [G07](ECO-MILESTONES.md#g07--p2--qwen4-q2-and-reproducible-manifests) | P2 | 2 | [Model conversion records](../../data/model-recipes/README.md). G06 establishes the reference. |
| [G08](ECO-MILESTONES.md#g08--p2--summaries-retrieval-and-continuity) | P2 | 5 | [Context](../reference/agent/CONTEXT.md), [journal](../reference/agent/EVENTS.md) and [Responses](../reference/OPENAI-REACTIVE.md). Extends G05. |
| [G09](ECO-MILESTONES.md#g09--p2--amd-npu-helper-services) | P2 | 6 | [Backend plan](../BACKEND.md), [resource ABI](../reference/ABI.md) and [coordination](../COORDINATION.md). |
| [G10](ECO-MILESTONES.md#g10--p2--layered-cache-and-concurrent-workload) | P2 | 8 | [Cache policy](../CACHE-POLICY.md), [state](../reference/STATE.md) and [metrics](../reference/METRICS.md). Builds on G04/G05. |
| [G11](ECO-MILESTONES.md#g11--p2--model-lifecycle-provenance-and-loom-kernel) | P2 | 3 | [Backend lifecycle](../BACKEND.md), [ABI](../reference/ABI.md) and [weights](../WEIGHTS.md). |
| [G12](ECO-MILESTONES.md#g12--p3--advanced-state-and-cooperative-prefill-research) | P3 | 3 | [State](../reference/STATE.md), [cache](../CACHE-STORAGE.md) and qualifying component dependencies from G04/G05/G09/G10. |
| [G13](ECO-MILESTONES.md#g13--p3--optional-modelmediaruntime-capabilities) | P3 | 7 | [Vision](VISION.md), [steering](STEERING.md), LA16 where applicable and model lifecycle prerequisites. |
| [G14](ECO-MILESTONES.md#g14--p3--two-spark-inference-distribution) | P3 | 3 | [Spark plan](../DGX-SPARK.md) and [coordination](../COORDINATION.md). Distinct from G03 job routing. |
| **Total** | | **60** | 7 P0, 16 P1, 24 P2, 13 P3. |

The later additions are `ECO-SCHED-02-P0` (parent `ECO-SCHED-02`, G01.C),
`ECO-P0-03-POINT` (parent `ECO-P0-03`, G01.D), `CODEX-LOCAL` (G02,
ECO-API-01/02/03), POOL-A through POOL-F (G03) and the Git Flow decision
below. They leave the source count unchanged. SP01–SP18 retain their
existing checklist, evidence and constraints. LA14 is mDNS watch/discovery,
LA15 checkpoint/journal branches, and LA16 later ecosystem extensions.
Their existing status and dependency rules remain in the agent plan.

## Common decisions and operating limits

- Recover already measured paths before new capability work. An explicitly
  scoped P0 scheduler child and demonstrated recovery dependencies may
  proceed within G01. A new-model result does not qualify an older path.
- Keep C17 ownership of core, libuv network, demand/backpressure, resources,
  cache and observability. Retain HIP/C++ and CUDA at their numerical
  boundaries. GPU forward remains authoritative. Source presence, build,
  selected dispatch, numerical correctness, task quality and real-model
  throughput each need appropriate evidence.
- Evaluate donors by component. Verify revision, applicable license,
  notices and local changes before adopting code. Distinguish the adapter's
  actual Gufo pin from upstream and forks. Documentation-only references
  support behavior research. Preserve other agents' work and read-only
  model/source inputs. Keep product docs independent per workspace policy.
- Record commands, exit codes, hardware/build/model identity, raw data,
  variability, failed attempts, effect state and independent validation
  where risk warrants. Use focused fixtures or BDD for critical transitions.
  Use CTest and sanitizers for lifecycle/parser/metrics changes. Use separate
  controls for timing, quality, diagnostics and resource teardown.
- Work a single active milestone to its verified exit or a concrete
  blocker. Finish independent work when a dependency is missing. Do not
  repeat failed operations unchanged. A research milestone may conclude with
  evidenced deferral or rejection, while implementation acceptance requires
  demonstrated behavior. Report actual resource state at each handoff.

| Owner node alias | Authorized planning use | Future pool |
| --- | --- | --- |
| `spark156` | Frozen reference CUDA deployment. Read or reuse the authorized service only when applicable. | Primary/worker only while compatible with the frozen service. |
| `halo157` | Strix Halo gfx1151 Ryzen AI MAX+ 395 / Radeon 8060S / 128 GB. Coordinate HIP or future NPU admission. | Primary or worker after checking actual capacity. |
| `spark158` | CUDA development/qualification under the Spark plan. | Primary or worker. |
| Strix Point | Historical gfx1150 qualification. Confirm availability and ownership at execution time. | Outside the three-node pool. |

Discover active endpoints, models, occupancy and leases through existing
coordination channels. Private addresses and credentials belong in operator
configuration. Never infer GPU admission from an inventory entry or a quiet
device. Follow the [coordination protocol](../COORDINATION.md) for heavy model
hashes, conversion, GPU runs and remote builds, and verify teardown under that
protocol. The frozen Spark deployment remains excluded from changes without
a specific owner instruction.

## Evidence and open conflicts

| Requirement(s) | Retained evidence and scope | Open issue and next action |
| --- | --- | --- |
| ECO-P0-01/02/03/05 | November 29 and December 5 C1 walks share physical input `c52664c9…19e`, core walk geometry, 128 frontiers, PP2048/TG128, cache policy and reported YaRN2/allocation. At 2K Q2 AR is 1572.61/27.93 → 1391.54/30.31 PP/TG, an observed PP −11.51%. December's 256K Q2 AR is 1035.80/29.79. December Q2/Q4 AR/MTP match 16,384 tokens within each model, but across dates Q2 matches 53/128 frontiers and Q4 44/128. | One walk per reported mode provides no repeated 2K spread. Verify timers, runtime, dispatch and precise binary provenance. Repeat before attributing a causal regression. Keep cross-date token drift visible. [November 29](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md), [December 5](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md). |
| ECO-P0-01/02 | The 1,855.47 Q4 figure is reproduced on the November 28 binary at native RoPE, 4,096 positions, physical PP2048 and TG128 with MTP. The repeated long-allocation control reaches 1,851.87 Q4 AR PP with YaRN2. These are separate historical receipts. The later 456.01 Q4 MTP release row is also a separate result. | The integrated full-allocation Q4 MTP comparison repeats near 1,660 PP in both arms. The historical 456.01 PP outlier has unresolved causality. Retain the native 2K MTP gap and run further equivalent precision and quality checks before declaring recovery. [Baseline and bounded attribution](validation/G01-RETAINED-BASELINES-2026-12-10.md#halo-release-repeat-and-original-geometry). |
| ECO-P0-04 | Spark r7 `328d2fe3` / reference `89eb38d9` uses MLX affine4/group32, C/CUDA, SSD PLE, KV8, C1, no MTP, chunk2048 and TG256. At 8K, 64K and 128K it reports PP/TG 2597.14/32.22, 2384.32/30.65 and 2159.28/30.38. The 64K row may explain the ~2400 owner recollection. | r7 PP includes first sampling. Antirez/FP8 paths differ in format/timer. SP16–SP18 are still checked open in the baseline. Preserve accepted functional slices and verify the corresponding fixed-2K path before claiming recovery. Required binary/build provenance and live availability remain open. [Spark plan](../DGX-SPARK.md). |
| ECO-SCHED-02-P0 | Current FAIR defaults to decode-first under the reactive turn. SWEEP revisits slots and decodes at the end of the turn. The retained November 29 C2 phase trace shows no overlapping intervals and does show decode between prefill chunks. | Per-kernel exclusion falls short of full cold-prompt exclusivity. The owner's separate synthetic FAIR/SWEEP traces need in-tree reproduction. Keep old policy controls, verify real KV exemption and prove the server dispatch contract in a separate change. [Owner scheduler](../../src/core_owner_schedule.c), [previous phase proof](../PROGRESS.md#november-29--qwen-prefill-and-decode-separation-at-c2). |
| ECO-P0-03-POINT | Point HX 370/890M ROCm 10 with original Unsloth UD-Q4_K_XL, PP2048/TG128, historically 479.881 PP/10.440 TG C1 (three samples) and 32.837 aggregate TG at C8. | This is proof for that build/weights/workload. Verify live eligibility and repeat a brief same-platform gate after shared changes. [Point report](../benchmarks/models/qwen3.8-flash-next/strix-point/README.md). |
| ECO-P0-06 / ECO-API-01 / CODEX-LOCAL | Actual base HTTP docs describe C17 Chat/Responses, retained behavior and SSD-related state, and cite existing Pi evidence. Pages source has release/report updates at `92ff15b8f`. | Historical blanket absence wording cannot describe the current surface. Audit remaining docs/Pages drift and confirm deployed revision separately. No end-to-end native local Codex proof from the intake's read-only investigation. [HTTP contract](../reference/HTTP.md), [Responses evidence](../reference/OPENAI-REACTIVE.md). |
| ECO-MEM-01/03/08/09 | Existing journal, artifacts and guarded compaction persist. Exact agent count remains null in the current context contract. `feature/agent-checkpoint-frontiers@a0a60fa08c9aaa304a08241178702a8e4fa4de18` and `feature/agent-control-checkpoint-composition@56456adbd5272d7b9f38d195021ca2367ede3c4e` retain related work. | Inspect branch ancestry, receipts and accepted scopes before redoing LA15 work. Verify original-turn retrieval, real-model retention and unresolved effects separately. [Agent plan](SYNAPSE-LIE-AGENT-PLAN.md), [agent alpha](../guides/LIE-AGENT-ALPHA1.md), [context contract](../reference/agent/CONTEXT.md). |
| ECO-EXT-03 | December Strix release retains two-image Q2/Q4 AR/MTP evidence with separate Q8_0 projector. | This qualifies its listed vision cases, with wider media support and persistence still open. [Vision receipt](../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/vision.json). |

### Revision evidence and preservation

The repository is non-shallow. Read-only `git ls-remote origin` confirmed
`master` at `34b186381e27c945fa8db5e2522749593139c013`, `develop` at
`9e793a64d725394ee5763b03dd1f143a4a2d8a6c` and `gh-pages` at
`92ff15b8f7eb3f4b2990aac0dbe72783c0caede7`. Cached tracking refs for master
and Pages lagged those tips. By local ancestry, the release commit is the
second parent of local `develop` at `cec2086cb` (master…develop 0/1).
The remote develop anchor is 3,726 commits behind local develop. The
cross-platform feature has two additional commits over local develop
(`9115f7971`, `8a64f5f38)) plus a separate working diff. That is a CUDA
Q4 candidate, not an accepted overall performance baseline. Select candidate
revisions by actual ancestry and retained qualification, not branch names.
P00 leaves specialist histories and the release/Pages tips intact.

### First P0 comparison

Use the first **physical 2,048-token frontier, Qwen3.8 Flash Next original
Antirez Q2, C1 AR, chunk 2,048, TG128, serving KV off**. The first point
avoids restore/replay. Match capacity (262,273) and YaRN2 to the historical
release arms, or record a controlled matched adaptation separately. Repeat
saved/rebuilt November 29, published December 5 and actual candidate under
the same documented controls. Predeclare repetitions, warmup treatment and
tolerances from repeated controls. Keep the two original raw rows visible.
Start by checking the retained corpus/binary identities and inspecting the
existing JSONL contract before selecting an exact runtime command.

From the repository root, the initial receipt inspection is reproducible
without a model, host access or GPU:

```sh
git worktree list
git log -1 --format='%H %s'
base=docs/benchmarks/models/qwen3.8-flash-next/strix-halo
python3 - "$base" <<'PY'
import csv
import json
from pathlib import Path
import sys

base = Path(sys.argv[1])
reports = (
    ("2026-11-29", "receipts.json", ("walk", "binary"), ("walk", "input")),
    ("2026-12-05", "qualification.json",
     ("models", "q2", "build_sha256"), ("models", "q2", "physical_input_sha256")),
)
def get_path(document, path):
    for component in path:
        document = document[component]
    return document

for date, receipt_name, binary_path, input_path in reports:
    folder = base / f"release-{date}"
    receipt = json.loads((folder / receipt_name).read_text())
    with (folder / "corpus-walk-256k.csv").open(newline="") as stream:
        samples = [row for row in csv.DictReader(stream)
                   if (row["model"], row["mode"], row["prompt_tokens"])
                   == ("q2", "ar", "2048")]
    assert len(samples) == 1, (date, len(samples))
    row = samples[0]
    print(date, get_path(receipt, binary_path), get_path(receipt, input_path),
          f"PP={float(row['prefill_tps']):.2f}", f"TG={float(row['decode_tps']):.2f}")
PY
```

[Core bench invocation and timer definitions](../guides/BENCHMARKS.md#shared-core-corpus-walk).
The retained CSV lists the sample and original timers where available. Recover
the original run manifest to select the exact CLI flags and environment. If the
binary, original tensor identity, input or timer cannot be recovered, record
that blocker and do the independent source/dispatch audit. A frozen matched
plan precedes any staging.

## Decision record · Keep Git Flow during stabilization

**Accepted December 10, 2026.** Continue feature branches from develop.
Keep release/hotfix lanes and their backmerges as defined by workspace rules
(`master` is this repository's release branch). Keep site changes isolated
from the engine, and keep source comparisons in separate worktrees. One
owner per area checks the diff and evidence before integration. Keep traceable
base, reviewed source, tested build, raw results and backmerge destinations.
Integrate/release/publish only with applicable authorization.

After stabilization, evaluate a simpler parallel-agent workflow with observed
conflict/rework counts, integration and branch age, failed/duplicate merges,
and ability to reproduce a tested release. Include shared-resource
coordination and rollback cost. Record a separate decision before changing
branch policy. P00 records the existing workflow.

## Coverage verification

Run the following command at the worktree root. The independent index of
prefix/ordinal ranges comes from the source appendix. The explicit membership
in each goal contract gives a second check on row IDs. The check rejects
duplicate or missing rows, unreferenced catalog sources, unknown
dependencies and dependency cycles. It also checks the fixed specialist
identifiers and separately accounted additions.

```sh
python3 - <<'PY'
from collections import Counter
from pathlib import Path
import re

docs = Path("docs/development")
catalog = (docs / "ECO-REQUIREMENTS.md").read_text()
sources = (docs / "ECO-SOURCES.md").read_text()
contracts = (docs / "ECO-MILESTONES.md").read_text()
roadmap = (docs / "ROADMAP.md").read_text()
widths = {"P0": 7, "API": 6, "SCHED": 4, "CACHE": 8, "OBS": 3,
          "MEM": 10, "MODEL": 7, "NPU": 7, "EXT": 5, "DIST": 3}
expected = {f"ECO-{family}-{number:02}" for family, width in widths.items()
            for number in range(1, width + 1)}
rows = [line.strip().strip("|").split("|") for line in catalog.splitlines()
        if line.startswith("| ECO-")]
identifiers = [row[0].strip() for row in rows]
assert len(expected) == 60 and Counter(identifiers) == Counter(expected)
assert Counter(row[1].split()[0] for row in rows) == {
    "P0": 7, "P1": 16, "P2": 24, "P3": 13
}
assert all(len(row) == 7 and all(field.strip() for field in row) for row in rows)
source_ids = re.findall(r"^\| ([A-Z][A-Z0-9-]+) \| \[", sources, re.M)
cited = {source.strip() for row in rows for source in row[6].split(",")}
assert len(source_ids) == len(set(source_ids)) == 58
assert cited == set(source_ids), (cited - set(source_ids), set(source_ids) - cited)

dependencies = {row[0].strip(): {dep.strip() for dep in row[5].split(",")}
                - {"—", "LA15"} for row in rows}
assert all(deps <= expected for deps in dependencies.values())
unresolved = set(identifiers)
while unresolved:
    ready = {item for item in unresolved if not dependencies[item] & unresolved}
    assert ready, f"dependency cycle: {sorted(unresolved)}"
    unresolved -= ready

sections = re.split(r"^## (G\d\d) · .*\n", contracts, flags=re.M)
goals = dict(zip(sections[1::2], sections[2::2], strict=True))
assert list(goals) == [f"G{i:02}" for i in range(1, 15)]
members = []
for goal, size in zip(goals, [7, 3, 0, 5, 7, 1, 2, 5, 6, 8, 3, 3, 7, 3],
                      strict=True):
    section = goals[goal]
    scope = re.search(r"^\*\*Requirements:\*\* (.+?)(?:\.|$)", section, re.M)[1]
    ids = re.findall(r"ECO-[A-Z0-9]+-\d\d", scope)
    assert len(ids) == size and f"> /goal {goal} " in section, goal
    assert f"| [{goal}]" in roadmap, goal
    members.extend(ids)
assert Counter(members) == Counter(expected)
assert set(re.findall(r"^\| (POOL-[A-F]) \|", contracts, re.M)) == {
    f"POOL-{letter}" for letter in "ABCDEF"
}
for child, goal in (("ECO-SCHED-02-P0", "G01"), ("ECO-P0-03-POINT", "G01"),
                    ("CODEX-LOCAL", "G02")):
    assert child in goals[goal] and child in roadmap, child
assert "Decision record · Keep Git Flow" in roadmap
for filename, family, ordinals in (("docs/DGX-SPARK.md", "SP", range(1, 19)),
                                    (str(docs / "SYNAPSE-LIE-AGENT-PLAN.md"),
                                     "LA", range(14, 17))):
    document = Path(filename).read_text()
    actual = set(re.findall(rf"^\| ({family}\d\d)\b", document, re.M))
    assert {f"{family}{i:02}" for i in ordinals} <= actual
print("60/60 ECO, 58/58 linked sources, 14/14 goals, 6/6 POOL children, SP/LA preserved")
PY
```
