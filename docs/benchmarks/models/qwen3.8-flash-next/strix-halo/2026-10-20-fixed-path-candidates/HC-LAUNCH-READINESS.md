<!-- SPDX-License-Identifier: MIT -->
# Current HC launch proof and readiness attribution — R149/R150

The actual model reaches96native HC-down +96SiLU +96half-narrow kernels in the control and96fused epilogues in the candidate. Every other prefill kernel count is unchanged. Complete-chain diagnostic time82.271007->81.582026ms(-0.837451%); one profiled pair does not establish throughput. The earlier12-pair synthetic complete-chain result remains-1.861%.

A reproduced4K stall is localized to row readiness: total prefill increases472.127764ms while row-copy completion increases481.946212ms and the data-ready wait increases482.215586ms. The owned process observes660.359375MiB additional physical reads. This locates this episode before row consumption; it does not identify every historical stall or prove filesystem/compression/CPU scheduling as its unique cause.

## Preserved implementation and scope

R149 exactly reconstructs the R146model binary then links C17 host probes only. FullHIPfatbin is identical; no numerical source recompilation. The probes retain original arguments/results/lifetimes and record submit/executor/row-copy intervals plus owned-process IO counters. Normal andASan/UBSan fixtures pass; local GPU-masked build CPU peak89.25C.

R150 has four host-probed ABBA corpus walks:physical2/4/6/8K,newPP2048/chunk2048/TG128,C1 AR,noMTP,capacity262273/YaRN2,RAM0/liveOFF/SSD0,exact temporary checkpoints andsamebufferedrowIO. Two separate rocprofv3 requests use fixed2K/PP2048/TG1 for launch/attribution only. All18original-model jobs, preflight, frozen review and launcher exit0. Exact physical/output-ID witnesses pass. No profiled or host-probed rate is presented as throughput or task quality.

## Host interval closure, all unprofiled diagnostic walks

|Context|Shortest prefill ms|Longest prefill ms|Total delta ms|Row-copy delta ms|Data-ready wait delta ms|Physical-read delta MiB|
|---:|---:|---:|---:|---:|---:|---:|
|2048|1226.435819|1230.977687|4.541868|0.505058|0.000000|0.000000|
|4096|1302.252529|1774.380293|472.127764|481.946212|482.215586|660.359375|
|6144|1324.373393|1329.932356|5.558963|0.125807|0.000000|-2.031250|
|8192|1342.705591|1409.733058|67.027467|78.148282|74.216700|0.914062|

Every host partition sums exactly to its observed prefill interval. At4K the after-copy interval is9.993993ms shorter, so the readiness delta can exceed the net total delta. At8K, a74.2167ms late-ready event accompanies only0.914MiB extra physical reads; waits are not equivalent to physical-read bytes. The process IO interval begins at executor entry and may omit work already started during submit. It includes all process reads, not a named file or row-reader-only counter.

## Actual complete HC chain

|Mode|Native down calls|SiLU calls|Half-narrow calls|Fused calls|Complete kernel sum ms|
|---|---:|---:|---:|---:|---:|
|Control|96|96|96|0|82.271007|
|Candidate|0|0|0|96|81.582026|

Both HC projections launch grid1280x64,workgroup256 at actual2048rows,M320,K10240. The removed scalar passes are identified by their exact kernel and655360-element launch. The original1,232device-function instances plus the qualified new epilogue remain unchanged. All14phase-family labels are explicit; unclassified duration is0.

## Current profiled prefill family costs

|Family|Control ms|Candidate ms|Control share|
|---|---:|---:|---:|
|routed experts and preparation|377.481551|376.937698|30.508%|
|dense F16 matrix projection|340.501393|338.416436|27.520%|
|HC projection and mixing|289.195444|290.130195|23.373%|
|GDN PLE recurrent state|123.666867|123.330152|9.995%|
|attention and indexer|43.474683|43.165414|3.514%|
|Q8 dense projection|42.592379|42.496833|3.442%|
|Q8 activation quantization|5.460863|5.434948|0.441%|
|normalization|4.456530|4.539007|0.360%|
|Q8 vocabulary projection|3.064404|3.069805|0.248%|
|activation and casts|2.919447|1.336566|0.236%|
|expert router|2.820729|2.821696|0.228%|
|expert combine and counts|0.788617|0.787863|0.064%|
|embedding|0.553346|0.591906|0.045%|
|runtime buffer operations|0.325152|0.324471|0.026%|

Family migration matters: the fused epilogue now charges SiLU/narrow work to HC rather than the activation family. Compare the complete chain, not HC-family time alone. The three largest current families remain routed experts/preparation,denseF16compute over original stored formats,andHC. Largest exact variants are the36-call stacked Q8/F16 SSM projection148.997236ms,the48-call Q2down147.746629ms,and48-call wideIQ2 projection136.768823ms. These are original-model prefill costs, not counts of all compiled variants.

## GPU span closure

|Quantity|Candidate minus control ms|
|---|---:|
|All kernel sum|-3.918415|
|Complete HC chain|-0.688981|
|Other kernel sums|-3.229434|
|GPU gaps|-0.983163|
|Overlap|+0.000000|
|Device span|-4.901578|
|Closure residual|+0.000000|

Kernel_delta - overlap_delta + gap_delta equals device_span_delta exactly. The other kernel sums also vary, so the full4.901578ms span decrease is not attributed solely to the HC change. Host partitions and GPU intervals close independently; no unsupported cross-clock alignment or hardware bandwidth/occupancy claim.

## Validation and closure

15bad review controls and12bad runner scopes reject. The initial classifier dry check missed the existing planar vocabulary alias; preserve that local failure and its explicit correction before the frozen run. Actual trace coverage then passes.66collection hashes and a fresh independent GPU-masked CPU replay match the frozen review, including both CSVs.

Plan`lie-q2-hc-launch-readiness-20261021-r150` SHA`38e8c5f88b3305f9e8e7e3c4efcffe7dac2d53df01dfd0320a666a2485d40efe`.
Strong`1c700ff8c446ec0301b9240422570085d79057ab32a2e9a3bb31a4177dd03471`; release`c0c5a9ac2d3bb2c1db9e4212fde2f65cdb12f9c0b3b6f4bbbf0d10fe341e981f`.
Two external owned PID/start/group scans empty,KFD empty,modelstat unchanged andregistryrelease matches. Original-FD/GLM-off waivers,no held-five-FD claim,remote build/install/tuning/model hash/mutation/cleanup orfuturegrant. No owned GPU job remains.

The HC component and actual-chain savings are retained; this diagnostic does not itself promote a product or establish a general PP/TG improvement. R136 remains selected while final admission is assessed. Separate current readiness-tail policy and larger dense/expert designs remain open; MTP optimization remains paused.
