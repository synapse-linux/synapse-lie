<!-- SPDX-License-Identifier: MIT -->
# G01 retained baseline reconciliation

This checkpoint reconciles retained benchmark evidence and records the
separate December 10 G01 recovery and scheduler qualifications. Rates are
PP / TG in tokens/s.
See [Resume here](../ROADMAP.md#current-work--resume-here).

The [fixed2048 checkpoint data](g01-fixed2048-checkpoints-2026-12-10.json)
feeds the development table in README and the Pages preview.

## Measured causes of the reported slowdowns

| Workload | Causal evidence | Limit |
| --- | --- | --- |
| Halo C1 short prefill against the November build | Twelve attention calls rose from about 42 to 132–133 ms after the F32 precision change. F32 corrected premature EOS on a split prompt. Grouped F32 recovers part of the time and preserves its tested numerical contract. [Matched trace](#current-halo-2k-mtp-recovery-recheck) | The remaining absolute gap to the historical F16-input WMMA build requires a quality-preserving speedup. |
| Halo short AR versus MTP prefill | A prefill selector gave MTP a denser F32 attention leaf. Sharing that leaf raises matched AR PP by 6.15–6.70% at 2K with stable output IDs and decode. [Dispatch control](#why-short-ar-prefill-trails-mtp) | These pairs use native RoPE and 4,096 positions. |
| Halo Q4 intermittent slow prefill | Identical prompts on fresh private copies with cold PLE pages reproduce the extra time. PLE readiness blocks account for 1.29–1.36 s in those tests. [Cold-read control](#halo-q4-short-mtp-cold-ple-attribution) | The old outlier lacks per-read measurements. The original model and storage policy are preserved. |
| Halo Q2 C8 MTP decode | With exact output IDs, MTP uses 99 scheduler calls versus 135 in AR. The independent stage trace measures about 40.55 ms of added target time and 7.92 ms of added completion time per full cohort. Q2 routed down launches double from 48 to 96. [Reached operators and replay](#halo-c8-target-rows-and-serial-completion) and [Q8 output comparison](#halo-q2-c8-target-q8-output) | The current read counter has no valid DRAM calibration. The [short IQ2 groups](#halo-q2-c8-short-iq2-groups) save time in isolation but fail the paired decode gate. |
| Spark Q4 short partial prefill | At 2,047 tokens the exact-2048 selector used direct routed experts. The same binary on the same tokens reaches 470–471 PP with grouped routing enabled, up from 136–137, with exact logits and output. [Paired routing check](#spark-original-q4-grouped-prefill-at-partial-chunks) | The evidence covers original Q4 C1 and the measured prefill shapes. |

## G01 exit coverage

| Contract | Verified evidence | Evidence still required |
| --- | --- | --- |
| Comparable baselines | [Fixed-2K recovery](#fixed-2048-recovery-and-release-references), [Halo release walk](#matched-halo-c1-release-walk-through-256k) and [matched Spark MLX engines](#matched-mlx-fixed-2k-c1-and-c5) distinguish physical inputs, warmup, KV, timer and weight formats. | Reconcile the final integrated Halo matrix with the release and matched controls. Preserve unresolved peak claims as separate leads when the original protocol cannot be reconstructed. |
| Repair confirmed regressions | [Short Halo attention attribution](#current-halo-2k-mtp-recovery-recheck), [four-head F32 reduction](#halo-c1-four-head-f32-score-reduction) and [Q4 blocked-read observer](#halo-q4-device-counters-during-the-cold-ple-gather) distinguish the extra F32 device work and the intermittent storage cost. [Spark original Q4 C8](#spark-original-q4-c8-with-aligned-direct-gateup-loads) qualifies a matched decode gain with output parity. | The Halo short-MTP PP deficit and long-allocation Q4 variability remain open. Keep the current precision and storage contracts until a candidate passes the relevant numerical, quality and paired timing checks. |
| Cold ownership and concurrent decode | [Eight-user real-model admission](#halo-seven-decoders-and-eight-cold-prompts), [policy comparison](#uninstrumented-halo-policy-comparison), [SSD exemption](#real-ssd-hits-alongside-cold-prefill), [live reuse](#real-live-kv-continuation-alongside-cold-work) and [unified host qualification](#unified-halo-and-spark-host-qualification). | The [unified serving replay](#unified-halo-server-and-embedded-predictor-admission) passes offline. Preserve the remote wrapper failure and repeat affected cases on the final candidate. Confirm the final report's latency populations retain staggered arrivals. |
| Spark SP qualification | [SP12 and SP16 scope](#spark-sp12-and-retained-sp16-inputs), [unified automatic Q4 trace](#spark-original-q4-c8-with-aligned-direct-gateup-loads), [deep Q2 C4](#spark-original-q2-matched-c1-and-c4-at-256k) and [deep Q4 C2](#spark-original-q4-c2-at-256k). | Finish SP12 and SP16–SP18 in their existing scopes. Keep memory-refused geometries separate from executed cohorts and keep the shared task-quality failures visible. |
| Point | [Correct gfx1150 cross-build and hardware baseline](#point-current-source-cross-build). | Original-weight load, selected path, output, memory, PP and TG on Point. The active router holds the GPU. |
| Documentation and provenance | README, validation data and Pages preview pass the shared source checker. The canonical roadmap preserves all identities, dependencies and linked raw receipts. | Reconcile the final release candidate's evidence and regenerate the development preview for any changed verified rows. |

## Quality coverage and open gates

| Scope | Matched evidence | Remaining coverage |
| --- | --- | --- |
| Halo original Q2 and Q4 serving | Three assertions pass for each control and candidate in AR and MTP. The 24 outputs cover exact recall, arithmetic and typed tool arguments on matching uncached inputs. The local grader reproduces all 24 passes. Evidence `worktrees/g01-halo-serving/evidence/g01-halo-serving-quality-20261210-r2/`. | These are bounded serving fixtures for the combined build. The newer DPP attention change has separate numerical and fixed-generation evidence. |
| Halo first-chunk F32 DPP | All 37,748,736 finite oracle words match. All eight real-model fixed-2K Q2/Q4 MTP streams preserve their 128 token IDs and their speculation counts against the current F32 control. [Matched scope](#same-window-short-mtp-attribution-against-the-retained-binary). | Final task quality across the affected release matrix remains open. The faster November binary produces different IDs with the same model inputs. Both streams repeat within each build. The differences leave the task-quality direction unresolved. |
| Spark original Q2 C1 AR | The 128K-range and deep-context comparisons each pass three paired tasks covering late correction, arithmetic and typed tool arguments. The pairs match all 119 and 103 IDs, respectively. The final checkpoint transport walk preserves 3,072 generated IDs and 24 prefill-logit hashes against the native reference up to 262,015 positions. The normal unified bench preserves all 2,473 naturally stopped IDs on the four retained SP16 cases. [Task checks](#spark-matched-128k-device-attribution) · [Checkpoint walk](g01-spark-auto-checkpoint-walk256k-2026-12-11.json) · [Unified SP16](#unified-spark-original-q2-and-q4-quality-replay). | The completed ring answer contradicts its own cursor-ordering code. The library ordering error and missing memo rewrite are retained with exact output parity. Representative release task quality and the remaining SP16–SP18 cases stay open. |
| Spark original Q4 grouped prefill and Point | The grouped Q4 path keeps original Q4_K and MXFP4 weights with the current F32 dot-product order and BF16 boundaries. The GPU fixture matches 72,547,200 synthetic BF16 words. Original-weight logits and output IDs also match. Both server arms pass three tasks with all 119 emitted IDs matching. Paired device traces confirm automatic selection in the local Spark release preset at 2,048 prefill rows. [Matched Spark Q4 tests](#grouped-q4-original-weight-comparison-at-2k). | Additional Spark Q4 workload checks and Point live qualification remain open. |
| Spark restored Q4 C1 decode | The normal binaries and the unified server pass three original-weight HTTP tasks and match the earlier witness for all 119 output IDs, physical inputs, task scores and finish reasons. At 8K C8 all 4,096 IDs also match. [Unified server replay](#unified-spark-original-q2-and-q4-quality-replay) · [C8 control](#spark-restored-q4-c1-kernel-build-at-c8). | Broader SP16 workloads and the independent Point gate remain separate. |

## Fixed-2048 recovery and release references

Each row states its timer and workload. Use the single-window pairs in
its linked evidence for causal change and spread. Development checkpoints
retain their measured commit and are distinct from the distributed release.

| Fixed prompt and mode | Earlier reference PP / TG | Published or retained release PP / TG | Verified recovery PP / TG | Decision |
| --- | ---: | ---: | ---: | --- |
| Halo original Q2 AR, C1 TG128, native 4,096 positions | 1,612.94 / 27.92 | 1,553.67 / 30.66 on the retained December 5 repeat | 1,662.69 / 30.70 on `d94a84592` | Both same-build AR pairs improve and retain their output IDs. Historical timing varies. [Paired scope](#why-short-ar-prefill-trails-mtp). |
| Halo original Q4 AR, C1 TG128, native 4,096 positions | 1,290.98 / 26.32 | 1,599.27 / 28.98 on the retained December 5 repeat | 1,699.26 / 28.94 on `d94a84592` | Both same-build AR pairs improve and retain their output IDs. The 1,852 PP observation belongs to the separate YaRN2 allocation. [Paired scope](#why-short-ar-prefill-trails-mtp). |
| Halo original Q2 MTP, C1 TG128, native 4,096 positions | 1,754.68 / 35.30 | 1,397.32 / 35.31 on the retained December 5 repeat | 1,616.40 / 35.28 on `d94a84592` | Measured recovery remains below the historical repeat. Earlier output drift and quality differences require separate coverage. [Paired scope](#why-short-ar-prefill-trails-mtp). |
| Halo original Q4 MTP, C1 TG128, native 4,096 positions | 1,855.47 / 32.31 | 1,469.05 / 33.69 on the retained December 5 repeat | 1,701.57 / 33.71 on `d94a84592` | Measured recovery remains below the historical repeat. The low single release row has a different allocation and timing scope. [Paired scope](#why-short-ar-prefill-trails-mtp). |
| Spark original Q2 AR, C1 TG32 | 2,400.42 on the same-source native control before the C17 regression | No homogeneous fixed-2048 row from the older deployment. The published affine4 reference uses a different format and context. | 2,409.57 / 28.968 in the matched combined candidate. The same-window native arm is 2,410.07 / 29.153. | The original Q2 fixed-2048 path recovers the preregistered native speed guard. Wider qualification stays under SP12 and SP16–SP18. [Paired samples](g01-fixed2048-checkpoints-2026-12-10.json). |
| Spark original Q4 AR, C1 TG32 | 141.77 / 25.867 on the pre-grouped candidate | Historical Q4 fixed-2048 publication remains unverified | 492.60 / 25.932 on `c469cfd5f`, against 492.12 / 25.623 in the same window on `b0e99e683` | Both TG pairs recover at least 1.04% with exact IDs and logits. The prior aligned gate/up opt-out measures the separate PP gain. Paced continuation and final-build cohorts have their own acceptance. [Normal-build comparison](#spark-matched-normal-q4-c1-decode-at-fixed-2k) · [Earlier prefill pairing](#spark-original-q4_k-aligned-gateup-transport). |
| Strix Point original Unsloth UD-Q4_K_XL, C1 TG128 | 479.881 / 10.440, three historical runs | Same retained Point publication | Live qualification pending | The gfx1150 cross-build and model receipts pass preflight. The resident router occupies the device. [Point scope](#point-current-source-cross-build). |

The published Halo 256K walk and its 2K first row are covered in the
[matched long-allocation comparison](#matched-halo-c1-release-walk-through-256k).
Paired diagnostic improvements at 8K and the Spark 64K checkpoint use
separate timer and capacity definitions.

### Unified Halo and Spark host qualification

Local branch `feature/g01-unified-qualification` combines Halo
`a8bd880fa` and Spark `60c644a12` from development base `cec2086cb`.
The merge at `c581f456d` preserves all 44 Halo and 232 Spark changed
engineering source paths from their respective parents. Eighteen of the
21 overlapping paths already have identical versions, including the
C17 scheduler, owner and server sources. CMake and the ABI reference
merge automatically. Both platforms' entries from the progress journal
are preserved in the only manually resolved conflict.

A portable build with GPU masks executes thirteen focused CTests three
times with normal flags and three times with AddressSanitizer,
UndefinedBehaviorSanitizer and LeakSanitizer. All 78 executions pass.
They cover region lifetime, owner retirement, SSD read fallback, bounded
admission, mixed arrivals, synthetic HTTP AR/MTP and four Spark host
contracts for expert dispatch, route planning, state binding and cohort
submission. The original-weight device evidence in this report retains
each tested parent build. Device confirmation on the unified branch is
still pending.

The commands, exits, CTest logs and hash manifest are under
`worktrees/g01-unified-qualification/evidence/g01-unified-host-20261212-r1/`.
The host report SHA256 is
`30e190a3e741a9a3122d3dd5278e5ebe682ccb4b87c5c8d293c06bca989430ca`.

#### Unified Halo gfx1151 build identity

The normal HIP provider and both clients build locally at `795e47d80`
with CUDA and ROCm devices masked. All 1,032 pinned provider-variant
source entries match the retained Halo provider. Both preflight
build-info calls and the compiled selector check exit zero.

The unified bench is
`f0ddf1060bee1899aa333a68786eab44aa62182f2a3b7c57526499dd4fe7df76`
and the unified server is
`13118f569df53add7b08e2c1a7205daf277dee7daa75bada4eee9325e33ad3d2`.
Each client embeds 54 gfx1151 code objects. Against the retained
`ab45b9fcd` build, 53 match in both `.text` and `.rodata`. The MMQ
object also has identical `.text` and all 996,542 disassembled
instructions repeat at the same addresses. Its sole `.rodata`
difference is the local directory in the recorded source path for
`mmq_matrix.hpp`. This checks device code identity. The runtime bench
and serving contracts each require their own original-weight evidence.
The receipt, code object comparison and tool exits are in
`worktrees/g01-unified-qualification/evidence/g01-unified-halo-build-20261212-r1/`.

#### Unified Halo release-allocation comparison through 8K

On Halo, the unified normal bench at `795e47d80` and retained
`ab45b9fcd` run ABBA in each of four original-weight cases. Each run
uses the same physical Qwen3.8 Flash Next input at 2K, 4K, 6K and 8K,
with incremental PP2048, chunk2048, TG128, C1, YaRN2, 262,273 allocated
positions and cache off. At 4K and later, restore uses the benchmark's
temporary snapshot without replay. PP and TG exclude its capture and
restore time. Each value below is the median of two observations.

| Original model and mode | Frontier | Retained PP / TG, tok/s | Unified PP / TG, tok/s |
| --- | ---: | ---: | ---: |
| Q2 AR | 2K | 1,553.12 / 30.28 | 1,549.43 / 30.28 |
| Q2 AR | 8K | 1,329.59 / 30.39 | 1,331.08 / 30.36 |
| Q2 MTP | 2K | 1,594.82 / 37.57 | 1,596.29 / 37.56 |
| Q2 MTP | 8K | 1,323.06 / 35.45 | 1,326.96 / 35.45 |
| Q4 AR | 2K | 1,580.58 / 28.35 | 1,580.88 / 28.36 |
| Q4 AR | 8K | 1,067.48 / 28.32 | 1,318.85 / 28.55 |
| Q4 MTP | 2K | 1,645.25 / 34.24 | 1,648.12 / 34.30 |
| Q4 MTP | 8K | 1,286.62 / 30.04 | 1,348.07 / 31.17 |

All 8,192 generated IDs and all draft and acceptance counters match
their corresponding retained witnesses. No metric reaches the frozen
loss screen, which requires both unified samples to trail the slower
retained sample by more than 3%. Every paired 2K change is within
0.40% in either direction. At Q4 AR 8K, paired PP changes are +64.32%
and −0.29%. At Q4 MTP 6K they are +83.38% and +0.36%. The faster
medians reflect wide Q4 timing spread. The trial does not attribute
these outliers or establish an optimization gain. All pairing data,
snapshot timings and VM counter deltas are in the sealed review.

Both masked preflights, all sixteen walks and review exit zero. The
CPU peak is 86.375 °C. All 115 sealed files verify. Independent
retirement observes no owned processes or KFD clients in two scans.
The owner waiver applies to the five legacy locks. The verified model
metadata and registry chain are unchanged outside this window.
Plan `f78af418bc0be3e0776ec6bd253ba960deac4a99b7d865ee5152e6df39fa2756`.
Strong closure `232321ac8901c761e1144154cc4428a703063bef592574f8d94576ab824d0155`.
Release `49ac60196d1b40abe27b6932a072675dc66f7717b91682268e72d28368ab90a1`.
Registry `2163837b4dd177d35f4f118111217855261674fa886b4918672e7c6704807326`.
Run `python3 review.py remote "$(cat plan.sha256)" --stdout | cmp - offline-review.json`
in `worktrees/g01-unified-qualification/evidence/g01-unified-halo-walk8k-20261212-r1/`.
The unified-engine 256K walk and integrated server quality and
multiuser qualification remain open. The short native-allocation MTP
comparison below has its own historical reference and unresolved gap.

#### Unified Spark original Q2 and Q4 quality replay

On Spark the same normal `715e22041` bench and server as the unified
CUDA dispatch check replay four original Q2 SP16 prompts and three
original Q4 HTTP tasks. The runner checks the sealed binary hashes,
masked identities and original model metadata. The Q2 scope uses fixed
physical PP2048, chunk2048, C1 AR, capacity4096, cache off and natural
EOS. The Q4 scope uses the retained cold C1 HTTP requests on private
loopback and the same typed grading rules as the earlier model check.

| Scope | Original cases | Unified result |
| --- | --- | --- |
| Q2 SP16, natural EOS | SPSC ring, sorted library carts, forecast horizon, quote and rewrite | All four physical prompts and all 2,473 output IDs match the respective retained native outputs. Natural stops at 1,238, 746, 479 and 10 tokens. The ring explanation contradicts its own ordering example, the library answer retains its ordering contradiction, and the memo rewrite remains absent. |
| Q4 HTTP, cold | Late correction, ordered total, typed tool result | Three of three task assertions pass. Physical prompts, 119 output IDs, and all finish reasons match the retained Q4 proof. |

R1 fails before any inference. Both masked build-info commands exit
zero. The runner then expects a `synthetic` field in the server's
schema, which only the bench returns. The external checker confirms
release and two empty retirement scans. R2 compares each client's
full build-info record with its own archived identity. Both preflights,
all four benchmark invocations, all three HTTP requests, the private
server shutdown and review pass. The independent replay verifies all
60 sealed files, both binary hashes, 65 collected files and the raw
HTTP response and token witnesses. Both external scans are empty.

R1 plan `6b71325cdb7c200b19608d2d795b4c1447edabe0e28b54902ce2646bf7371232`.
R2 plan `cf3f5f004989221014485ae78812818f4e4088c53d6c30529a5dfef98779fbfa`.
R2 strong collection `a697ff66961f6fb49e0243f1f2671a91e194d59942ee46326bacaf13e954bf0c`.
R2 release registry `14a4f588ab9ec24808e4fde5e86d57faa79b8da61ced7694ebaabea83bbb813e`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-unified-qualification/evidence/g01-unified-spark-quality-20261212-r2/`.
The bounded parity result closes neither the broader SP16 quality
scope nor the SP17/SP18 release gates.

#### Unified Spark staggered Q2 and Q4 cold ownership

The normal `715e22041` server is reproduced byte for byte from the
retained CUDA build objects inside the same GPU-masked image. The
diagnostic relink adds only the retained scheduler trace consumer. Its
44,708,776-byte CUDA image matches the normal server with SHA256
`c0dfc856c35fecbc4b0ab614bf8f90df1e7973081b71eb03954db95e538b610d`.
Each workload exercises directed peer joins and retirements, followed
by six streaming decoders and two late cold requests with 7,676
physical tokens each. C1 control and staggered output IDs agree in
each completed workload. The ninth HTTP request receives 429
`queue_full`. All full-width throughput below uses only eight-row
decode dispatch time in the trace and has a different denominator
from cold-to-completion throughput.

| Original model, AR | HTTP deadline | First cold hold | Second cold hold | Eight-row batches | Full-width decode service |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 45 s | 4.302 s | 4.249 s | 47 | 79.14 tok/s |
| Q4 | 45 s | 23.800 s | 23.887 s, cancelled at 6,144 tokens | 0 | Not measured |
| Q4 repeat | 120 s | 23.725 s | 23.745 s | 47 | 76.77 tok/s |

Both successful cohorts complete 12 requests and preserve the
directed one → two → one → two → one membership sequence. Each has
670 trace events with zero loss. No decode begins during any cold
ownership interval. R1 Q4 records eight HTTP inference deadlines and
retires all affected requests. Its 484-event trace has no drops. R2
uses the same binary and only extends the server deadline to 120 s
and the client wait to 135 s. Both Q4 cold prompts still hold the GPU
for about 24 s apiece. R2 qualifies scheduler behavior under the
stated budget. The Q4 prefill cost and its impact on serving deadlines
remain open. Instrumented rates are diagnostic.

Both external release checks pass with two empty owned-process and
CUDA scans. The 37 R1 and 20 R2 sealed files verify. R1 plan
`ad0ab920216a45cf3758f475a11bc5ca7add63368463791a7281f79274c225d3`,
registry `272f40d15c9df8c1a02f39646e3604bd9c56dfde9072f84677d12b9fdac5d908`.
R2 plan `8ee79c2ce04756085cba6383c38ff1b32fc77cde13d7f3f18a60aa39e24a814c`,
registry `b2ceb6e250235bd37e91910ac0fcb5d6c222531b2e5b10d30bc2105c4b6d79ab`.
Run `python3 replay-cold.py | cmp - offline-review.json` in
`worktrees/g01-unified-qualification/evidence/g01-unified-spark-cold-20261212-r2/`.

#### Unified Spark Q2 RAM checkpoint exemption

Two successive private HTTP servers use the same traced `715e22041`
CUDA binary, original Q2 weights and C1 AR at context 8,192 with
chunk2048. The only configured difference is the RAM budget, 0 versus
3,072 MiB. SSD and the live-session cache are off in both arms. The
fixture disables the extra assistant-anchor cut and captures at the
normal 2,048-token boundaries and the complete prompt.

| Request | Physical input | Cache-off prefill calls | RAM reused | RAM computed | RAM prefill calls | Cold ownership with RAM |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Seed | 4,315 | 3 | 0 | 4,315 | 3 | Acquired and released |
| Full hit | 4,315 | 3 | 4,315 | 0 | 0 | Exempt |
| Partial hit | 4,326 | 3 | 4,096 | 230 | 1 | Exempt |
| Miss | 4,316 | 3 | 0 | 4,316 | 3 | Acquired and released |

All 33 output IDs and the physical input for each case agree between
arms. The 112 cache-off and 122 RAM scheduler events have zero loss.
Hits emit `prefill_reused`, and no decode begins inside any cold hold.
Actuator reports two RAM hits, two misses and 8,411 reused tokens,
consistent with the request witnesses. The CUDA checkpoint ABI
currently rejects multiple model slots. Its live-session hooks use
the weak unsupported fallback. This proof covers C1 RAM. The
preceding C8 evidence covers cold scheduling.

All workload and review exits are zero. The independent release
verifies 31 sealed artifacts, 36 collected files and two empty CUDA
and owned-process scans. Plan
`5ac6d4b32888822316e58cf5026aef815babb05f6082eec839fff401af7eef44`,
strong collection `5573ff1c04e87d124c25d5f7237fc02d82b7ef307564bcb97a82be3bdad4f505`,
registry `9655cb9c8c135cdc9d9e142273451c9eb71550d0b3214771219d7263b4f710b9`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-unified-qualification/evidence/g01-unified-spark-ram-20261212-r1/`.

Five focused CPU contracts also pass in normal and sanitizer builds on
the same source composition. They cover execution policy, memory
admission, decode graph identity, DS4 joined workspace binding and the
isolated FP8 staging ABI. The default continues to reject derived
Q8-to-FP8 weights. The staging fixture qualifies its host descriptor
checks only. SP12 and SP17 retain their open model-wide gates. Logs
`worktrees/g01-unified-qualification/evidence/g01-unified-spark-sp12-sp17-host-20261212-r1/`.

### Current Halo 2K MTP recovery recheck

The unprofiled repeat uses the same physical PP2048, chunk2048, TG128,
C1, native RoPE, capacity 4,096 and cache off as the previous short MTP
comparison. It compares retained November binary
`qwen-q4-mxfp4-plane128-owned-provider-r1` with normal `ab45b9fcd`.
Each build has one sample at each of two opposite process orders. PP is
computed from the core prefill-call timer. These samples use the retained
no-warmup protocol.

| Original model | Historical PP (tok/s) | Current PP (tok/s) | PP change by pair | Historical TG (tok/s) | Current TG (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 1,756.58 / 1,755.13 | 1,643.35 / 1,642.92 | −6.45% / −6.39% | 31.95 / 35.31 | 36.01 / 37.27 |
| Q4 | 1,852.96 / 1,853.65 | 861.78 / 1,710.86 | −53.49% / −7.70% | 32.12 / 32.33 | 35.21 / 37.05 |

Q2 has a repeatable prefill deficit against this historical binary. Q4
retains a severe low sample even though the same process finishes and
emits the same IDs as the faster current sample. Its 2,376.47 ms prefill
exceeds the other current arm by 1,179.40 ms. System-wide direct and
background page-scan counters are flat in all four Q4 samples. Per-read
PLE wait and GPU dispatch time require a separate matched short-MTP
profile with owner/PLE and kernel timing. Each binary repeats its own
output. Across binaries, 117 Q2 and 16 Q4 positions differ out of 128,
consistent with the earlier comparison. Q2 repeats its draft/accept
counts across builds. Q4 changes from 75/58 to 89/67. Decode rate and
cross-build correctness require their own interpretation. The existing
quality gate for paired HC concerns a same-build selector.

Eight original requests and two masked preflights pass. Independent
review, 66 sealed hashes and two empty retirement scans verify.
Plan `bb9a7125b6b69f40ca292c95260df4ea7dc3aa8714fcb30996b211edc92a312d`.
Strong closure `110106662564a45093a37c1c539e7b9f4032bb96826b0774bbe0dc4d1047680f`.
Release `fcb9a79f3952ffc80c5fc169c0b8ec962682654e0fcba2f97ad93b9ed03971ea`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-mtp-current-historic-matched2k-20261212-r1/`.

Four separate TG1 traces on the same binaries and physical input
measure from the first 2,048-row embedding to the first one-row decode
embedding. The selected attention leaf runs 12 times in each case.

| Original model | Historical → current device span (ms) | Historical WMMA → current F32 leaf (ms) |
| --- | ---: | ---: |
| Q2 | 1,188.53 → 1,269.70 | 42.36 → 133.43 |
| Q4 | 1,117.33 → 1,220.80 | 41.78 → 132.09 |

The extra Q2 device span is 81.17 ms, consistent with the repeated
unprofiled prefill deficit. Q4 adds 103.47 ms on the device, consistent
with the faster current sample. The matched traces leave the separate
1,179.40 ms current Q4 outlier unexplained. The historical leaf uses
F16 inputs with F32 accumulation. The current leaf keeps F32 input
and the same precision policy used to avoid prior output failures.
Restoring the old WMMA path requires independent precision and quality
acceptance. Each trace matches the first token of its own timed build.
All 50 sealed hashes, local replay and independent release verify.
Plan `26e0e57672accd1756c5659467ebf236af24eeefa70d7a8dcb85f9e4b9f5ba63`.
Strong closure `e41488da87ec88499eac1aa13fd080caa2387838762f6ff6e8c1143abab8f3d6`.
Release `ef939d9909d79f2c26c71d48b7cebfac4c1f1f917ccae332abb54e342c4c9034`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-mtp-current-historic-trace2k-20261212-r1/`.

#### Halo native C1 MTP prefill precision and softmax

The [seven archived comparisons](g01-halo-c1-softmax-2026-12-12.json)
use the same 2,048 physical IDs and original model metadata. Each timed
request uses C1, MTP, native 4,096 positions, one chunk of 2,048, TG128,
no warmup and no inference cache. File residency can still vary. Compare
the prefill figures below within a column and model. The first column
pools token counts over total time. The second takes the median of two
rates. Both aggregations and all pairs are in the archive.

| Original | Historical PP, Dec 5 recheck | Shared F32 PP, Dec 11 | Changed output IDs | Historical repeat PP, Dec 12 | Integrated F32 PP, Dec 12 |
| --- | ---: | ---: | ---: | --- | --- |
| Q2 | 1,754.68 | 1,616.40 | 117/128 | 1,756.58 / 1,755.13 | 1,643.35 / 1,642.92 |
| Q4 | 1,855.47 | 1,701.57 | 16/128 | 1,852.96 / 1,853.65 | 861.78 / 1,710.86 |

The historical executable is identical across the two dates. The
historical and shared builds use the same request flags but take
different numerical paths. The 12 traced attention calls above account
for about 91 extra ms on Q2 and 90 ms on Q4 with integrated F32.
The changed output IDs prevent an exact parity claim. They do not
measure task quality. Restoring lower input precision requires separate
acceptance. Keep the 861.78 receipt and the [cold read controls](#halo-q4-short-mtp-cold-ple-attribution).

Two gfx1151 fixtures isolate changes to the dense four-head score
prefetch path. Both match 37,748,736 finite F32 words on three patterns
and detect one corrupted bit before HIP event timing. Four ABBA cycles
require six faster pairs and at least 1% median paired latency savings.

| Variant | VGPRs | Median control → variant (ms) | Paired latency | Faster pairs | Decision |
| --- | --- | --- | ---: | ---: | --- |
| Wave vote for fully visible nonzero weights | 114 → 154 | 10.5794 → 11.2411 | +6.010% | 0/8 | Reject |
| DPP softmax reductions | 114 → 108 | 10.8772 → 10.6114 | -2.374% | 8/8 | Test on both models |

The second variant preserves reduction order and removes all 80 static
`ds_bpermute_b32` instructions from this kernel. The private overlay on
`ab45b9fcd` retains all 29 original functions in the affected device
image and 45 other code objects. Only `LIE_DIAG_F32_SOFTMAX_DPP` changes
between arms. Run Q2 ABBA and Q4 BAAB twice. Four separate TG1 traces
confirm 12 selected launches per prompt and identical ordered geometry
for 1,432 other Q2 and 1,384 other Q4 prefill dispatches. Positive
attention savings mean less time on the device. PP and TG show the
median of four paired rate changes without profiling.

| Original | Attention control → variant (ms) | Saved | PP | TG | Worst TG pair | Screen |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Q2 | 134.45 → 130.86 | +2.67% | +0.383% | +0.038% | -0.130% | Pass |
| Q4 | 131.97 → 129.80 | +1.65% | +0.246% | -0.027% | -3.759% | Fail |

The frozen gate requires at least 1% attention savings, 0.1% median
paired PP gain, three PP wins and no TG pair below -2%. Each model wins
three PP pairs. Across 16 timed calls the integrated reference matches
all 2,048 output IDs. Drafted, accepted and decode calls stay at
78/57/71 on Q2 and 89/67/61 on Q4. The first Q2 control runs at
1,393.56 PP. The first Q4 candidate takes 4,329.39 ms versus 1,197.52 ms
in its paired control, with TG 35.66 versus 37.05. Model loading is
timed separately. These receipts lack per-read PLE waits, so neither the
slow first calls nor the Q4 TG loss can be attributed to storage from
these data. Keep both outliers, the Q2 pass and the failed joint gate.
No change to the default. This comparison covers a single MTP prompt
and provides no AR, long-context or multi-user qualification.

Replay from `worktrees/g01-unified-qualification` with the original
sibling archives present. The JSON includes the window names, plan,
executable, closure and release digests. Both fixture inventories have
18 entries and the model inventory has 141. All three reviews replay
and each external release check found two empty owned and KFD scans.
The softmax fixture had an initial shell syntax error before admission
and a trailing shell error after collection (exit 2). The independent
post-release replay passed without rerunning the GPU job.

```sh
tool=tools/qualification/qwen-mtp-confidence/c1_attention.py
v=docs/development/validation
python3 -B "$tool" evidence/g01-unified-c1-softmax-model2k-20261212-r1 \
    --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-softmax-2026-12-12.json"
```

#### Halo C1 MTP order reversal and PLE waits

The [second order](g01-halo-c1-order-2026-12-12.json) starts with
Q4 ABBA twice, then Q2 BAAB twice. Both the first model and the first
arm change. After normalizing the staging path, the 21 commands, inputs,
executable and thresholds match the first order. The 16 timed runs
reproduce all 2,048 output IDs and the same draft, acceptance and
decode call counts. Four separate TG1 traces measure attention time.

| Original | Attention control → variant (ms) | Saved | PP | TG | Worst TG pair | Screen |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Q2 | 134.43 → 131.40 | +2.26% | +0.436% | +0.128% | -0.317% | Pass |
| Q4 | 135.33 → 129.26 | +4.48% | +0.183% | -0.177% | -0.330% | Pass |

Across both orders each model wins seven of eight PP pairs. Q2 gains
0.436% median PP and 0.126% TG. Both orders pass the Q2 screen. Q4
gains 0.225% PP and loses 0.092% TG. The original Q4 loss of 3.759%
still fails the per-pair guard. The first Q4 candidate previously took
3,131.87 ms extra in prefill and 134.94 ms extra in generation compared
with the following control. In the reverse order the first Q4 control
takes 1.57 ms and 2.41 ms extra. The corresponding Q2 prefill differences
are +229.97 ms and −2.62 ms. Keep both first-use observations. Consider
only the exact Q2 shape for integration and retain the Q4 default.

In the Q4 candidate trace rocprofv3 wrote one copy row ahead of three
earlier dispatches. Sorting by device start time restores the sequence.
The reader also requires a single agent, queue and stream, strictly
increasing dispatch IDs and equal launch geometry including the positions
of all 12 attention kernels. Replaying the first order produces the same
report byte for byte.

The [separate instrumented run](g01-halo-c1-ple-2026-12-12.json) uses a
host relink with the same HIP device image. Each request starts a new
process. There is no forced eviction. Each of the 256,440 observed
prefill reads found all pages resident at the read boundary. In every
request the large PLE stage was ready before the consumer waited.
The last column counts decode wall time outside scheduler service.

| Sample | Reads with all pages absent | PP ms | PP wait ms | Decode ms | Longest call ms | Outside service ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| q4-candidate-a | 0 | 1196.39 | 0.00 | 3455.08 | 71.76 | 0.36 |
| q4-control-a | 0 | 1198.57 | 0.00 | 3455.19 | 71.46 | 0.37 |
| q2-control-a | 0 | 1249.18 | 0.00 | 3435.24 | 63.97 | 0.40 |
| q2-candidate-a | 0 | 1244.57 | 0.00 | 3435.13 | 63.85 | 0.38 |
| q4-control-b | 0 | 1202.28 | 0.00 | 3457.37 | 71.90 | 0.38 |
| q4-candidate-b | 0 | 1202.33 | 0.00 | 3459.24 | 71.49 | 0.37 |
| q2-candidate-b | 0 | 1255.25 | 0.00 | 3435.47 | 64.13 | 0.40 |
| q2-control-b | 0 | 1250.64 | 0.00 | 3437.70 | 63.94 | 0.39 |

The 528 decode calls account for 1,024 matching output IDs. No small
stage completion was observed, so the time waiting for individual small
reads is unknown. The [earlier controlled cold backing pairs](#halo-q4-short-mtp-cold-ple-attribution)
added 122.36 and 117.84 ms of generation time (−3.416% and −3.295% TG)
on the earlier instrumented binary. That makes storage a plausible
contributor. The first uninstrumented Q4 candidate has no page witness
and its slowdown did not recur here. These diagnostics cannot establish
the cause or replace either unprofiled comparison.

Reproduce the two tables and frozen reviews from the unified worktree
with the sibling archives present. The inventories contain 141 and 69
entries. Both external release checks passed.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
for s in order ple; do
    d=evidence/g01-unified-c1-softmax-${s}-20261212-r1
    python3 -B "$q/c1_$s.py" "$d" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
        cmp - "$v/g01-halo-c1-$s-2026-12-12.json"
    python3 -B "$d/review.py" "$d/remote" "$(cat "$d/plan.sha256")" | cmp - "$d/remote/review.stdout"
done
```

#### Halo C1 integrated Q2 softmax

The [integrated replay](g01-halo-c1-q2-dpp-2026-12-12.json) tests
`592bcad5d` on gfx1151. The C selector follows dense four-head
admission and the automatic short MTP score-prefetch decision. It
recognizes IQ2_XXS gate/up and Q2_K down. Q4_K gate/up with MXFP4 down
keeps score prefetch. Both AR paths keep their dense DPP kernel. The
new reduction retains the F32 tree. All 30 compiled attention functions
match the private experiment instruction for instruction. Bench and
server embed the same attention image. Only the bench ran inference.
The full binaries differ from the private build. The integrated
bench contains 47 device images and the private bench 46.

A and B use one binary. B has no overrides. A sets
`LIE_DIAG_F32_SOFTMAX_DPP=0` for Q2 MTP and requests 1 for the other
three cases to test rejection. Run Q2 MTP ABBA, Q4 MTP BAAB, Q2 AR
ABBA, Q4 AR BAAB and Q2 MTP BAAB. Each unprofiled C1 invocation
runs one native corpus-walk point, 2,048 physical IDs, chunk 2,048,
capacity 4,096, TG128, EOS ignored, no prefix reuse or warmup.
Rates are medians in tokens/s. Deltas are medians of rate changes
within pairs. They can differ from ratios of the displayed medians.

| Case | PP A → B | Δ PP | TG A → B | Δ TG | Worst TG | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q2-MTP | 1585.28 → 1584.85 | -0.016% | 37.15 → 37.17 | +0.052% | -0.153% | Fail |
| Q4-MTP | 1706.80 → 1713.54 | +0.395% | 36.96 → 36.99 | +0.092% | -0.112% | Pass |
| Q2-AR | 1598.08 → 1597.13 | -0.059% | 30.70 → 30.67 | -0.084% | -0.219% | Pass |
| Q4-AR | 1698.73 → 1700.20 | +0.086% | 28.90 → 28.93 | +0.083% | -0.007% | Pass |

The Q2 MTP gate requires at least 1% less attention time, a median PP
gain of 0.1% or more and at least three winning pairs out of four.
For each unchanged route the limit is 2% median PP loss. Every TG
pair must stay within 2% loss. First uses count.

The Q2 MTP traces show 134.48 → 129.65 ms for attention, a 3.587%
reduction. The unprofiled prompt gains +0.425%, −0.464%, −0.416%
and +0.385%. Both wins occur when B runs second in its pair. The
paired median of −0.016% and two wins miss the gate. The time
saved in the trace is only about 0.37% of a 1.29 s prompt. This
estimate cannot isolate the cause of the variation in the timed
runs. Q4 MTP varies by +0.395% even with identical attention dispatch.
Both earlier private Q2 orders passed. Preserve all three outcomes.

Keep Q2 MTP on score prefetch by default. Allow the softmax variant
only for an explicit diagnostic on the eligible layout. This returns
to the selection measured in A. The final selector has host coverage
only. The B column describes the measured candidate before that
decision. The C1 performance gap remains open.

All 2,560 timed output IDs match the archived sequences. Q2 MTP
drafted 78 tokens, accepted 57 and used 71 decode calls per prompt.
Q4 MTP recorded 89, 67 and 61. The AR controls used 128 calls without
drafting. Each of the eight separate TG1 traces confirms 12 expected
launches at the same positions and matching other prefill dispatch
geometry. These traces supply device times only. The one prompt
does not qualify general model quality, longer contexts or serving.

The build directory in local evidence is
`g01-unified-c1-q2-dpp-build-20261212-r1`. The masked provider
build ended with 143 and completed from the checked configuration.
The linker warned about libcurl requiring libcrypto.so.4 alongside
direct libcrypto.so.3 linkage. Both masked build IDs passed. No TLS
compatibility conclusion follows. Three normal host tests passed.
LeakSanitizer rejected ptrace in two launch tests (CTest exit 8).
Both passed untraced with sanitizers. The source contract passed
in both builds. Replay from the unified tree with the raw archives
present. The sealed inventory contains 197 entries. Independent
retirement checks passed.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
d=evidence/g01-unified-c1-q2-dpp-model2k-20261212-r1
python3 -B "$q/c1_integrated.py" "$d" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-q2-dpp-2026-12-12.json"
python3 -B "$d/review.py" "$d/remote" "$(cat "$d/plan.sha256")" | cmp - "$d/remote/review.stdout"
```

#### Halo C1 four-head F32 score reduction

A previous softmax change saved device time but missed the full-prompt
gate. The next comparison changes the score sum alone, keeping the
corrected F32 path for split prompts. In the previous control traces,
12 eligible dispatches took 138.35/138.20 ms on Q2/Q4 AR and
134.48/131.57 ms on Q2/Q4 MTP. This was 10.17–11.30% of the
respective first prefill spans. The recurrent
updates, expert kernels and token sampler are outside this change.

**Mechanism.** Each wave previously reduced four independent head
sums in five steps per head for each key. The existing
`scatter_reduce_sum<4>` helper shares the work. Each group of eight
lanes finishes one head. Two exchanges across lane offsets 8 and
16 restore all 128 head/key slots per tile. The symbolic check
loses 64 slots when the second exchange is omitted. Pair order is
preserved up to commutation. Both paths retain the scale, invalid-key
mask, F32 softmax and ordered value accumulation. AR retains ordinary
key loads. MTP retains the full-tile key lookahead. Both run on the
first dense 2,048 positions with 24 query heads, two KV heads, D256,
no sparse mask and capacity 4,096 on gfx1151. Longer allocations
do not select this specialization.

**Isolated checks.** The first header-only build produced different
control instructions. It was excluded before GPU timing. Rebuilding
with the provider definitions and includes reproduced the control.
The resulting AR and MTP fixtures each matched all 37,748,736 finite
F32 words across three inputs and detected a one-bit error. Event
timings use eight pairs each. Static instruction counts describe the
compiled functions. They do not measure executed instructions or
DRAM bandwidth.

| Mode | Median A → B (ms) | Paired time change | Faster pairs | VGPR A → B | Static v_add_f32_dpp A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 10.8754 → 9.8277 | -9.505% | 8/8 | 113 → 119 | 32 → 8 |
| MTP | 10.7158 → 9.1423 | -14.566% | 8/8 | 114 → 120 | 48 → 12 |

Neither version spills. Each uses 12,544 bytes of LDS. At
`0ac672d25`, 30 prior attention functions retain their exact device
code. The two added functions match the isolated fixtures byte for
byte. Bench and server share the attention image. The
[portable replay](g01-halo-c1-scatter-2026-12-12.json) includes
the image and kernel hashes, per-run rates, pair changes, input hash,
gates and closure records. The versioned HIP fixture reproduces the
four function hashes in a masked build. Only the original two
synthetic executables were timed in isolation.

**Original models.** A sets `LIE_DIAG_F32_SCORE_SCATTER=0`. B
uses the tested build's default. All other settings are identical
within a pair. The two sets run Q2 MTP, Q4 MTP, Q2 AR and Q4 AR
in that order. Q2 uses ABBA then BAAB, Q4 uses BAAB then ABBA.
All 32 measurements include first uses with no warmup. Each process
runs one native C1 corpus-walk point with 2,048 physical tokens,
chunk 2,048, native RoPE, EOS ignored, cache off and TG128.
The eight separate TG1 traces must match every other launch and
show exactly twelve calls to the selected leaf. These traces
provide the device time change only.

Each row requires exact output and speculative counters, at least
1% less attention time, a median paired PP gain of at least 0.1%,
three or more PP wins and no individual TG loss over 2%. Rates
are medians in tokens/s. Delta columns summarize the four paired
rate changes. The device column gives the reduction in attention
time, with positive values indicating savings.

| Case | Device saving | PP A → B | Δ PP | PP wins | TG A → B | Δ TG | Worst TG | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q2-AR | +10.47% | 1595.58 → 1614.12 | +1.020% | 4/4 | 30.69 → 30.71 | +0.066% | -0.301% | Pass |
| Q2-MTP | +15.69% | 1585.90 → 1608.04 | +1.375% | 4/4 | 37.16 → 37.23 | +0.178% | -0.216% | Pass |
| Q4-AR | +11.24% | 1700.34 → 1716.85 | +0.971% | 4/4 | 28.93 → 28.95 | +0.111% | -0.298% | Pass |
| Q4-MTP | +16.18% | 1706.69 → 1732.49 | +1.473% | 4/4 | 36.99 → 36.99 | -0.014% | -0.153% | Pass |

All 4,096 timed output IDs matched the archived reference.
The Q2 MTP runs proposed 78 tokens, accepted 57 and used 71 decode
calls each. Q4 proposed 89, accepted 67 and used 61 calls. AR made
128 calls with no proposals. This is a fixed-input regression check.
Task quality, other contexts, serving and C8 still require their own
evidence.

**Decision.** Keep the four-head score reduction on the eligible
short C1 path. All 16 PP pairs improved. The smallest PP gain
was 0.76%. The largest individual TG loss was 0.30%. This supports
a prefill improvement only. Keep the existing softmax and leave its
separate DPP diagnostic off. Even the new Q2 and Q4 AR medians
remain below the approximate 1,700 and 1,800 PP leads. The results
do not establish equivalent historical quality or full recovery.

The TG1 traces also identify a separate difference in the shared
SSM projection. Q2 uses 36 fixed Grid4 launches, 145.78 ms in AR and
146.56 ms in MTP. Q4 uses 34 vector-window launches **plus two
fixed launches**, 137.64 and 137.51 ms in total. The five largest
kernel families and the complete Grid4 breakdown are available in
the replay. The latter overlaps the former. The Q4 input uses a
deferred HC normalization buffer. Verify whether Q2 can provide
equivalent data and lifetime before comparing this path on Q2.
Cross-model timing alone does not isolate a cause.

**Verification.** All three normal host tests and two ASan/UBSan
launch tests passed. The local masked link retained the libcrypto
3/4 warning through libcurl. TLS compatibility remains untested.
Rebuilding the portable fixture initially used an absent clang alias
(exit 127). With the configured clang-22 the audit helper then lacked
two Python imports. The corrected checks pass. No model job was
restarted for these local checks. The model window reached
89.125 °C peak CPU with at least
46.43 GiB available. The sealed model
inventory contains 269 hashes. The external check confirmed
two empty owned process and KFD scans and unchanged model metadata.

From the unified tree at `beb260ba3`, use the fixture instructions in
`tools/qualification/qwen-mtp-confidence/README.md`.
Raw inputs and logs are under `evidence/g01-unified-c1-scatter`
with suffixes `-20261212-r1` (MTP), `-ar-20261212-r1` (AR) and
`-native-20261212-r1` (original weights). Insert `-build` before
the date for their build logs. The label dates the preparation.
The native run took place on December 13 UTC.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
d=evidence/g01-unified-c1-scatter-native-20261212-r1
python3 -B "$q/c1_scatter.py" "$d" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-scatter-2026-12-12.json"
python3 -B "$d/review.py" "$d/remote" "$(cat "$d/plan.sha256")" | cmp - "$d/remote/review.stdout"
```

#### Halo Q2 direct HC to packed SSM

The [replay data](g01-halo-c1-ssm-2026-12-13.json) separate one synthetic
experiment and one original-weight comparison. In the previous Q2 AR
and MTP traces, 34 deferred HC mixers and their next three operations
(Grid4, the convolution boundary and alpha/beta) cost 175.886 and
176.521 ms respectively. The corresponding Q4 sums were 165.283 and
165.176 ms. Q4 has a different normalization producer. The comparison
between models suggested an experiment. Only the within-Q2 control
can measure its effect.

**Scope and mechanism.** The new mixer uses the existing HC weight
panel and writes the same F16 values directly in the layout consumed
by both SSM readers. Skipping the unused F32 destination avoids
34 × 2,048 × 2,560 × 4 bytes of logical stores (680 MiB). Physical DRAM
traffic was not measured. The first two groups retain their fixed
readers. The remaining 34 require a compatible deferred input,
weight mirror, exact tensor types and shapes. A missing mirror falls
back before enqueue. Failure after enqueue propagates. No row-major
identity survives a packed write. The Q4 producer guard stays in place.
The new selection is limited to the first full Q2 chunk in the short
gfx1151 C1 geometry. It does not extend to the release allocation.

**Synthetic check.** The previous and new mixer plus consumer chains
used in the synthetic check agree on 5,242,880 F16 words after
permutation, 33,554,432 raw QKV positions (16,515,072 written),
20,971,520 convolved outputs and 196,608 alpha/beta values. The test
checked guards, untouched F32 storage and detection of a one-bit fault.
After eight warmups all 24 paired times decreased. Chain medians were
5.1725 and 4.9697 ms, with a paired change of −4.123%. Seven existing
device functions retained their instruction bytes. The eight selected
function bodies in both new executables matched the fixture. The
complete fixture and application GPU images have different hashes.

**Rejected R1.** With source `bca3a7ecf` the bench and traces ran to
completion. The independent reviewer rejected the run. Both Q2 arms
issued 36 fixed SSM projections per profile. An extra check for the
GDN output panel, which defaults on for the Q4 path, prevented the Q2
input panel from running. R1 contributes no throughput measurement.
Its failure receipt and external release are part of the replay.

**Original Q2 R2.** Source `afe9b36ac`, bench SHA256
`f9b09d13fc2324eb6565bb07dacf9969e0c84d7b2a44051a26abe1a6fd3ed965`.
R2 removes that extra condition in the host selector. The device images
match R1. A regression test composes the pinned executor and checks the
Q2 gate independently of the Q4 output policy. Both runs use the same
reviewer and decision thresholds.
Control A disables `LIE_DIAG_QWEN_Q2_SSM_PANEL` with value 0.
B is the candidate default in this measured binary. Both modes use
ABBA then BAAB, retaining all first calls. C1 corpus walk, native
capacity 4,096, first physical PP2048, chunk 2,048, TG128, caches off,
one request per process. Four separate TG1 traces identify the launches
and device cost. Require the archived token IDs and counts, at least
three PP wins in four pairs, median paired PP gain ≥0.1%, no pair
losing over 2% TG and a reduction of at least 1% in the traced
34-group sum. PP and TG are medians in tokens/s. The paired changes
use individual ratios. The final two timing columns are GPU milliseconds.

| Mode | A PP | B PP | Paired PP | Wins | A TG | B TG | Worst TG change | A chain | B chain | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| q2-ar | 1613.72 | 1626.93 | +0.925% | 4/4 | 30.666 | 30.688 | -0.165% | 175.789 | 167.631 | pass |
| q2-mtp | 1612.63 | 1620.55 | +0.332% | 4/4 | 37.174 | 37.155 | -0.129% | 177.355 | 169.356 | pass |

Paired PP gains ranged from 0.163% to 1.725% in AR and 0.259% to
0.730% in MTP. In the profiles, the summed device cost decreased
4.641% in AR and 4.510% in MTP. Only the mixer and two readers
changed in each of 34 groups. All 2,048 timed output IDs match the
archived sequence across 16 requests. Drafted, accepted and decode
call counts remained 0/0/128 in AR and 78/57/71 in MTP. The MTP
median TG is slightly lower in B. Both modes meet the preset gate.
Keep the selector for this geometry only. The sample covers a single
input. It establishes neither general task quality nor recovery of the
historical long-context release.

**Verification.** Five focused host tests and four sanitizer tests
passed. The pinned composition test caught the R1 dependency. An
obsolete Q4 test also assumed AR-only prefill. It now checks the
existing MTP target allowance separately from the predictor. The
Q4 runtime is unchanged. The relink used the previous GPU objects
and regenerated the client build identities. Build logs retain the
existing narrowing and libcrypto link warnings.

R2 ran from 01:00:10 to 01:05:57 UTC on December 13. The sampled CPU
peak was 89.625 °C. All 141 hashes verified. Strong retirement, release
and two empty external process and KFD checks passed. The replay data
include receipt digests for the synthetic test, the failed selection
and the corrected run. Keep both native runs, their build records and
the synthetic fixture under the same evidence parent. Run in the
unified worktree with the report and offline receipts present.

```sh
q=tools/qualification/qwen-mtp-confidence
v=docs/development/validation
d=evidence/g01-unified-ssm-q2-native-20261213-r2
python3 -B "$q/c1_ssm_model.py" "$d" --check-table "$v/G01-RETAINED-BASELINES-2026-12-10.md" |
    cmp - "$v/g01-halo-c1-ssm-2026-12-13.json"
python3 -B "$d/review.py" "$d/remote" "$(cat "$d/plan.sha256")" | cmp - "$d/remote/review.stdout"
```

#### Halo Q4 short MTP cold PLE attribution

The host relink of `ab45b9fcd` keeps its exact HIP device image and
adds only row timing and residency observation. It runs the same native
4,096-position original Q4 MTP prompt, 2,048 physical IDs, chunk2048 and
TG128 with inference cache off. A first scope makes two stock and four
observed requests. All 32,055 PLE reads in each observed request see
resident pages, and the owner never blocks on PLE readiness. Instrumented
prefill ranges from 1,197.40 to 1,201.51 ms. The outlier does not recur
in this all-resident scope. All 768 IDs and 58 sealed artifacts verify.
Plan `449185981c44c247d98a2082ab068a061a39d64767ca0d082043268ace775d6d`.

A second scope uses the same observer binary and request against the
original path and a new exact-byte Btrfs reflink per cold process. Each
cold copy sees approximately 31,500 reads with fully absent pages out
of 32,055 reads. Neither original-path arm sees a missing page.

| Order pair | Original → cold PP elapsed (ms) | Extra PP (ms) | Blocked PLE (ms) | Tail and other PP delta (ms) |
| --- | ---: | ---: | ---: | ---: |
| A | 1,197.81 → 2,548.44 | 1,350.63 | 1,360.84 | −10.21 |
| B | 1,213.89 → 2,482.51 | 1,268.62 | 1,286.86 | −18.24 |

Cache residency reproduces the order of magnitude of the 1,179.40 ms
unprofiled outlier. The original observation lacked per-read evidence,
so the result establishes the controlled cause and leaves individual
historical provenance open. All four requests retain the same 512 IDs
and speculation counts. The 45 sealed hashes match, and both private
paths, process groups and GPU clients retire under independent checks.
Plan `79118a2de2c14618bd28eb31ffcaabac945228a47e749ba0b565ca303ea6abb1`.
Release `f841176f836fd3b6150cca07da29fe638c6d5980b7c9f3d8098e7e1c8cb4f996`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-q4-short-mtp-ple-cold-20261212-r1/`.

#### Halo Q4 short cold PLE extent encoding

The two sealed diagnostic cold runs reach the same 32,055 distinct PLE
rows and 34,002 pages (132.82 MiB). A metadata-only FIEMAP query finds
31,452 encoded extents with 4,122,476,544 logical bytes. Both private
Btrfs reflinks rewrite only these extents, encoded with the existing
Zstd format in the control and plain in the candidate. Every changed
span is checked against the original bytes. Setup takes 27.27 s and
uses about 7.00 GiB of temporary filesystem space. The read advice is
limited to the two private inodes. The original model is unchanged.

| Pair | Encoded PP | Plain PP | PP change | Encoded engine TTFT (ms) | Plain engine TTFT (ms) | TG change | IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 936.26 | 1,628.21 | +73.90% | 2,245.67 | 1,317.56 | −0.68% | 256/256 |
| B | 921.39 | 1,634.31 | +77.37% | 2,282.91 | 1,313.29 | −0.19% | 256/256 |

The native uninstrumented comparison uses physical PP2048, chunk2048,
MTP TG128, C1, cache off and a 4,096-position native allocation. All
runs, including the two separate probes, match the 768 archived IDs
and speculation counters. The observed pair touches the same rows
and blocked PLE time falls from 939.25 to 68.39 ms. The 33,442 versus
34,002 missing pages overlap at 98.35%, below the prespecified 99%.
Keep this diagnostic. Timing excludes private storage setup, and the
sample cannot qualify other prompts or the default storage policy.
A fresh-inode control can establish identical initial residency before
running the short prompt. Both private paths are absent after retirement.
The original metadata, 69 sealed hashes and two external scans verify.
Plan `fe19e536b4f81bc6e574b9af4b91e91f6259a1954318b3d965c148a718bdd9b0`.
Strong closure `0ee424a050f37a0e11349a5911bdec6a19b6ccaae3e51fde7352fd2737632921`.
Release `588248422d8c1f60a4f27e28aa6bf3ff66040580af7711859834a5502c2c7719`.
From `worktrees/g01-halo-serving/evidence/g01-halo-q4-short-mtp-ple-extent-20261212-r1/` run
`python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`.

#### Halo Q4 repeated storage test with identical initial page residency

Each of the six phases receives a new private Btrfs inode cloned from
its encoded or plain parent. Before each benchmark a non-touching
`mincore` check verifies the identical set of 34,002 PLE pages is
entirely absent. The positive resident-page control passes in a private
CPU fixture. The original model and its cache advice are untouched.

| Pair | Encoded PP | Plain PP | Paired PP | Paired TG |
| --- | ---: | ---: | ---: | ---: |
| A | 272.24 | 273.15 | +0.33% | −0.40% |
| B | 880.09 | 1,366.88 | +55.31% | −0.91% |

The first timing pair misses the preregistered 1% PP gate. The observed
pair reads the same 32,055 rows and blocked PLE time increases from
1.106 to 6.481 s on the plain arm. The set of missing pages during
prefill still differs between encodings at 98.35% overlap after the
same entirely cold start. System-wide reclaim counters stay constant
across each request. The run leaves the cause of the read tail open.
All 768 output IDs, speculation counters, 75 sealed hashes and
independent closure verify. Both encodings remain diagnostic.
Plan `90f98e56e7adf0552024159ee9c6d5e7767d21ea2efce27f498b6bf28aa6fe1d`.
Strong closure `c887b8ef19954d0752bda6082ddbb171689ae47bebc4245cfd9023e3629db03b`.
Release `33f28034177842f93a0a8b9f55357b813896b06fefa65c9a84310f3c0b44d401`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-q4-short-mtp-ple-extent-20261212-r2/`.

#### Halo Q4 long reads in the repeated cold-storage probe

An independent replay rehashes the original read, dependency and token
receipts from both extent-encoding scopes. All four probes request the
same 32,055 original-byte row offsets. The slow plain R2 gather reaches
50% completion at 6.039 s, 90% at 6.420 s and 100% at 6.501 s from
submission. In the corresponding plain R1 gather the points are
45.55, 80.06 and 90.00 ms.

| Probe | Blocked PLE (ms) | Reads ≥20 ms | Reader threads with a ≥20 ms read | Union of ≥20 ms reads during wait (ms) | Time after last read (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 encoded | 939.25 | 0 | 0 | 0 | 37.9 |
| R1 plain | 68.39 | 0 | 0 | 0 | 36.7 |
| R2 encoded | 1,106.48 | 0 | 0 | 0 | 36.9 |
| R2 plain | 6,481.02 | 3,062 | 32 | 6,287.10 | 99.8 |

Every long read in the slow probe sees at least one missing page.
These calls span 97.0% of the blocked interval, and the total thread
CPU brackets are 0.498 s across all 32 workers. The measured delay lies
inside concurrent host read calls. The probe observes residency and
completion, with no block-level timestamps. Storage-device queuing,
filesystem wait and interference remain unresolved. The result
supports keeping both encoding policies diagnostic. The next
discriminating observation is short-interval block completion and
queue telemetry aligned with the gather, alongside identical private
inode and token checks.

Run `python3 read-tail.py | cmp - read-tail.json` in
`worktrees/g01-halo-serving/evidence/g01-halo-q4-short-mtp-ple-extent-20261212-r2/`.

#### Halo Q4 device counters during the cold PLE gather

Four diagnostic C1 MTP requests use original Q4, physical PP2048,
chunk2048 and TG128. Each starts with the same 34,002 manifest pages
absent on an isolated original-byte backing. The encoded and plain
arms request the same 32,055 rows and preserve all 512 output IDs.
The host observer samples the system I/O pressure and block counters
about every 20 ms, using the gather's monotonic clock to bracket device
activity. The table shows deltas for the model's `nvme0n1p2` partition.

| Probe | Blocked PLE (ms) | Block completed reads | Read sectors | Mean ms per completed read | Reads ≥20 ms in process |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoded A | 978.55 | 31,566 | 6,561,536 | 0.893 | 0 |
| Plain A | 130.60 | 32,077 | 272,760 | 0.137 | 0 |
| Plain B | 120.98 | 32,077 | 273,016 | 0.130 | 0 |
| Encoded B | 952.81 | 31,566 | 6,561,536 | 0.882 | 0 |

The encoded probes coincide with about 24× the read sectors and
6.5–6.8× the mean completed-read time. Every bracket also includes
partition writes, from 10,189 to 19,108 completions. The samples
measure partition-wide activity and cannot assign sectors or queue
delays to a process. The earlier 6.481-second plain stall did not
recur. A repeat with a bounded per-device event trace and process
brackets would be needed to attribute that tail. Keep both encodings
diagnostic and retain the complete-walk result as the policy control.

All 65 sealed hashes, the byte-identical offline review and the
private-backing retirement check pass. Plan
`368a76dd525c1056128ca6949c0515e5882072ae4c31c993345510e6f0bfa6f0`.
Strong closure `a004f3768743b9cfc1651297f8d4867fff92238a67d99235ad56176c584ddaec`.
Release `95a55a1df011e68a8658f6e6216f4fe76cca93d59e8c31328d71ba84545423a7`.
Registry `a56b600b8fe566ccf76ec3538e89d33eb98c6cfdf32101e056752d723474b632`.
In `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-block-observer-20261212-r1/`
run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`.

#### Halo F32 value lookahead on full dense tiles

The active four-head F32 kernel accounts for 10.51% and 10.82% of the
current profiled Q2 and Q4 2K device interval. The private candidate
issues the next packed F16 value read during the current value update.
It retains the existing key lookahead, unchanged F32 accumulation and
partial-tile path. Fully valid tiles may load a value whose weights are
all zero. The measured profile does not expose physical DRAM bytes.

In the same-binary synthetic 2,048-row oracle, all 37,748,736 finite
output words match. A one-bit defect is detected. The eight timing
pairs all improve, with median latency change −1.39% and median
10.5197 → 10.3648 ms. Both kernels use 114 VGPR and 12,544 LDS bytes
with no spills. SGPR count is 38 → 32. The private model relink keeps
all 29 pre-existing functions in the affected device object and all 45
other code objects byte identical. The integrated function has its own
code hash. The model traces below confirm actual dispatch.
The 18 sealed files and retirement check pass for the synthetic run.
Plan `85923bf6ec03ee23f83c19b5dcb43e2ce4fa8612dce8673ae26159e47629dc9a`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-value-prefetch-20261212-r1/`.

The original-weight test uses the same privately relinked executable for
both arms, original Q2/Q4, native 4,096 positions, physical PP2048,
chunk2048, MTP TG128 and cache off. Each model gets four counterbalanced
unprofiled pairs and a separate TG1 trace pair. The trace shows twelve
candidate launches replacing twelve control launches per model.

| Model | Selected device leaf (ms) | Leaf gain | PP change by pair | Median paired PP | Median paired TG |
| --- | ---: | ---: | --- | ---: | ---: |
| Q2 | 133.790 → 131.744 | 1.53% | −0.088%, +0.502%, −0.240%, +0.312% | +0.112% | −0.029% |
| Q4 | 130.759 → 130.228 | 0.41% | +0.328%, −0.072%, +0.150%, −0.048% | +0.051% | −0.015% |

All 2,048 unprofiled token IDs and speculation counters match. Both
models miss the required three positive PP pairs. Q4 also misses the
1% device and 0.1% median end-to-end gates. Keep both paths diagnostic.
The 141 sealed hashes, exact local replay and independent release pass.
Plan `a30455918746ce5ee750fb156dc8a9b30e697c53ea216c835b09e7047eb90472`.
Strong closure `2682b7692ea47696b3a67442f7ef9c2a5b4beda8651fc8cadb631a6bd30d8085`.
Release `f4fb6612e551bf183c9cc63df6409f9e9f9fcbd15fcd2baa238d3b4d8985e623`.
Registry `cc0f6be2a2856c4922b95181e74467bc38b3d39c69c8580d81bf41198211dbfb`.
From `worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-value-prefetch-model2k-20261212-r1/` run
`python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`.

## Halo: release, repeat and original geometry

The December 5 release plots are one walk per model and mode with 262,273
allocated positions, YaRN2, 128 physical frontiers of PP2048, chunk2048,
TG128, C1, and serving KV off. Snapshot, restore and prefix replay are
excluded from the incremental PP/TG times. The 2K row has an empty prefix.
The November 29 report shares physical input identity
`c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e`.
Raw rates and scope come from the [November 29 report](../../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md)
and [December 5 report](../../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md).

The separate retained `halo-qwen-{q2,q4}-release-prefill-abba8k-20261205-r1`
windows repeat the retained executables with the same physical prefix, chunk,
TG128, allocation and YaRN2. Their endpoint is 8K, so the first frontier
has a matched empty prefix without replay. Reported 2K PP is a harmonic
mean of two samples. These timing rows and the release rows are separately
measured results.

| 2K cell | Nov 29 release row PP | Dec 5 release row PP | Repeat Nov → Dec PP | Paired changes | Judgment |
| --- | ---: | ---: | ---: | ---: | --- |
| Q2 AR | 1572.61 | 1391.54 | 1632.21 → 1553.65 | +1.88%, −11.48% | Signs disagree. The single release drop is real as a sample. Its causal size is unconfirmed. |
| Q2 MTP | 1635.12 | 1513.68 | 1749.22 → 1514.10 | −13.52%, −13.36% | Matched loss in both orders. |
| Q4 AR | 828.06 | 881.06 | 1851.87 → 1531.59 | −19.32%, −15.12% | Matched loss in both orders despite opposite single-walk signs. |
| Q4 MTP | 889.83 | 456.01 | 1237.75 → 1592.86 | +71.60%, −14.12% | Historical controls span 929.37–1852.41. Investigate storage/page pressure and distinguish it from device work. |

Continuity test: the paired releases are exact within each executable.
Across releases the timing witness differs at 117 of 128 output IDs per
short Q2 arm and 74 of 128 per short Q4 arm. Original integrated walks also
show cross-release token drift. Test correctness/quality under the contract
before adopting an arithmetic rollback.

The independent short-capacity `halo-qwen-first2k-historic-recheck-20261205-r1`
uses 4,096 positions, native RoPE, exactly 2,048 physical IDs, chunk2048,
TG128, native C1, and serving prefix reuse off. All 24 forward/reverse order
requests and its independent review passed. The retained three executable
hashes and physical input hash matched on December 10. The grouped F32
route explains a measured portion of each MTP loss discussed below.
AR has two samples with opposite changes in both models and needs stronger
repeat controls.

| 2K native cell | November 28 replay | December 5 alpha | December 5 then-current | Historical PP sample range |
| --- | ---: | ---: | ---: | ---: |
| Q2 AR | 1612.94 / 27.92 | 1557.55 / 30.70 | 1553.67 / 30.66 | 1492.97–1753.88 |
| Q2 MTP | 1754.68 / 35.30 | 1399.14 / 35.29 | 1397.32 / 35.31 | 1749.22–1760.18 |
| Q4 AR | 1290.98 / 26.32 | 1598.86 / 28.91 | 1599.27 / 28.98 | 982.34–1882.41 |
| Q4 MTP | 1855.47 / 32.31 | 1467.83 / 33.69 | 1469.05 / 33.69 | 1854.04–1856.91 |

The 1855.47 Q4 figure is now identified and is specifically native 2K MTP.
The 1851.87 Q4 AR figure is the earlier executable at the first YaRN2
frontier under the repeated long-allocation control. There is also a
separate eight-pair Plane128 experiment at 4,096 positions: automatic
packed V measured 1702.52 PP / 26.11 TG AR, with all 128 generated IDs
matching the ordinary-V arms. The December 5 C8 with lossless packed Q4
and the 256K original-layout C1 walk use different backing and policies.

### Halo remaining short-attention service time

The matched historical-to-integrated TG1 traces close at 129.92 ms of extra
device span on Q2 and 129.02 ms on Q4. The replaced attention leaves account
for 122.17 and 120.06 ms. Other busy work adds 8.26 and 10.82 ms. Idle time
decreases by 0.51 and 1.86 ms. These are first-chunk device measurements.

The later four-head F32 candidate measures 138.62 ms on Q2 and 138.29 ms on Q4
across the twelve reached launches. The corresponding historical values are
41.98 and 41.51 ms. Closing that leaf gap requires a further 69.7% and 70.0%
reduction. The selected historical binary uses F16-input WMMA with F32
accumulation. The F32 candidate uses scalar FMA, DPP and LDS permutations.
The selected gfx1151 symbols and code-object metadata replay from the pinned
executables. These instructions are static counts. The original prompt and
model stayed fixed and the historical and integrated token streams differ.

For 2,048 queries, 24 query heads, two KV heads and D256, six heads per group
reduces the source K packet requests by one third from the four-head path.
Scaling the entire measured leaf by that ratio would still take about 92 ms.
This estimate assumes time proportional to the source request count. Physical
DRAM traffic and the binding resource remain unmeasured. Use matched
score and value-accumulation attribution for the next exact F32 experiment.

Replay in `worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-gap-budget-20261211-r1/`.
The generic ISA audit skipped metadata because its YAML module was unavailable.
The selected-symbol replay reads the metadata directly and checks the actual
DPP arithmetic mnemonics. The two output SHA256 values are
`a3c0676a46bdaa356c55324b37681ed26b527353ca906748db43ec53099a2769` and
`4050de10f212e8dae9f29ea0e9606906039ea4d223300ed2c588bf449e948823`.

### Halo HIP memory and weight upload admission

On the retained .157 firmware and driver, `hipMemGetInfo` reports
128,849,018,880 total and 128,844,787,712 free bytes. The DRM aperture is
536,870,912 bytes. DRM GTT and Linux `MemTotal` are each 134,145,544,192
bytes. The heap and aperture report distinct resources on this host.

Two PP2048, chunk2048, TG32 original Q2/Q4 C1 AR diagnostic traces use the
`cbc66df95` bench. Before the first embedding, 3,247 Q2 and 5,119 Q4
host-to-device records correlate with `hipMemcpyAsync`. Both traces
show 16 transfer streams, 22 pinned allocations and zero host-register
calls. The composed `DeviceModel::LieUpload` selects device allocations
and the C17 upload owner. The HIP leaf uses `hipHostMalloc` and asynchronous
host-to-device transfer. This is runtime evidence for the current model
loader under the checked configuration. Transfer volumes and BIOS
sensitivity remain unmeasured.

The projected copy-size field is absent from the raw ROCm CSV. The
frozen review exits 1. The preserved API and copy correlation IDs allow
an offline replay of direction and call counts. Both GPU workloads and
the HIP probe exit zero. The independent release and 39 hashes verify.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-hip-memory-admission-20261211-r1/`.
Plan `92690df4fc42aa76cdee3ca2357afb42ade8f1ae032cdbddbe90c387f548c878`.
Release `a7d1a4ca329028a2e44e357c154a5c549f91a41f6d70889da3114e4443954709`.

### Attribution and bounded recovery

Profiles are limited to first-chunk witnesses. They are separate from
the unprofiled throughput rows. In the 262,273-position Q2 AR and Q4 MTP
profiles, the alpha replaces twelve WMMA attention launches with twelve
scalar F32 launches.

| First-chunk profiled quantity | Q2 AR old → alpha (ms) | Q4 MTP old → alpha (ms) |
| --- | ---: | ---: |
| Attention kernel, 12 calls each | 42.58 → 217.04 | 42.08 → 213.16 |
| GPU active total | 1184.23 → 1335.71 | 1116.99 → 1298.50 |
| Between-kernel gap | 7.99 → 9.90 | 141.23 → 61.22 |
| Device span | 1192.22 → 1345.61 | 1258.22 → 1359.72 |

The alpha spends +174.46 ms (Q2) and +171.08 ms (Q4) in the attention leaf,
with other device changes contributing −22.98 and +10.44 ms, respectively.
The Q4 device gap decreases by 80.01 ms in this profile. These traces
establish a device-stage change but cannot assign the whole unprofiled
first-walk PP drop or an achieved-bandwidth ceiling. Tensor traffic for
these exact leaves was not measured.

The precision boundary is a correctness constraint. `b7344f790214` selected
F32 after the same physical Q2 prompt returned premature EOS when its
prefill was split at 9,475 tokens. The earlier query-isolated WMMA candidate
still selected EOS. The F32 control matched the full and split activation
and logits witnesses and started nonempty output in all nine arms. A
candidate seeking the historical WMMA time must preserve this result and
the applicable cache/restore contract. See the [original F32 attention
control](q2-eos-f32-attention-gpu-2026-10-10.json).

At 4,096 positions the base C17 selector admitted the grouped F32 MTP
route only at the 262,273-position allocation. Consequently the alpha's
ordinary short MTP prefill falls back to twelve scalar attention calls.
The retained controlled original-weight comparison
`halo-qwen-mtp-first-chunk-f32-auto2k-20261205-r1` binds the automatic
grouped route specifically to the first dense PP2048 chunk. Q2 MTP improves
1400.33 → 1518.15 PP (+8.41%) and Q4 MTP 1467.92 → 1600.71 PP (+9.05%).
Both orders improve on both models. Twelve attention calls drop
330.22 → 214.57 ms for Q2 and 330.83 → 213.61 ms for Q4. It preserves
full target/restored logits and 768 generated IDs per model across the
timing and AR witness cases. The reached body uses the original F32
arithmetic. CLI and core policy guards exclude non-C1 MTP, vision,
observers, wrong chunk, later/sparse short frontiers and unsupported
model routes.

The first G01 code slice ports only the already evidenced C17 default
selector guard, separately from scheduler work. The previous executable
is an evidence lead for this guard, not a build receipt for the new
branch. Rebuild and compare the actual source with the existing OFF
diagnostic under identical weights/conditions. Require an exact logits
and output witness in that cell, and derive speed tolerance from repeated
controls. Longer prompts and the remaining MTP delta require separate
evidence. The base already contains a 262,273-position MTP selector, so
reconfirm its execution rather than introducing another implementation.

A later closed same-binary F32 dense-finalization candidate
`halo-qwen-f32-dense-finalize-product-model2k-20261205-r3` retains exact
full target/restored logits. Its Q2/Q4 AR/MTP first-chunk pairs all improve
about 1.1–2.5% and leave decode close. It belongs to its retained source
diff and build with a separate review. Keep it as a bounded candidate
until it can be isolated against the actual G01 integration.

### December 10 verification of the committed short MTP guard

The G01 HIP bench and server build from
`3eec6e2731b0f66cb1e929b8110f91ba001cb74f` with the scheduler unchanged.
Bench SHA256 is `3c5497b0034ad433f0afbe5bad7d8ae5dbf4a365831355273f0c591e4289e88b`.
The original Q2/Q4 models ran at the same native 4,096-position C1 PP2048/
chunk2048/TG128 scope. Each model/mode uses two pairs in OFF/default/default/OFF
order. Four separate TG1 traces ran after the unprofiled requests.

| Model / mode | OFF PP / TG | Automatic PP / TG | Paired PP change |
| --- | ---: | ---: | ---: |
| Q2 AR | 1558.71 / 30.726 | 1562.16 / 30.660 | −0.14%, +0.58% |
| Q2 MTP | 1403.76 / 35.297 | 1518.72 / 35.291 | +8.09%, +8.28% |
| Q4 AR | 1598.70 / 28.939 | 1601.68 / 28.942 | +0.27%, +0.10% |
| Q4 MTP | 1469.39 / 33.670 | 1599.55 / 33.683 | +8.82%, +8.90% |

Both MTP gains exceed the recorded control spread and the one-percent paired
floor. AR changes are below that floor. All 16 sequences match their archived
128-token witnesses. Q2 MTP proposes/accepts 78/57 per run and Q4 MTP
89/67. The profiler confirms twelve 2,048-row `AttentionScalarHeadTriple`
launches in each automatic arm instead of twelve `AttentionKernel` launches.
Their summed time changes from 333.60 to 216.98 ms in Q2 and 329.24 to
214.49 ms in Q4. The one-row decode launch family is unchanged. The retained
full-logit proof is from the earlier guard candidate. This run proves output
IDs, draft counts and dispatch on the committed build.

Masked preflight and all 20 model commands exited 0. The frozen reviewer
exited 1 because it counted the twelve one-row decode attention calls with
the twelve prefill calls in the TG1 control. The offline replay used the
same sealed CSVs, classified launches by logical grid rows and retained
both phases. It exited 0. All 141 collected artifacts verified. Strong
closure records the original failure. Release and two independent empty
owned-process/KFD scans passed with unchanged model metadata.

### December 10 controls at long allocation through 8K

The December 5 alpha and the committed pre-scheduler build ran the two
previously confirmed problem cells at 262,273 positions with YaRN2, C1,
physical PP2048, chunk2048 and TG128. Each arm ran twice in ABBA order with
independent timing, then separate TG1 traces. The four incremental frontiers
all have zero replayed tokens. All corresponding 128-ID outputs match.

| Cell | Frontier | Alpha → candidate PP | Alpha → candidate TG | Paired PP change |
| --- | ---: | ---: | ---: | ---: |
| Q2 MTP | 2K | 1518.64 → 1517.66 | 35.602 → 35.586 | −0.34%, +0.21% |
| Q2 MTP | 4K | 1305.11 → 1302.71 | 34.010 → 33.997 | −0.40%, +0.04% |
| Q2 MTP | 6K | 1296.22 → 1298.08 | 35.612 → 35.600 | +0.10%, +0.19% |
| Q2 MTP | 8K | 1303.88 → 1304.20 | 33.818 → 33.806 | −0.06%, +0.11% |
| Q4 AR | 2K | 1538.27 → 1519.64 | 28.486 → 26.725 | +0.51%, −2.79% |
| Q4 AR | 4K | 980.17 → 1018.45 | 27.517 → 26.735 | +40.25%, −25.71% |
| Q4 AR | 6K | 1055.08 → 1277.72 | 28.614 → 28.592 | +48.97%, −6.12% |
| Q4 AR | 8K | 1077.75 → 1332.15 | 28.305 → 28.604 | +46.31%, +0.22% |

The build leaves the long-allocation Q2 MTP route unchanged. Both traces
execute twelve first-prefill `AttentionScalarHeadTriple` launches with
217.55/216.66 ms total. Q4 AR also selects that F32 family in both arms
with 221.45/212.08 ms. Q4 timing samples have large order-dependent spread,
including alpha PP 808.7/1244.0 at 4K and 897.3/1349.1 at 8K. Kernel activity
alone does not explain that spread. During the four timing processes host
`pgscan_kswapd` rises 400,899 to 1,071,297 pages per process interval, with
no swap or direct reclaim. Q2 timing processes show zero changes in all
three counters. Reclaim is an observed covariate. Collect per-frontier CPU/GPU
frequency, memory pressure and dispatch with a repeat before attributing the
Q4 variance or promoting a change. The historical long-allocation Q2 MTP
and Q4 AR recovery goals remain open.

All 12 model commands, two masked preflights and independent review exit 0.
99 artifact hashes and external closure verified. Plan
`c3958ceb34a332c03f3ebaa52fb8da7562fa38fcc684c2953242205c7a633a9b`,
strong `8fc92fea4f450399c498d341ab333c69746e4c5d93b2c561996d13ed50301f68`,
release `fcf7392cb2b4a780be35aabcb5c2429aa3d9ff7df1563c22c8277f0a3743c1aa`,
review `50d05a01b34913b6f356610fc03074119d573613b8c29a69226c3160d7c7d66e`.
Evidence is in `worktrees/g01-halo-first-chunk/evidence/g01-halo-long-allocation-8k-20261210-r1/`.

| Record | SHA-256 |
| --- | --- |
| Plan | `17baa2cecc8a3dcf10a22c4845ac5621d097c82a59f2ae005cde481ac51a6136` |
| Strong closure | `3b507ecdce574b290b4da3c42b666ab39add7da44caa59e1da9012e131d8fe84` |
| Release | `23a6ad15d2bbb32137a3635fce7f71397bc48ab551907c3be40e8203305045e5` |
| Corrected offline review | `ddbc301c4e8887c54f9fe09c03e1c9c5ea7c0d5c2200d5f54bc98b8215711c1e` |

Raw events and both reviews are retained under
`worktrees/g01-halo-first-chunk/evidence/g01-halo-first-chunk-model2k-20261210-r2/`.
This fixes a measured part of the 4,096-position MTP regression. The
historical short MTP replay remains faster, and the long-allocation and
cohort gates remain separate.

### Preserved artifact identities

The listed scope labels are under the existing
`worktrees/q4-deepseek41-integration/evidence/` collection. Keep the
original raw logs and executables there. Locate the named artifacts in
the owner worktree or archived evidence when reproducing.

| Evidence and artifact | SHA-256 |
| --- | --- |
| First2K historic replay, `plan.json` | `bc3a9a7ac716a19253cbcda7a0d81c23e95cf5514346e081b7da1babb9b6b99a` |
| First2K historic replay, `verified-summary.json` | `b6fa308124273d53642bed9b1a77be19f104cc16f1f5e160c4c3bdad751bb85a` |
| Q2 release prefill ABBA, `first-prefill-attribution.json` | `691f9127f7b67640b8a3fba5ab907903707893304e1441b8fa209b2c61d9c642` |
| Q4 release prefill ABBA, `first-prefill-attribution.json` | `35523151e639887995b036ff6b74095611e05e399a76f88cb729d5f8ef119cc0` |
| First-chunk grouped MTP automatic qualification, `plan.json` | `3121d95a66924049c4f4ec1f7c99ccbd31ce4bfdf4338d8733313aacbb6f44b` |

Read the frozen commands with `jq -r '.work[] | [.label, .argv] | @json' plan.json`
or directly from the collected per-command JSON. Verify inputs/receipts with
`sha256sum`, and compare the raw `local-review.json` under each label.
Use the runtime registry only for fresh permission and predecessor checks.
The December 10 read-only Halo observation found SSH reachable, no PID entries
under KFD, no target listening port and the previously used executables still
present. Availability must be checked again at admission.

### First-chunk dense F32 finalization

A same-binary ABBA at `6a144ea6b` compares the previously repaired grouped
F32 path with dense finalization on 2,048 physical prompt tokens, chunk
2,048, C1, TG128, native context capacity 4,096 and cache off. All generated
IDs and MTP draft/accept counts match their controls. The 16 requests,
four separate TG1 traces and review exit 0. All 141 hashes and external
retirement verify.

| Original MTP | Control PP | Finalized PP | Paired change | Attention device sum control → final |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 1523.62 | 1592.17 | +4.28% / +4.72% | 215.94 → 163.00 ms |
| Q4 | 1598.00 | 1668.30 | +4.47% / +4.33% | 213.58 → 161.87 ms |

The AR pairs show uncertainty. Q2 gains of 10.99% and 3.97% straddle
the 6.02% control spread. The first Q4 AR control takes 4.530 s to prefill,
with about 67,694 additional direct scan pages, 8,504 swap-in pages
and 45,745 swap-out pages over the command. The second Q4 AR control takes
1.281 s. The two candidate prefill calls take 1.243 and 1.245 s. These
are correlated process-window and system-wide measurements. They do
not establish which pages came from LIE. An allocation and in-process
repeat diagnostic follows separately.

`868fa36c6` selects dense finalization automatically only for the measured
short MTP guard and preserves the AR default. The independently rebuilt
binary (SHA256 `2d2a8497f37fe48efef2fe4b9bfa60bad278ba4f19c032666d3d17805b4921af`)
passes the 21-command check. Q2 MTP 1518.05 → 1586.27 PP and Q4 MTP
1598.77 → 1665.60 PP, equivalent to +4.44%/+4.55% and +4.27%/+4.09%
in their two pairs. All generated IDs and MTP counts match. The TG1
traces confirm the default path triggers the dense finalized kernel.
The AR control pairs are within 0.94% in both directions. The original
long-allocation regression and remaining short historical gap stay open.

Default-route plan
`1b2941e3a712e8eb87a3e0ae01aadd74ea376efc87a098769b24ab0e543280a3`,
review `d6add547ac47ef5c090d930b8eb519fecf314b09b34fead23119bf643ce8de15`,
strong `0c99b710a08a2a1052cdd2739b4b5d52752b30882d24f188a735b981e0a3f694`,
release `2ab1e9ab7b7493a452540fd19791302d2c7eb55f88b99342ae0fe1313d419543`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-default-model2k-20261210-r1/`.

#### Four-head dense F32 diagnostic

`0c6cf778b` adds a same-binary four-head diagnostic for the short MTP
guard. The standard three-head path still applies in the normal build.
The code object uses 112 VGPR and 12,544 LDS bytes for the four-head leaf,
against 92 VGPR and 11,456 bytes in the three-head leaf. Both report zero
register spills on gfx1151. Three focused host contracts pass normally
and with ASan/UBSan.

| MTP case | Three-head PP A / B | Four-head PP A / B | Paired change | Attention device sum control → candidate |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 1378.87 / 1586.99 | 1595.18 / 1591.65 | +15.687% / +0.294% | 163.398 → 161.263 ms |
| Q4 | 1077.18 / 1673.59 | 1669.74 / 1673.68 | +55.010% / +0.005% | 161.135 → 159.061 ms |

A and B refer to the corresponding orders in ABBA. Both first controls
are slow. The second pairs show only a small change, below the frozen
gate. System-wide direct and background reclaim counters stay flat
in the eight timing commands. This rules out an increase in those
counters in this window. The cause of the slow initial samples is open.
All four samples per model match each other and the historical recorded
outputs at all 128 IDs. The candidate preserves draft/accept counts
(78/57 for Q2 and 89/67 for Q4). The separate TG1 traces each verify
twelve calls to the selected leaf and unchanged one-row decode geometry.
Keep the four-head route diagnostic.

The 13 GPU commands, frozen CPU review, 93 artifact hashes and independent
retirement checks pass. The local unpack initially used the wrong archive
name. The same verified archive was unpacked after fixing the local name.
Plan `bebc8c14c1bb8e5ecc8562ebced9a737747e6d5a9360acd45437393883bef905`.
Release `e62c86e92a0ec5709eecf5df3f83e3a1ac1e8691a00da4575c246429e6939fc5`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-quad-model2k-20261210-r1/`
and the gfx1151 metadata in `g01-halo-dense-quad-build-20261210-r1/attention-isa-summary.json`.

Plan `e092968d062ddeeffb9e8706fb35ebcf300de7c3b9ff59bd3c8938150b941fae`,
review `062730bbafcdbf44b116e25702237de1151ad06a439ca03aa6419e56ae2b8f49`,
strong `3f89c0bc99a1eae4861e195bc5f5784985f73755b056b61d3b39a76180810e28`,
release `c21a2455324e4e2b6eada9e09d237c9f5c34e151cf2af283d043875500f24f2e`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-finalized-model2k-20261210-r1/`.

#### Static resource check on the verified gfx1151 build

The retained first-chunk code object from `94b38d6d5` reports 92 VGPR,
11,456 bytes of static LDS and zero private segment bytes for dense
triple-head finalization. The separate sparse-capable finalized quad and
six-head kernels report 121/160 VGPR, 17,952/20,128 bytes of static LDS,
and zero private segment bytes. All three are Wave32 with 256-thread
workgroups. The sparse-capable kernels include additional code and
scratch. Their resource counts do not predict the dense variant's
speed or occupancy. The exact dense triple remains the control.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-attention-f32-isa-20261210-r1/analysis.json`
for the code object identity and counted instructions.

### Q4 first-pass and allocation diagnostic

The same original Q4 binary at `6a144ea6b` runs the public core suite with
three independent first-frontier requests in each process. The physical
prompt, TG128 and cache policy match within every run. Compare native
capacity 4,096 with capacity 262,273 and YaRN2. These two settings change
together. The core suite permits repetition. The initial attempt returns
CLI usage exit 2 because the cumulative walk admits one repetition.

| Workload | First PP A / B | Subsequent PP range | Window reclaim pages (kswapd) A / B |
| --- | ---: | ---: | ---: |
| Q4 AR 4,096 native | 1471.0 / 1440.3 | 1591.5–1605.2 | 88,841 / 0 |
| Q4 AR 262,273 YaRN2 | 1137.0 / 577.7 | 979.9–1580.6 | 599,785 / 820,794 |
| Q4 MTP 4,096 native | 1601.9 / 1360.5 | 1600.9–1601.4 | 0 / 0 |
| Q4 MTP 262,273 YaRN2 | 1393.3 / 1343.4 | 1505.9–1589.9 | 664,921 / 464,657 |

All three generated sequences per run match. The large-allocation Q4 AR
loss reproduces with unchanged source in the first sample, and its later
samples can approach short-allocation rates or fluctuate substantially.
Concurrent system reclaim is higher in all four long-allocation commands.
There are no direct scan pages in this scope. The measurements do not
distinguish reserve pressure from model placement, RoPE or unrelated
memory consumers. Neither tuning nor resetting host cache formed part
of the comparison. The matched C1 alpha versus promoted-source check below uses the canonical
physical input through 32K.

Plan `b8e59e7d66ba34c956cb13d35f51f8020e82270a1ead1beae4e43493a6680347`,
review `ad3c8c8adaff8686e98be871a281a77b3080d8ba7067f12e7dbbb82212d5c565`,
61-artifact strong closure
`6cc6aed4a56382c7f866427fa4177a595a9c3991707c51cd0648b5383be94ceb`,
release `46c115b98c62d8c8040297b7dd58c846f1d1313ddaad73ba1a07033f60058eaf`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-allocation-warm-20261210-r2/`.

### Q4 AR published binary replay through 32K

Two ABBA arms per build compare the archived December alpha executable and
`868fa36c6` on the first 32,768 published physical IDs. Both use C1,
PP2048/TG128, capacity 262,273, YaRN2 and forced snapshot restoration between
frontiers. Every restore advances without token replay. All 128 generated IDs
agree in both pairs at every frontier. The table shows harmonic rates and
within-pair PP changes at selected frontiers. The receipt includes all 16.

| Physical frontier | Alpha PP | Current PP | Paired PP change A / B |
| --- | ---: | ---: | ---: |
| 2,048 | 1582.70 | 1495.21 | −5.80% / −5.25% |
| 4,096 | 691.01 | 748.92 | +48.14% / −34.81% |
| 8,192 | 785.27 | 744.80 | +24.96% / −37.07% |
| 16,384 | 681.51 | 880.18 | +23.46% / +37.75% |
| 24,576 | 685.83 | 892.45 | +19.32% / +47.63% |
| 32,768 | 714.54 | 874.59 | +10.21% / +41.05% |

The archived executable's 2K replay differs from the original release
report's 881.06 PP. Within this window the new build loses at the first
frontier, has inconsistent paired results at intermediate depths and wins
both pairings from 16K to 32K. All phase exit codes are zero. System kswapd
scans more pages during the current build's walks (4.018–4.209 million)
than during the alpha walks (3.443–3.447 million). The aggregate page
counts leave attribution unresolved. The 256K range remains open.

See `worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-ar-allocation32k-20261210-r1/`.
Plan `8b46a889dea97cabcf33ee12424aafd866e243bd6ad5778b308117428abaa2bf`,
review `b07622a9ad9423defe079e0bf0eda31b7b25e7335f67ff82a54230ea92ec3129`,
43-artifact strong closure `09f7403b86450cd8e643cb664747507d0d82c05f1e2899e0ec39d31bb90b0f1a`,
release `36f306fa7da293ec3d914f186d9a5f9ee9a31f289657c2bbe92d383e204c289b`.

### Q4 AR integrated fixed-2K repeat

The archived alpha binary and integrated `fb3c37da5` run the same first
2,048 published physical tokens with chunk2048, C1 AR TG128, YaRN2 and
262,273 allocated positions. Both retain disabled serving cache and the
same flags. A separate process for each build supplies an excluded
warmup. Three measured pairs use alpha/integrated, integrated/alpha,
then alpha/integrated order. All eight output streams are exact.

| Arm | PP median, tok/s | PP range | TG median, tok/s | TG range |
|---|---:|---:|---:|---:|
| Archived alpha | 1,034.20 | 910.34–1,249.19 | 24.09 | 22.40–24.69 |
| Integrated | 1,053.30 | 967.38–1,576.39 | 28.53 | 23.60–28.54 |

Paired PP changes are +15.70%, −6.46% and +26.19%. Paired TG changes
are +27.41%, −2.01% and +15.53%. The frozen repeatable-loss test
requires all three PP pairs at or below −3% and is not met. The alpha
warmup reaches 1,572.66 PP. The integrated warmup reaches 961.51 PP.
This confirms wide single-process variability across both binaries.

Observed per-process I/O is 71.7–74.8 GB on measured commands. Whole-command
kswapd scan deltas range from 251,319 to 700,239 pages with zero direct-scan
deltas. The observations include model load and decode. They do not attribute
the timed PP loss to reclaim. The next discriminator retains one model per
process across first and steady PP2048 requests, with prefix reuse disabled.

All commands and the offline replay exit 0. All 83 artifact hashes and both
external release scans verify. Plan
`f929509fc80f1910fcfecb420b56c659fd39ef155c0b5a6f9dd64c819fab3882`.
Release SHA256 `6d74dab09b1a2ec7d00ef3257d14634575ac822cf004e6537fcf7b27c567cd74`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-ar-integrated-repeat2k-20261211-r1/`.

### Q4 AR fixed-2K repeat with a resident model

The same binaries and original input use public `--suite core`. This
preserves the physical PP2048/TG128, C1, chunk2048, YaRN2 and 262,273
allocated positions. Each of four ABBA processes loads once, runs one
excluded first prompt, then runs three measured prompts. All jobs
compute the entire prefix and report zero cached tokens. Durations use
the benchmark's prepared-phase timer.

| Arm | PP median, tok/s | Steady PP range | TG median, tok/s | Steady TG range |
|---|---:|---:|---:|---:|
| Archived alpha | 1,579.97 | 1,552.58–1,588.60 | 28.565 | 28.538–28.582 |
| Integrated | 1,584.23 | 1,580.67–1,588.26 | 28.642 | 28.602–28.653 |

Paired medians change +0.10% and +0.15% PP, and +0.33% and +0.26% TG.
The excluded first alpha prompts measure 1,289.98 and 1,585.41 PP. The
integrated first prompts measure 1,582.41 and 1,589.88 PP. The wider
separate-process samples do not reproduce during steady execution in
this scope. The prepared-phase timer and residency differ from the
one-request corpus-walk protocol. The result qualifies the steady AR
comparison and keeps the cause of the earlier outliers unresolved.

All sixteen 128-token outputs match, including warmups. All commands,
review and offline replay pass. Fifty-one hashes and both release scans
verify. Plan
`f90690a6132bb4644570ba74f36f655cad6392056d32adae26a8fef07d51b249`.
Release SHA256 `f85deb458a2ab29f251c58ecad3ebf693e3a01d2047012352efbd14b552aa176`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-ar-resident-repeat2k-20261211-r1/`.

### Matched Halo C1 release walk through 256K

The integrated candidate `fb3c37da5` replays the December 5 physical corpus
on the original Q2 and Q4 weights. Each AR and MTP run covers 128 frontiers
with chunk2048, TG128, YaRN2 and 262,273 allocated positions. Serving cache
is disabled. PP and TG exclude temporary checkpoint capture and restore.
Each restored frontier has zero replay.

| Model and mode | PP at 2K | PP at 8K | PP at 64K | PP at 256K | TG at 256K | Median PP change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 1,391.54 → 1,565.11 | 1,214.80 → 1,338.50 | 1,086.80 → 1,257.55 | 1,035.80 → 1,115.30 | 29.79 → 29.77 | +5.27% |
| Q2 MTP | 1,513.68 → 1,578.43 | 1,301.24 → 1,297.61 | 1,312.29 → 1,310.27 | 1,183.04 → 1,177.70 | 42.31 → 42.28 | -0.61% |
| Q4 AR | 881.06 → 1,584.45 | 822.30 → 888.94 | 839.39 → 814.07 | 727.35 → 732.86 | 28.17 → 28.11 | -0.14% |
| Q4 MTP | 456.01 → 883.13 | 773.76 → 804.07 | 737.77 → 825.07 | 725.07 → 708.01 | 38.21 → 38.22 | +3.85% |

Rates are tokens/s, shown December 5 → integrated December 10 candidate.
The median covers the relative PP change at every frontier. All 512
output sequences agree with the release, and AR and MTP match within each
model at every frontier. Each cell has one run per build. The integrated
Q4 MTP result starts at 883.13 PP, below the 1,573.43 PP observed with the
previous full-allocation MTP build. The ready-stage kernel plan matches
that run. The two measurements leave build and startup effects unresolved.

The four model commands, masked preflight and frozen review exit 0. The
collector verifies all 38 strong-inventory hashes and two empty retirement
scans. Plan `f122357ff51f4241b654edbf2b0f46bfd41cbc0364171d87e520f1d081f2064a`.
See [all measured frontiers and identities](g01-halo-c1-integrated-walk256k-2026-12-10.json) and
`worktrees/g01-halo-first-chunk/evidence/g01-halo-serving-final-c1-walk256k-20261210-r1/`.

The full-allocation Q4 MTP ABBA repeat measures the prior `2f9f9bf90`
and integrated `fb3c37da5` binaries on the same physical prefix. With one
excluded first-frontier warmup per arm, the measured 2K PP is 1,660.25 →
1,656.52 tok/s (paired changes -0.27% and -0.18%). Decode is 31.678 →
31.676 tok/s. All outputs and draft/accept counts agree. The earlier 44%
single-run PP drop fails to reproduce under the warmed protocol.

The excluded prior-build warmup measures 722.91 PP. Its first measured
walk slows to 744–794 PP at 4–8K. The reverse-order pair differs by
0.03–0.24% across those depths. The observed intervals have zero scanned
reclaim pages. Startup and later-frontier outliers remain recorded. Their
cause remains open. The three slow intervals add 3, 4 and 0 system-wide
major faults and swap-ins. The corresponding integrated-arm intervals
add 0, 2 and 8 while holding about 1,350 PP. The later slowdown therefore
has no consistent association with the retained memory counters. The
next focused run should correlate per-process faults, GPU clock and
power, and elapsed kernel time at the same frontiers. All eight phase
exits, 61 file hashes and two empty
retirement scans pass. Plan
`8d17e580aab4e9bc1157c266dcb509ff80571db219dbfa721e6108705fad3c61`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-mtp-integrated-repeat8k-20261210-r1/`.

The read-only process/GPU telemetry replay repeats the exact Q4 MTP ABBA
and excluded warmups. At 2K the harmonic PP rates are 1,659.94 and 1,660.86
tok/s. Every paired PP difference through 8K stays within 0.33%. The earlier
744–794 PP intervals and slow warmup do not recur. Later frontiers have
98–99% median GPU busy readings and zero observed process major faults and
storage reads. Observations bracket flushed frontiers and include decode.
They establish stable conditions for this replay while leaving the cause
of the historical outlier open. Outputs and MTP counters agree exactly.
All eight phase exits, 67 hashes and independent release pass. See
`worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-mtp-interval-telemetry8k-20261210-r1/`.

### Current Halo C1 release walk through 256K

Current `67bce4242` replays the same original Q2/Q4 physical corpus as
December 5 and integrated `fb3c37da5`. Each phase rate uses PP2048,
chunk2048, TG128, C1, YaRN2 and 262,273 allocated positions. Serving KV
is off. Capture, restore and replay have separate timers. The validated
temporary snapshots replay zero tokens at each frontier.

Each rate is December 5 published → December 10 integrated → current,
in tokens/s. The last column is the median paired difference across
all depths against the December 10 build.

| Model and mode | PP at 2K | PP at 64K | PP at 256K | TG at 256K | Median PP / TG vs earlier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 1,391.54 → 1,565.11 → 1,557.04 | 1,086.80 → 1,257.55 → 1,135.02 | 1,035.80 → 1,115.30 → 1,128.91 | 29.79 → 29.77 → 29.79 | -2.72% / +0.05% |
| Q2 MTP | 1,513.68 → 1,578.43 → 1,590.46 | 1,312.29 → 1,310.27 → 1,292.25 | 1,183.04 → 1,177.70 → 1,164.11 | 42.31 → 42.28 → 43.39 | -1.26% / +2.67% |
| Q4 AR | 881.06 → 1,584.45 → 1,526.38 | 839.39 → 814.07 → 772.66 | 727.35 → 732.86 → 734.29 | 28.17 → 28.11 → 27.59 | -6.15% / -0.18% |
| Q4 MTP | 456.01 → 883.13 → 837.58 | 737.77 → 825.07 → 805.26 | 725.07 → 708.01 → 740.75 | 38.21 → 38.22 → 42.21 | -0.10% / +9.90% |

All 512 output streams match both references. AR and MTP match at all
128 frontiers per model. The two integrated builds have identical
proposal and acceptance counts at every frontier. Current MTP decode
rises by 2.67% Q2 and 9.90% Q4 by median frontier against the earlier
integrated build. Q2 AR has a 25.62 TG first sample with a median TG
change of +0.05% through the full walk. Q4 AR PP falls at 126 of 128
frontiers against the earlier integrated walk. The system-wide Q4 AR
`pgscan_kswapd` total rises from 52.3 to 60.7 million pages, and total
major faults rise from 6,748 to 14,683. These counters cover the whole
command. Attribute the Q4 AR difference using matched repeated windows
with PLE wait and GPU activity aligned to frontier boundaries. One
walk per build observes depth dependence. Repeated trials estimate
variation at the same frontier.

The sealed full-walk replay gives identical reported attention dispatch
at all 128 Q4 AR frontiers and identical final host kernel plan records.
This verifies the recorded route fields. Q4 AR issues 4,143,717 and
4,143,713 buffered read calls, with a maximum difference of two calls
at one frontier. Its median timed prefill increase is 172.69 ms. The
generic preparation counter covers 99.988–99.999% of the prefill timer
in these walks. It measures ticket observation across almost the whole
prefill, so the numerical difference between those timers cannot isolate
PLE wait. Use the private stage-ready and dependency-wait timestamps
for that distinction. See `replay.py` in
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ar-full-walk-attribution-20261211-r1/`.

All four model commands, masked preflight and the frozen review exit 0.
Independent local replay reproduces the remote review. All 38 hashes
and two empty retirement scans verify. Plan
`4fd84e753cb48f876994a93f8301b2f6c422a5792ffdcde18b8afa67afc91980`.
Release `17a9cfdaf41363c92c0c8ddc97d53709af80ffcbc2cf7b0708093b49320bd44a`.
See [all 512 measured frontiers and identities](g01-halo-c1-current-walk256k-2026-12-11.json) and
`worktrees/g01-halo-serving/evidence/g01-halo-serving-final-c1-walk256k-20261211-r1/`.

### Unified Halo C1 release walk through 256K

Each row shows December 5 release → retained `ab45b9fcd` → unified
`795e47d80` in tokens/s. The three builds use the same physical Q2/Q4
corpus, C1, chunk2048, TG128, YaRN2 and 262,273 allocated positions.
Temporary snapshots restore with zero replay. PP and TG exclude
checkpoint capture and restoration. The last column gives the median
per-frontier change from the December 5 release.

| Model and mode | PP at 2K | PP at 256K | TG at 256K | Median PP / TG vs release |
| --- | ---: | ---: | ---: | ---: |
| Q2 AR | 1,391.54 → 1,554.52 → 1,547.36 | 1,035.80 → 1,099.56 → 1,207.83 | 29.79 → 29.73 → 29.78 | +10.10% / -0.21% |
| Q2 MTP | 1,513.68 → 1,599.65 → 1,586.73 | 1,183.04 → 1,171.58 → 1,169.07 | 42.31 → 45.27 → 45.30 | -1.27% / +7.14% |
| Q4 AR | 881.06 → 1,584.07 → 818.28 | 727.35 → 716.35 → 795.11 | 28.17 → 27.93 → 28.13 | +1.58% / -0.02% |
| Q4 MTP | 456.01 → 826.10 → 975.34 | 725.07 → 752.80 → 687.83 | 38.21 → 42.10 → 41.89 | +8.74% / +10.73% |

All 512 unified output streams match the published and retained walks.
AR and MTP agree at all frontiers. Proposal and acceptance counts match
between the retained and unified builds. The raw series preserve lower
points as well as gains. Q4 AR loses 1,209.95 ms on the first prefill
against the retained build and gains a median 6.30% PP across all their
frontiers. Its next three frontiers through 8K also fall 31.69–41.21%,
and the remaining Q4 AR points fall at most 1.33% against the retained
build. Q4 MTP loses 8.63% PP against the retained build at 256K. The
repeated 8K release-allocation comparison kept every paired first-frontier
change within 0.40%. The full walk has one sample per arm per depth. Its
command-wide page and fault totals cannot assign the first Q4 delay to a
specific phase. The [controlled PLE read test](#halo-q4-short-mtp-cold-ple-attribution)
reproduces comparable startup delays under known page-residency changes.

Both masked preflights, all eight GPU commands, frozen review, local
replay and external release pass. All 67 sealed hashes verify and two
retirement scans are empty. Plan
`499fc9a7e39d7600fd19d275de9a044369ee351dbf4c4902d9f7602a7a7457e0`.
Strong closure `94ff58282c8c07ee17ae101c2d58e9dd633dfae136bd43716e9aea73ebddb4a2`.
Release `e8f06d388f5bc7e13bac56d9dbf3aa011c232b02b05d136fa0dca0ff727881ba`.
The independent comparison checks the published CSV against the sealed
raw logs of all 512 published frontiers before comparing current IDs and
rates. Run `python3 compare-published.py` after `bash finish.sh` in
`worktrees/g01-unified-qualification/evidence/g01-unified-halo-walk256k-20261212-r1/`.
[All matched measurements](g01-halo-unified-walk256k-2026-12-12.json).

### Earlier Halo C1 release walk through 256K

The December 10 candidate `868fa36c6` replays the December 5 physical
corpus for Q2/Q4 AR/MTP. Each mode completes 128 frontiers with chunk2048,
TG128, YaRN2 and 262,273 allocated positions. Serving cache is disabled.
The benchmark uses a verified temporary snapshot with zero replay after
the first frontier. Reported PP and TG exclude checkpoint capture and
restore. The full allocation retains its qualified default dispatch.

| Model and mode | PP at 2K | PP at 8K | PP at 64K | PP at 256K | TG at 256K | Median PP change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 1,391.54 → 1,552.73 | 1,214.80 → 1,330.00 | 1,086.80 → 1,189.05 | 1,035.80 → 1,092.22 | 29.79 → 29.81 | +0.88% |
| Q2 MTP | 1,513.68 → 1,517.01 | 1,301.24 → 1,299.52 | 1,312.29 → 1,310.89 | 1,183.04 → 1,184.83 | 42.31 → 42.29 | -0.08% |
| Q4 AR | 881.06 → 1,470.12 | 822.30 → 1,338.71 | 839.39 → 677.45 | 727.35 → 750.16 | 28.17 → 28.16 | -9.78% |
| Q4 MTP | 456.01 → 660.29 | 773.76 → 727.40 | 737.77 → 805.03 | 725.07 → 701.75 | 38.21 → 38.19 | +1.88% |

Rates are tokens/s, shown December 5 → December 10. The median is taken
over per-frontier relative changes, with one sample per build and mode.
Each current output agrees with its publication counterpart at all 128
frontiers. On each model, AR and MTP match across the 16,384 current output
IDs. Q2 MTP PP stays within 0.71% across the two runs at every frontier.
Q4 AR falls 19.29% at 64K and has variable signs across the short and
long portions. The Q4 AR/MTP commands record about 52.4 and 45.3 million
background reclaim pages with zero direct reclaim. The Q2 commands
record zero background reclaim in this window. These are command-wide
system counters. Repeat the affected Q4 AR region with time-aligned memory
observations before assigning a cause or claiming a recovery.

All four commands and frozen review exit 0. The independent collector
verifies 38 file hashes, two empty owned and KFD scans, and release of the
original locks. Plan `5c448abedc763457f4e77a9287b6dcf1283e7bcefd47eebb9e09da0950a39e58`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-default-c1-walk256k-20261210-r1/`
and [all measured frontiers](g01-halo-c1-walk256k-2026-12-10.json).

#### Q4 AR repeat through 64K with memory observations

The follow-up repeats the same published binary and candidate in ABBA
order from 2K through 64K. It retains YaRN2, the full allocation, the
physical tokens, TG128 and verified snapshot restore. The keeper reads
system-wide VM counters at each flushed frontier. An interval includes
prefill, decode and checkpoint work. The first interval also includes
model startup.

| Frontier | Published PP | Candidate PP | Paired PP changes |
| --- | ---: | ---: | --- |
| 2K | 967.08 | 992.73 | +12.54%, -7.57% |
| 32K | 816.45 | 815.42 | +2.40%, -2.63% |
| 48K | 870.35 | 863.94 | +1.38%, -2.89% |
| 64K | 906.80 | 902.69 | +0.98%, -1.94% |

Rates are harmonic means of the two measured samples per arm.
The first order favors the candidate at 13 of the 17 frontiers from
32K. The reverse order favors the published binary at all 17, with a
median candidate change of -4.37%. The median change in the first
order is +0.98%. The 64K harmonic mean differs by -0.45%, compared
with -19.29% in the full 256K walks. Background reclaim spans 5.95
to 8.28 million pages across the four runs. Its rank association with
PP from 32K is weak and changes sign across runs. Reclaim and timing
data remain open as a causal question at longer depths.

All 32 frontiers produce exact IDs across both pairs and use zero
replay. Four commands, the review, 47 file hashes and external release
pass. The memory reduction is `analyze-memory.py` in
`worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-ar-reclaim64k-20261210-r1/`.
Plan `b79f9d56aa00112fc33a4a935408d783e32c4ca79e6d8c933b07c5ef55c167ab`.
#### Q4 AR repeat from a fresh 96K seed through 128K

This ABBA repeats the same binaries, full allocation, YaRN2 and physical
input at deeper frontiers. Each command measures one fresh 96K prefill
and then sixteen 2K increments with verified restores and zero replay.
Keep the initial total separate from the incremental series.

| Frontier and measurement | Published PP | Candidate PP | Paired PP changes |
| --- | ---: | ---: | --- |
| 96K fresh prompt | 1272.71 | 1269.84 | -0.62%, +0.17% |
| 112K incremental | 835.66 | 823.69 | +3.52%, -6.50% |
| 128K incremental | 803.43 | 820.44 | +3.57%, +0.70% |

The sixteen incremental frontiers report median paired changes of
+3.20% and -5.81%, with 11 and 3 positive frontiers respectively.
The opposite direction by order prevents a stable band-wide conclusion.
System-wide background reclaim ranges from 12.37 to 14.43 million pages
across the four runs. Its rank association with PP changes sign between
runs. These samples do not establish which memory traffic caused the
variation. TG at 128K is 27.162 → 27.145 tok/s.

All four commands and the reviewer exit 0. Every 128-ID stream matches
across both pairs and within each binary. All 47 artifact hashes and the
external release check pass. See
`worktrees/g01-halo-first-chunk/evidence/g01-halo-q4-ar-reclaim128k-20261210-r1/`
and its `memory-analysis.json`.
Plan `7a28cc870964f461f6cca32d9c2b198d7ff976d57f47d1f9ad29a8b379a85b20`,
release `3480d406099ace2c620bc71780599259f966b162301a3c10e0ef2c831287fae5`.

### MTP first-chunk diagnostic at the full allocation

`94b38d6d5` compares the dense F32 finalizer off/on in one binary under
capacity 262,273 and YaRN2. Two paired walks per arm use the first 8,192
canonical physical IDs, PP2048/TG128, C1 and forced snapshot restoration.
Separate TG1 traces show exactly 12 first-chunk attention launches. The Q2
sum drops 216.472 → 164.015 ms and Q4 drops 214.077 → 162.466 ms. The old
and new leaves produce exact 128-token outputs and identical proposal and
acceptance counts at every frontier and in both pairs, with zero replay.

| Workload | 2K PP off A / B | 2K PP on A / B | 8K PP off A / B | 8K PP on A / B |
| --- | ---: | ---: | ---: | ---: |
| Q2 MTP | 1053.43 / 1513.17 | 1581.82 / 1579.17 | 1187.38 / 1301.05 | 1301.73 / 1299.12 |
| Q4 MTP | 1537.52 / 1585.83 | 1540.23 / 1655.35 | 816.22 / 1321.35 | 1299.68 / 1318.45 |

Both Q2 first-block pairings improve. Q4's first-block improvements are
0.18% and 4.38%. Later chunks use unchanged attention dispatch and their
variance is retained. Q4 walks record 893,469–1,356,484 background reclaim
pages, while Q2 records zero. The first Q2 control also shows a large PP
outlier with zero reclaim, so the Q4 memory observation cannot explain all
variation. These results retain the large-allocation path as diagnostic.

All 13 measured commands, the review, 94 hashes and the independent release
pass. Plan `62e18b0b1e97c1ef5dc78754773cf9333191c08cd99123422ec3d3ad4f66ecff`,
review `0ffddab45f47b132f5930eec0d83e4eb9523b9ddea23168f2da3a0c5b01b2398`,
strong `c3144d5c90e30fbe620d876125f617caaafea32c03b8854212a128dbfb02b5e2`,
release `417768353dd3cc6b74f94b7ecfc9977e499ccbd8facedb594357eb84faaf1770`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-long-mtp-model8k-20261210-r1/`.

#### Warmed repeat at full allocation and default selection

The repeat uses the same `94b38d6d5` binary, exact original Q2/Q4 physical
IDs, C1 MTP, YaRN2, 262273 capacity, cache off, PP2048 and TG128 through 8K.
One full walk per model warms the system before its paired comparisons.
Warmup output remains in the audit and its timing is excluded.

| Original MTP | First 2048 PP control | First 2048 PP finalized | Paired first-block change |
| --- | ---: | ---: | ---: |
| Q2 | 1517.27 | 1586.58 | +4.192% / +4.946% |
| Q4 | 1586.23 | 1656.90 | +4.381% / +4.529% |

All four timed arms and the excluded warmup per quant match the complete
128-ID sequences and draft/accept counts. Every 4K–8K frontier restores
an actual checkpoint with zero replay. Later Q2 pairs vary by at most
0.37%. Q4 later samples are more variable and their kernel selection is
unchanged. The change qualifies the first physical chunk at full allocation.
The first 8K still contains four separate prompt processing blocks.

Plan `d5e8b35efb8565c08bd45cc1113b607f926a7801198d2b25aa2e83d2491f85e8`, 74 artifact hashes,
review and independent release `0a1fac94da984b1c4467927d253d2d697c428410ded48bfeb2f84ea0e7559f9a` pass.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-long-mtp-warmed8k-20261210-r1/`.
The initial local freeze identified the warmup output argument by position
and rejected it before admission. The corrected freeze uses the flag.

Commit `2f9f9bf90` enables the measured dense leaf for this allocation
as well as the existing 4096 allocation. The policy applies only to
the initial qualified MTP F32 chunk. The two attention launch tests
and source composition test pass.

#### Rebuilt full-allocation MTP default through 256K

The rebuilt `2f9f9bf90` completes both canonical C1 MTP walks. Each has
128 frontiers, PP2048, TG128, YaRN2, 262273 capacity and zero replay.
Every output ID matches both the release and the previous candidate
`868fa36c6`. The two separate TG1 traces each select 12 dense-finalized
first-chunk launches, totaling 163.80 ms Q2 and 167.69 ms Q4.

| Model / physical frontier | Release PP | Previous PP | Current PP | Current TG |
| --- | ---: | ---: | ---: | ---: |
| Q2 2K | 1513.68 | 1517.01 | 1592.96 | 35.61 |
| Q2 8K | 1301.24 | 1299.52 | 1312.11 | 33.80 |
| Q2 32K | 1223.65 | 1223.69 | 1122.53 | 33.40 |
| Q2 256K | 1183.04 | 1184.83 | 1121.12 | 42.33 |
| Q4 2K | 456.01 | 660.29 | 1573.43 | 30.33 |
| Q4 8K | 773.76 | 727.40 | 911.10 | 28.39 |
| Q4 32K | 706.14 | 745.91 | 724.52 | 31.50 |
| Q4 256K | 725.07 | 701.75 | 718.25 | 38.18 |

Across frontiers after the first chunk, median PP changes relative to the
previous candidate are −7.12% Q2 and −0.58% Q4. These are depth samples
from one walk per mode. The comparison establishes the slower observed
Q2 curve and leaves its cause open.

The two walks, two traces, masked preflight and frozen review exit 0.
All 42 artifact hashes and independent release pass. Plan
`ea3c2d6b7c1a69d84b451ffff8e1ce76a32fd6b4d13b710a487d07cf96daafdf`,
strong `5e82ba1f31d8d7d5571cdba9a34289d42e85d3af8c2176bc58ef55a1b4f448e4`,
release `9255f0bedca90f9da2059214e562d195d0d38dad68889ce3b07bab855865c630`.
See `worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-long-default-mtp256k-20261210-r1/`.

The same-binary Q2 ABBA through 32K isolates the first-chunk switch at the
first differing depths. After one excluded warmup, Q2 first-block PP is
1512.23 → 1580.88, with paired gains of 4.26% and 4.82%. At 32K PP
is 1220.64 → 1221.33. All paired deltas beyond 8K stay within 0.50%.
Every output ID and draft/accept count matches and each restored prefix
uses a snapshot with zero replay. Separate TG1 traces verify twelve
first-block launches at 218.47 → 163.87 ms. The slowdown from the unpaired
walk fails to reproduce under the selector change through 32K. The longer
portion of the integrated curve still requires measurement.

Plan `3f017e7ff22705495b3617c021b7d0cd95dfa88a805d170f0d2186ea47891fd2`,
strong `a59541678a08cfe746bb078c95966cf27e671fa652ec53aaa15180028f425cd4`,
release `c7d9585632546be8c18d1922d6e13301d9dc5577f72d440fecfab8eb20d70ee8`.
All eight commands, 60 artifact hashes and independent release pass. See
`worktrees/g01-halo-first-chunk/evidence/g01-halo-dense-long-mtp-repeat32k-20261210-r1/`.

`fb3c37da5` integrates the verified three-head selector into the serving
candidate. The source composition test and GPU-masked bench and server
builds pass. The final C1 plan
`f122357ff51f4241b654edbf2b0f46bfd41cbc0364171d87e520f1d081f2064a`
uses the original physical tokens and archived metric protocol for all four
Q2/Q4 AR/MTP cells. The [completed matrix](#matched-halo-c1-release-walk-through-256k)
records all 512 exact output sequences. See
`worktrees/g01-halo-first-chunk/evidence/g01-halo-serving-final-c1-walk256k-20261210-r1/`.

The sealed short TG1 traces also bound the remaining Halo costs from
the first embedding through the first vocabulary logits. The device span
is 1316.80 ms Q2 and 1244.35 ms Q4 in the three-head controls. Estimated
gaps inside those spans are 7.59 and 7.34 ms. The Q2 routed down and SSM
projection sum to 149.91 and 146.62 ms. Q4 routed gate/up and down sum
to 196.34 and 141.28 ms. These are device timings with fixed launch counts.
R570 already tests the balanced Q2 HC issue-fence variant across 256K
and records a flat model result. Preserve that finding before reusing
the operator. See
`worktrees/g01-halo-first-chunk/evidence/g01-halo-short-mtp-stage-audit-20261210-r1/`.

#### Same-window short MTP attribution against the retained binary

The original Q2 and Q4 weights use identical physical PP2048, chunk2048,
TG128, C1, native RoPE, capacity 4,096 and cache off. Two orders compare
the retained November executable with `fb3c37da5`. Q2 PP pairs are
1,552.81 → 1,587.27 and 1,759.42 → 1,589.46. Q4 PP pairs are
1,855.57 → 654.03 and 1,855.32 → 1,663.93. Both Q4 integrated samples
have flat system-wide direct and background reclaim counters. The Q4 low
sample stays visible as unexplained variation. Output is repeatable within
each binary. Against the archived November stream the integrated binary
differs at 117 Q2 and 16 Q4 positions out of 128.

| Original MTP | Device interval before → after | Replaced attention leaf before → after |
| --- | ---: | ---: |
| Q2 | 1,187.42 → 1,317.34 ms | 41.98 → 164.15 ms |
| Q4 | 1,120.91 → 1,249.92 ms | 41.51 → 161.57 ms |

Each separate TG1 trace spans physical prefill embedding through the start
of decode embedding. It contains 48 routed layers and 12 launches of the
replaced attention leaf. Other device work and idle time account for about
8–9 ms of each increase. No measured memory bandwidth verdict follows
from these traces. All 14 commands, 98 stage hashes and both release scans
pass. The local replay matches the sealed review. Plan
`0a924e8d0b8b8be172e0ffa27f026bb218937915683dafa3b826f0bac1d6acff`.
See `worktrees/g01-halo-serving/evidence/g01-halo-mtp-historic-matched2k-20261211-r1/`.

The complete-tile F32 diagnostic moves the per-key bound out of the
provably full 256-key loop. Q and softmax remain F32. Key/value packets,
dot product order, accumulations and the partial tile path are retained.
At 2,048 rows, 87.55% of valid row/key pairs are in full tiles. The
standalone gfx1151 oracle compares 37,748,736 finite words exactly across
three patterns and all tail lengths. Static LDS remains 11,456 bytes
with zero spills. The source change increases VGPRs from 92 to 94 and
SGPRs from 21 to 31. The first fixture link fails on missing C++ library
symbols and the corrected invocation passes. The synthetic window closes
with 18 artifact hashes and two empty retirement scans. Plan
`cb88321795df95a43eee0227c3b09af9af51a9275f7bb6f7a3d9a66390681a45`.
The original-model scope uses one binary with the complete-tile loop OFF
or ON. Every stream matches the integrated reference, including proposal
and acceptance counts. Both orders improve PP on each model, at +0.04%
and +0.24% on Q2 and +0.25% and +0.34% on Q4. The 12 selected attention
launches take 163.87 → 160.47 ms and 162.39 → 159.28 ms in the separate
traces. TG changes stay within 0.19%. All 13 commands, 93 stage hashes,
local replay and independent release pass. Plan
`6fd18d9f9fb099e0693c7d7ec8600c7d79778dcdefb12f69503037f948216b39`.
See `worktrees/g01-halo-serving/evidence/g01-halo-dense-full-tiles-model2k-20261211-r1/`.

`57132a7b4` selects the measured loop by default only for the first
dense MTP chunk with 4,096 positions. The repository's host attention
launch and source contracts pass in normal and sanitizer modes for the
diagnostic build. The final source composition checks pass. The rebuilt
normal entry point confirms 12 complete-tile launches in both short MTP
traces, with the same first emitted ID. Short AR and long-allocation MTP
have zero complete-tile launches. The R1 long control uses native RoPE
and correctly refuses the allocation before inference. The two valid Q2
traces from R1 are replayed independently. R2 uses YaRN2 for the long
controls and verifies the four remaining cells, 45 artifact hashes and
the independent release. Plan
`ee09eb392c2b9fa1528f0ecf5aa94659cc377521a38a0e1df063dbc132b1a822`.
Most of the short historical gap remains open.

#### Same-order F32 score reduction in short MTP

The gfx1151 DPP leaf retains the F32 XOR butterfly and softmax order. Its
fixed-operands comparison preserves all 37,748,736 finite output words.
The matched PP2048, chunk2048, C1 MTP, capacity 4,096 comparison uses TG128
and cache off. Each model has two pairs. All generated IDs and MTP
proposal and acceptance counts match. Attention sums use separate TG1
traces across the 12 reached launches.

| Model | Median PP, tok/s | Attention kernel sum, ms |
| --- | ---: | ---: |
| Q2 MTP | 1,590.69 → 1,606.74 | 160.616 → 144.577 |
| Q4 MTP | 1,671.44 → 1,693.11 | 160.423 → 143.564 |

All 13 commands, 93 artifact hashes and independent release pass. Plan
`e3e236b82d0c8d0acbc28964a353d3af4b0bcd2ca5b759e484678b8a88d24f3f`.
The masked build of `b0b27a96e` selects 12 DPP launches in short Q2 and
Q4 MTP with no overrides. The short AR and full-allocation YaRN2 MTP
controls select zero DPP launches. Both short MTP first IDs match
the archive. All six traces, 61 artifact hashes and independent release
pass. Plan `5d6f8a3338cd7b7ac053b093ebf5951369149fc884cc9512cb61d1a80566ce1c` and
release `c17da5b58513b30606e4bdc8131783814efc2f092a31022f2c36ce809f2e2887`.

The same-binary short MTP replay with DPP score reduction measures 1,590.69 → 1,606.74 tok/s PP on Q2 and 1,671.44 → 1,693.11 tok/s PP on Q4.
The retained faster Q4 historical path still has a separate recovery gap.

#### Halo F32 attention stage costs and key-load lookahead

The December 11 synthetic gfx1151 fixture reproduces the four-head dense
F32 2,048-row geometry with three input patterns. The timed copy matches
37,748,736 finite output words. Across 3,456 sampled wave intervals, the
score and wave reduction, softmax and rescale, and value accumulation take
49.20%, 11.98%, and 38.83% of the recorded intervals. Across 3,072 complete
tiles, the median stage times are 11.34, 2.00, and 9.02 µs. Tail tiles have a
different split. These are sample-weighted issue intervals and are separate
from both the HIP event timer and full model wall time.

A second fixture issues the next packed K load during the current score
calculation only for complete tiles. It preserves F32 operations and the
partial-tile path. All 37,748,736 finite output words match bit for bit.
Across four ABBA cycles, the control and candidate event medians are
10.819 and 10.370 ms. The median paired latency change is −3.81%. All eight
pairs improve, seven by 3.25–4.45% and the opening pair by 16.34%. LLVM
reports 113 → 114 VGPRs and 37 → 38 SGPRs with 12,544 LDS bytes and no
private segment in either leaf. The compiled object contains a changed
load and wait schedule. The fixture establishes an operator-level result.
If the gain scaled to the roughly 138 ms traced real-model attention sum,
it would save around 5 ms, roughly 0.4% of the whole 2K prompt. The required
follow-up is a same-binary original Q2 and Q4 ABBA with unchanged numerical
precision, matched output IDs and separate dispatch traces.

Both frozen reviews and local replays pass, with 19 and 18 sealed hashes
and two empty external scans per release. Stage scope
`worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-stage-split-20261211-r1/`,
plan `f3e261595b173f3a507f73e331a060597784666ea0a80f0c562473ae8917f95d`,
release `3452f884e8c4a2c026ed655fe93b0d55f095b7e319b2ffcbd38ea19eae1a7a2f`.
Lookahead scope
`worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-score-prefetch-20261211-r1/`,
plan `f76812d887a63387485c555b9eaca7c2a97923627f1c8e3816d9b72f9e704006`,
release `fcab0654dbb3aeab21e69fb28940eb8e904e6395094ef21e1836ef6a09e499b4`.
The local `selected-isa.json` binds the two disassemblies to the frozen ELF.
Replay `python3 review.py remote "$(cat plan.sha256)"` in either scope.

#### Halo original Q2 and Q4 F32 key lookahead at 2K

The private relink of `67bce4242` adds one four-head F32 device function.
All 45 other device objects and all 28 existing functions in the replaced
object match the retained build in device bytes. The new kernel issues a
packed key load one iteration early only for fully valid tiles. It leaves
the numerical order and partial tile path intact. The linked candidate
uses 114 VGPRs and 38 SGPRs against 113 and 37 for the control. Both use
12,544 LDS bytes and zero private memory.

Each original checkpoint uses one 2,048-ID prompt, C1 MTP, chunk2048,
TG128, native RoPE, capacity 4,096 and cache off. Each model has four
unprofiled pairs across opposite ABBA orders. Separate TG1 traces verify
12 expected four-head launches and exclude the opposite leaf in each arm.

| Original model | Control → lookahead median PP, tok/s | Control → lookahead median TG, tok/s | Paired PP changes | Attention sum |
| --- | ---: | ---: | ---: | ---: |
| Q2 MTP | 1,640.09 → 1,646.33 | 36.064 → 36.008 | +14.23%, +0.56%, +0.61%, −0.35% | 139.491 → 132.795 ms |
| Q4 MTP | 1,700.84 → 1,707.58 | 37.016 → 37.016 | −21.24%, +0.52%, +0.71%, +0.29% | 137.700 → 131.461 ms |

The median of the paired PP deltas is +0.59% and +0.40%. The first Q2
control and first Q4 candidate are slow outliers in opposite directions.
Keep them in the reported distribution. The attention device sums improve
4.80% and 4.53%. All 2,048 IDs are exact against the retained continuation
and all draft, accept and decode-call counts match by arm. TG changes stay
within 0.65%. The frozen screen passes for this shape. Before any automatic
selection, cover the actual default selector, AR and adjacent guard cases,
state/recovery and bounded original-weight task quality. This run measures
the short MTP path with the four-head geometry explicitly selected.

All phases and the byte-identical local review pass. The 141 sealed hashes
and two independent empty scans verify. Peak CPU temperature is 94.625 °C.
Plan `4be9b3bc513e996a6fd86302893876cc78ac2c87fd9c3779266cc3bb304ad0c9`.
Release `89e518f2bd7141108268055051b8f7ff494f4ff8121800d73ef1acbcf355e982`.
Registry `45a5ef95d5319193000ca637b62f7b842ca475bf587693c35ed861afce43b988`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-f32-score-prefetch-model2k-20261212-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in the scope.

#### Halo automatic F32 selector and the Q4 configuration gap

The normal `8087834f4` binary compares its default short-MTP path with
`LIE_DIAG_F32_SCORE_PREFETCH=0` on both original checkpoints. The two
paired C1 samples per model use the same physical PP2048, chunk2048,
TG128, native RoPE, capacity 4,096 and cache off. A separate set of
traces confirms 12 short-MTP lookahead launches per model and none
in AR, capacity 4,097, 2,047-token tails or YaRN capacity 262,273.

| Model | Median paired PP delta | Median paired TG delta | Short leaf device sum |
| --- | ---: | ---: | ---: |
| Q2 | +0.325% | +0.058% | 140.40 → 134.95 ms |
| Q4 | +0.171% | −0.354% | 136.23 → 130.31 ms |

Within each model the timing arms and the paired snapshot continuations
match all emitted IDs and speculation counters. The F32 candidate and
its opt-out both reuse 2,048 tokens through the temporary snapshot
with zero replay. The emitted policy label is `snapshot-auto`.

The frozen reviewer exits 1 because both current Q4 timing arms diverge
at token 69 from the archived Q4 output. Input IDs and model metadata
match. The historic private relink used a different binary and explicit
Q4 routed and fused GDN switches. Its Q4 control has 48
`RoutedPairDsHalfWaveKernel` and 96 `RoutedDownPadAliasKernel` launches.
The default control instead has 144 `mul_mat_vec_q_moe` launches and
96 `mul_mat_q` launches in the entire TG1 profile. Its PP is about
609–611 tok/s under both F32 choices, versus about 1,701 tok/s for the
earlier configured control median. The launch difference is the first
configuration lead. The same-binary F32 pair isolates the lookahead
effect. It leaves attribution of the historical Q4 gap and cross-build
task quality open.

All 181 sealed artifact hashes and two empty retirement scans verify.
The frozen review failure is preserved. The supplemental
`python3 paired-audit.py` reproduces the matched pairs and records the
historical environment differences without changing the archived gate.
Plan `d3fc2f70c65879b983ffe3aa74ba8230459bcd6cd988f738e86ad28db39fd806`.
Released registry `ec6a911394e2f82f1189230ece333651bfb0d7bef8804f36c3014afbd1535dce`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-score-prefetch-default-20261212-r1/`.
The next comparison holds the binary, physical history and F32 setting
fixed and changes only the archived Q4 prefill options, with automatic
dispatch left to a separate promotion and correctness decision.

#### Halo Q4 routed prefill configuration isolation

One normal `8087834f4` binary replays the archived original Q4 input
with physical PP2048, chunk2048, TG128, C1 MTP, cache off and native
4,096-position allocation. All arms disable the new F32 lookahead.
Two opposite orders cross the four archived Q4 routing options with
the fused GDN option. Separate TG1 traces verify the reached leaves.

| Configuration | PP A / B (tok/s) | Median TG (tok/s) | First difference from the archived IDs |
| --- | ---: | ---: | --- |
| Default | 611.85 / 608.48 | 38.125 | Token 69 |
| Fused GDN only | 619.55 / 618.57 | 38.100 | Token 69 |
| Grouped Q4 routes | 1,635.61 / 1,642.15 | 37.027 | Exact |
| Grouped Q4 routes and fused GDN | 1,701.36 / 1,697.45 | 36.982 | Exact |

The route factor explains the large difference in this fixed comparison.
It restores 48 half-wave Q4_K gate/up launches and 96 pad-alias MXFP4
down launches. Their sum is 338.93 ms in the route-only arm. The default's
`mul_mat_vec_q_moe` sum is 1,878.11 ms, and the archive-like arms
reduce it to about 7.15 ms for remaining uses. The same 12 F32 attention
launches run in all traces. Fused GDN changes the 36 row-split launches
to 36 panel16 launches and adds 3.37% and 4.02% PP within the grouped
pairs. Its presence does not change the outputs or MTP counters within
either route group. Differing routes give different free-generation
streams and acceptance counts, so the TG differences include workload.

The reviewer, all 93 artifact hashes and both empty retirement scans
pass. Reproduce with `python3 review.py remote "$(cat plan.sha256)"`
under `worktrees/g01-halo-serving/evidence/g01-halo-q4-prefill-config-factorial-20261212-r1/`.
Plan `a28b258328b8f5a443db116ae523b137baccd525f1e57fffdcc2d48ae4dbf0d6`.
Registry `155446ef37027d2f64f1d40f765b5d16ccba5c71151486d37a6e9888c5819d32`.
This reconstructs the earlier configured C1 2K MTP prefill measurement.
The historical AR target, default selection, broader prompt geometry
and task quality have separate exit criteria.

The Q4 quality follow-up uses the same normal server implementation
with the base and combined profiles. Both the AR and the MTP arms
pass exact recall, integer JSON arithmetic and a typed tool call.
All prompts compute two chunks, with 3,051, 3,062 and 3,369 physical
tokens and zero cache reuse. Completion counts and finish reasons
match between profiles. MTP drafts and accepts match per task. The
review checks the emitted tool-call structure without executing it.
All 12 tests, the replay, 58 artifact hashes and both empty process,
KFD and loopback-port retirement scans pass. This bounds quality at
the tested C1 4K capacity. Plan
`0e2e2e9513f229856754c3333e75d7410173da61693347b542e46f9e6e5d4e57`,
released registry
`a3b5c85e264bb3927f274110ac2f46479862310f8055bcc606ba60c7883545b0`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-prefill-config-quality-20261212-r1/`.

The AR follow-up keeps the same original Q4 model, 2,048 physical
input IDs, chunk2048, TG128, C1, F32 selector and 4K capacity. In ABBA,
default PP is 610.02 and 611.15 tok/s. Grouped routes plus fused GDN
reach 1,698.21 and 1,697.20. Both selected runs preserve all 128
archived AR IDs. The default diverges at token 69 in both arms. Median
TG is 29.016 and 28.943 respectively. Those free-generation streams
carry different token histories. The selected trace reaches 48
Q4_K gate/up, 96 MXFP4 down and 36 fused GDN calls, and both traces
keep the 12 F32 attention calls.

The frozen AR reviewer exits 1 because the profiler's output directory
still names the earlier MTP scope. The four misplaced files were
collected separately. The two overwritten kernel traces were
restored from the verified original MTP bytes under the registry lock.
The 93 earlier MTP hashes verify again. The local AR replay applies
the frozen reviewer to its 49 sealed artifacts and four separately
recovered profiling files. It passes. The release checker verifies
both empty retirement scans. The preparation script now pins the
profiler output directory to the active scope.
Plan `ebea36349af5bfbce59cebf370ade20cf7832c736befcb2e4dde22e87d2f001e`,
registry `b40e3cdd57a9b4eccdb18431c5460d83070c834cf360b49c45998e6b9012c7a3`.
Run `python3 replay-recovered.py` in
`worktrees/g01-halo-serving/evidence/g01-halo-q4-prefill-config-ar-20261212-r1/`.
The 4K measurements demonstrate the configuration effect. Qualification
at release allocation and the automatic policy remain separate gates.

#### Halo Q4 profile on the release allocation

Use the first 8,192 physical IDs from the archived release corpus.
The same original Q4 and `8087834f4` binary use C1, chunk2048, TG128,
YaRN2 and 262,273 allocated positions. Both profiles force the same
temporary checkpoint policy and have the same diagnostic F32 setting.
Four frontiers use fresh 2,048-token suffixes. The last three restore
the prior prefix with no replay. The comparison has two unprofiled
pairs per mode.

| Frontier | AR PP default → profile | AR TG default → profile | MTP PP default → profile | MTP TG default → profile |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 588.99 → 1,555.68 | 28.219 → 27.837 | 596.80 → 1,539.19 | 34.594 → 33.324 |
| 4,096 | 538.41 → 1,222.85 | 27.201 → 26.529 | 550.05 → 1,332.86 | 33.232 → 31.948 |
| 6,144 | 545.07 → 1,267.58 | 28.081 → 28.436 | 546.90 → 1,336.76 | 34.668 → 33.885 |
| 8,192 | 526.00 → 1,327.28 | 28.323 → 28.072 | 546.86 → 1,343.71 | 31.571 → 30.927 |

Rates are arm medians in tok/s. All paired PP gains are positive and
range from +104.11% to +176.91%. All 2,048 emitted IDs in the configured
arms match the archived release streams. Both defaults repeat, with
the first differences from the archive at tokens 55, 11, 80 and 21.
The TG timings include different emitted histories and speculative
acceptance. On the full increments the separate TG1 traces reach 48
mixed-width Q4_K gate/up, 96 wide MXFP4 down and 36 fused GDN launches
in each configured profile. The 2,047-token tail traces use a
different F16 route with 48 down launches. All four tails emit the
same first token. The proposed automatic policy leaves these partial
chunks on the previous default.

All commands, the independent replay, 125 artifact hashes and two
empty retirement scans pass. Plan
`f5cf84f1eb731a1c3654adc6241491b575086688568f744eccda77029c77192f`.
Released registry
`b136e7979d48bd56a18a7fd1f2a4f36daee480f80f58e77c1822d2ee5c428984`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-release-walk-20261212-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` there.

The source candidate `912c8b9ec` centralizes the resolved profile in
C17 and selects it for eligible original-Q4 C1 full prefill chunks.
Its envelope is the first native 4K-capacity chunk and aligned full
increments through 8K at release capacity. It preserves independent
legacy overrides and the guarded gfx1151 binding. Four focused host
checks pass in normal and sanitizer builds. The candidate needs
same-binary automatic-versus-explicit hardware proof and the wider
context/cohort quality and timing gates.

The masked provider and both normal clients build successfully. The
linked candidate bench preserves executable and constant sections for
all 54 device objects. Whole ELF hashes differ. The follow-up
`0d2aa5d14` keeps the source recipe specific to gfx1151. The gfx1150
composition excludes it, and all 1,032 gfx1151 source hashes remain
identical to the provider manifest of the already built candidate.
See `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-automatic-build-20261212-r1/`
and `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-automatic-host-20261212-r1/`.

#### Same-binary Halo Q4 automatic selection

At release allocation, four AR and four MTP arms on `912c8b9ec`
have identical output IDs and speculation/decode-call counts for both
explicit and automatic selection. All eight streams match the archived
output at each of the four physical frontiers, 4,096 timed IDs in all.
Each of the eight automatically selected full chunks across the two
TG1 traces reaches 48 mixed-width Q4_K gate/up, 96 wide MXFP4 down and
36 fused GDN launches. Each 2,047-token cold tail reaches none of these
three leaves. The trace proves these selections and the tail guard.

A separate replay compares the complete ordered GPU dispatch signatures
between the older explicit `8087834f4` traces and the automatic `912c8b9ec`
traces above. All 11,956 launch signatures match by symbol, grid and
workgroup dimensions across the eight full chunks. Summed device duration
per chunk differs by −1.24% to +0.76%. This is a cross-build profiled check
of launches between embedding boundaries. It does not measure host-side
waits in the unprofiled same-binary comparison. Run
`python3 compare-full-dispatch.py` in the R1 automatic scope.

| Allocation: 262,273, YaRN2 | Explicit PP, tok/s | Automatic PP, tok/s | Paired PP deltas |
| --- | ---: | ---: | --- |
| AR, 2K | 1,356.81 | 1,114.48 | −28.09%, −3.27% |
| AR, 8K | 1,141.54 | 1,006.64 | +27.55%, −39.14% |
| MTP, 2K | 1,497.22 | 1,214.70 | −27.65%, −8.01% |
| MTP, 8K | 1,119.97 | 1,151.94 | +46.69%, −26.20% |

The table gives medians of two samples. At 2K both paired differences
favor explicit selection. Later differences can reverse across orders.
The available timing arms lack direct file-read and dependency data.
Keep the performance deficit open. Repeat with matched first and
resident requests in the same process, then directly price PLE wait
versus the reached GPU leaves if the difference persists.

The frozen window stopped on its first native-capacity arm. Its input
file contained 8,192 IDs, longer than the 4,096 allocation can admit
with TG128. The CLI exits 2 before inference. All 93 hashes and two
independent empty retirement scans verify. The local subset replay
checks only the completed release-allocation arms and the guard traces.
Plan `497ff5531da65f1ca199d4aaf50563f497b03667ffa90061cd13b38d463e0f57`.
Release `1fc0e71ed75faabdea46da911bcf52cea2198561127bfdb28b41998187d32a21`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-automatic-model-20261212-r1/`.
Replay `python3 review-completed-release.py` from that scope. The native
retry uses the separately verified 2,048 IDs from the historical native
arms, which are exactly the release file's prefix. Its masked CLI test
reproduces exit 2 with the long file and reaches the deliberate missing
model error with the corrected input.

#### Same-binary Halo Q4 automatic selection at native capacity

R2 compares explicit and automatic profiles of `912c8b9ec` at 4,096
positions, native RoPE, physical PP2048, chunk2048 and TG128. All
eight timing processes complete and reproduce all 1,024 archived
output IDs and per-mode draft, acceptance and decode-call counters.

| Mode | Explicit PP / TG, tok/s | Automatic PP / TG, tok/s | Paired PP deltas |
| --- | ---: | ---: | --- |
| AR | 1,700.53 / 28.793 | 1,698.42 / 28.914 | −0.105%, −0.143% |
| MTP | 1,698.94 / 36.612 | 1,701.76 / 36.977 | +0.043%, +0.289% |

Both automatic TG1 traces match the historical explicit trace in
every ordered prefill launch signature, 1,395 AR and 1,396 MTP.
The native route uses 48 `RoutedPairDsHalfWaveKernel`, 96
`RoutedDownPadAliasKernel` and 36 `GdnPrefillFull2048Panel16Kernel`
launches in each mode. Native and release allocation reach different
route kernels. The native timings do not resolve the release deficit.

The frozen reviewer exits 1 because both profiler directories pointed
to the previous owned stage. The four misplaced CSVs were collected
separately. The two changed CSVs in the release-allocation stage were
restored from exact local bytes under its coordination lock and all 93
prior hashes verify again. The native frozen replay then identifies an
incorrect expectation of release-allocation kernel names. The local
native replay corrects those two assertions, compares the full launch
signatures with the archived native profiles and verifies all 73 sealed
native artifacts, the four recovered traces and independent release.
The original failures remain visible. Use
`python3 tools/qualification/check-bench-plan-outputs.py PLAN.json`
from the Halo worktree to check the output paths before submitting the
next plan. The check rejects the frozen R2 plan and accepts the intended
native and resident paths.

Plan `0d404d4bf8909686aab9a5879c4fab07ea6df04628c0a3bbccda46307f0b9aab`.
Release `614bda0a812b78946cedf3e51162c1783cb98c6b940a15d49a85c8bbf914f372`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-automatic-native-20261212-r2/`.
Run `python3 replay-native-corrected.py` in that scope.

#### Same-binary Halo Q4 resident comparison at release capacity

Eight processes on `912c8b9ec` use `--suite core`, physical PP2048,
chunk2048, TG128, C1, YaRN2 and 262,273 positions. Each executes one
first request and three steady requests with zero cached or replayed
tokens. The prepared-phase timer differs from the corpus-walk timer.

| Mode | First PP explicit / automatic, tok/s | Steady median PP / TG explicit | Steady median PP / TG automatic | Paired steady PP changes |
| --- | --- | ---: | ---: | --- |
| AR | 1,592.43 and 1,524.56 / 1,591.52 and 1,591.34 | 1,576.85 / 28.553 | 1,577.12 / 28.538 | −0.28%, −4.77% |
| MTP | 1,619.25 and 1,592.20 / 1,566.05 and 1,657.71 | 1,644.10 / 34.453 | 1,646.86 / 34.538 | +5.91%, +0.01% |

The large 2K gap from the one-request corpus walks does not recur in the
pooled medians. One order in each mode exceeds the declared ±2% steady PP
margin. The slowest steady samples occur in different profiles, 1,381.22
automatic AR and 1,274.35 explicit MTP. This leaves an explanation of the
variability open. A separate observed run uses the same HIP image to
measure the reader dependency for each request.

All 4,096 emitted IDs match their archived continuation. Each mode's
draft, accept and decode-call counts agree across all 16 requests. The
frozen reviewer, byte-identical local replay, 61 sealed hashes and two
empty retirement scans pass. Peak CPU temperature 89.0 °C.
Plan `d5e896c90de2cb811dbc01de9d7d5a2c2d384b24cc0f08ff7fe1885bf45874ab`.
Release `bf690542c6b8963e0bb893f546f1ae0ee123feef790521cfb6257896b351148c`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-profile-automatic-resident-20261212-r1/`.
Run `python3 review.py remote "$(cat plan.sha256)"` in that scope.

#### Same-binary Halo Q4 resident PLE wait attribution

The paired diagnostic repeats the resident protocol with link-only PLE
read and dependency observers. The masked build identity and HIP image
match the unobserved bench. All 32 jobs and every read frame are joined
to the corresponding PLE ticket. Prefill elapsed time, the portion
blocked on read readiness and the stage tail are measured separately.

| Mode | Requests with a blocked PLE wait | Peak blocked wait | Paired steady PP changes | Largest absolute PP delta remainder after measured wait and tail |
| --- | ---: | ---: | --- | ---: |
| AR | 1 of 16 | 46.69 ms | +0.04%, −0.37% | 15.40 ms |
| MTP | 7 of 16 | 430.05 ms | −5.90%, −0.03% | 8.13 ms |

The MTP explicit arm has the longest wait (430.05 ms). The automatic
arm also waits up to 394.41 ms. In opposite pairs the wait changes sign.
Of the 25,472 reads taking at least 1 ms, 25,457 were preceded by a
missing page in the sampled row span. Between PLE submission and
the consumer reaching the dependency there are only 16.48–23.22 ms
on the eight affected requests. This accounts for the observed MTP
spread in these instrumented samples. Attribution of the earlier
unobserved outliers and the cause of page eviction remain open.

A separate replay clips every read interval to its request's blocked
dependency. A read preceded by a sampled page miss is in flight for
at least 99.91% of each of the eight blocked intervals. The median is
99.98%. Intervals are joined by union to avoid double counting work
across readers. This is coverage by outstanding calls and includes
filesystem, worker and scheduling time. Run
`python3 replay-critical-read-intervals.py` in the same scope.

##### Catalog follow-up on reader concurrency

The public catalog's residency-adaptive reader note points to Strata's
first-prompt switch to four threads when sampled expert file pages are
at least 90% resident. In the pinned-RAM follow-up on the same issue,
the improved build also ran fast with the 32-thread profile forced.
That follow-up does not isolate a gain from reducing concurrency.
[Catalog entry](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/mincore-residency-adaptive-stager-threads.md) ·
[Strata issue and follow-up](https://github.com/Niko1221/Strata/issues/1353).

Replay the eight blocked Halo Q4 requests and count overlapping host
`pread` calls inside each dependency wait. All eight reach 32 outstanding
calls preceded by a sampled page miss. At least 24 calls are in flight
for 94.60–99.56% of each wait, with a median of 98.41% across requests.
The mean number of outstanding calls per wait is 29.75–31.75. The last
read ends 28–42 µs before reader readiness. Four affected requests see
all pages resident on over 90% of observed calls and still block for
46.69–89.39 ms.

The LIE figures describe in-flight syscalls and per-call page masks.
They do not measure NVMe queue depth or estimate physical bandwidth.
Strata's threshold uses sampled expert file pages, a different
denominator. Keep the current reader width while qualifying a change.
A candidate test can compare bounded service on the exact missing-row
set at equivalent residency, or start that service earlier and measure
first-request latency. Cutting the reader to four workers based on an
aggregate warm percentage has no supporting LIE result for these waits.
The data also leave performance on an entirely resident workload open.

Run `python3 replay-reader-concurrency.py` in the same scope. The replay
verifies the plan, strong closure, release and input hashes. Its
`reader-concurrency.json` SHA256 is
`a058d4069fdca6d1132a83241b1f02421881503114049788df768fe00f4697ac`.

The current [C17 prepared-chunk owner](../../../src/core_preparation.c)
already hints one next chunk before binding the current ticket. An
isolated 2K request has no next chunk. The previous async-reader
comparison has opposite-signed pairs under different observed waits.
Measure whether a bounded earlier launch or smaller service time reduces
waits on the same physical pages before proposing a default change.
Keep cold and resident prompts, PP and the first-request time visible so
the cost cannot simply move outside the PP timer.

Both reviews, all 4,096 emitted IDs and execution counters, all 69
artifact hashes and two empty retirement scans pass. Peak CPU 87.125 °C.
Plan `b70a4f7c26f37add40e70320cb8fe493d6d5dfbaf8f8257c9195a8c8ecefb177`.
Release `77b83a722e48ed81886c4fe9f1fd1ec04fdc9d9946d8186cfe337ceccbaaf0d2`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-automatic-ple-resident-20261212-r1/`.
Run `python3 review.py remote "$(cat plan.sha256)"` in that scope.

#### Same-binary Halo Q4 resident PLE row-cache comparison

The sealed dependency capture records all 32,055 unique BF16/160 row
offsets at the first 2K prefill of each process. The cache stores encoded
320-byte rows and rounds the slot count down to a power of two. At 8 MiB
requested the reader has 16,384 direct-map slots. At 32 MiB requested it
has 65,536 slots. A serialized replay of the same sorted row set predicts
4,548 hits (14.19%) and 19,530 hits (60.93%) for a repeated gather. This
model omits intervening decode inserts and concurrent publication.
Run `python3 replay-cache-footprint.py` from
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-cache-resident-20261212-r1/`.

The existing private capacity switch had mixed results in the earlier
Q2 2K–8K study. The new Q4 test compares the two budgets at physical 2K
and release capacity, with the automatic model path in both arms. AR and
MTP are measured in ABBA order with a new process per arm, one first
request and three steady requests. Two separate linked MTP runs count
actual row reads and blocked wait. The first request, steady requests,
and the instrumented read counts retain their separate scopes.
[Prior Q2 study](../../Q2-PLE-CACHE.md#current-c17-comparison--october20-r74).

| Mode | Steady 8 MiB PP / TG, tok/s | Steady 32 MiB PP / TG, tok/s | Paired steady PP changes |
| --- | ---: | ---: | --- |
| AR | 1,582.32 / 28.600 | 1,582.68 / 28.584 | −0.188%, −0.003% |
| MTP | 1,650.87 / 34.504 | 1,648.38 / 34.551 | −0.243%, −0.058% |

Both instrumented first requests read all 32,055 unique rows. The three
repeated MTP gathers have median 28,007 reads at 8 MiB and 13,094 at 32 MiB,
a 53.25% reduction. Both arms have zero blocked PLE wait in these samples.
First unprofiled request rates range from 1,529.73 to 1,655.36 PP. All
paired steady changes stay within 0.25% in PP and 0.33% in TG.
Keep the 8 MiB default. Target the service of missing pages for the
remaining cold-prompt loss.

All 5,120 emitted IDs, execution counts, 80 hashes and two empty retirement
scans verify. Both GPU-masked preflights pass. The frozen reviewer exits 1
because its preflight branch recognizes only the first asset name and
tries to parse the second as a timing phase. The sealed replay recognizes
both asset names and checks their flags and identities. Timing and
numerical criteria stay the same.
Plan `8f87a0588897534b30acec4d727cd42be59e8205af62d8d2eb82fddd8456111f`.
Release `8cdf72a6dcdcd739a33d8df5bd936a670091a9f02d56f4194db66c1e066c2139`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-cache-resident-20261212-r1/`.
Run `python3 replay-review.py` in that scope.

#### Halo Q4 reader comparison with pre-submit page masks

The link-only observer in `d68ac1368` saves exactly which pages a
requested gather needs and which of those pages are resident before
the reader sees the request. The original PP2048/TG128 Q4 MTP inputs
hit the same 34,002 file pages on every request. Their sorted page
IDs match the sealed prior per-read footprint. One relinked
`912c8b9ec` binary carries the same HIP image and toggles only the
existing async backend. The two positive arms each reach 32 rings
and 16,028 batches with zero reader failures.

| First request | Missing pages, synchronous / async | Blocked PLE, synchronous / async (ms) | First-token delta, async minus sync (ms) |
| --- | ---: | ---: | ---: |
| Synchronous first | 303 / 1,649 | 20.95 / 103.85 | +88.00 |
| Async first | 3,383 / 6,336 | 200.67 / 260.90 | +60.45 |

Across the eight paired requests the first-token delta follows the
blocked wait to within 10.11 ms. The page sampling itself takes
22.09–31.93 ms. The steady PP medians are 1,620.61 and 1,543.06 tok/s.
Every paired missing-page set differs, including when both requests
observe the same overall footprint. Treat the rates as diagnostic
and retain the synchronous default pending a matched cold comparison.

The four MTP arms, all 2,048 output IDs, independent review, 41 artifact
hashes and two empty retirement scans pass. The normal and sanitizer
host fixtures each pass all ten observer cases.
Plan `3d890769ab01c3ebee7301411aa951c75275671929952eb50c956adaf130ee23`.
Strong closure `e555d961cd6f558af2456fad49b9ab324692fd372ded91a03fda21adba336a82`.
Release `7faf35c6884ca56c887ceed4430a9592538f2fe5ab1848b39589ee0ea8ac1622`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-current-async-pages-20261212-r1/`.

A CPU-only proof makes two Btrfs reflinks of an owned 512 KiB fixture.
The source has 128 resident pages and both copies have zero. Reading
one clone makes one of its pages resident while the other clone
remains at zero. All bytes match and the source size, mtime and ctime
agree with the starting values. The fixture establishes cache isolation for
that case. The real Q4 cold comparison requires the pre-submit
observer to verify the page set after model loading.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-ple-cold-inode-fixture-20261212-r1/`.

#### Halo Q4 reader comparison with the same cold file pages

The controlled follow-up uses an independent FICLONE inode for each
process, ABBA, one original Q4 C1 MTP request per process, cache off,
physical PP2048/chunk2048/TG128 and the same release allocation and
HIP image. The source and copied header identities verify. All 34,002
required pages are sampled as missing in each first gather. The
backend reaches 32 async rings and 4,007 batches in each positive arm.
Both pairs preserve all output IDs, 77 proposals, 57 accepts and 71
decode calls per request.

| Pair order | PP off → on (tok/s) | TG off → on (tok/s) | Blocked PLE off → on (ms) | First-token latency off → on (ms) |
| --- | ---: | ---: | ---: | ---: |
| Synchronous first | 785.07 → 884.13 | 32.60 → 32.61 | 1,366.64 → 1,084.12 | 2,833.72 → 2,540.11 |
| Async first | 837.54 → 890.88 | 33.01 → 32.42 | 1,210.82 → 1,066.35 | 2,671.72 → 2,520.31 |

Paired PP gains are 12.62% and 6.37%. The first-token savings exceed
the blocked-wait savings by 11.10 and 6.94 ms. The probe itself takes
8.69–10.02 ms. Reflink and header setup, 6.50–7.72 s across the four
private files, and model loading precede the request timers. Shared
extents can still share storage-device caching. The matching criterion
refers to filesystem page residency at submission. The follow-up below
tests uninstrumented timing and warm residency. The affected depth
checks remain pending.

All 512 output IDs, 49 collection hashes, the frozen/independent
review and two empty retirement scans verify. Peak CPU is 80.0 °C.
The external probe also verifies that all four private clone paths
are absent after release.
Plan `0971746941894de1c296211d03fc066588a91b6aa0810311827d326978bd1d94`.
Strong closure `276669581f1df6f16198efadb11ada5ff454b9c6831b0ec1745ee658c39f013e`.
Release `d6db38fc60ed5a46bfd2fa5496dad9aec36579916e4f375b649bde1ef3fc9fe5`.
Registry `b37b33b3c7123178185ae3d90a6d24ac92f10986c951f45f90b72236bde4d711`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-current-async-reflink-20261212-r1/`.
Run `python3 review.py remote "$(cat plan.sha256)"` in that scope.

#### Halo Q4 reader confirmation without per-request probes

Two opposing timing pairs use the same release allocation, original Q4
C1 MTP, physical PP2048, chunk2048 and TG128, and prefix retention off.
Each process uses its own private reflink of the original model bytes.
The timing build omits the page, read and dependency probes. Four separate
diagnostic processes preserve the same HIP image and reader archive.

| First request | PP off → on (tok/s) | TG off → on (tok/s) | First-token latency off → on (ms) |
| --- | ---: | ---: | ---: |
| Synchronous first | 811.94 → 886.30 (+9.16%) | 33.34 → 32.90 | 2,747.54 → 2,534.91 |
| Async first | 848.06 → 758.83 (−10.52%) | 33.40 → 28.68 | 2,636.78 → 2,919.29 |

The six paired repeated requests give pooled medians of 1,652.24 →
1,652.34 PP and 34.537 → 34.514 TG. Maximum absolute paired changes
are 0.226% PP and 0.132% TG. In the diagnostic processes exactly
34,002 pages are missing before the first gather and none are missing in
the paired repeats. Both reader arms issue 32,055 first-request reads
with zero row-cache hits. The async probe pairs increase the blocked PLE
interval from 1,218.26 to 1,709.11 ms and 1,347.13 to 1,874.97 ms.
The earlier cold gains do not repeat, so keep the synchronous default.
Physical storage-device caching remains unobserved.

Host replay verifies matching dispatch summaries. The slower timed
async start also takes 24.71 s to reach readiness against 20.06 s for its
control. Whole-phase VM counters include loading and repeated requests.
They cannot attribute first-request wait to reclaim or device I/O. If
the long-frontier check shows a material PLE wait, sample reader and
device activity at the gather boundary with the same page set. Use a
separate diagnostic arm so the foreground probe stays out of timing.

All 4,096 emitted IDs and speculation counters agree. Independent replay,
86 sealed artifact hashes, eight private-file retirement receipts and
two empty external process/KFD scans pass. Peak CPU is 86.625 °C.
Plan `bc4d2be66dc26ac4ce318be6120fd4eb7fabb742147a7fcc1cf1aa4359a1a9d0`.
Strong closure `db6a4cce78f76ff3f5a14f63ab08be9f688e7bbe4919f79596fb321ccd27669c`.
Release `3dbd6901876569a86878532d85348f5c8933ef831d772e6e7fe51b178964c1d8`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-current-async-confirmation-20261212-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` and
`python3 replay-host-attribution.py` from that scope.

#### Four-head dense F32 attention at fixed 2K

The paired workgroup change shares half K/V loads across four query heads
while preserving the F32 operation order. The original Q2 and Q4 models
use the same `93d388207` bench in both arms, PP2048, chunk2048, TG128, C1,
capacity 4,096 and cache off. Two unprofiled pairs per model and separate
TG1 traces record the exact three- and four-head launch geometries.

| Model | Three heads PP / TG, tok/s | Four heads PP / TG, tok/s | Paired PP change | Attention sum |
| --- | ---: | ---: | ---: | ---: |
| Q2 MTP | 1,611.29 / 35.357 | 1,617.91 / 35.352 | +0.30%, +0.52% | 146.653 → 138.622 ms |
| Q4 MTP | 1,693.96 / 33.695 | 1,700.49 / 33.697 | +0.25%, +0.52% | 143.624 → 138.287 ms |

All eight 128-token streams and all speculative counts match the retained
reference. TG changes stay within 0.06% in each pair. The reviewer confirms
twelve selected attention launches per trace. All 13 commands, 93 artifact
hashes, local review replay and independent release pass. The four-head
path remains opt-in pending checks on the rebuilt automatic selector.
Historical MTP recovery and final task-quality qualification remain open.
Plan `221e66a8646e58a871871b2fa49a5fd7cd99271bd1b758c26261f812d8f2b5c0`.
Strong closure `df1f7cf466f220f28afeaf0e24b4cbfd6c441aa47f45c73e45fa2e95c851dbe6`.
Release `90b7cbcb18cf59f084be5a94ce64459fc25f5984fcbbfdac43ffae2c5be2a78c`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-dpp-head-sharing-model2k-20261211-r1/`.

#### Why short AR prefill trails MTP

The paired short AR and MTP selector traces on `b0b27a96e` use the same
2,048 physical IDs, chunk size, context allocation and cache policy.
Before the first generated token, both modes reach the same 12 attention
layers with different F32 leaves. AR selects `AttentionScalarHeadTriple`.
The MTP-only prefill guard selects `AttentionScalarHeadTripleDenseDpp`.

| Original model | AR attention sum, ms | MTP attention sum, ms |
| --- | ---: | ---: |
| Q2 | 214.707 | 142.622 |
| Q4 | 211.614 | 143.430 |

These are sums of the selected attention kernels in separate TG1 traces.
The throughput comparison requires matched unprofiled runs. The measured
dispatch difference originates in the prefill selector before speculation.
The AR diagnostic in `d94a84592` uses the same dense four-head candidate
within the short allocation. The numerical gate compares full frontier and
continuation logit hashes on original Q2 and Q4, with both launch geometries
observed. Both models reproduce all six first-frontier hashes and the three
greedy or seeded continuation witnesses across fresh and restored state.
The paired programs each dispatch 48 selected attention kernels. Separate
TG1 controls verify twelve four-head calls in default short MTP, twelve
three-head DPP calls with the override, and twelve full-allocation finalized
calls at 262,273 positions. The 11 commands, 93 hashes, independent review
replay and external release pass. The full-allocation AR path needs its
own qualification.
Source traces are in `worktrees/g01-halo-serving/evidence/g01-halo-dense-dpp-default-dispatch-20261211-r1/`.
Numerical plan `89802c8a09b0921bafd0520127079c1c8f98d304cf44a9826c2c27fc037602c5`.
Release `1f7f917d7284b99a6d98834860105f2f7e85b65118ba6fa6a47a2c508c98f62e`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-dpp-head-sharing-ar-oracle-20261211-r1/`.

| Original model | AR control PP / TG | AR shared prefill PP / TG | MTP shared prefill PP / TG |
| --- | ---: | ---: | ---: |
| Q2 | 1,561.05 / 30.59 | 1,662.69 / 30.70 | 1,616.40 / 35.28 |
| Q4 | 1,598.82 / 28.92 | 1,699.26 / 28.94 | 1,701.57 / 33.71 |

The table gives median tokens/s for the same `d94a84592` binary, physical
PP2048, chunk2048, TG128, C1, native 4,096 positions and cache off. Two
AR pairs improve PP by 6.32% and 6.70% on Q2, and 6.15% and 6.42% on Q4.
TG changes stay within 0.41% in those AR pairs. Both contemporaneous MTP
samples per model use the same short attention kernel. All 12 timing streams
match their respective archived 128 IDs and the MTP draft counts repeat.
The old AR prefill deficit disappears on Q2 and falls to 0.14% on Q4.
All 13 commands, 85 hashes, local replay and independent release pass.
Plan `2514764106b4f96153df3439bca9dc277b546e537ee0528405169d29d4c0428f`.
Release `81fb8bd3731585798aefb5411a363c0d71952ef6a477697792a1ccf1d678c703`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-dpp-head-sharing-ar-model2k-20261211-r1/`.

### Rebuilt short default and long-allocation AR control

`195fc3b1d` selects the shared short leaf for both AR and MTP. The first
masked build ended with exit 143. The retry built both clients and passed
the masked build-identity checks. The rebuilt bench launches 12 four-head
attention kernels on each short default arm, and 12 three-head kernels
in the short AR opt-out. The device prefill interval is 1,260.18 ms AR
and 1,281.37 ms MTP on Q2, and 1,222.59 and 1,222.51 ms on Q4.
Separate TG1 captures, 93 hashes, independent review and both retirement
scans pass. Timed AR/MTP throughput above comes from the earlier
unprofiled same-binary comparison.

The physical first 2,048 tokens with 262,273 allocated positions and
YaRN2 still dispatch different leaves. Attention across 12 calls takes
214.56 ms AR versus 162.27 ms MTP on Q2 and 213.51 versus 162.38 ms
on Q4. These first-block results leave later frontiers unqualified.
`ab45d3baf` adds an opt-in AR control for this exact long allocation
and first block. The two launcher contracts and source-composition check
pass on host. The masked build and both client identities pass. Actual
device selection, full frontier and restored logits, and unprofiled timing
remain open for the new control.

Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-dpp-shared-short-default-dispatch-20261211-r1/`.
Plan `c659ab732d4d561ef444ea524ca1c3e3367b143f82080903428e0a1cb27364c8`.
Release `db7dd33939163bd2600d8f78c1eb41a25d87f896ed43238c6fea945b8d2b6add`.

The long AR diagnostic subsequently reaches exactly 12 dense-finalized
launches per original model in the first chunk. Both models reproduce all
16 full-logit frontiers and every 128-token timed output. Separate kernel
traces measure 215.025 → 166.889 ms on Q2 and 214.683 → 161.485 ms on Q4.
In the unprofiled fixed-2K corpus-walk, Q2 prefill improves by 4.32% and
4.71% in its two pairs. Its first control has an unusually low decode rate.
The first Q4 candidate takes 1,373.59 PP / 22.73 TG while the other
candidate takes 1,659.26 / 28.59. Both Q4 controls are near 1,589 PP
and 28.6 TG. The slow candidate coincides with about 149,000 pages
scanned by kswapd versus about 94,000–100,000 in the other Q4 processes.
System-wide counters alone give correlation. Keep both samples.
`worktrees/g01-halo-serving/evidence/g01-halo-dense-long-ar-model2k-20261211-r1/`
retains 93 verified hashes and release
`d808275fb87b156f812f48847e50cd92edf132a01fc1134fc66e5630ec84627c`.

The separate Q4 core-client experiment uses one same-process warmup
followed by one measured cold PP2048/TG128 request in each of four
order-balanced arms. All eight streams reproduce the earlier output IDs.
Measured PP is 1,591.68 → 1,639.12 (+3.19% and +2.77% within pairs).
TG is 28.637 → 28.378, with pair differences of −1.82% and +0.01%.
The first candidate's busy-sample median core clock is 2,817 MHz versus
2,848–2,852 across the other processes. Both pairs retain the PP gain.
The clock and memory data do not isolate the remaining TG variation.
The cold corpus-walk and warmed core-client results retain separate rows.
The local replay verifies 37 hashes, and the external two-scan verification
passes. Scope
`worktrees/g01-halo-serving/evidence/g01-halo-dense-long-ar-warm-q4-20261211-r1/`.
Release `17b0214d2f20d027715c1bc6e1622ba31c757afb12b2ecdbd2636d66d696c4bc`.

The continuation check captures 183,560,284 bytes per arm and restores
2,048 tokens before processing a new 2,048-token suffix. Both original
models preserve the two 128-token output sequences across selectors.
The frozen reviewer assumes one input record and exits 1 after all four
successful workloads. The offline review checks the separate input
records, all 37 retained hashes, actual snapshot reuse and exact outputs.
Independent external release passes. The second-chunk Q4 candidate
sample is slow, around 707 PP, and coincides with more kswapd page scans.
The first-chunk selector is scoped to the zero starting position.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-long-ar-snapshot-20261211-r1/`.
Release `0a57935acdae27d68ee4255c90c8d3c936940e79b143daed0e7672cc17da7499`.

The Q4 cold corpus-walk follow-up uses ABBA through 8K with the same
262,273-position allocation. Every arm restores three checkpoints, and
the four 128-ID sequences agree across arms at every frontier.

| Arm in run order | 2K PP | 4K PP | 6K PP | 8K PP | Pages scanned by kswapd |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control A | 1,288.2 | 1,312.3 | 747.8 | 773.0 | 758,298 |
| Candidate A | 1,008.6 | 1,323.7 | 865.2 | 1,315.8 | 918,476 |
| Candidate B | 1,545.8 | 1,318.8 | 1,303.2 | 1,313.8 | 618,061 |
| Control B | 1,203.9 | 1,265.2 | 1,298.9 | 1,317.3 | 485,608 |

Slow later intervals occur with both selector settings. The 2K cold
pairs disagree (−21.71%, +28.40%) despite both warmed PP pairs improving.
The scope reports no direct reclaim or swap writes. The process-level
kswapd counts indicate concurrent reclaim. It remains unclear how much
that reclaim contributes to individual chunk times. Keep the
long-allocation AR path opt-in pending a reproducible cold result.
All four commands and the reviewer exit 0. Local replay verifies 37
hashes, and the external verifier passes two release scans.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-dense-long-ar-q4-walk8k-20261211-r1/`.
Plan `9632c8d3ef6b81753fef46fdede2f0a5d8915bcc234cd1333ef26725586d20cb`.
Release `c04513ee91d20f1ccd1299769ba861963ae2ce90fe9f3748d1962ce954f1943c`.

A sealed job-level replay over all 16 requests puts the large 6K and 8K
differences inside the prepared prefill timer. The ranges across arms are
1,167.11 and 1,094.61 ms. The maximum combined checkpoint capture and
restore durations are 27.12 and 9.57 ms. No checkpoint replays any token.
The slow cases also have exact output sequences. The VM counters cover
whole processes. Attribute the remaining spread with time-correlated
memory events and device timestamps at each affected prefill, while
keeping checkpoint work outside the timer.
Replay `python3 evidence/g01-halo-q4-ar-checkpoint-timing-replay-20261211-r1/compare-frontier-latency.py`
in `worktrees/g01-halo-serving`.

#### Halo Q4 long-allocation I/O stalls

Four profiler arms repeat the original Q4 C1 AR snapshot walk with the same
`ab45d3baf` binary, physical PP2048, TG128, and YaRN2 at 262,273 allocated
positions. The trace spans each full-chunk embedding through its first-token
vocabulary projection. The owner PP timer exceeds this device interval by
2.13–5.60 ms across all sixteen points. Device time separates the union of
kernel and explicit copy intervals from the remaining gaps. The host samples
use the same monotonic clock and bound the observation to the traced interval.

| Arm and physical frontier | Owner PP, ms | Kernel union, ms | Device gap, ms | I/O pressure some inside device span, ms |
| --- | ---: | ---: | ---: | ---: |
| Control A at 6K | 2,636.96 | 1,572.60 | 1,061.10 | 654.02 |
| First-chunk candidate A at 6K | 1,606.35 | 1,586.97 | 15.87 | 0.00 |
| Control A at 8K | 2,590.30 | 1,562.61 | 1,023.98 | 692.00 |
| Control B at 8K | 1,582.68 | 1,574.53 | 4.37 | 0.00 |
| First-chunk candidate A at 4K | 2,533.29 | 1,555.63 | 974.41 | 594.88 |

The slow cases show roughly unchanged kernel work and up to 1.06 s between
device operations. The large gap follows the same HC combine before PLE
consumption in both selector arms, including the 871.12 ms interval in the
other candidate at 2K. The slow 8K control has zero `pgscan_kswapd` in the
contained samples. The profiler distinguishes the I/O-pressure windows from
whole-process reclaim activity. PSI is system-wide and does not identify a
request or file. The previous [PLE timing witness](../../Q2-PLE-CACHE.md#december-3--original-antirez-q2-and-q4-storage)
measured 938.13 ms waiting for row data inside a 939.93 ms device gap on this
model. All four fresh trace arms log `selected=0 reused=0` for row backing.

All 2,048 output IDs match the archived unprofiled walk. The frozen review,
local replay, 53 artifact hashes and two empty retirement scans pass. The
profiler values are attribution data. Preserve separate unprofiled rates.
Plan `a632149aacba32cf3255ef53988f8aeaa3689f9e0e9963ff9b0b4a81142ef1df`.
Release `9a862073a92a8f1a5850c13ac71ea03d2d32a06091b556d94cebcf86f9cf48b1`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ar-prefill-attribution-20261211-r1/`.
Use the plan-bound `review.py` or `replay-longest-gaps.py` to reproduce the
device intervals from collected traces.

#### Halo Q4 verified PLE backing comparison

Four unprofiled ABBA arms use the same binary and walk geometry. The
first-chunk selector is off throughout. The only arm-specific setting
is the cache root that exposes the existing verified PLE row file.
Each backing arm logs `selected=1 reused=1` with zero copy, validation
and scratch costs at startup. Both control arms read the original GGUF.

| Physical frontier | GGUF PP | Backing PP | Paired PP deltas | GGUF TG | Backing TG |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1,237.88 | 1,366.11 | −12.30%, +50.52% | 28.524 | 27.623 |
| 4,096 | 1,318.11 | 1,224.68 | −7.63%, −6.55% | 28.240 | 27.289 |
| 6,144 | 1,275.36 | 1,222.56 | −6.07%, −2.17% | 28.557 | 28.024 |
| 8,192 | 1,292.35 | 1,261.32 | −4.98%, +0.17% | 28.473 | 28.486 |

Rates are medians of two observations per arm in tokens/s. The
control varies from 893.08 to 1,582.68 PP at 2K. The backing loses
both continuation pairs at 4K and 6K and fails the throughput screen
for this workload. Treat the December 3 backing gain as a separate
receipt. The current unprofiled comparison establishes the storage
choice and performance. Causal attribution still needs per-chunk
blocked PLE time and reader I/O counters for both storage choices.
Keep one verified storage path per subsequent kernel comparison.

All 2,048 generated IDs match the archived output. Peak CPU temperature
is 85.88 °C. Frozen and local reviews agree. All 37 sealed hashes and
both independent post-release scans pass.
Plan `24b1baa6f9ae0268e6d1b819a018a8f15945d06d4eee9b10b4cc4d5eae0cf193`.
Release `e86e3c3061056e2d6fb2a89b468f1229ba71655be4702ed0e153e833afd84518`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ar-verified-ple-backing-20261211-r1/`.

#### Halo Q4 prepared PLE instrumentation and retirement

R1 attached probes to the demand-reader branch. The core walk consumes
prepared rows and the frozen reviewer found zero records on its first
arm. The host relink also omitted the n-gram translation unit's
`LIE_HIP_ARCHITECTURE=gfx1151` definition, so both attempted backing
arms selected the raw GGUF. All four commands exited zero. The failed
review, 37 hashes and independent release are preserved. Release
`536483a0d583568bf0b0c51f855779d93d5fd589b434d16a988c41802066dfae`.

R2 placed the probe in the bench-side static archive. The resulting
binary was identical to the control because the link resolved
`row_stage.c.o` from the provider's `libgufo_core.a` earlier. The run
was started before that host identity comparison was enforced. An
identity-checked request asked the owned keeper to stop. The original
strong closure preserves a KFD client in its first retirement scan.
The second scan was empty and the initial window recorded no release.
Under the original registry lock, the separate late retirement passed
26 artifact hashes, unchanged input metadata and two new empty scans
including the supervisor. It appended a release for this admission
while preserving the failed closure and all original bytes. An
independent verifier confirmed the resulting release. Its scope is
retirement only. Original strong closure
`3b7b9a50527b3e0d4f0d69e0f5abbc5c8c399f0ea436ff052576b61b7bb9559c`.
Late release `07b2678c42ce7988c22f903a9b628bb4bf44bbbed336823321cc865548b1fdd7`.

R3 retains the original n-gram object and relinks the resolved provider
archive. The binary must carry the expected timing marker and differ
from the control, the link map must select the instrumented C17
object, and the HIP image and masked identity must match. This gives
separate queue, ready, dependency wait, copy and reader byte counters
for each prepared chunk. Reader bytes count read returns rather than
physical device traffic.
Plan `347eba4e620f07346531c47b399e6832fa00e32bc18596233008a48162425d30`.
Scopes `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-reader-timing-20261211-r{1,2,3}/`.

| Physical frontier | GGUF PLE wait A0 / A3, ms | Backing PLE wait B1 / B2, ms | GGUF / backing median PP, tok/s |
| ---: | ---: | ---: | ---: |
| 2,048 | 848.14 / 985.34 | 158.41 / <0.01 | 933.26 / 1,504.64 |
| 4,096 | 6.59 / 950.68 | 137.85 / <0.01 | 1,072.33 / 1,266.99 |
| 6,144 | 37.93 / 375.18 | 135.00 / <0.01 | 1,167.83 / 1,253.30 |
| 8,192 | 55.23 / 582.99 | 125.43 / <0.01 | 1,119.25 / 1,261.65 |

For all eight matched differences, the change in owner prefill time
agrees with the change in measured PLE wait within 2.33–17.59 ms.
Copy takes 0.90–2.04 ms per chunk. The stage sees 32,768 row slots per
chunk and the same 29,103–32,055 unique rows at each frontier across
arms. All four processes use the selected buffered reader. The three
continuations improve in one pair and slow down in the other. The
backing is useful for some observed storage states. The stable finding
is that the prefill variation follows the prepared-row wait. The
reader counters alone give no physical SSD traffic or filesystem page
residency. Use the original GGUF for published comparisons, and carry
explicit reader timing when estimating the remaining Q4 compute gap.

All four commands and frozen review exit zero. The local review matches
byte for byte and validates all 2,048 output IDs against the archive.
Peak CPU temperature is 86.25 °C. All 37 artifacts verify and two
external scans show empty owned groups and KFD.
Release `8e7b6392396cb6c84749a3d253c1500444c9daaa5606008bd6ef27255e48bc25`.
Replay `python3 review.py remote "$(cat plan.sha256)"` from the R3 scope.

The independent timing decomposition replays the sealed review and subtracts
only the observed time blocked before PLE readiness. It preserves all 16
original timings. Every sample uses 28,852–32,055 buffered reads of 320
bytes. Subtracting the dependency wait leaves the following range across
the four processes at each frontier.

| Physical frontier | Span of measured prefill, ms | Span after subtracting blocked wait, ms | Median remainder, ms |
| ---: | ---: | ---: | ---: |
| 2,048 | 977.04 | 12.91 | 1,281.85 |
| 4,096 | 943.16 | 13.90 | 1,543.58 |
| 6,144 | 366.86 | 12.81 | 1,564.80 |
| 8,192 | 570.03 | 18.16 | 1,554.39 |

The remainder still includes host and copy work. It does not measure a
no-wait run or give GPU-only throughput. The archive already contains a
possible targeted reader intervention. [R293](../../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ROW-ASYNC-MODEL256K.md)
measured +7.14% aggregate PP with bounded async row reads on an older Q2
C1 build, with some early AR losses. Use the same original Q4 GGUF and
current HIP image in a paired reader test before deciding whether that
mechanism applies here. Independent of the reader choice, the remainder
rises after the first chunk. Keep that depth effect in the device analysis.
Run `python3 evidence/g01-halo-q4-ple-wait-analysis-20261211-r1/replay.py`
in `worktrees/g01-halo-serving` to reproduce the decomposition.

The private Q4 observer now links the existing bounded `io_uring` reader to
`67bce4242`. The link map identifies the instrumented reader and stage
objects and the normal C1 client's HIP image matches byte for byte. The
22 row fixtures pass normally and with ASan, UBSan and LeakSanitizer outside
the restricted runner. The original sandbox runs preserve four real-kernel
`EPERM` failures and the LeakSanitizer ptrace failure. A read-only check on
Halo returns `io_uring_disabled=0`. Neither check establishes model selection.

The original-GGUF 8K replay runs OFF/ON/ON/OFF on the same binary with
PP2048, TG128, full release allocation and zero replay. All 2,048 output
IDs match the short-corpus reference. Both enabled arms execute 15,236
asynchronous batches over 121,881 prepared rows, with 349,184 owned ring
bytes and zero recorded failures. Both controls record zero async work.

| Physical frontier | Buffered PLE blocked A0 / A3, ms | Async blocked B1 / B2, ms | PP gain, paired % |
| ---: | ---: | ---: | ---: |
| 2,048 | 962.99 / 478.17 | 142.90 / 282.13 | +57.51%, +12.64% |
| 4,096 | 1,041.01 / 17.61 | 16.35 / <0.01 | +65.41%, +0.23% |
| 6,144 | 985.52 / 26.86 | 19.79 / 10.42 | +60.30%, +2.48% |
| 8,192 | 939.78 / 22.61 | 18.00 / 13.28 | +58.21%, +3.82% |

Both pairs improve at every frontier. The large gains coincide with
blocked waits removed from the first control. Its four owner-prefill
deltas agree with the blocked-wait deltas within 8.90 ms. In the reverse
pair the deviation reaches 50.62 ms. The raw TG pairs range from −1.82%
to +2.68%. Preserve the measurements as diagnostic evidence. The repeat
uses the first 32K tokens of the canonical release corpus, which differs
from this short input, and keeps the normal launch path pending the
longer prefill, decode and output check.

The diagnostic's open path returns an error when async ring creation
fails. A release selection requires a bounded equivalent buffered path
when optional ring setup fails cleanly, with owned I/O retired before
resources are reused. Existing failure and ownership semantics still
apply after work is accepted. [Reader admission](../../../src/row_reader.c).

All four commands, masked preflight, frozen review, local replay, 37
hashes and the independent release verify. Plan
`05de5849b73ce89b7f6bb6fd75f0174ed16147a4ca6651dd898c610959436c71`.
Release `da40ea1ff581e6ea8e03318021a8e204cb8b2b9cbd7acaffe018b3bcb41267d0`.
Model scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-async-model8k-20261211-r1/`.
Build and preparation
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-async-observer-build-20261211-r1/`.
Host tests
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-async-host-20261211-r1/`.

#### Canonical Q4 prepared-row comparison through 32K

The same observer and original Q4 GGUF repeat OFF/ON/ON/OFF at the
first 16 frontiers of the December 5 corpus. The allocation remains
262,273 positions, C1 AR, PP2048 and TG128. Each continuation restores
its input frontier with zero replay. All 8,192 generated IDs across
the four arms match the retained reference. Each enabled arm records
64,011 async batches, 512,060 rows and zero async failures. Both
controls record zero async work. The four processes report
163.290–163.300 MB of logical reads.

| Pair, buffered to async | PP tok/s | PP change | TG tok/s | Time blocked on PLE, s |
| --- | ---: | ---: | ---: | ---: |
| A0 to B1 | 826.22 → 1,102.76 | +33.47% | 28.070 → 28.304 | 14.503 → 4.435 |
| A3 to B2 | 1,156.46 → 984.11 | −14.90% | 28.289 → 28.088 | 3.027 → 8.042 |

Rates divide total phase tokens by total phase time in each process.
Across the 32 paired frontier differences, subtracting the change in
time blocked before PLE readiness leaves at most 13.502 ms per chunk.
The async reader gains at 16 of 16 frontiers against the opening
control and 3 of 16 against the closing control. Whole-process reclaim
and major-fault counts vary, and the original files sit on Btrfs.
These observations locate the varying time at the PLE dependency.
They do not identify file residency, physical SSD traffic or the
cause of the difference from the earlier software revision.

Keep the async reader diagnostic. First compare repeated buffered
controls on the same canonical corpus and capture PLE-file-specific
residency or I/O evidence alongside the blocked wait. Then recheck the
old and current source revisions with the same observer and storage
conditions. The external catalog's host-gather case includes Qwen3.8
and separates first-touch from resident performance. Its cited filesystem
test covers DeepSeek Engram on other mounts. Treat both as hypotheses
for matching storage conditions while preserving the original GGUF.
[Host row gather](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/model-specific/ngram-embedding-table-off-gpu-async-row-gather.md) ·
[Random pread experiment](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/hardware-os/filesystem-choice-for-random-preads.md).

Preflight, four workloads and review exit zero. The frozen and local
reviews agree. All 37 hashes, model metadata and two independent empty
owned-process and KFD scans verify. Plan
`f9625f0d0900fc030d7b6f6f27c0d8b5a0d993c5e4d2307456583d5ccb0867fc`.
Release `5ea4db891d44792688e1837be4558eed48bd4c557e7dc1db4e15353a17751936`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-async-canonical32k-20261211-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` from that scope.

#### Q4 filesystem residency in the two integrated Halo builds

The private observer relinks the same existing residency and dependency
objects against `fb3c37da5` and `67bce4242`. Both sides retain the
original client identity and the exact device image of their respective
builds. All six CPU fixture cases pass normally and with ASan, UBSan and
LeakSanitizer. The initial restricted LeakSanitizer run fails on ptrace.
The branch comparison shows no changes in the owned row reader, stage
or Qwen storage binding between the two revisions.

ABBA visits the canonical 2K, 4K, 6K and 8K frontiers, using PP2048/TG128,
C1 AR, full release allocation and zero continuation replay. The archived
comparison had a 19.38%, 17.39% and 14.03% current-build PP loss at
4K, 6K and 8K. Both diagnostic builds use the original Q4 GGUF and
buffered I/O. Each `mincore` result describes the requested bytes
immediately before a `pread`. No payload is touched by the probe.

| Arm in order | Reads with all pages resident | Blocked PLE, s | Diagnostic PP, tok/s |
| --- | ---: | ---: | ---: |
| Earlier A0 | 50.50% | 3.181 | 913.07 |
| Current B1 | 97.34% | 0.199 | 1,358.47 |
| Current B2 | 98.77% | 0.071 | 1,385.01 |
| Earlier A3 | 99.46% | 0.022 | 1,397.27 |

Across 510,863 read observations, 63,906 of 63,907 calls lasting
at least 1 ms saw at least one missing page. At 8K the reverse pair
has zero observed blocked PLE time in both arms. PP there is
1,347.60 earlier and 1,346.10 current. At 4K and 6K the reverse pair
differs by 0.23% and 0.10% PP. Across all paired frontiers, the
largest difference left after subtracting blocked wait and the observed
stage tail is 15.89 ms per chunk. The probe adds work and the page
state is observational. These measurements place the early-frontier
variation at missing-page service. The old 4K–8K gap does not recur
at comparable observed page residency. A matched unprofiled
comparison and the deeper frontiers remain open. The observations
give no split between SSD service, decompression and filesystem waits.
[Linux residency snapshot semantics](https://man7.org/linux/man-pages/man2/mincore.2.html).

Both masked preflights, four model commands, frozen review and identical
offline replay pass. All 2,048 output IDs are exact, 46 hashes verify
and both release scans find no owned process or KFD client. Plan
`58d97ddb765b1be09bfc056640adf81098410fd00d0c880f8156aa42026c2c91`.
Release `8831cd34affbca503d60f865605023b04926cff052bff4d06495750c6f4892d5`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-residency-abba-20261211-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in the scope.

#### Metadata-only Halo PLE page manifest through 32K

The retained Q4 header hash binds the original BF16 table's 320-byte
rows and its file range. The unchanged C17 n-gram planner maps the
canonical 32K inputs to row IDs. The first four chunks contain all
510,863 read offsets from the earlier four diagnostic processes.
Each trace covers at least 98% of its corresponding unique row set.
The manifest selects 256 distinct pages spread across the sorted
page set of each 2,048-token chunk.

A read-only `mincore` rehearsal uses a `PROT_NONE` mapping and checks
the owner's file identity before and after the sample. It sees 255–256
of 256 first-8K pages resident, 245 at 16K, and 210 at 32K. The 16
snapshots take 9.27 ms in total. They are observations of cache
state at one instant and do not load model rows. Use the same
manifest outside normal benchmark timers to witness initial file
residency in the next earlier/current comparison. Model allocation
may change residency between the snapshot and actual execution.

Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-residency-manifest-20261211-r1/`.
Manifest SHA256 `8d14f2256d1f483f759de94b5b44ed5e664a2136ecccd327a01c1447a374a822`.

The catalog describes two distinct uses of filesystem residency. Strata
uses it to select read concurrency. The Qwen3.8 qfnx case fills the page
cache and measures PLE gathers after pre-warm. For this G01 comparison,
first measure the normal build pair with passive residency samples before
and after each arm. This keeps the earlier and current builds on the same
storage protocol and exposes residual cache-state differences. If cold
row service remains material in matched samples, compare a bounded hint
for the current chunk's exact pages with the existing buffered reader.
Report load, hint and blocked time separately along with memory pressure.
The donor's thread counts, timing gains and full-table warm-up do not
establish suitable settings for the original BF16 table on Halo.
[Residency-sensitive readers](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/mincore-residency-adaptive-stager-threads.md) ·
[PLE page-cache pre-warm](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md).

#### Normal Halo Q4 ABBA with residency snapshots through 32K

This ABBA compares `fb3c37da5` and `67bce4242` with the original
executables, weights, physical histories, PP2048, chunk2048 and TG128
AR C1. It samples 256 planned PLE pages for each chunk before and
after each process. The samples neither read model payload nor add
work to the inference executable. All 8,192 output IDs match the
retained histories and all continuation frontiers restore without
replay. CPU peaks at 91.5 °C.

| Pair | Earlier PP, tok/s | Current PP, tok/s | Aggregate gain | 2K change | 24K change | 26K change | 32K change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier then current | 1,017.33 | 1,120.10 | +10.10% | −27.22% | +43.89% | +32.29% | +26.00% |
| Current then earlier | 1,130.58 | 1,146.60 | +1.42% | +24.32% | −27.69% | −24.99% | +24.18% |

Aggregate PP divides the 32,768 physical input tokens by the sum of
the measured incremental prefill times. Ten of 32 paired initial
samples fall within the frozen eight-page difference. In the reverse
pair the 24K chunk has 254 versus 255 resident sampled pages before
the processes and 253 versus 254 afterward. At 26K those counts are
256 versus 255 beforehand and 254 versus 256 afterward. The large
losses in these two cases persist despite similar boundary samples.
Those samples cannot see the service of individual rows within a
process. They also leave most pages outside the sample. This result
therefore leaves the cause of the deep-chunk losses open. Repeat the
actual row and dependency observations at the requested depth, as a
separate diagnostic, to measure how much of the difference lies in
blocked PLE time and how much remains elsewhere.

All phases and the frozen and local review pass. All 76 sealed hashes
and both independent empty retirement scans verify. Plan
`6362be0c0d8d42c085c952b23ce7d98b663724deccac089d34e61ac1247ea246`.
Release `b9d0af49fa0760a39c5c36a9deb56180dc7cd7e648c2bae8c3a7ebecad559570`.
Registry `7f6c98e837d08e560365e9dfba8fe0415a5451ea86eaa4cf0013362b287efbde`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-residency-normal32k-20261211-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in the scope.

#### Halo Q4 read-side PLE attribution through 32K

The December 11 Q4 ABBA at the same physical frontiers uses identical
link-only read and dependency observers on the earlier and current
bench executables. Each retains its original HIP image. All 8,192
output IDs match. Signs below are current minus earlier. The PLE
tail column captures the remaining measured stage after PLE readiness.

| Pair | Physical frontier | Prefill delta (ms) | Blocked PLE delta (ms) | PLE tail delta (ms) | Remainder (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier then current | 24,576 | +384.25 | +395.55 | −2.39 | −8.91 |
| Earlier then current | 26,624 | +680.69 | +692.45 | −1.94 | −9.81 |
| Current then earlier | 24,576 | −69.77 | −73.95 | +2.29 | +1.89 |
| Current then earlier | 26,624 | −139.98 | −144.17 | +0.04 | +4.14 |

Of 2,041,208 buffered reads, 235,844 last at least 1 ms. Of those,
235,831 see at least one missing page immediately before the read.
Across all 32 paired frontiers, the median absolute attribution
remainder is 8.12 ms in the first pair and 4.27 ms in the second.
The maximum remainders are 68.02 and 10.42 ms. The deep-chunk
slowdown reverses with the measured PLE wait. These observations
explain the varying critical path and the limitation of the passive
boundary samples. The observers add work, so use the unprofiled
ABBA for performance. The source of the missing-page service time
below the reader remains unresolved by these observations.

The frozen review, local replay, 46 sealed hashes and both empty
retirement scans pass. Peak CPU temperature is 91.375 °C. Plan
`11fbc843dae32cd9eb3eedbff0972c8bd91ee26e8b756d32e209d17d627c744d`.
Strong closure `e2e2c6966ebcdbb2ae55c466035aaf39fe80ef7cc4ee29e89c76f021a56fd19f`.
Release `c035f178875bda22c33828cd9af655863a6c97c2769fad6ce6a3c96c5f961252`.
Registry `b0e9a5f664e4eca5e65e05f32d7edc1d7314eb293c3f5ff307b51906b4e93ec6`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-residency-observed32k-20261211-r1/`.
Run `python3 attribution.py` in that scope after the local replay.

The catalog's PLE warmup proposal also motivates a footprint replay. The
local `page-footprint.py` validates the sealed per-read files and counts
all 4 KiB pages touched by the actual 320-byte reads. Across 64 measured
chunks the median unique page footprint is 132.30 MiB, the maximum is
133.24 MiB, and the maximum set with a sampled miss is 74.20 MiB. The
median overlap with the previous chunk is 1.90% of the current footprint.
The file table spans 95.37 GiB. The same 132.30 MiB is spread over a median
31,851 contiguous page ranges. Allowing gaps of up to 16 pages still
leaves 31,196 ranges and covers 153.58 MiB. Prefer measuring the existing
batched row path and its lead time before adding one hint per range.
At 24K and 26K two runs use essentially
the same page counts but observe sharply different residency, consistent
with the measured wait varying by run order. These are page sets, so they
do not establish physical read volume or an achievable prefetch rate.
They bound a targeted lookahead experiment with explicit launch lead time,
memory pressure and production PP controls. A broad cache warmup is a
different intervention. Run `python3 page-footprint.py` in the same scope.
[Catalog PLE warmup](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md).

A follow-up checked the catalog's Engram row deduplication idea against
the sealed Halo trace. Within each of the 64 measured chunks, every one
of the 2,041,208 completed 320-byte reads has a unique physical offset.
Another within-chunk row deduplication pass would remove zero of these
observed reads. This covers the reached Q4 path and fixed corpus only.
A given file page can still contain several distinct rows. The remaining
question is whether bounded lookahead on the existing reader can make the
required pages resident before the consumer needs them. Keep the staging
budget, actual read and transfer time, blocked wait and PP visible.
Replay `python3 catalog-ple-row-replay.py` in the same scope.
[Engram case study](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md).

#### Halo Q4 long-frontier reader concurrency and extent encoding

An offline sweep clips each sealed syscall interval to the consumer's
blocked PLE interval. Of 64 chunks, 50 have a positive blocked interval.
The median of their blocked times is 159.10 ms. The median share covered
by at least one read with a missing page is 99.968%. The median share
with at least 24 out of 32 readers in a syscall is 98.43%. The largest
gap after the final syscall ends is 0.092 ms. These are host observations
from an instrumented run. They prioritize service time below the reader
over its launch, reader count or completion bookkeeping.

| Current walk, earlier-first pair | Blocked PLE (ms) | At least 24 active reads (ms) | Submit-to-consumer lead (ms) | Time after last read (ms) |
|---|---:|---:|---:|---:|
| 24,576 | 395.55 | 393.08 | 17.99 | 0.032 |
| 26,624 | 692.45 | 690.11 | 17.12 | 0.042 |

The read-side replay finds 7,080 and 12,880 exactly matched row offsets
at the two frontiers. Each is missing before a syscall of at least 1 ms
in the slower walk and fully resident before a sub-ms syscall in the
other walk. Read-only FIEMAP on the same original inode inspects 16 rows
per frontier at evenly spaced ranks by slow-read duration. All 32 sampled
rows sit in Btrfs `ENCODED` extents. Their missing-page times range from
1.000 to 4.572 ms and resident times from 0.32 to 0.93 µs. The file stat
matches the sealed trace before and after mapping. The metadata probe
uses no payload reads, synchronization flag or GPU work.

The follow-up replays the exact 32 row offsets on two byte-identical
4 MiB private fixtures on the same mount. The control clones 32 bounded
128 KiB source ranges before copying their bytes to the two scratch
layouts. FIEMAP verifies encoded extents in one arm and unencoded ones in
the other. `mincore` verifies all 34 touched pages are absent before each
first request and resident before each repeat. Six opposing pairs use the
same 32 threads and row sizes with no GPU clients. Every returned byte
matches. Original metadata is unchanged and the scratch paths are removed.

| Median across six groups per arm | Unencoded | Encoded |
|---|---:|---:|
| Cold group wall span | 0.590 ms | 0.923 ms |
| Cold per-group median syscall | 0.253 ms | 0.498 ms |
| Cold summed thread CPU time | 0.417 ms | 1.308 ms |
| Resident group wall span | 0.492 ms | 0.487 ms |

The encoded group is slower on all six cold pairs. These samples include
host thread dispatch, and filesystem encoding also changes physical layout.
The results establish a repeatable cost in this small cold-read control.
Storage-device cache and block timings remain unobserved, and the fixture
cannot explain every millisecond of the full-model wait or predict PP.
The 24K footprint preflight finds 32,038 distinct issued row offsets in
the union of the four sealed runs. Of those, 32,033 occur in all four.
The initial equality check fails on the five differing offsets and the
replay uses their union. FIEMAP finds 31,433 extents, of which 31,432 are
encoded. They account for 4,119,855,104 logical bytes (3.84 GiB) if
materialized unencoded. Available space at observation is 70,819,500,032
bytes. These are footprint bounds for the observed suffix, excluding
metadata, work setup and any additional rows at the next run. Gate a
matched original-model comparison on verified byte identity, actual
staged space and the reached extent coverage. Retain the original weights
and the synchronous reader while collecting that proof.

From the scope above run `python3 blocked-read-partition.py` and
`python3 select-extent-sample.py`. `probe-extent-flags.py` reads the latter
JSON as its argument on the model host. The released local outputs are
`blocked-read-partition.json`, `extent-sample.json` and `extent-flags.json`.
`extent-encoding-control.py` uses the same probe helpers. The retained
plan is `extent-encoding-plan.json` and the receipt SHA256 is
`a4aec8f3eece0a2df9d610a4f6b2fc9b45e0021d0967dcc48cb596711c2dc279`.
`extent-union-input.py` and `extent-union-probe.py` produce
`extent-union-plan.json` and `extent-union-result.json`. The latter covers
every observed row and has SHA256
`32f569b306ccfaac8fffe1c480c98347e40a7b5fa166fe6041ee374d22b7cb2e`.

#### Halo original Q4 at 24K with private PLE backing encodings

Both private reflinks rewrite the 31,432 selected encoded extents from
original Q4, preserving all 4,119,855,104 rewritten bytes per arm and
the original header and inode. FIEMAP checks the full rewritten spans.
The two layouts use about 7.00 GiB of additional available space at
staging completion. Only the private model page cache is advised cold
before each process. The synchronous reader and all model values stay
fixed. The normal `67bce4242` client runs physical 2K–24K AR C1 walks
at chunk2048, TG128 and release YaRN2 allocation. Every point after the
first restores its previous prompt checkpoint with zero prefix replay.

| Pair order | 24K suffix PP encoded → plain (tok/s) | 24K suffix TG (tok/s) | Summed prefill throughput through 24K (tok/s) |
|---|---:|---:|---:|
| Encoded first | 886.39 → 1,176.41 (+32.72%) | 27.86 → 27.21 | 716.74 → 703.50 (−1.85%) |
| Plain first | 892.52 → 1,177.08 (+31.88%) | 27.51 → 27.90 | 767.29 → 712.99 (−7.08%) |

The final 2,048-token block saves 569.61 and 554.73 ms. The previous
11 prefill calls cost 1,214.79 and 2,993.67 ms more on the plain arm,
so both whole-walk sums are slower. The summed rates exclude restore,
decode and all time outside the prefill timers.

The separate probe pair executes 32,036 reads per arm, of which
31,985 fall within the known extent union. The median syscall falls
from 502.12 to 63.57 µs and the consumer's blocked PLE time falls from
656.20 to 98.66 ms. The plain arm observes 30,533 missing pages against
24,364 for the encoded arm, with 24,363 pages in common. This confirms
the reached storage path and faster service on the targeted suffix.
It leaves the effects of earlier cache activity, physical extent
placement and the exact missing-page set visible. Keep the existing
reader and storage policy. A next isolation should restore the same
22K checkpoint in both arms before the cold target request and directly
verify target residency. Treat recovery of complete cold requests and
long walks as separate acceptance checks.

All 9,216 IDs match the external archive. All 69 sealed artifact hashes,
independent replay, two empty retirement scans and external absence of
both private file copies pass. Thermal peak is 89.75 °C.
Plan `e61cdf437d21af9891fd96734600cb18967703266dce1f353c651c646a62902c`.
Strong closure `32612f94255cf97f0ac885885951103fa94fea4f6a35e6bb1dcb0cb5ec305e84`.
Release `8922ee1b1cc4f4d31655c84ea43bcf56eb04c4f27abd1276727046fe12ac38bf`.
Registry `ea276d3ba52040cc3bf8ba8e414d0bd02f3525b042019cd6fae6f64e4ce66318`.
From `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-extent-model24k-20261212-r1/`,
replay `python3 review.py remote "$(cat plan.sha256)"` and
`python3 prefill-walk-sum.py`.

A sum of the sealed prefill call timers puts the suffix-only experiment
in perspective. If the original prefix time and the observed plain-suffix
time transfer without extra cost, PP through 24K improves by 1.69% and
1.76% in the two pairs. The unchanged-prefix assumption leaves 230–238 ms
of extra work before the modeled improvement drops below 1%. The measured
whole-plain arms add 1.21–2.99 s before the suffix. This calculation
prioritizes preserving the earlier inode and records the gain needed to
justify separate backing. A cold full-prompt run is needed to price
its actual I/O, memory and switching costs. Replay
`python3 phase-local-budget.py | cmp - phase-local-budget.json` in
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-extent-model24k-20261212-r1/`.

#### Halo Q4 24K suffix from one retained 22K checkpoint

Each process captures one original-Q4 checkpoint at 22,528 physical
tokens and restores the same handle for all four AR continuations. The
separate processes reverse the order. The private bench relink retains
the normal `67bce4242` HIP image. Both private layouts preserve the
original bytes. The diagnostic routes only the admitted 320-byte PLE row
reads to the selected backing and disables the reader's row memo. Before
each arm, `mincore` verifies that all 33,947 pages in the selected
manifest are absent from the file page cache. Each continuation executes
34,206 intercepted row reads including decode. Restore consumes 22,528
tokens with zero prefix replay and is outside the PP timer.

| Process order and pair | PP2048 encoded → plain (tok/s) | PP change | TG128 encoded → plain (tok/s) |
| --- | ---: | ---: | ---: |
| Encoded first, opening | 774.00 → 1,190.79 | +53.85% | 27.54 → 27.48 |
| Encoded first, closing | 797.05 → 1,188.47 | +49.11% | 27.54 → 27.08 |
| Plain first, opening | 696.87 → 954.47 | +36.97% | 21.76 → 23.38 |
| Plain first, closing | 702.89 → 954.10 | +35.74% | 22.63 → 22.10 |

All 1,280 output IDs, including both checkpoint witnesses, match the
archive. Peak CPU temperature is 86.125 °C. Both timings and staging
exit zero. The frozen review exits one after equating the completed-call
decode time with the outer benchmark decode time. The corrected offline
review checks the completed-call timer against its matching raw field
and reports TG from the archived outer timer. The original reviewer
failure, both raw clocks and all 35 sealed hashes are retained. External
release verifies unchanged original model metadata, two empty owned/KFD
scans and removal of both private files.

This isolates a local gain with matched prefix, bytes and sampled file
residency. It supports the earlier read-service finding while leaving
physical extent placement and device cache outside the control. The
complete walk above still takes longer with the plain backing. Keep the
current storage policy. A serving candidate must recover complete cold
prompt time, including load or staging costs and memory pressure, and
preserve the early-frontier results.

Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-shared-checkpoint-model24k-20261212-r1/`.
Plan `81f91d5cc45ead1073ff1f94cbd6699c4d5fc7d4206560c7b17ac11599a19ce3`.
Strong closure `05c81c587eb31babdf566f7950d0b917647cdeb0937da5956a3b95e8e6847450`.
Release `e025cc9e6693aff846228b17b2c5591897d67b5f44359c4a5df6014f0a07efff`.
Registry `ed28f74770aa79edcb3df857584d31a22ba5a59a5421c69ed576a0d80b99aa11`.
Replay `python3 review-offline.py remote "$(cat plan.sha256)"` in that scope.

The paired 2K–24K probe archives also price how much of each earlier
chunk the 24K extent selection touches. The rewritten ranges contain
5.38–6.25% of actual PLE row reads through 22K and 99.82% at 24K.
In the earlier instrumented chunks, the plain arm adds 211.12–721.17 ms
to the PLE readiness wait and 209.04–723.23 ms to PP duration. At 24K it
saves 557.54 ms of that wait and 552.97 ms of PP duration. This locates
the observed change in the reader dependency. Different file residency
and physical placement across the processes prevent assigning the early
penalty to the rewritten extents alone. Keep the same original inode for
the earlier chunks in a full-prompt test of phase-local backing.
Run `python3 rewritten-footprint.py` from
`worktrees/g01-halo-serving/evidence/g01-halo-q4-ple-extent-model24k-20261212-r1/`.

### Halo decode on the pinned Halogen prompt suite

The normal LIE server at `195fc3b1d` runs the ten original prompts from the
[pinned Halogen suite](https://github.com/peonist-ai/halogen-flash-server/blob/3accdc2f8e4d51df32df33c88fec21e7a3643e82/tools/eval-prompts.json).
Each model and mode serves two opposing prompt orders at C1, greedy
thinking off, cache off, 4,096 positions and a 256-token limit. The rates
are the means of per-prompt median synchronous executor TG in tokens/s.

| Model | AR | MTP | MTP / AR | Exact text, token count and finish |
| --- | ---: | ---: | ---: | ---: |
| Antirez Q2 | 31.49 | 38.11 | 1.211× | 10/10 |
| Antirez Q4 | 29.64 | 34.69 | 1.171× | 10/10 |

Across those requests Q2 emits 1.883 tokens per measured MTP decode
call at 49.71 ms per call, versus 31.75 ms in AR. Q4 emits 1.971 at
57.39 ms per call, versus 33.74 ms in AR. Draft acceptance is 77.17%
and 80.11% respectively. The standard MTP verifier cycle therefore
spends more per call even as it reduces calls. The engine timing covers
the whole measured call and does not attribute that cost to a particular
kernel. The two longer repetition controls reach 49.59–50.50 TG on Q2
and 40.94–44.64 on Q4 with matched text within each model. Their text
reconstructs the published workload shapes and is treated separately from
the ten pinned prompts.

[Halogen 0.20.7](https://peonist.ai/halogen/docs/performance/#0207-both-checkpoints)
publishes 41.07 → 74.57 TG (1.816×) for v2 and 41.63 → 74.81
(1.797×) for ht43 in its same-release single-request comparison.
Halogen uses its own checkpoints and combines its draft head with prompt
lookup. LIE runs its standard draft policy with lookup disabled and
original GGUFs here. Local access to both Halogen main/draft asset pairs
returned I/O errors, so the comparison uses Halogen's published rates.
Use a separate same-binary lookup arm to measure its contribution in LIE
before assigning the remaining difference to verification or kernels.

All commands, review replay, 54 stage hashes and two external retirement
scans pass. Plan
`91468ee58435f638490be7e1f936b3edbcb8d7270ad048e752b483049fe07558`.
Release `4d79dae55a9dbe02a8d0869b0812e1f9f43afbe6540a52f3c2ef8a3844e19102`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-halogen-prompts-20261211-r1/`.

### What Halogen's faster path changes

The LIE lookup follow-up runs the same original Q2 and Q4 weights and the
same binary in both settings. The code, proof and prose samples gain
0.20–0.87% across the two models. The reconstructed word-repeat sample
gains 3.13–3.21%. The exact 19-token red sample gains 11.23–12.35%.
All 12 model/case cells preserve text, token count and finish reason.
This tests the observed benefit on these cases. It leaves lookup
selection and potential benefit on longer copy-heavy work open.
Plan `d909f4af780611736917f2398fdfee6fa67981e808109a6cce5b478ec0fe8275`,
54 hashes, offline review replay and two independent release scans.
Release `bf614217855b5e4f5c3f08a16c73a7be44a7f8ad85f9785ec77448715d15bfdc`.

The retained Halogen 0.21.0 ABBA keeps its v2 checkpoint, an exact
8,192-token input and cache off. With `HALOGEN_PLD=0`, AR 38.88 rises
to MTP 64.31 tok/s (1.654×) with the same 131 output IDs including
three untimed seed tokens. Both MTP arms record 55 speculative rounds,
one serial counter, and 74 accepted out of 100 neural proposals, with
zero copy and grammar proposals. This uses a different prompt and model
from the ten-prompt LIE test. It establishes a 65.39% MTP uplift in this
case with lookup disabled. The archive is
`worktrees/q4-deepseek41-integration/evidence/halo-halogen-flash-private-prefill-mtp-20261202-r7/`.
[Published confidence gates and verify policy](https://peonist.ai/halogen/docs/FLAGS/).

REA binds the measured 0.21.0 Flash Next ELF to
`ev_cd8b90c14696c556a13b4289091e458dbdfa6f5149b0fdb7a8948126b4be3ef8`
and the 0.22.4 Flash Next ELF from the public Linux/amd64 image to
`ev_ad9efb819721d17c6572305fb0a5aa481a141391c71ef655785efadf4b408d5e`.
The 0.22.4 manifest SHA256 is
`c91a93e828ea74f319bb2cab0906e50f9dc757508bb3fb88c2efaf67fc766090`.
The configured deep native provider is unavailable. Separate LLVM
disassembly and offload symbol inspection find 25 → 50 `k_ht_ring_q`
variants, 36 → 144 routed down GEMV variants and 90 → 360 routed gate/up
variants in the first gfx1151 code object. Sampled kernels contain
FP16/BF16 packed dot products and FP32 accumulation, and the ring sample
contains WMMA and device-side publication. Symbol counts and instructions
show available implementation shapes. The 0.22.4 selection and latency on
these prompts remain unmeasured.

The follow-up REA replay records the public Linux/amd64 0.23.1 Flash Next
ELF SHA256 `4b615a869d849f2cdfabaf7c12150c7fe8c9a6d44725510a5bcc29a071dda7cb`
as `ev_ec5854d54852edd7d02e1088824133b583d1ec56838f7ee758695c3b18a4c189`.
All 642 distinct 0.22.4 symbols sampled across ten families have a byte
match in a 0.23.1 device object. The dense and sparse attention leaves
reached in the 0.21.0 profile also have byte-identical bodies in 0.23.1.
The historical grouped AR ring bodies lack byte matches. Each result
describes the shipped binary. Runtime selection on 0.23.1 is still open.
Its GGUF parser's upper type bound also excludes MXFP4 type 39. Reads of
the retained native Halogen assets on Halo returned EIO.
Replay `python3 replay.py` in
`worktrees/g01-halo-serving/evidence/g01-halogen-rea-20261211-r2/`.

The retained same-Halogen 0.21.0 grouped-kernel AR A/B isolates a
7.9–8.0% gain, about 2 ms per token at equal history. The matched traces
drop 1,286 → 662 dispatches per token. Kernel time falls about 1.24 ms
per token and the interval outside executed kernels about 1.25 ms in the
two profiled requests. The cross-engine 8K profiles also account for about
2.71 GB less logical dense, HC and vocabulary-head weight payload per AR
step in the Halogen checkpoint. Payload differs from measured DRAM
traffic. LIE Q2's routed kernels are faster than Halogen's on that trace.
The common components and launch structure explain more of the recorded
AR gap than the routed Q2 experts do. The short grouped AR traces match
output IDs. The longer unprofiled same-Halogen grouping trial first
diverges at token 99.

For prefill, the same-physical-input 8K traces run 2,048-token chunks
with prefix reuse disabled. Halogen 0.21.0 selects different first-chunk
and sparse attention leaves. The replay compares kernel sums in ms.

| Chunk ends at | LIE Q2 F32 | LIE Q4 F32 | Halogen attention |
| ---: | ---: | ---: | ---: |
| 2,048 | 214.75 | 215.41 | 36.02 |
| 4,096 | 418.74 | 418.41 | 61.99 |
| 6,144 | 425.76 | 421.57 | 62.84 |
| 8,192 | 427.46 | 424.53 | 63.23 |

LIE is `ab45d3baf` with its ordinary device image and a host observer.
On the last chunk Halogen adds 18.06 ms for index, selection, mask and KV
staging. The LIE attention helpers add 7.32 ms Q2 and 7.38 ms Q4.
The reached Halogen leaves use BF16 matrix instructions and F32
accumulation. The sparse leaf consumes staged KV tiles and a selected-tile
mask. Checkpoint precision, arithmetic and attention contracts differ.
The data motivate an ordered F32 sparse candidate on original LIE weights.
The earlier short-default repair qualifies only the first 2K.

#### Early sparse F32 binding control

`e805a549b` ran two orders of the same original Q2 and Q4 C1,
8,192-ID corpus walk with PP2048/TG128, native RoPE, 16,384 positions and
temporary snapshot restore. All 32 continuations matched their
corresponding 128-ID witness. The two candidate device profiles each
reached 12 baseline three-head attention leaves per chunk and zero
compaction launches. The PP differences are consequently both-arm
fallback variation. The 8K medians are 1,334.93 → 1,333.71 Q2 and
1,361.30 → 1,357.28 Q4 tok/s. All commands pass. The reviewer
summarizes reached leaves and the trace shows the experiment missed
its candidate execution criterion.

The diagnostic guard used a compilation macro defined only on
`attention.hip`. It compiled out of the host executor despite source
composition passing. The missing selector string in the built client
confirms that diagnosis. `a58d88327` uses the composed F32 head-pair
marker verified for the optimized gfx1151 build. The retry requires
the compiled selector in both clients and proof of the compact reader
and mask-compaction dispatches on all three sparse chunks.

The first scope verifies 77 artifact hashes, replays its review and
passes the two external retirement scans. Plan
`c7d20e274e7d9c8c1e37c480dc27ec1c9cc26e77240d6ea13da0cd6f0c5023cb`.
Release `08812c06ca2a2ee804d48edfb482f2c401a09688b80be6b4ba90a313ec2c0dc7`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-early-sparse-f32-model8k-20261211-r1/`.
The original saved and canonical EOS inputs were recovered from the
October run. Their file and physical-ID hashes verify. The live replay
against the corrected route is prepared and remains unrun.
[October numerical witness](q2-eos-f32-attention-gpu-2026-10-10.json).

The repeat at `a58d88327` verifies the compiled selector in the bench
and server. Both device traces actually launch 12 compact readers and
12 mask compactors per sparse chunk. The first chunk retains its 12
baseline attention launches. All 32 output-ID streams are exact.

| Frontier | Q2 incremental PP control → compact | Q4 incremental PP control → compact |
| ---: | ---: | ---: |
| 4,096 | 1,352.48 → 1,347.95 | 1,372.58 → 1,369.46 |
| 6,144 | 1,343.66 → 1,342.77 | 1,364.95 → 1,366.20 |
| 8,192 | 1,338.53 → 1,337.75 | 1,358.44 → 1,359.43 |

Across both orderings the sparse PP changes range from −0.62% to
+0.22%, with different signs by model or depth. The last compact
attention leaves sum to 427.43 ms Q2 and 422.20 ms Q4. The corresponding
mask compactors add 0.84 and 0.82 ms. The compact route still spends
over 419 ms per sparse chunk in the reader on both originals. Its
separate preprocessing accounts for less than 1 ms per sparse chunk.
Keep this route opt-in. The next attribution should isolate data
reuse and synchronization inside an ordered F32 attention tile.
The prepared EOS replay is required before a future default change.

The repeat verifies 77 artifact hashes, reproduces its review offline
and passes two external release scans.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-early-sparse-f32-model8k-20261211-r2/`.
Plan `ecd67e2171ee88cafad350466294c08c6bef334a7826c334b4e8df95f3d1b8db`.
Release `c644e321c0fb92ce2f5dbaadc992ff72b9eab498d506f6a8cf172fedb9362909`.

#### Ordered DPP reduction in the Halo bitmap reader

`7ec0a90ac` replaces the lane exchange in the score sum with DPP and
cross-half permutation. The XOR order and F32 arithmetic are retained.
The compiled gfx1151 benchmark retains 128 VGPRs, zero scratch and the
same LDS and barrier metadata. Static `bpermute` sites fall from 185 to
125 and the new kernel has 48 DPP and 12 permutation sites.

The GPU fixture agrees on 37,748,736 finite words. The saved and canonical
original-Q2 EOS witnesses both preserve full logits, first argmax 760 and
all 16-token streams across the full and split-at-9,475 runs. The review
checks fresh, restored and capture-only frontiers. All 73 hashes verify.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-bitmap-dpp-eos-20261211-r1/`.
Release `28afe8914609d3f5baac83298be85073524d5d82f12750551c75e77de83eb68c`.

The original Q2/Q4 C1 AR ABBA uses four successive PP2048 windows with
TG128, native RoPE, a 16K allocation and verified temporary checkpoints.
All 32 output streams match. Separate traces confirm 12 new bitmap leaves
in each sparse chunk and the original dense leaf in the first chunk.

| Frontier | Q2 incremental PP control → DPP | Q4 incremental PP control → DPP |
| ---: | ---: | ---: |
| 4,096 | 1,346.40 → 1,390.69 | 1,368.78 → 1,418.62 |
| 6,144 | 1,339.90 → 1,381.35 | 1,362.35 → 1,409.85 |
| 8,192 | 1,336.19 → 1,376.65 | 1,357.02 → 1,399.94 |

At 8K the traced attention leaves sum to 430.50 → 381.46 ms Q2 and
427.99 → 376.38 ms Q4. The end-to-end TG changes across pairs remain
within 0.43%. The release and local replay verify 93 hashes.
`f36ea9034` restricts automatic selection to the qualified 16K allocation
and three early sparse frontiers after bitmap admission. The rebuilt AR
entry points reach that path and the exclusion controls preserve the
original bitmap reader. At the same allocation MTP still uses generic
attention. The frozen reviewer assumed it would reach the bitmap reader
and exits 1. Offline replay verifies actual dispatch, exact paired IDs,
85 hashes and independent release. Last-chunk attention is 377.43 ms AR
versus 676.67 ms MTP on Q2 and 375.42 versus 668.54 ms on Q4. These traces
establish a prefill route difference and motivate the matched MTP test.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-bitmap-dpp-model8k-20261211-r1/`.
Release `dc3b66027e72c6db5fa4985095c59f06d5e768c9adb99f03f9dfe3336ccf11b3`.
Normal-entry scope `worktrees/g01-halo-serving/evidence/g01-halo-bitmap-dpp-default-device-20261211-r1/`.
Release `62decf81a9fa15c307fe7094e94a9fa7822447192acbb1e51de7c2ac626139aa`.

#### Restore the F32 prefill route in Halo C1 MTP

At 16,384 allocated positions the automatic MTP helper rejects every
chunk, although the F32 route is qualified separately at the short
4,096-position and long 262,273-position allocations. A same-binary
`f36ea9034` ABBA compares generic MTP with
`LIE_DIAG_QWEN_MTP_C1_F32_PREFILL=1`. All eight timed requests use
original weights, the same physical corpus IDs, C1, PP2048/chunk2048 and
TG128. Later chunks restore a temporary checkpoint and perform zero
replay. Persistent prefix caching is disabled.

| Frontier | Q2 PP generic → F32 | Q4 PP generic → F32 |
| ---: | ---: | ---: |
| 2,048 | 1,399.43 → 1,513.59 | 1,457.52 → 1,582.97 |
| 4,096 | 1,154.95 → 1,362.40 | 1,194.64 → 1,417.08 |
| 6,144 | 1,135.76 → 1,352.92 | 1,177.51 → 1,405.32 |
| 8,192 | 1,132.93 → 1,349.03 | 1,170.72 → 1,385.25 |

At 8K both paired PP changes are positive, +18.75% and +19.40% on Q2
and +19.71% and +16.94% on Q4. Median TG is 34.510 → 34.529 and
33.265 → 33.394 respectively. All 32 MTP output streams match per
model/frontier and have the same counts of draft and accepted tokens.
The retained AR pair has identical output IDs at the same four inputs
for each model. These fixed-input checks establish output identity for
the scope. Real tasks and fresh or persistent-cache continuation are
separate quality gates.

The four separate TG32 traces show twelve dense F32 kernels in chunk
one and twelve sparse DPP kernels in each later candidate chunk. The
8K attention sum falls 673.50 → 381.64 ms on Q2 and 670.71 → 377.83 ms
on Q4. The control traces show twelve generic leaves per chunk. Replay
matches the frozen reviewer byte for byte. All 93 artifact hashes and
both independent release scans pass. The candidate is diagnostic. The
next decision is whether to qualify a bounded 16,384-position automatic
selector and preserve the existing short and long guards.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-f32-sparse-model8k-20261211-r1/`.
Plan `204971a436484fee3a9fc28cdbb0300186f32b264c2730d5e94c4a4ffa1698f9`.
Release `6b402db395d28439985f564b8e3e41feabf498639f084f7b347ae2f21135cf63`.

`cbc66df95` enables exactly the measured dense first chunk and the
three sparse chunks at the 16,384-position allocation. The host test
reproduces the excluded path on the parent. The two host workspace
configurations, the source contract, native ASan/UBSan/LeakSanitizer and
the masked clients pass. The source change is included in the F32
recipe digest used for SSD state compatibility.

The first device scope exits after the profiler succeeds because the
monitor incorrectly requires a server child receipt for it. The fixed
scope verifies six original-model traces. Both default models select
dense F32 followed by sparse DPP. Explicit opt-out and the adjacent
allocation preserve generic attention. At 8,191 tokens the last
2,047-row chunk also preserves generic attention. Default and opt-out
match all output IDs and speculation counters. The last full chunk's
attention sums are 671.44 → 378.68 ms Q2 and 673.78 → 374.92 ms Q4.

Four server processes answer the fixed recall and late-correction tasks.
The exact repeated prompt reuses 6,240 RAM tokens with zero prefill.
The edited prompt with cache trim and alignment explicitly disabled
has no compatible captured boundary and performs all 6,244 tokens of
cold prefill. The frozen review fails that partial-hit criterion. The
offline analysis verifies this miss and the preceding dispatch and
quality cases. Independent release verifies 108 hashes and two empty
scans.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-f32-16k-default-device-20261211-r2/`.
Plan `41c3a8d50539802dbfe800083f2314aace38b08ed23b5261c664cb90c9e8ead3`.
Release `60ec3abf02f3c4217dbb02a6ede1de7267c634b5f0e692a9f12ae43b6b340074`.

R3 restores the default cache capture trim and alignment in the test.
Both original Q2 and Q4 restore all 6,240 tokens with zero
prefill for exact repeats. A later correction restores 6,144 tokens and
computes 100 new ones. The full and partial paths agree across default
and opt-out runs and satisfy the task answers. Four server processes and
the frozen review exit zero. The independent replay matches exactly and
all 54 artifact hashes and both release scans verify.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-f32-16k-default-cache-20261211-r3/`.
Plan `67fd49422449b764800afe6bc60a0e177084ae65a479fc6535d58364e4a6f7fc`.
Release `898292ee664b8e864473624eccf76059b93a55de1c7c90c09bc72ca247b687a1`.

#### Related verifier path

The composed LIE provider uses vector verification for ordinary greedy
chains of two or three rows and permits up to eight with experimental
lookup. Several single-row decode optimizations require
`!session.mtp_enabled_` in the executor, even in an MTP session's
one-row fallback. Wider verification, rejected rows and fallback can
therefore pay different costs. This is a source restriction, with
device timing per width still open. Measure the target, predictor and
rollback on the same token history, then qualify shared numerical leaves
where the state and arithmetic contracts agree.

REA inventories, ISA samples and the replay of the retained and new
measurements live in
`worktrees/g01-halo-serving/evidence/g01-halogen-rea-20261211-r1/`.
The lookup experiment is in
`worktrees/g01-halo-serving/evidence/g01-halo-halogen-lookup-20261211-r1/`.

#### Target width and rejection cost

The 20 matched requests per model from the ten-prompt test save 2,402
executor calls on Q2 and 2,522 on Q4 with MTP. At the observed mean AR
call cost those savings are 76.26 s and 85.10 s. MTP's mean call cost
adds back 48.83 s and 61.45 s, respectively, yielding net savings of
27.43 s and 23.65 s. This accounting closes against the recorded decode
times. The pooled rate ratios are 1.203× and 1.159×. The table above
uses the mean of per-prompt medians.

The December 1 original Q2 C1 observer at `b324f5b46` provides an
independent device breakdown at 8,192 physical input tokens and 32
generated tokens. Both arms emit the same 32 IDs. The replay derives
each target width from the embedding grid, assigns device activity by
HIP submission correlation and reconciles the recorded draft counts.

| Target and outcome | Cycles | Median wall ms | Median target kernel ms | Median predictor kernel ms | Median commit kernel ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR, one row | 32 | 36.75 | 33.72 | 0.00 | 0.00 |
| MTP, one row | 2 | 48.74 | 34.77 | 1.64 | 0.00 |
| MTP, two rows, accepted | 13 | 50.63 | 43.46 | 2.40 | 0.02 |
| MTP, two rows, recurrent restore | 4 | 62.26 | 44.88 | 2.22 | 1.07 |

Relative to the 13 accepted cycles, the four restore cycles add 14.15
ms of mean wall time. The union of kernel and memory-copy intervals
inside each cycle accounts for 2.32 ms of that difference. The
remaining 11.83 ms is outside the recorded device intervals. Trace
overhead, history differences and host work may contribute. In the
current composed source, greedy speculative commit downloads the
selected logits row and drains the stream in `Executor::Rollback`
even when all rows are accepted. The lookahead path can scan the row
and catch up the predictor. These are candidate costs for the next
measurement.

Probe a fixed history on the current provider with ordinary AR,
singleton MTP fallback and matched greedy verification at widths two
and three. Use the existing fixed-depth control, verify actual widths,
and record keep/reject, draft head, target, restore, frontier download
and host intervals. Match output IDs at the compared boundaries. This
historical TG32 trace reaches width two only. Q4 and current-device
cost remain open. Use a separate unprofiled comparison for throughput.

Replay with `python3 evidence/g01-halo-mtp-cycle-accounting-20261211-r1/replay.py`
from `worktrees/g01-halo-serving`. The two source plans are
`91468ee58435f638490be7e1f936b3edbcb8d7270ad048e752b483049fe07558`
and `56cf5c3f546802b099363e9d89530602e1e468b6ff4777516de41367c7f00e61`.
The replay output SHA256 is
`92dada6275e6ab69da1fde07ea2f5474707e4a5d8792c00fede1f23fbfe14db1`.

#### Current provider fixed-width verification at 8K

The `ab45d3baf` C1 observer changes only host marker ranges. The
packaged HIP image is byte-identical to the ordinary bench and the
GPU-masked build identity matches. The first local build-info probe
could not resolve `libglog.so.2`. Verification succeeds with the
retained local SDK library path. The native Halo build-info also
passes.

The six device arms use the archived 8,192 physical input IDs, four
2,048-token prefill chunks, a 16,384-token capacity, 96 output tokens
and cache disabled. Q2 and Q4 each match all 96 generated IDs across
AR, forced depth two and forced depth three. Embedding geometry and
per-cycle positions verify the actual widths reached. Match cycles
by their base position and identical preceding IDs. The pairs below
also require every row accepted in both cycles. These are profiled
durations, with a separate unprofiled throughput check.

| Model | Matched bases | Median target GPU time, two → three rows (ms) | Mean added routed-expert kernels (ms) | Mean added HC and small GEMM kernels (ms) | Mean added dense Q8 matvec kernels (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 14 | 43.57 → 51.96 | 3.76 | 2.69 | 0.69 |
| Q4 | 15 | 48.54 → 60.77 | 5.75 | 3.39 | 1.23 |

The full target family sums reconcile mean additions of 8.44 ms
and 12.12 ms. Mean wall time rises by 12.22 ms and 26.17 ms,
respectively, of which 1.50 ms and 10.30 ms fall outside the union of
traced GPU kernels and copies. Q4 width-three needs further
attribution for those intervals. In the separate rejected cycles,
median recurrent restore kernel time is 1.04–1.32 ms. The singleton
MTP observations number one or two per arm and include startup or
budget-bound cycles. Keep these out of steady single-row comparisons.

The six profiles and reviewer exit 0. The independent scope checks
retire all owned groups and GPU clients in two scans. The archive
verifies 79 hashes, and the local reviewer reproduces the remote
result byte for byte.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-width-device-20261211-r1/`.
Plan `c830e119ba72aa1dc0bde6a619d2477964b2581a3590122c24fcf404bf1385a6`.
Release `bd8e17acaf2c929c9436220032bf30ac9acc34301156ec5bbaf1407ede13fca8`.
Run `python3 target-family-replay.py` from the scope for the exact
family reconciliation.

The uninstrumented bench uses the same fixed input, settings and
ordinary device image. Each process runs one excluded warmup and two
timed requests. Q2 uses ABBA, and Q4 uses BAAB. All 24 output streams
match their corresponding AR witness. Prefill below measures the
complete 8,192-token prompt.

| Model | Prefill, depth two → three (tok/s) | Decode, depth two → three (tok/s) | Paired decode differences | Accepted/drafted, depth two → three |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 1,182.31 → 1,179.49 | 34.57 → 34.31 | −0.68%, −0.97% | 40/55 → 50/89 |
| Q4 | 1,224.78 → 1,223.52 | 31.85 → 29.32 | −7.91%, −7.93% | 42/52 → 50/89 |

This input does not benefit from forcing depth three. Retain the
existing automatic selection policy. Improve the reached routed and
HC work and measure the extra host intervals in Q4 before making any
policy change. The measurements compare forced settings at one
history. Automatic depth selection across other workloads remains a
separate check.

The eight trial processes and reviewer exit 0. Peak CPU temperature
is 88.63 °C. Local review reproduces the remote result over 61
verified hashes. Independent release passes.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-width-warm-20261211-r1/`.
Plan `e314c1380522febbd56ce37504bd3b51bd625595cd57b8b26abc82c46b1e26c7`.
Release `f4570a8a340244854c8ffbe4aa056de85ca01413c0e6f8013bdbf558288bc1e9`.

#### Grouped routed work in the Halo Q4 verifier

At `3c50df754` both arms run the same binary on the retained 8,192 physical
input IDs, chunk2048, C1, forced MTP depth three, TG96 and cache disabled.
Two timed requests per process follow one warmup in the four ABBA processes.
Whole-prompt PP is 1,229.84 → 1,226.70 tok/s. Per-pair PP changes are −0.66%
and +0.02%. Native TG is 29.326 → 32.624 tok/s, with +11.24% in each pair.
All streams match the 96 original AR IDs. Each timed and traced request
records 89 proposals and 50 acceptances. The opt-in is still experimental.

The two separately profiled requests verify the hardware path. After the
four prefill chunks, independent Q4_K gate/up launches fall from 6,540 to
108 and grouped gate/up launches rise from 49 to 4,321. Together those
families sum 547.87 → 456.16 ms. MXFP4 down falls from 6,569 to 2,297
launches and 287.58 → 230.94 ms. The small GEMM family falls from 438.33
to 329.95 ms, including the grouped router. These device sums include
the reached decode work and are distinct from the native PP and TG timers.

All eight scope phases exit 0. Local review reproduces the remote result
over 53 verified artifact hashes and independent retirement verifies the
release. The first collection call used a path where the collector expects
the label. The corrected read-only collection succeeds without repeating
GPU work. Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-c1-q4-routed-model8k-20261211-r1/`.
Plan `ec858fc45ac6bc62c8b9bb43be24b2ba6749ae243f043f681078b6e6514cb2c7`.
Release `1a0d891f5d2f29a48d09c0445ff89edcb39dcd61e459786f9267f3e591a2a947`.

The ordinary HTTP server from the same source and Q4 weights then compares
AR, adaptive MTP control and adaptive MTP with the opt-in grouping.
Each process serves a warmup and two opposite orders of the ten pinned
Halogen prompts plus three repetition controls. The means of per-prompt
median executor TG on the ten original prompts are 28.763 AR,
35.368 adaptive MTP control and 38.875 grouped MTP tok/s. That is a 9.92%
gain over the MTP control and a 35.16% gain over AR on this workload.
The per-case gains over MTP control across all 13 cases span 7.41–13.93%.
Mean executor PP on the ten upstream prompts is 190.14 → 190.25 tok/s.
These are short rendered HTTP prompts and the fixed-2K prefill baselines
above apply to a different workload. All 13 cases preserve exact HTTP
message, completion length and finish across AR and both MTP arms.
Proposals, acceptances and decode-call counts match between MTP arms.

Both masked preflights, the three serving workloads and the frozen
review pass. Offline review reproduces the remote result over 44
artifact hashes. Two external scans verify release and empty KFD.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-mtp-c1-q4-routed-serving-20261211-r1/`.
Plan `28febd791a4679876e4f2356256170e906b7b30144390f5ed2f3144165a82bcd`.
Release `59c3a7e6d5f1d149e5b686141befcb1e9ec7d7194136f777028514f70c5f7fba`.

The normal selector at `184907e74` uses that grouped path for the C1
text device verifier at two or three rows. At physical 8K, chunk2048,
cache off and TG96, the adaptive A/B reaches 31.363 → 34.014 TG
(+8.44% and +8.48% in the two pairs). Whole-prompt PP is
1,231.36 → 1,227.00 (−0.66% and −0.02% in the pairs). All ordinary runs
match the original 96 AR IDs, with 57 proposals, 43 acceptances and
53 decode calls in each.

Separate traces show 42 → 2,778 grouped Q4_K gate/up launches and
5,297 → 65 independent gate/up launches after prefill. For host checks,
both settings retain the same 42 grouped and 5,297 independent launches
with matching output and speculative counters. The source gate restricts
admission to one text sequence and excludes prompt lookup and vision.
Live SSD reuse and broader modes have separate coverage. The recipe and
the diagnostic opt-out contribute to the SSD numerical identity.

The two source contracts, masked clients, 69 artifact hashes, offline
review and independent release pass. Scope
`worktrees/g01-halo-serving/evidence/g01-halo-mtp-c1-q4-routed-default-model8k-20261211-r1/`.
Plan `882721f4e4441e2b2b1e7b057b6f02c14fe798297eb9f183cfacf0399fc11d6f`.
Release `f78efb53338d4ac2b66039d02daa5e40960888e39b57fb9966251f5fac39537b`.

#### Halogen MTP comparison and LIE implementation

The grouped verifier described above is LIE's implementation of grouped
target work on its original Q4 layout. It is selected by default in
`feature/g01-halo-serving` for the measured C1 device verifier. Its
scope is two or three verification rows. The adaptive HTTP comparison
measures +9.92% over the previous LIE MTP path on Halogen's ten prompts.
The branch has direct dispatch and matched output evidence. The Halogen
0.21.0 1.654× retained result uses its own checkpoint and a different
input, and remains a separate reference.

On Q2 the matched 8K width probe assigns 3.76 ms of the added target
kernel cost at width three to routed experts and 2.69 ms to HC and
small GEMMs. Forcing depth three lowers Q2 TG from 34.57 to 34.31.
Lookup does little on the mixed sample. The next decode comparison
should test grouped Q2 target work at the existing adaptive widths
and keep proposal budget, restored state, physical IDs and cache
fixed. Assess recurrent restore and host frontier waits independently.
The Q4 verifier result does not qualify Q2, cohorts or CUDA.

#### Inference Techniques catalog review

The public catalog at `eae24f705385ac425f33048988bb196db53dc083` contains
823 technique notes and one index under `techniques/`. The
CC0 designation covers its original material. Upstream code and
models retain their own terms. The following entries inform the
existing G01 work without adding a runtime dependency.
[Catalog](https://github.com/lxe/inference-optimization/tree/eae24f705385ac425f33048988bb196db53dc083),
[notice](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/NOTICE.md).

The small-width verifier case study reports faster target verification
after switching to decode kernels, yet misses its full-cycle break-even
gate on the donor's host-resident MoE. Apply the same accounting on Halo
to the reached Q2 verifier widths. Measure draft, target and commit over
one complete cycle and normalize by committed tokens. Reconcile grouped
dispatches and any rereads against expert-route bytes before attributing
the cost to the weight format. The donor's hardware and acceptance
threshold are specific to its experiment.
[Small-width verifier](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/verify-on-multitoken-decode-kernels.md) ·
[Executed-route byte accounting](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/price-moe-floor-from-timed-routing-bytes.md).

Decode rounds between cold prompt chunks are a diagnostic comparison
for FAIR and SWEEP under the G01.C exclusivity contract. The catalog
includes a cadence experiment on other engines with a different service
policy. Its pause and latency metrics are transferable to the existing
G01 test matrix.
[Prefill cadence and decode latency](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/prefill-batching/prefill-cadence-vs-decode-latency.md).

A separate mixed-step experiment on eight H200s finds that a local
decode gain can be offset by prefix eviction and recompute on later
turns. This motivates an additional check of the existing G01.C cache
guard. When replaying staggered cold prompts and exact continuations,
record the requested and restored frontier, wait before admission and
the physical tokens recomputed on the next turn. Keep the existing
cold-prefill exclusivity contract and interpret the donor numbers only
within its own memory policy and model.
[Mixed-step cache case](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/speculative-riders-cold-chunk-lru-eviction-trap.md).

Weight precision remains a separate constraint. The catalog's BF16
hi/lo router reports finite approximation error despite the title's
use of “exact.” A different entry demonstrates bit-exact BF16 storage
round trips but reports a slower exact kernel once out-of-window
exponents are handled. Preserve the existing FP32 values and check
ordered route IDs on real inputs when screening a low-level change.
[Router numerical scope](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md) ·
[Lossless codec counterexample](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/gemm-gemv/bf16-11bit-lossless-codec-escape-cliff.md).

The same-model PLE rewind entry is a useful follow-up to the existing
per-row MTP rollback path. It rebuilds the accepted conv history from
pre-step state and retained conv inputs. Its claimed memory savings use
a 16-row snapshot layout and its speed effect is unmeasured. Price the
actual writes and waits at LIE's two or three reached rows before changing
the state owner. A useful fixture would compare every retained PLE history
word and the next proposal after the first or second draft is rejected.
This keeps PLE history rewind distinct from GDN and predictor-state
restoration. [PLE rewind case study](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/ple-conv-history-rewind-by-recompute.md).

The composed Halo source captures one nine-position PLE history with
10,240 F32 values per position. In the two- and three-row C1 verifier
the explicit serial PLE snapshots copy one or two such histories,
360 or 720 KiB of payload respectively. A partial commit adds one
history copy back and restores the n-gram window. The separate exact
serial verifier copies up to 108 MiB of F32 recurrent state per
captured boundary across its 36 linear layers, before convolution
state. These are source-derived payloads for the named paths.
Measure reached copy durations and critical-path waits before
trading either snapshot for recomputation.

Two transfers now have original-weight results. Grouping the Halo Q2
gate/up work raises adaptive MTP decode from 34.509 to 35.194 tok/s with
identical output IDs and acceptance counts. On Spark Q4, coalescing the
MXFP4 down reads preserves logits and token IDs, but lowers PP2048 from
491.78 to 485.59 tok/s. That change was reverted. The separate aligned
Q4_K gate/up path gains 11% at fixed PP2048 and stays selected. Treat the
fused GEMM crossover as an operator-specific hypothesis. Use the actual
route-group histogram and device traffic to separate load, reconstruction
and multiply costs on the current Q4_K and MXFP4 leaves before selecting
another kernel change.
[Halo adaptive timings](#halo-q2-adaptive-grouped-gateup) ·
[Spark aligned gate/up](#spark-original-q4_k-aligned-gateup-transport) ·
[Spark down transport rejection](#spark-original-q4-mxfp4-down-transport-rejection).

The catalog is useful as a source of discriminating experiments. Three
checks apply directly to the remaining G01 evidence:

- **Q2 MTP.** Evaluate each verification width on matched output IDs
  using total cycle time and committed tokens. The real Q2 target replay
  already shows how full acceptance can make the three-row path faster
  while the actual three-row policy loses throughput. Audit predictor
  inputs at the first proposal after cold start, exact restore and
  rejection before altering the depth policy. Use the same GGUF's
  effective RMS scale and an independent FP32 activation check to
  separate a state or input mismatch from intrinsic acceptance.
  [Local replay](#halo-q2-target-only-verifier-replay) ·
  [Predictor input check](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/mtp-input-contract-oracle-check.md).
- **Halo Q4 long prefill.** The catalog's staged-reader notes reinforce
  measuring the file-page state where it matters. At 24K and 26K the
  matched LIE differences follow the blocked PLE wait in both orders.
  Use the known upcoming row ranges to price any bounded staging test.
  Record the warmup time, peak shared memory pressure, and read wait
  separately from prompt throughput. A full table warmup or the donor's
  fixed I/O thread counts need independent capacity and timing evidence.
  [Local read-side measurement](#halo-q4-read-side-ple-attribution-through-32k) ·
  [Reader concurrency replay](#catalog-follow-up-on-reader-concurrency) ·
  [Catalog residency note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/mincore-residency-adaptive-stager-threads.md) ·
  [Catalog PLE warmup note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/offload-memory/background-page-cache-prewarm-mmapped-tables.md).
- **Halo 2K attention.** Check compiled loads, waits, and register
  pressure before attributing an overlap benefit. The local four-head
  F32 fixture now measures a 3.81% median paired latency reduction with
  exact output words when it looks ahead by one packed key. Carry this
  result only to a short original-weight A/B at the same precision and
  with exact generation checks. The H200 FP8 results cover a different
  device, attention geometry and execution phase.
  [Local F32 screen](#halo-f32-attention-stage-costs-and-key-load-lookahead) ·
  [Catalog rejected variants](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/attention-kernels/verify-attention-negative-results.md).

| Technique | Application and next discriminator |
| --- | --- |
| Verify width priced by actual routed work | Record the unique expert count per layer, number of repeated routes, verified rows, draft and target GPU time, host waits, and committed tokens. Reuse the current 8K fixed-history Q2 widths two and three. Compare a grouped narrow IQ2/Q2_K path against the same AR reference before changing the adaptive controller. The current Q2 width-three cost already rises 8.44 ms in matched target kernels. [Expert grouping note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/moe/unique-expert-dedup-token-grouping.md) · [HybridSpec](https://arxiv.org/abs/2611.04055v1) · [EVICT](https://arxiv.org/abs/2605.00342v2). |
| Recurrent state replay | Keep committed state read-only during verification and apply only accepted updates. First price ongoing snapshots and copies as well as restore kernels. The retained Halo traces put the visible restore kernels at 0.52–1.02% of the profiled request decode time. State replay needs a separate cost comparison and forced rejection coverage for GDN/conv, PLE, KV/index frontiers and the predictor. [ReplaySSM](https://arxiv.org/abs/2610.13778v1). |
| Time a whole verification cycle at fixed acceptance | For each paired request keep physical input, output IDs, committed tokens per cycle, draft/accept counts and stop behavior. Report latency by reached width, including draft, target and commit. At the observed Q2 mix of 1.883 tokens per measured call and the AR suite rate of 31.49, a 1.50× target at that same acceptance would need about 39.9 ms per cycle, versus 49.71 ms observed. That is a budget estimate from the reported means. [Benchmark normalization note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/speculative-benchmark-normalization.md). |
| Predictor K/V from accepted backbone hidden rows | The catalog’s same-model case makes predictor-state refresh a testable cause of lost acceptance. LIE already has a K/V-only replay composition in `adapters/gufo-state/qwen-mtp-cache-replay-candidate-edits.json`. Compare the first draft after cold and restored prefill and after a rejected second proposal to determine whether there is a gap. Check source, position and exact hidden-row identity before considering changes to the draft head. The qfnx receipts use different weights, hardware and timing conditions. [Native MTP note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/native-mtp-chained-self-speculation.md). |
| MoE bytes by executed route plan | For Spark Q4, derive bytes from the actual grouped Q4_K gate/up and MXFP4 down jobs at PP2048, including separate groups that reread an expert. Compare the latest two-output leaves with the retained replay and keep the shared Q8 path fixed. Earlier compact scheduling reduced the launched grid from 7,684 to 6,145 groups and raised end-to-end PP by only 0.48%. Use kernel time and observed traffic before promoting further route-packing experiments. [Timed route accounting](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/price-moe-floor-from-timed-routing-bytes.md). |
| Fused reconstruction versus a staged GEMM | Screen the crossover by rows assigned to each expert. The 2,048-token original Q4 trace has 22,528 routed and shared slots across 513 expert IDs in each layer. The resulting 43.9 rows per ID is a mean. Use the actual histogram and preserve route weights, decoded weight values and reduction order in a GB10 fixed-operand comparison. The catalog's thresholds depend on donor formats, shapes and GPUs. [Fused prefill GEMM](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/gemm-gemv/fused-dequant-tiled-prefill-gemm.md). |
| GDN chunked WY prefill | Candidate at the already instrumented GDN boundary. Qualify against the original F32 recurrent state and end-to-end output before considering the extra grouped transforms. The catalog reports mixed outcomes by GPU and a small end-to-end gain in its Strata Halo example. The immediate 2K AR/MTP route repair has a narrower, already measured cause. [Catalog note](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md) · [FlashQLA](https://github.com/QwenLM/FlashQLA). |
| Fixed-continuation verifier ceiling | Replay saved physical continuation IDs at the existing Q2 widths and measure verify plus commit. Keep the same frontier and account for restores outside the measured interval. Time the real draft and rejection paths separately. Report the committed tokens per cycle needed to beat the measured AR time and the maximum when every proposal matches. A low maximum points to target verifier cost. A high maximum with a slow real cycle calls for checking draft, acceptance, synchronization and rollback. Preserve original target outputs and keep this diagnostic separate from generation throughput. [Speculation ceiling](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/speculation-upside-oracle.md). |
| Same-model MTP input audit | The Qwen3.8 Flash Next entry identifies the effective RMSNorm scale and hidden-stream grouping as separate checks. In the composed Halo `67bce4242` source, `src/models/qwen_gguf_catalog.c` binds `nextn.hnorm.weight` as F32 over the full hidden width times the stream count. `device_model.cpp` uploads those bytes verbatim. `Executor::MtpBody` runs one RMS group over that full dimension and one embedding group over the single-stream width. The affine4 loader's optional `1 + w` conversion is a separate format contract. Verify the GGUF's effective stored gamma and a matching predictor activation after cold load, restore and rollback. The reference observation uses a different pack and gives no independent original-weight activation parity. [Input-contract oracle](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/mtp-input-contract-oracle-check.md). |
| Prefill overhead by shape and frontier | At 2K and the first slower continuation, keep physical inputs, chunk, policy and timer fixed. Separate Q2/Q4 routed gate/up and down, shared dense projections, GDN and attention, gathers, intermediate writes, and the wait on the critical path. Use same-size device traffic if a bandwidth bound is needed. The catalog's measured ceilings and launch costs come from other GPUs. Export cache, snapshot and replay time independently of PP. [Prefill attribution](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/prefill-glue-byte-floor-audit.md) · [Cross-engine controls](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/fair-cross-engine-benchmark-config.md). |

DeepInfer's variable-length verification supports the cost-based
approach. Its deployment curves are for a different drafter and
load. The staged LIE experiment keeps the current proposer and
serving policy until the measured costs justify a policy change.
Deferred host reads and graph truncation also depend on verified
acceptance, cancellation and ownership. Evaluate them after the
same-history stage data identifies the wait or repeated work.
[DeepInfer deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md#speculative-decoding).

The catalog's verify-row caps are measured on other model and hardware
combinations. Halo C1 already shows a rising target cost from two to
three rows on exact matched histories. Use its measured per-width cost
and committed tokens to evaluate the existing adaptive policy on the
pinned Halogen prompts. For deferred accept readback, first establish
whether a host wait is on the critical path and check output, rejection,
stop and cancellation together. The catalog records three changed
answers in the standalone donor experiment.
[Verify row limits](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/verify-rows-in-weight-bound-regime.md) ·
[Per-step cost model](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/cost-model-per-step-draft-length.md) ·
[Deferred accept readback](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/greedy-accept-sync-elimination.md).

The clearest transfer is expert grouping. The LIE probe below finds
20.24–29.65% repeated routed selections and the gate-only experiment
gains 1.95–2.64% TG in paired samples. Larger donor gains depend on
their verification widths, layouts and workload. The next comparison
should price the full verifier cycle using the retained fixed 8K IDs,
including the marginal cost of the third row and the cycles that
commit fewer than three rows. Keep AR and the adaptive controller as
controls. Budget changes to GDN rollback from measured snapshot
writes and waits, in addition to the explicit restore kernels.
[Multi-row decode verification](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/verify-on-multitoken-decode-kernels.md) ·
[ReplaySSM analysis](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/linear-attention-ssm/replay-ssm-verify-rollback.md).

#### Matched accepted-cycle replay

Applying the catalog's comparison method to the archived 8K device
profile, select bases with complete acceptance in both MTP width arms.
For each base, compare the measured cycle wall time with the sum of
the corresponding consecutive AR step times for the same output IDs.
The paired prefixes and generated trajectories match exactly.

| Model | Shared bases | Rows | Serial median, ms | MTP median, ms | Pooled serial/MTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 14 | 2 | 66.43 | 50.78 | 1.312× |
| Q2 | 14 | 3 | 99.67 | 62.99 | 1.584× |
| Q4 | 15 | 2 | 70.77 | 57.56 | 1.226× |
| Q4 | 15 | 3 | 106.12 | 83.33 | 1.265× |

The Q2 width-three result describes the cases where all three rows
commit, including the anchor. Real warm wall throughput on this prompt
falls from 34.57 to 34.31 tok/s at the forced depth three setting.
The corresponding Q4 result shows a narrower gain even with full
acceptance. Keep the existing automatic selection. The accepted-cycle
subset is profiled and conditions on the proposals succeeding. A
separate fixed-ID target replay without the drafter is still required
to measure the verifier ceiling and commit cost without that selection.
The replay verifies the sealed reviewer hash and exact ID streams.
Run `python3 evidence/g01-halo-mtp-width-device-20261211-r1/accepted-window-replay.py`
in `worktrees/g01-halo-serving`.

#### Halo Q2 target-only verifier replay

The private observer relinks the `8ad12acde` bench with an identical HIP
image. It supplies the retained original-Q2 AR continuation to the
normal C1 target and commit path. The current target still selects the
anchor and verifies the subsequent proposals. The diagnostic rejects
any mismatch or partial acceptance. It skips predictor preparation and
the post-commit predictor lookahead. Both live MTP controls retain those
stages. Six process arms use the same 8,192 physical input IDs, four
2,048-token prefill chunks, 16,384 positions, TG96 and cache off.

| Arm | Cycles | Mean prepare ms | Mean target ms | Mean finish ms | Mean whole cycle ms | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AR opening | 96 | 0.003 | 39.150 | 0.006 | 39.159 | 25.525 |
| Fixed proposals, two rows | 48 | 0.056 | 46.751 | 0.140 | 46.948 | 42.597 |
| Live MTP, depth two | 56 | 0.059 | 46.429 | 3.102 | 49.590 | 34.566 |
| Fixed proposals, three rows | 32 | 0.054 | 55.950 | 0.176 | 56.180 | 53.394 |
| Live MTP, depth three | 46 | 2.249 | 60.661 | 3.670 | 66.580 | 31.337 |
| AR closing | 96 | 0.001 | 32.522 | <0.001 | 32.524 | 30.744 |

The target timer covers the existing forward call including waits.
The finish timer covers target checks, state commit and, for the live
arms, any predictor lookahead. All fixed cycles use GPU verification
and commit every row. The best-case fixed output rate reaches 42.60
and 53.40 tok/s from the cycle timers. Those rates assume the provided
AR continuations and zero neural proposal cost. The opening and
closing AR controls differ by about 20.4% in throughput. Relative to
the faster end, the live two- and three-row arms need about 1.52 and
2.05 committed tokens per cycle to match AR. They deliver 1.71 and
2.09, respectively. These are single-prompt cost bounds with observable
run-order variance.

In the live depth-three arm, the target interval averages 55.46 ms
for the 18 three-row cycles with full acceptance. It averages
64.41–66.65 ms for the 26 three-row cycles with partial acceptance.
That difference occurs before commit and may reflect different routes
or host waits for the proposed rows. The live depth-three result gives
no reason to force depth three. Retain the measured grouped-gate lead
and isolate target costs on matched inputs before changing policy.

As a prioritization exercise, apply the catalog's cost model to the
faster closing AR sample (32.524 ms per cycle). A 1.50× rate on this
input would be 46.120 tok/s. The live times would need 2.287 committed
tokens per cycle with two rows or 3.071 with three rows, above the
respective row caps. At observed commitment rates, cycle time would
need to fall from 49.590 to 37.170 ms and from 66.580 to 45.251 ms.
The fixed-proposal two-row replay reaches 42.601 tok/s even with every
row committed. The three-row replay reaches 53.400 tok/s without
proposal cost. Measure target-time and per-cycle state costs before
trying a different proposal policy. These calculations are conditional
on the faster AR sample and apply to one 8K diagnostic, with the run-order
spread above. They do not set a release threshold. Derive them from
`offline-review.json` in the scope below using `wall_mean_ns`, `cycles`
and the 96 emitted tokens per arm. Cycle budget in milliseconds is
`1000 * (tokens / cycles) / target_tps`.
[Per-step draft cost model](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/cost-model-per-step-draft-length.md) ·
[Verify-width discontinuities](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/speculative/verify-block-length-at-tile-stairs.md).

All six arms reproduce the archived 96 IDs. The frozen and local reviews
match, 49 sealed hashes and two empty retirement scans pass. The local
negative controls reject partial commit, host verifier selection and
an altered output ID. Peak CPU temperature is 83.25 °C. These are
private cycle diagnostics.
Plan `28efab99a40f48fbacbdb6bacb8720ecfce97add34a94ca08682fdd7cc4c2e1c`.
Release `397a21ec49daf97f0853e7630850f156ce34f5fa3273d7dd2baf872bed8a4dff`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-target-replay8k-20261211-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` from that scope.

#### Transfer to Spark and prefill controls

The December 11 source check adds a transport candidate for Spark Q4. The
catalog's storage-order loads trace to TensorFold 1.1.9 on GB10, with Kolibri-1
block-FP8 experts. LIE's original MXFP4 down leaf reads four consecutive
17-byte blocks in each warp K iteration. With a four-byte-aligned loan, 17
consecutive word loads cover those same 68 bytes. A CPU address replay across
all eight aligned base phases and five K iterations reconstructs all 1,280
lane operand pairs inside the row. The source model counts 575 per-instruction
sector incidences for the exponent and four byte reads, versus 120 for one
coalesced warp read per iteration. These counts describe the source addresses.
Measure the compiled loads, shuffles and GPU traffic before assigning a cost.
Keep the original FP32 accumulation order, BF16 output rounding and scalar
fallback. The existing matrix approximation failed on captured real operands.
Replay `python3 evidence/g01-spark-q4-down-sector-audit-20261211-r1/check-addresses.py`
in `worktrees/g01-spark-serving`.
[Catalog entry](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/low-level-gpu/sector-aware-shared-memory-staging.md) ·
[TensorFold release](https://github.com/ashhart/TensorFold/releases/tag/v1.1.9).

For small measured gains, calibrate the floor with same-binary A/A samples
on the actual target and repeat independently. The catalog's H200 allocation
study motivates that control. GPU-specific thresholds stay with their receipts.
[A/A calibration](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/aa-calibrated-keep-rule.md) ·
[Transfer failures](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/lab-to-engine-transfer-pitfalls.md).

#### Halo Q2 routed expert reuse at verification widths two and three

The host-only witness on `73770f3cc` uses the retained 8,192 physical
IDs, chunk2048, TG96, capacity 16,384 and cache off. It reads the
ten expert IDs from each existing singleton MoE row. The rebuild
retains the original HIP device image. Observed verification uses
eager execution so the extra readback can complete, and both arms
preserve the archived 96 output IDs.

| Verification width | Observed cycles | Unique experts per layer at 33 shared bases | Repeated selections |
| --- | ---: | ---: | ---: |
| 2 | 55 | 15.952 of 20 | 20.24% |
| 3 | 44 | 21.104 of 30 | 29.65% |

The first two rows have identical ordered top-ten routes in all 3,168
layer comparisons. The subset of 14 bases that were fully accepted
in both retained timing arms averages 16.443 and 22.076 distinct
experts. The third row therefore adds 5.15 unique experts at the
matched bases, against ten new selections. These are logical counts.
Measure dispatch, output, live traffic and change in full-cycle
time before folding more work into the verifier. The existing HIP
IQ2 vector kernels already support two and three grouped gate/up
rows. Keep the singleton router, down and epilogue as the numerical
controls for an isolated gate/up experiment.

The first relink missed per-source defines and failed its HIP
device-image gate. The corrected binary reached the initial route
sample and then hit the graph-capture restriction. The keeper
released that failure and all 14 artifact hashes verify. The
eager-only retry passes all commands, 25 artifact hashes, local
review and the two external retirement scans.
Plan `befa2cc7a41d4c7734e4b0fd13e4aee982a36284b1587b5bfdb9fbb2a2e8d4a7`.
Release `c742cb81463f34dfbcccc626611281bc7150a4dbe0c33b0876d7ac933d78a786`.
Replay `python3 evidence/g01-halo-q2-mtp-expert-union-model8k-20261211-r2/compare-histories.py`
from `worktrees/g01-halo-serving`.

The catalog's [route-cost accounting method](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/price-moe-floor-from-timed-routing-bytes.md)
motivates a join of both sealed observers. Across 14 fully committed
bases with the same history, the extra row adds a median 254.5 distinct
expert visits across 48 layers. Median paired target kernel cost rises
8.448 ms. Routed gate/up plus down accounts for 3.741 ms, HC mix and
down for 1.850 ms, small GEMM for 0.854 ms, dense Q8 matvec for
0.685 ms, attention for 0.386 ms, Q8 packing for 0.283 ms and the
router for 0.282 ms. The remaining paired median is 0.332 ms. Per-base
categories close to the observed target sum. Medians are calculated
independently. The route and time observations come from separate
instrumented runs, so the join describes executed work and GPU time
on this sample. It cannot establish DRAM throughput or whole-cycle TG.

A launch replay against the sealed CSVs checks the two reached HC
shapes. Both `HcDownF16VecKernel` (320 groups of 512 threads) and
`HcScalarUpMixKernel<false>` (320 groups of 256 threads) go from 192
to 288 calls per cycle with the same per-launch geometry. The source
binds both F16 matrices at 320 by 10,240, with the opposite orientation
for the up projection. This is an opportunity to share weight loads
across two or three verifier rows. Keep independent accumulators,
the F32 reduction order and the original F16 weights. Measure actual
traffic, waits, registers and completed-cycle time with matched outputs.
The catalog's [HC fusion study](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/model-specific/hyper-connection-fusion.md)
reports both benefits and failures at other geometries. Its CUDA MMA
case does not establish a suitable numerical or launch contract for
the reached Halo kernels. The observed small-GEMM paths need their own
comparison. Keep the adaptive controller and state snapshot path fixed.
Replay `python3 evidence/g01-halo-q2-mtp-expert-union-model8k-20261211-r2/price-matched-verifier-work.py`
from `worktrees/g01-halo-serving`.

#### Halo Q2 gate-only grouping in the current verifier

The October [R102/R103 comparison](../MTP-PROMPT-LOOKUP-2026-10-18.md)
already qualified the older gate-only component and exact greedy scope.
The current private host rebind uses the same grouped device leaf on the
exact 2–3 row verifier. The original per-row router, shared expert, fixed
Q2_K down and epilogue are held fixed. The masked relink keeps the original
HIP image hash `23799bd24aaf5e6f8cf7765b537f84b0f3a07966ad40fc2f7c01b711e0a13420`.

The eight same-binary runs use the previous physical 8K input, C1,
chunk2048, TG96, capacity 16,384 and cache off. Width labels below are
configured proposal depths. Launched verification width depends on the
cycle. All 768 IDs match the retained output. Every pair preserves the
draft, accepted-token and decode-call counts.

| Depth | Median control PP | Median grouped PP | Median control TG | Median grouped TG | Paired TG deltas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1397.67 | 1394.59 | 34.564 | 35.250 | +1.95%, +2.02% |
| 3 | 1392.38 | 1391.49 | 34.260 | 35.140 | +2.49%, +2.64% |

Paired PP deltas range from -0.42% to -0.02%. Repeat the prefill
guard and verify selected kernel dispatch, sampling and state restore
before promoting. The historical R103 improvement and this one-input
comparison are distinct receipts. Both reviewers and all 61 hashes
pass independently of the two empty retirement scans.
Plan `d0409c0924a03b24f8e2c4fb7c1641ec94e77693f7e087a8088f052951037fc9`.
Release `9faa0ec02b8e4d01b247b00e5e57475540bb1ae7a4f6baaa6d1b64f6c8f18be4`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-grouped-gate-model8k-20261211-r1/`.

The paired device scopes confirm that the gate-only change replaces
5,280 singleton launches with 2,640 grouped width-two launches and
6,432 singleton launches with 48 width-two plus 2,112 width-three
launches at the two configured greedy depths. Q2_K Rows4 down remains
at 5,328 and 6,480 calls and recurrent rollback counts match. Including
group-map work, gate kernel sums are 244.29 → 232.62 ms and 281.65 →
262.59 ms. These are profiled sums. All four ID streams, MTP counters,
45 hashes and both release scans agree. Plan
`2bddcad38b8b7944771267a16197dddbab869fb871bfeb10c5868cd49eb659e5`.
Release `0baa3bb34371a9c3f902423320193e8e03739f03a06fcfc70bb75cf7450a10f7`.

Seeded sampling at temperature 0.6, top-p 0.95 and seed 60261211
preserves the output and all counters in both pairs, with 756 matching
GDN rollback launches. Both requested depths reach 2,256 grouped
width-two launches each. The frozen review exits 1 on missing width
three. The original provider caps this sampled non-lookup route at
width two. The offline replay verifies 45 hashes and qualifies the
reached width only. The original failure and both external scans are
retained. Plan
`7727e608d943e74a0bfd27167afd2af1ae8116f66f85b2b121af6889b6384b59`.
Release `56a9d06905e97f85d87085bed940156c3419766d6a38eb291fbeb04505a9a620`.
Replay `python3 evidence/g01-halo-q2-mtp-grouped-gate-sampled8k-20261211-r1/verify-sampled-cap.py`
from `worktrees/g01-halo-serving`.

The local CSV replay checks all 45 sealed hashes and uses the decode
duration of the same profiled job as the denominator.

| Greedy depth and gate | GDN restore launches | Restore sum, ms | Profiled decode, ms | Ratio |
| --- | ---: | ---: | ---: | ---: |
| 2, serial | 540 | 14.998 | 2,882.70 | 0.520% |
| 2, grouped | 540 | 14.893 | 2,819.77 | 0.528% |
| 3, serial | 936 | 29.035 | 2,923.17 | 0.993% |
| 3, grouped | 936 | 29.086 | 2,858.99 | 1.017% |

These sums cover the explicit `RestoreGdnStateKernel` launches.
Writes folded into GDN, PLE and convolution bookkeeping, device copies
and host waits still need attribution. Use the unprofiled pairs for TG.
Replay `python3 evidence/g01-halo-q2-mtp-grouped-gate-device8k-20261211-r1/rollback-time.py`
from `worktrees/g01-halo-serving`.

The original Q2 dynamic-chunk RAM probe stops in the serial control.
After a valid 8,192-token hit, the 4,096-chunk cold case computes 8,192
tokens in three provider calls against the fixture's expectation of two.
The same fixed-chunk continuation then passes with the serial and grouped
gates. Both compute 8,192 cold tokens in four calls and restore all 8,192
in the next repetition with zero prefill calls. All 384 IDs and all MTP
counters match. The replay matches the frozen review and verifies 25
artifact hashes and two retirement scans. Dynamic-chunk behavior remains
open outside the fixed-2,048 contract. Plan
`a10f6e22bf02a85d29a5233fcc7df6e01eeed6a8c9d3546ae24503195cba524c`.
Release
`ebc8a8a6fecc582f799bad3b81cb2b3f1823dd5d14f1630e86764d6d467d5caa`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-grouped-gate-ram8k-20261211-r2/`.

#### Halo Q2 adaptive grouped gate/up

The host relink on `8ad12acde` preserves the qualified HIP image and
the adaptive proposal controller. C1 physical 8K, chunk2048, TG96,
16,384 allocated positions and serving cache off are constant. The
timed ABBA uses one warmup and two measured requests per process. Two
separate original-model traces observe dispatch with the same input.

| Metric | Serial | Grouped | Pair changes | Serial sample range |
| --- | ---: | ---: | ---: | ---: |
| Full-prompt PP, tok/s | 1,378.27 | 1,376.27 | −0.29%, −0.05% | 1.23% |
| TG, tok/s | 34.509 | 35.194 | +2.12%, +1.86% | 0.14% |

All 1,344 IDs match the retained AR continuation. Every request has
54 decode calls, 61 proposals and 42 accepts. The candidate runs
2,160 two-row and 384 three-row grouped IQ2 gates, replacing 5,472
singleton gate launches. Both arms run 5,520 Rows4 down kernels.
Gate/up plus map kernel sums move 250.35 → 237.45 ms. The two traces
peak at 98.00 °C and the unprofiled arms at 89.50 °C. Only the
unprofiled arms supply throughput. The matched dispatch and unchanged
prefill within the control spread support selecting the grouped gate
for this C1 device verifier, with the original singleton route for
other tensor layouts, prefill, AR, host verification and cohorts.

All commands and reviews pass, 53 sealed hashes verify and both
independent retirement scans are empty.
Plan `fa04b2024cc0ecb8990f96e596d4554acfa5c07b908544840a8ac264d085dad0`.
Release `9f2c2c1c778dbc8f92cf5e509dedf3a679ba5662e3772aa4f34f1051b5a026e9`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-grouped-gate-adaptive8k-20261211-r1/`.

#### Halo Q2 adaptive grouped gate/up normal build

The normal `67bce4242` bench and server pass their GPU-masked build
and identity checks. An ABBA on the same rebuilt bench compares the
automatic selector (no override) with `LIE_DIAG_QWEN_Q2_MTP_GROUPED_GATE=0`.
It uses the same physical Q2 8K C1 input, chunk2048, TG96, capacity
16,384, adaptive MTP and cache off. Each timed arm uses an excluded
warmup and two readings. The traces run separately.

| Metric | Serial opt-out | Automatic | Paired changes | Serial sample range |
| --- | ---: | ---: | ---: | ---: |
| Full-prompt PP, tok/s | 1,379.66 | 1,377.33 | −0.45%, +0.03% | 1.42% |
| TG, tok/s | 34.496 | 35.240 | +2.04%, +2.18% | 0.30% |

The normal selector reaches the same 2,160 two-row and 384 three-row
gate launches as the diagnostic. It replaces 5,472 singleton launches
and preserves 5,520 Rows4 down kernels. Gate/up and map kernel sums
move from 249.90 to 237.64 ms. All 1,344 IDs match the retained AR
continuation and each request reports 54 calls, 61 proposals and 42
acceptances. The unprofiled arms peak at 89.00 °C and the traces at
98.125 °C. These results qualify the selected C1 geometry on this
bench input. Server throughput, broader quality and the full release
allocation require their own checks on the combined build.

The frozen review, byte-identical local replay, 53 sealed hashes and
both external retirement scans pass. Bench SHA256
`717f7931f4e87560151584076866450ffcb95e394c7d4985e4a1a8ded07e0a08`.
Plan `42e2c012bccad4d749aa41d8ad81e52881711f26b263669fabc7b4aadfb7ff8a`.
Release `14eccc4f2f56c247d207869f551fcd307c14b0a13e3bd867f6276243f1277ccd`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-grouped-gate-default8k-20261211-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in that scope.
The [paired verifier data](g01-halo-mtp-c1-8k-verifier-2026-12-11.json)
also carries the separately qualified original Q4 samples, with one
binary and its opt-out per model.

#### Halo Q2 adaptive MTP with paired F16 HC

The existing paired HC implementation is already linked in the normal
`67bce4242` bench. The profiling-led comparison changes only
`LIE_QWEN_MTP_HC_PAIR=1`. Both arms retain automatic grouped IQ2
gate/up, original Q2 physical 8K, C1, chunk2048, TG96, capacity
16,384, adaptive MTP and cache off. Each timed process has one
excluded warmup and two readings. The traces run separately.

| Metric | Scalar HC | Paired HC | Opposing paired changes | Control sample range |
| --- | ---: | ---: | ---: | ---: |
| Full-prompt PP, tok/s | 1,382.81 | 1,380.04 | −0.53%, +0.16% | 1.67% |
| TG, tok/s | 35.201 | 36.355 | +3.21%, +3.32% | 0.18% |

All 1,344 IDs match the archived AR continuation. Every request
records 54 decode calls, 61 proposals and 42 acceptances. The separate
traces replace 10,944 singleton launches in each HC family with
4,320 two-row and 768 three-row launches, leaving 210 singleton calls.
The combined HC kernel sum falls from 462.25 to 364.23 ms. Both traced
arms retain 2,585 grouped gate/up and 5,520 routed down launches.
The unprofiled arms peak at 87.50 °C and the traces at 95.25 °C.

The frozen review, byte-identical local replay, 53 sealed hashes and
both external retirement scans pass. The first collection call used
a directory where the collector expects its run identifier. The
corrected collection uses the existing sealed scope and passes.
The targeted comparison supports a guarded Q2 C1 candidate. Release
allocation, cache restore, sampled output and serving require separate
checks before selecting a default. The other model and mode routes
keep their existing selection.

Plan `2db4969807de16db59f8c1f12ebb94fa4d5d839dcfd2fd237809af6a985ca6c5`.
Strong closure `fe731c5787547cb892d51472ac20732009709de12a86f011ea283226fd37683b`.
Release `1f969ba1a8bd4c3a3748e06e3406fb7c4cd6abfb8591a1527146ee5a4e254a96`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-hc-pair-adaptive8k-20261212-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in that scope.

#### Halo Q2 paired HC on the release corpus through 32K

Four same-binary ABBA walks use the official physical corpus prefix,
YaRN2 at capacity 262,273, C1, PP2048, chunk2048 and TG128. Serving caches
are disabled. Each frontier after 2K restores its prior temporary
checkpoint, with zero prefix replay. Both arms use the automatic MTP
controller and differ only in the existing F16 HC pair selector.

| Physical frontier | Scalar PP / TG (tok/s) | Paired HC PP / TG (tok/s) |
| --- | ---: | ---: |
| 2,048 | 1,606.23 / 34.49 | 1,602.91 / 37.57 |
| 8,192 | 1,327.01 / 34.44 | 1,325.40 / 35.40 |
| 32,768 | 1,172.35 / 34.06 | 1,219.81 / 35.05 |

The table gives the median of two samples per arm. Sum each arm's
prefill and decode timers independently across all 16 frontiers.
Median TG rises from 34.100 to 35.397 tok/s. The two order pairs gain
4.68% and 2.94% across that sum. Each of the 16 frontiers shows a TG
gain in both orders. The first scalar arm slows more than the other
from 10K onward in prefill. The two whole-walk PP changes are +6.50%
and +0.17%, with a 6.32% control spread. The 32K PP median therefore
includes a slow scalar observation. Keep both samples and treat this
as a decode result. Snapshot, restore and load time remain outside
these timers.

All 8,192 output IDs and the decode, draft and acceptance counters
match across arms at every frontier. The maximum measured CPU
temperature is 89.50 °C. Both reviews, 37 sealed hashes and independent
release pass with two empty owned/KFD scans. The paired path has
separate support from the 8K fixed-prompt test and this release-corpus
walk. The fixed-seed sampling and RAM controls follow below.
Plan `dacfbef5ff916e5b2ccddb06e33bd3c00994a663f2e304ef67481e2eeedc71c6`.
Strong closure `baa9d65ceaf62356dd8c4e67c2ed9550a072fa69ceb728b24fb70d59b8ae540c`.
Release `b5e39cea134165478122ae06a08c9c1457a08f8a88950e1027b44e9d24f6fff0`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-hc-pair-release-walk32k-20261212-r1/`.
Replay `python3 review.py remote "$(cat plan.sha256)"` in that scope.

#### Halo Q2 paired HC with sampling and RAM reuse

The normal `67bce4242` binary uses the same original Q2 physical 8,192
IDs at C1, chunk2048, TG96 and capacity16,384. Four ABBA processes
use adaptive MTP, temperature 0.6, top-p 0.95 and seed 60261211.
Each process has one warmup and two timed requests. Only the paired
HC selector changes.

| Fixed-seed metric | Scalar median (tok/s) | Paired HC median (tok/s) | Opposite-order pair changes | Scalar spread |
| --- | ---: | ---: | ---: | ---: |
| PP | 1,378.976 | 1,374.530 | −0.53%, −0.29% | 1.45% |
| TG | 27.958 | 28.805 | +3.06%, +2.97% | 0.08% |

Separate traces record 4,512 width-two paired launches in each HC
family. This sampled prompt reaches no width-three paired launches.
The greedy RAM controls use separate 2 GiB caches per arm. The second
request restores all 8,192 tokens with zero prefill calls on both arms.
Each of those four requests has 54 decode calls, 61 drafted tokens and
42 accepted tokens. The audit checks 1,728 output IDs across all modes
and equal counters within each paired workload. The timed sampling CPU
peak is 87.50 °C and the scope peaks at 98.125 °C during a trace. This
covers the core benchmark at fixed settings. HTTP, SSD reuse and
wider quality qualification remain separate.

All 65 sealed hashes, local replay and two empty retirement scans pass.
Plan `d5cc37c3a73f31b20ede046492205d83438c9b214366776fc5244d02a659af04`.
Strong closure `52586119dfbb2975d5395e8399ec21f173a485915c82fda3ec8b6a6027d63a89`.
Release `7bea0a85c55671b862e602c3c406141d402ce9b4be9fc4cbaddfef090c45d0ab`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-hc-pair-sampled-ram8k-20261212-r1/`.

#### Halo Q2 automatic paired HC with an explicit opt-out

Build `ab45b9fcd` scopes the default to exact width-two/three
verification in the existing original Halo Q2 C1 route. The masked
bench/server build passes. The matched native comparison uses the same
physical 8,192 IDs, four sampled ABBA phases at seed 60261211, TG96,
chunk2048 and capacity16,384. The control explicitly sets
`LIE_QWEN_MTP_HC_PAIR=0`. The default leaves the variable unset.

| Fixed-seed metric | Opt-out median (tok/s) | Automatic median (tok/s) | Opposite-order pair changes | Opt-out spread |
| --- | ---: | ---: | ---: | ---: |
| PP | 1,381.011 | 1,379.352 | −0.54%, +0.17% | 1.40% |
| TG | 27.984 | 28.786 | +2.87%, +2.96% | 0.24% |

The separate greedy trace records 4,320 width-two and 768
width-three paired launches per HC family in the automatic arm and
none in the opt-out. Replaced singleton counts agree exactly and the
other traced routed counts match. All 1,728 audited IDs and acceptance
counters agree with the archived controls in their respective modes.
Each greedy RAM hit restores all 8,192 tokens without any new prefill.
The timed sampling CPU peak is 86.50 °C and the scope peaks at 98.0 °C
during profiling. This qualifies the stated 8K core path. Separate
HTTP checks follow below, and SSD reuse and other model/concurrency
combinations remain outside this specific verification.

The workload and independent review exit zero. The initial local
collection rejected an absolute path where it expected the scope name.
The corrected collection verifies all 65 sealed hashes. Its offline
review matches byte for byte and the external verifier finds two empty
owned-process and KFD scans.
Plan `885e284b0ae6c1f7f755ee715e19369472e6328a505adb9cbfc5a77a8477eccb`.
Strong closure `f206acfe2369af9079af3f758a2642259b78e463152417db1bfe8e24761ddaba`.
Release `0bd077a79a626ab89802468d81b4386bbc16358e00f5284ce596fa202ec6ae65`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-hc-pair-default8k-20261212-r1/`.

The same `ab45b9fcd` server also passes three paired original-Q2 HTTP
quality fixtures with automatic paired HC and the explicit opt-out.
Native Chat Completions uses C1, cold-exclusive, cache off, YaRN2 at
262,273 positions, two prefill chunks and 3,051–3,369 input tokens.
The grader checks exact recall, structured integer arithmetic and
one typed tool call. All three answers, finish reasons and usage counts
match, with 17 proposed and 10 accepted tokens in each arm. The two
servers and review exit zero. The 36 sealed hashes, local replay and
independent retirement pass. This checks user-visible task behavior
for these fixtures without attributing HTTP speed.
Plan `d36225afb833b347f847c3705add52f19ef56627ab1af37b6b498914f3d4df3f`.
Strong closure `d241052b043f3bfd295462200f956e65a9ce91e8dac97912936cd8bc5abfc152`.
Release `2d7f3e6dd941fbc73a6b4c539d295b4b1335416666063aceeaa75f2983f86c0b`.
Run `python3 review.py remote "$(cat plan.sha256)" | cmp - offline-review.json`
from `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-hc-pair-default-http-20261212-r1/`.

#### Fixed-acceptance decode cost in the normal Halo builds

Applying the [catalog's benchmark normalization](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/speculative-benchmark-normalization.md)
to the normal 8K trials confirms the source of the measured speedup.
Divide each retained `job` record's `decode_ns` by `decode_calls` and
report the median of four measured requests per arm.

| Original model | Calls / drafted / accepted per request in both arms | Control ms/call | Automatic ms/call | Change |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 54 / 61 / 42 | 51.536 | 50.447 | −2.11% |
| Q4 | 53 / 57 / 43 | 57.753 | 53.253 | −7.79% |

Each of the 16 measured requests emits 96 exact output IDs. Within each
model, decode costs less at fixed acceptance and call count. These core
call averages cover draft, verification and state updates together.
Tagged traces separately establish grouped dispatch. For the remaining
Halogen gap, compare draft, routed verification and state commit/repair
with the same physical history and the same number of verified rows.
The [catalog review](#inference-techniques-catalog-review) also records
how to attribute the Spark Q2/Q4 prefill difference to shared and
format-specific work using reached trace shapes.

#### Halo original Q2 prefill differs with MTP at 2K

The earlier PP2048/TG128 comparison records 1,662.69 AR and 1,616.40
MTP tok/s for Q2, and 1,699.27 AR and 1,701.58 MTP for Q4 (derive from
the paired prefill durations). The separate TG1 traces on shared
short-attention build `195fc3b1d` use the same physical input, chunk
2048 and capacity 4,096. Their device prefill interval runs from the
first 2,048-row embedding to the first one-row embedding.

| Model | AR span (ms) | MTP span (ms) | AR routed kernels (ms) | MTP routed kernels (ms) |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 1,260.18 | 1,281.37 | 375.44 | 372.60 |
| Q4 | 1,222.59 | 1,222.51 | 338.30 | 339.02 |

Both Q2 paths invoke the same four-head F32 attention kernel 12 times.
Its sum decreases 138.77 → 137.11 ms with MTP. The Q2 GDN and input
projection switch from Panel16 to the fused-half GDN and generic
projection, increasing their combined sum 138.66 → 154.80 ms. Q4
retains Panel16 in both modes. Six distinct residual producer, mix,
resume and fence families sum to 163.80 → 169.44 ms on Q2, and HC
down adds 7.03 ms. These are signed sums of selected families.
The measured kernel changes can overlap with other savings. The Q2
AR routed kernel sum is also 37.14 ms higher than Q4 on this input.
That difference concerns the actual IQ2/Q2_K and Q4_K/MXFP4 launches
and does not estimate savings from weight size alone.

`73770f3cc` adds an opt-in comparison that admits the existing GDN
Panel16 path for Q2 lazy C1 target prefill at the first full 2,048-row
chunk and capacity 4,096. It gives the diagnostic a separate SSD
identity. Seven host composition tests, the masked bench and server,
and their selector checks pass. The original-weight oracle hits all 36
Panel16 recurrence and input projection calls, replacing 36 fused-half
and 36 generic projection calls. Those families total 156.35 → 139.26 ms
in the separate trace. All 248,320 F32 frontier logits, 135 typed state
sections, 32 output IDs and 18 proposed / 13 accepted tokens agree.
This confirms numerics and dispatch for the measured case. Native
corpus-walk PP/TG are evaluated in a separate unprofiled comparison.

The first oracle fixture submitted a 32-token reservation before querying
the admitted per-call limit. Its control captured the frontier and then
exited 1. All 15 hashes and external release verify. The corrected
fixture passes and independently releases with 27 hashes. Plan
`999db4ae33c6b9795fd937d5a01b004efc58f294a88cdd542102f3016024b39b`.
Release `2181240d6452be7dcaebc7095b8a6d249e2d89fb61243f967646dfe0ce6d48dc`.
Scopes `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-oracle-20261211-r1/`
and `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-oracle-20261211-r2/`.

The fixed-2K unprofiled corpus walk uses one measured request per process.
The initial wrapper used in-process warmups and repetitions, which the
corpus-walk CLI rejects. Its exit 2, 13 artifact hashes and release
are retained. The corrected comparison uses two AR anchors and four
MTP pairs in ABBA/BAAB order with the same physical IDs, chunk2048,
capacity 4,096, TG128, native RoPE and cache disabled.

| Arm | PP median (tok/s) | TG median (tok/s) |
| --- | ---: | ---: |
| AR | 1,661.18 | 30.684 |
| MTP with Panel16 off | 1,614.23 | 35.339 |
| MTP with Panel16 on | 1,639.12 | 35.320 |

The four PP gains range from 1.32% to 1.74%. The two MTP PP sample ranges
are 1,611.84–1,615.16 and 1,633.13–1,643.29. The four TG differences are
−0.01%, −0.15%, +0.10% and −0.07%. Every arm emits the same 128 IDs,
and each MTP request records 78 proposals, 57 acceptances and 71 calls.
Panel16 recovers about half of the 2K prefill gap to AR in this scope.
Retain it as a diagnostic while checking longer allocation and task
quality. Broader decode improvements are a separate target.

The local review matches the frozen result, 73 artifact hashes verify
and the external scans confirm release. Plan
`5014ef74a24e94be4e7bc8c94b3cf33051d6378395bf17de07694b3daa385a75`.
Release `87a040f9a9b21f227b83180e561e601173b0bcea1c85aa26b22c5f6b1eff10ce`.
Scopes `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-model2k-20261211-r1/`
and `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-model2k-20261211-r2/`.
Replay `python3 evidence/g01-halo-dense-dpp-shared-short-default-dispatch-20261211-r1/attribute.py`
from `worktrees/g01-halo-serving`.

#### Halo Q2 Panel16 at release allocation

`bc3c3d59a` extends the existing default-off first-chunk diagnostic
to the release allocation of 262,273 positions. The pinned source test
fails without that guard and passes after the change. The two HIP
clients build and report their identity with GPUs masked.

The original-model C1 YaRN2 profile changes 36 fused-half GDN
launches to 36 Panel16 launches and 36 Panel16 input projections.
All 248,320 F32 logits, 135 state sections, 32 output IDs and the
18 proposed / 12 accepted tokens match. The local review matches the
sealed review. Both profile commands, 27 hashes and independent
release pass. Plan
`d7a89ca389cf01a76330f12143ba6bbab6fdf4288d676f8ccd54beeccbfad4d1`.
Release
`89dd9909f8dd668c01adda9154df786e0e75b9e72d8cf50523e9579dc6be64eb`.

The separate unprofiled corpus walk uses two AR anchors and four
adaptive MTP arms in ABBA order. It retains release corpus IDs,
chunk2048, TG128, YaRN2 and 262,273 allocated positions. Each PP
measurement covers 2,048 new tokens. All later frontiers restore
temporary checkpoints without replay. PP/TG exclude checkpoint
time. Both inference caches remain disabled.

| Physical frontier | AR PP / TG | MTP off PP / TG | MTP Panel16 PP / TG | Paired PP change |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1,556.04 / 30.02 | 1,580.93 / 35.11 | 1,601.45 / 35.61 | +1.06%, +1.54% |
| 4,096 | 1,331.15 / 30.18 | 1,299.26 / 33.81 | 1,299.11 / 34.01 | −0.21%, +0.19% |
| 6,144 | 1,322.72 / 30.28 | 1,295.46 / 35.51 | 1,293.71 / 35.63 | −0.14%, −0.13% |
| 8,192 | 1,329.53 / 30.11 | 1,300.52 / 33.82 | 1,298.81 / 33.83 | −0.05%, −0.21% |

Rates are token/s. All 3,072 output IDs and all same-frontier MTP
counters agree. The first pair's 2K TG improves 2.93%, while the
second changes −0.02%. PP gains are confined to the first block in
this scope. At 4–8K MTP prefill remains below the AR anchors.
All commands, byte-identical review replay, 49 hashes
and both release scans pass. Plan
`a714ae772c23f489f2a923c3a5a4677d3c3d841a3bd511d644ed115185e638c5`.
Release
`a82858b3bad3bd810b66ba261d250d5c85da3f04f42eb795941389ad8219a056`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-long-walk8k-20261211-r1/`.

Converting each run's rates to elapsed milliseconds per 2,048 new
tokens puts the remaining MTP-on median excess at 37.93 ms at 4K,
34.70 ms at 6K and 36.41 ms at 8K against the two AR anchors. At 4K
the two AR samples span 1,533.66–1,543.39 ms and the four MTP arms span
1,573.68–1,578.90 ms. This supplies a target for the next device and
host trace at a single frontier. The AR anchors bracket the MTP ABBA.
Time spent in each kernel, synchronization and MTP state preparation
still needs to be attributed.

A paired HTTP check on the original Q2 MTP weights at the same
262,273 capacity covers recall, structured arithmetic and typed tool
arguments with 3,051–3,369 input tokens. Both arms pass all three
tasks with matching answers, token counts, finish reasons and 17
proposals / 10 acceptances. The initial run exits before inference
because a GPU mask leaks from the preflight. The corrected run and
the failed attempt both release. The corrected scope is
`worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-long-quality-20261211-r2/`.

`857bcbcd1` makes the qualified leaf automatic for a complete first
2,048-token Q2 MTP C1 chunk within the fused-GDN profile on gfx1151.
The rebuilt original-model device witness runs at 4,096 and 262,273
allocated positions. Each automatic arm dispatches 36 Panel16 and 36
input kernels. Both explicit opt-outs and the 16,384 automatic control
dispatch 36 previous fused-half kernels. At each paired capacity
the logits, 135 state sections, 32 generated IDs and MTP counts
match. All phases, offline replay and both empty release scans pass.
Plan `7f45c268c4053520f9309a294bc138320b65547d79b7f28b2823d232c44856dd`.
Release `54fa8f4d68872ccbfbb47fc5691111e12bd745ecf9398ddb73766ef5505cf136`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-panel16-default-oracle-20261211-r1/`.

#### Halo Q2 release-geometry continuation attribution

Four profiles in AR/MTP/MTP/AR order use the same release allocation, first
4,096 physical IDs, chunk2048 and TG128. The relink adds only host markers
around the prefill entry. The HIP device image matches the regular build.
The second call restores 2,048 tokens, replays zero and computes the next
2,048. All 1,024 output IDs match the archived unprofiled walk.

| Second chunk, median of two profiles per mode | AR (ms) | MTP (ms) | MTP minus AR (ms) |
| --- | ---: | ---: | ---: |
| Whole owner prefill interval | 1,568.17 | 1,595.92 | +27.76 |
| Device operation union inside the executor marker | 1,559.35 | 1,588.85 | +29.50 |
| Attention kernels | 444.04 | 445.09 | +1.05 |
| Hyperconnection kernels | 286.02 | 298.69 | +12.67 |
| Selected GDN input and recurrence kernels | 138.53 | 156.03 | +17.51 |
| Routed-expert kernels | 376.41 | 375.13 | −1.29 |
| Snapshot restore outside PP | 5.48 | 5.50 | +0.02 |

The profiler captures overlapped host waits and device work. Kernel
groups report sums and can overlap. MTP's HC selector excludes the
AR half residual resume path. Its GDN selector qualifies Panel16 for
the first chunk and uses the generic input plus fused-half recurrence
for the second. At 2K a separate selector gives MTP the dense-finalized
attention leaf. Its attention time is 163.99 ms against 215.27 ms for
the AR leaf. These traces establish the reached paths and their cost
in the profiled runs. Unprofiled tests qualify any throughput gain.

The four commands, masked identity, all 57 sealed hashes, local replay
and both release scans pass. The offline symbol review preserves the
original reviewer and disambiguates anonymous-namespace kernel names.
Plan `515bf1bbb4ccbcd71a8f997ac29a949cd8e4ed2114bd544d0a840c33b7ab0af9`.
Release `5747565eeedf14efd5127bab0937b98e0deb5e92a1314efa5b47a47aa2a9dd5e`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-frontier4k-20261211-r1/`.

The HC-only candidate reuses the admitted original-Q2 residual
resume operation without changing the HIP device image. The unprofiled
OFF/ON/ON/OFF walk gives second-chunk median PP 1,303.90 → 1,315.60
tok/s. The two pair gains are +0.61% and +1.19%. TG changes 33.99 →
34.01 tok/s. The first chunk passes the frozen timing guard. All 1,024
output IDs and speculative counters match. The direct after-restore
witness matches the complete logits, 135 serialized state sections and
32-token continuation. It observes 46 half residual resume calls in
the second chunk on the candidate and zero on the control. Offline
replay, all 56 seals and release pass. GDN selection remains a separate
unresolved contribution at this frontier.
Plan `9b7500b0689bd0a23be0ae9c3135d59eed64ed7c3692b62cdd762774c29fd03a`.
Release `ad768619d5cc44027528d516ee71415ba5cf7e9769e7d5d9a3512993b690ccc7`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-hc-20261211-r1/`.

`bd7b87229` selects this HC path automatically only in the guarded C1
second-chunk envelope. Both masked build identities pass. The original
Q2 device probe sees 46 resume calls in both automatic runs and zero
in the opt-out. All four stdout witnesses match, covering complete
logits, 135 state sections and 32 output IDs across live and restored
prefixes. Local replay verifies 41 sealed hashes and both release scans.
Plan `732bd0bd865cf3504717b59532c53cea35c90c8c74db0d7c296db5c89213f997`.
Release `2d890158d0175b95814990dc13f946d7139f83f70dff45c5692c8b5b1a1ed4e3`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-hc-default-oracle-20261211-r1/`.

Separate same-source timing keeps the HC path in both arms and
changes only the second-chunk Panel16 input and recurrence.
The paired trial yields median 4K PP 1,317.26 → 1,329.68 tok/s,
with +0.84% and +1.04% per pair. Prefill at 2K and TG at both
frontiers pass the frozen guards. All 1,024 IDs and MTP counters
match. The state probes reproduce the full 4K logits, 135 sections
and 32 output IDs after restoring the first chunk. Both have 36
Panel16 and 36 input launches at the first chunk and 46 HC resume
calls. The continuation changes from zero to 36 Panel16 recurrent
and 36 input launches. Local replay verifies 56 hashes and both
empty release scans. The two measured gains use separate controls.
Plan `3a4eda8f391cbf962d63ec5d731283b0ece6afd705376ce474f309031929c38b`.
Release `151eebeffa48c93d440dc955dbbad91dd2c590d60b94c10d804698179daae868`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-gdn-20261211-r1/`.

The rebuilt `e16f2c7e5` bench and server pass masked build identity.
The automatic device proof uses the same original Q2 and live and
restored prefixes. It observes 36 Panel16 recurrent and 36 input
launches per chunk. The Panel16 opt-out observes zero of both.
All four arms retain 46 HC resume launches and match full logits,
135 serialized sections and the 32-token trajectory. The local and
frozen reviews match, with 41 artifact hashes and two empty retirement
scans. Plan `e2081b9edd034947d1d11ca50768b78d8a32b93d4ba7f120b4df87561d0170a1`.
Release `410ed64063fd9468683081bdec9e34831796c42d239860d92ff4c46fbc3454b0`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-gdn-default-oracle-20261211-r1/`.

The unprofiled combined comparison uses the first-chunk-only
`857bcbcd1` bench as the MTP control and the rebuilt `e16f2c7e5`
bench as the MTP candidate. The same candidate binary supplies both
AR anchors. All runs use C1, original Q2, the same physical IDs,
PP2048/TG128, YaRN2 and 262,273 allocated positions. Incremental
checkpoint restore happens outside the PP and TG timers.

| Frontier | AR PP | Control MTP PP | Combined MTP PP | Paired MTP PP change | AR TG | Combined MTP TG |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 2,048 | 1,550.53 | 1,603.50 | 1,596.55 | −0.76%, −0.10% | 30.246 | 35.594 |
| 4,096 | 1,325.22 | 1,298.57 | 1,320.10 | +1.49%, +1.83% | 30.180 | 34.005 |
| 6,144 | 1,318.72 | 1,294.13 | 1,288.76 | −0.82%, −0.01% | 30.256 | 35.623 |
| 8,192 | 1,324.72 | 1,298.13 | 1,296.00 | −0.47%, +0.14% | 30.380 | 33.819 |

Rates are medians, in tokens/s. All per-pair throughput guards,
3,072 output IDs and the matched MTP counters pass. The combined
repair brings the second block near its AR anchor. The third and
fourth blocks remain 2.27% and 2.17% below their AR anchors.
Both reviewers, 54 sealed artifacts and two empty retirement scans
pass. Bench SHA256
`369e7fd7107f49ec54183001dfc9947d08745d3272d5ee378d88d36f2a2d41bc`.
Plan `af12049a981587b1d143c30ef0e2168d8148ed3927dc7450df6ee965dfdbd8b6`.
Release `be8bc7b95cc07d9d6fa74103ffcd9fcf9807e5991af32d0c8a7a4e14a23c20fd`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-integrated-walk8k-20261211-r1/`.

The corresponding two normal HTTP servers pass exact recall,
structured arithmetic and typed tool-call checks at 4,491, 4,502 and
4,809 physical prompt tokens. Each request computes three prefill
chunks from cold with zero reused tokens. Both arms return the same
answers, finish reasons, reported token usage and MTP counters.
The inventory tool is rendered as structured arguments and remains
unexecuted. Both reviewers and all 41 hashes match. Two empty scans
verify retirement. This covers the reached server prompts and the
guarded Q2 MTP path.
Plan `4add72d89a628c2487b8e3d751db2a4f85fda0f9081cb061a0a7114e9ccc7b0b`.
Release `a23cab3627daecd17ba7943dda08833a5d9b92303b55fe77b1346eb23af7f6ae`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-integrated-quality-20261211-r1/`.

#### Halo Q2 prefill attribution at the 6K and 8K frontiers

The host observation build preserves the HIP device image of the
`e16f2c7e5` bench. The original fixed-input AR/MTP profiles verify
2,048 output IDs at 2K, 4K, 6K and 8K. Each continuation has one
2,048-token prefill call after restoring the preceding exact state.
The median profiler intervals and correlated kernel sums are below.

| Frontier | MTP minus AR prefill interval (ms) | GPU activity union delta (ms) | HC kernel sum delta (ms) | Recurrent kernel sum delta (ms) | Attention kernel sum delta (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | +0.53 | +0.28 | +0.82 | +0.16 | +0.51 |
| 6,144 | +28.79 | +27.80 | +13.51 | +5.77 | +0.52 |
| 8,192 | +34.68 | +35.12 | +14.43 | +6.52 | +2.38 |

At 6K and 8K MTP uses the HC issue-fence and GDN fused-half leaves.
AR keeps residual-resume and Panel16. The generic dense input
projections also change. The matched 4K selectors avoid these
substitutions at the second chunk. The profile separates snapshot
restore from PP. Host synchronization overlaps device work.
The unprofiled walk supplies throughput and the interval union
supplies elapsed device activity. R1 local validation rejected a stale HTTP port
scope before remote submission. R2 uses the no-service runner scope.
Both reviewers, 57 seals and both retirement scans pass.
Plan `2173a3a5ebd2c3fe328b2032486015ace4bf5758be99b9f02e58d224534a5f4d`.
Release `547c8dc44f67d588c769db77c4b127ca254b6f29b907f8eea9d8798d374cb543`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-integrated-frontier8k-20261211-r2/`.

Runtime `f27bd5946` adds independent off-by-default experiments
for HC and Panel16 when the full third or fourth chunk is submitted
to the original Q2 C1 MTP path at the release allocation. Source
composition and host geometry tests pass. Each opt-in records its
own SSD numerical identity. Live and restored state, dispatch and
matched throughput qualification are separate.

The masked rebuild passes the public bench and server identities.
The same-build original Q2 device oracle runs six arms. It compares
HC only, Panel16 only, both and control after exact restoration of the
6K state. It also compares combined and control with live prefixes.
At 6K and 8K, the HC variants reach 46 resume launches per chunk and
the Panel16 variants reach 36 input and 36 recurrent launches per
chunk. All six full 8K logits, 135 serialized sections, 32 output IDs
and speculation counters match. Both reviewers, 55 sealed hashes and
two empty release scans pass.
Plan `5a4fd8b03f65917643e48e40bdf02556a1624ed11d36b297c68f5e9559335422`.
Release `385c64882b19f8cc7ab88367404064ad6eafdf9b5582a8d5dc752b79b01e7f8b`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-late-oracle-20261211-r1/`.

The unprofiled same-binary ABBA toggles both later-chunk selectors
together. The baseline uses the qualified 2K and 4K paths. All cases
use the original Q2, physical PP2048/TG128, C1, YaRN2 and 262,273
allocated positions. Each warm-prefix step restores the exact state
with no replay. PP is the incremental computed block. Restore is
outside the PP interval.

| Frontier | AR PP | Control MTP PP | Combined MTP PP | Paired MTP PP change | AR TG | Combined MTP TG |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 2,048 | 1,551.45 | 1,601.90 | 1,602.16 | −0.03%, +0.06% | 30.318 | 35.593 |
| 4,096 | 1,328.13 | 1,326.65 | 1,325.70 | −0.08%, −0.06% | 30.245 | 34.005 |
| 6,144 | 1,320.86 | 1,293.96 | 1,319.83 | +1.94%, +2.06% | 30.282 | 35.616 |
| 8,192 | 1,329.15 | 1,300.00 | 1,325.45 | +2.05%, +1.87% | 30.437 | 33.800 |

Rates are medians, in tokens/s. At the two affected frontiers
the candidate is within 0.28% of the AR anchors. Every paired
PP/TG guard, all 3,072 output IDs and the matched MTP counters
pass. Both reviewers, 49 sealed hashes and two empty retirement
scans pass. This qualifies the measured geometries and input.
Plan `49cdea58cc80b854e5202b0cf09e5cc4e216937b6db8b695d411cf8c09902501`.
Release `ed62dc5020c116683346797ea0a5c58f05dd9dd8145dc1ef2b6ee8c5f611d8f5`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-late-walk8k-20261211-r1/`.

The paired normal HTTP servers use the same binary and request
payloads, with both later-chunk selectors off and on. They run exact
recall, structured arithmetic and typed
tool-call rendering at 8,811, 8,822 and 9,129 prompt tokens. Each
scored request has five cold prefill calls, zero reused tokens and
the expected output. Both arms match the rendered response, finish
reason, token usage and MTP counters. All 36 hashes match and the
independent release check records two empty scans.
Plan `1bc521e9d80e07a3882e2f7d3b9073d8ca9a38890e31f16aa187bdca592a7b08`.
Release `04c9921787707ed16b74aa19083241063cfeae6b97debfc57fbe3244284fadc7`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-late-quality-20261211-r1/`.

The local source selection `8ad12acde` enables both qualified
continuations by default in the measured geometry and retains
their independent diagnostic opt-outs. The Q2 cache policy
identifies each selected path. The default source composition and
host shape checks pass. In the rebuilt `8ad12acde` client, both late
selectors are absent from the environment in the automatic arms. On
original weights the late chunks each reach 46 HC resume calls and
36 each Panel16 input and recurrent calls. The two independent
opt-outs still isolate the planned leaves. All six full-logit, state
and continuation witnesses equal the retained `f27bd5946` digest.
Both external release scans and all 55 artifact hashes verify.
Plan `ddc3c254c0eace8f0bb1a59569aff82c9ee04f5f152c31aa43654452e87be714`.
Release `5033fbb13c90b3b04a7161c3d5571faf8a4fa8fc692054c1c3ee69669f773b28`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-late-default-oracle-20261211-r1/`.

#### Halo Q2 automatic MTP continuation comparison

The rebuilt `8ad12acde` normal selection and explicit opt-outs are
compared in an unprofiled same-binary ABBA, with two AR anchors.
The original Antirez Q2 workload uses YaRN2, 262,273 allocated
positions, C1 and physical PP2048/TG128. The PP rate times the
increment after exact snapshot restoration. Each rate is a median
in tokens/s.

| Physical frontier | AR PP / TG | MTP with opt-outs PP / TG | MTP automatic PP / TG |
| ---: | ---: | ---: | ---: |
| 2,048 | 1,552.37 / 30.262 | 1,598.62 / 35.623 | 1,601.49 / 35.545 |
| 4,096 | 1,326.99 / 30.183 | 1,325.90 / 34.010 | 1,325.45 / 33.962 |
| 6,144 | 1,320.90 / 30.268 | 1,293.32 / 35.639 | 1,319.62 / 35.566 |
| 8,192 | 1,327.89 / 30.347 | 1,298.78 / 33.819 | 1,326.52 / 33.766 |

All PP/TG guards, 3,072 output IDs and the matched MTP counters
pass. Both reviewers and all 49 artifact seals agree. The independent
release confirms two empty scans. [Samples and receipt identities](g01-halo-q2-mtp-continuation-2026-12-11.json).
Plan `4401dfd32a6c29baaa183649ca59354213e592f9ed4675da9adea8e23787f866`.
Release `c4bef4ada60c9382e7a117da4bc019d5e0c096936a86a3426dd3372060fb3f06`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-mtp-prefill-late-default-walk8k-20261211-r1/`.

### Spark common Q8 paths and routed Q4 attribution

The two original Antirez GGUFs on the development Spark have the same
tensor names. All 1,109 non-routed tensors match in type, shape and the
first 32 data bytes. This sample leaves full tensor byte identity
unverified. Of the 147 routed tensors, 96 change IQ2_XXS to Q4_K,
48 change Q2_K to MXFP4 and three retain their type.

The Q4 MoE dispatcher requests decode kernels for the shared Q8 gate,
up and down projections even on prefill. `d40d9f93f` adds an opt-in
shared prefill selector for the fixed 2,048-row Q4 shape. It leaves the
router arithmetic, routed experts and decode unchanged. The focused host
checks pass with and without sanitizers. The masked CUDA bench and server
builds, independent release and both empty scans pass. Separate
original-model device selection and quality checks are recorded below.

The default original-Q4 fixed-2K CUDA trace sums 6,452.079 ms of prefill
kernels, including 78.983 ms in those three shared Q8 projections and
5,774.812 ms across routed Q4_K gate/up and MXFP4 down. The grouped
routed kernels unpack four weight values per lane, perform scalar FP32
multiply-adds and reduce within each warp. Investigate that larger
operator family separately from reuse of shared dense paths. Preserve
the weight formats and route contract, and establish numerical checks
before timing any alternative accumulation path.

Tensor sample and host checks are in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-common-q8-prefill-host-20261211-r1/`.
The fixed-2K device attribution is in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-compact-routes-device-20261211-r1/offline-attribution.json`.

The original Q4 follow-up confirms 144 shared projections move from
`q8_packed_k32` to `q8_prefill`, with 96 grouped routed prefill and
3,072 direct routed decode launches preserved. Independent replay of
the CUDA traces reduces shared projection time from 80.081 to 27.022 ms.
Fixed PP2048/chunk2048/TG32 unprofiled medians are 315.97 → 318.57 PP
and 25.891 → 25.817 TG. PP improves by 0.77% and 0.88% in the two pairs.
Every 32-token stream matches. Prefill and decode logit hashes differ.
Both same-binary server arms pass the late correction, arithmetic and
typed tool-call fixtures with exact emitted IDs. This is a bounded
quality check for the changed floating-point order.
The performance and task reviews independently verify 38 and 17
stage hashes, respectively, including the raw traces and task bodies.
The first warmed repeat stopped after one successful command because
its wrapper expected a single execution-profile event. The retained raw
rows show one cumulative profile per sample. The external release of
that failed scope passed before the corrected probe.

Device and timing scope
`worktrees/g01-spark-serving/evidence/g01-spark-q4-common-q8-prefill-model2k-20261211-r1/`.
Task scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-common-q8-prefill-quality-20261211-r1/`.

The corrected warmed comparison includes one excluded warmup and two
measured requests per arm, in opposing orders. All 12 streams match.
The four measured samples per setting give median PP 316.33 → 319.06
and TG 26.099 → 26.131. Paired PP gains are 0.99% and 0.86%, with TG
changes of +0.04% and +0.32%. These independently released results
support selecting the phase-specific path. `d6941f687` automatically
selects it for the original-format grouped 2,048-row prefill when the
shared projections use original Q8 weights and FP8 staging is disabled.
The opt-out, partial row, decode and configured-FP8 host controls pass
in normal and sanitized builds. The qualification rates use the
preceding same-binary comparison.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-common-q8-prefill-warm-20261211-r2/`.
Registry after external verification
`3cc6a89c97c92ba574d1202597f15aa5f44de4250a6eece6320d7bd8490a57e9`.

The masked rebuild of `d6941f687` and the normal-entry verification
both pass. The original Q4 C1 default executes 144 shared Q8 prefill
GPU calls and retains 3,072 routed decode calls. The qualified original
Q4 output IDs match. Opt-out, Q4 with 2,047 physical tokens and the
original Q2 control stay outside the new dispatch. The external release
verifies 29 collected text and metadata artifacts and two retirement
scans. Both archived device trace files hash-match their sealed
collection. A local SQLite replay recovers the same dispatch counts.
The instrumented check establishes selection and numeric
scope. Use the separate warmed comparison for throughput.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-common-q8-prefill-default-device-20261211-r1/`.
Plan `bdcc95f09bf6c163e4091baf56c714cbfeddaa8bf660a96e6fc96dea3801961e`.
Registry after external verification
`68138b4b05c601cc29915884602133b251a90faac3105b7d19bd422b9a1880fa`.

#### Spark original Q4 grouped MXFP4 down at fixed 2K

The grouped down kernel at `47aa5a7e4` can consume the same
activation vector for two output rows in each warp. Each output
retains its four-value lane mapping, ordered FMA accumulation and
XOR reduction. The original MXFP4 and BF16 data formats are used
throughout. The diagnostic applies to the grouped 2,048-row BF16
prefill. Three host tests pass normally and with ASan/UBSan. The
first sanitized invocation encounters a LeakSanitizer tracing
restriction. The native retry passes with LeakSanitizer enabled.

The locally rebuilt Spark preset uses the same original Q4 weights,
2,048 physical IDs and chunk, C1 AR, 32 outputs and zero reused
tokens in both conditions. One excluded warmup and two timed
requests per process yield four measured samples per setting.

| Mode | PP median (tok/s) | TG median (tok/s) |
| --- | ---: | ---: |
| One output per warp | 318.93 | 25.968 |
| Two outputs per warp | 403.74 | 26.047 |

PP rises by 26.38% and 26.66% in the opposite-order pairs. TG changes
by +1.05% and −0.35%. All 14 output ID streams and prefill and decode
logit hashes match the qualified Q4 witness. The two separate traces
keep 48 grouped down launches and halve each X grid from 640 to 320.
Summed down time falls from 3,042.02 to 1,674.86 ms. Prefill device
span falls from 6,434.26 to 5,062.96 ms, with 3,072 direct routed
decode calls per arm.

All six workloads finish, and the original review records the timing,
device and numeric results. The final closure writer raises
`NameError` on an undefined plan digest after that review. The
external verifier confirms retirement and release in two scans.
The local replay validates 38 collected text hashes and re-derives
the timing and geometry from both SQLite traces verified against the
review hashes. The original finalizer failure is retained. The local
replay does not recreate a remote strong-collection receipt.

Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-down-two-outputs-model2k-20261211-r1/`.
Plan `901cacc4b1b05cef975eb8550258d99f1422c57817d367645d265d80250dfffa`.
Registry after external verification
`357e7bfcb23c6d27cb33f27beab040f8b8292d1b1d2f5e0a54bab8f89a1a49fc`.
Run `python3 offline-review.py` in the scope to reproduce the result.

Two sequential same-binary Q4 servers then pass late correction,
an ordered total and typed tool arguments on identical cold prompts.
The output IDs and finish reasons agree across all three tasks.
The release verifies 21 collected text artifacts. Independent local
replay regrades the archived request and response data.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-down-two-outputs-quality-20261211-r1/`.
Plan `b69ced158c22632a427f127c654f7f0a83b64b877453f92a7af6d8c5b46f8e9f`.

The rebuilt `3f483474d` bench selects the two-output path by default
on the qualified original-Q4 grouped prefill. The 48 down kernels use
320 × 7,684 blocks without an override. Explicit opt-out selects
640 × 7,684, and the optional compact route uses 640 × 6,145 without
the new mapping. The 2,047-row Q4 request takes the direct path, and
the original Q2 control reproduces its 32 IDs. Full Q4 trace arms
match the qualified output IDs and logit hashes. The CUDA traces
verify dispatch. The unprofiled comparison above supplies the rates.

All five commands and the finalizer pass. The first verification
connection times out after the keeper records child exit 0.
The read-only retry verifies retirement and release, and local replay
checks 34 collected text hashes and three raw CUDA databases.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-down-two-outputs-default-device-20261211-r1/`.
Plan `a7e67e684cfab9a485877427f3464f87fb26914574765f7ff69b4f787a33058a`.
Registry after external verification
`c093231bde67f16bf8f7b96e4fbdc7feb6efc03e5622258daa723e0d8d02b5ee`.

#### Spark original Q4 grouped gate/up activation reuse

`19aefa709` consumes each BF16 activation packet for two Q4_K output rows
in one warp while retaining the per-row FMA and reduction order. It retains
the qualified grouped MXFP4 down path. The three host tests pass normally
and with ASan, UBSan and LeakSanitizer. The first masked build failed in
CMake because the native test target requires a core-only configuration.
A separately configured fixture builds successfully. GPU fixed operands
confirm 72,547,200 exact BF16 words and both fault guards.

The original Q4 C1 AR ABBA uses fixed physical PP2048, chunk2048 and TG32
at allocation 4,096. Prefill rises from 403.87 to 460.02 tok/s in the
unprofiled comparison. The two paired gains are 14.01% and 13.81%.
Decode medians are 26.026 and 26.027 tok/s. All output IDs and logit hashes
match. Separate CUDA traces confirm 48 gate/up launches and X-grid 160
to 80. Their time falls from 2,729.76 to 2,091.46 ms. The down shape and
3,072 direct decode dispatches stay fixed. Independent release and replay
verify 39 text artifacts and both SQLite traces.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-up-two-outputs-model2k-20261211-r1/`.
Plan `7ad765ef8ed8c543c11b76e562f2dc0da3913d1581c9d1cd620879610fc80c9c`.

The candidate and control pass all three fixed original-Q4 server cases
with identical output IDs. `af8ce890a` selects the two-output gate/up
path for the qualified full grouped BF16 chunk. The rebuilt model entry
point confirms grid 80 with the default and grid 160 with explicit opt-out.
The compact route, partial Q4 shape and original Q2 exclusion controls pass.
Independent replay verifies 34 text hashes and three raw CUDA traces.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-up-two-outputs-quality-20261211-r1/`.
Plan `c23afd5fc66470f1569643932b7af0409168c1543c6ebc28c8da3a71c369bf9d`.
Normal-entry scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-up-default-device-20261211-r1/`.
Plan `d9b269cab9acab494355df803748fc69bd055ecb871ae3849a286b6c99726f57`.

#### Current Spark Q2/Q4 fixed-2K cohorts

The original Q2 and Q4 weights run on development build `3f483474d` through
the shared-core bench with 2,048 physical IDs per user, chunk2048, TG32,
4,096 positions, AR and cache disabled. Two samples per width have the same
prompt input across models and users. PP and TG below are medians of
per-user executor rates. Aggregate output rates include prompt processing.

| Model | Users | PP per user | TG per user | Aggregate output/s | Median first token (ms) | Exact outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 1 | 2,399.03 | 28.90 | 16.23 | 859.29 | 2/2 |
| Q2 | 2 | 2,464.40 | 17.22 | 17.49 | 1,390.00 | 4/4 |
| Q2 | 4 | 2,557.28 | 13.49 | 21.85 | 2,242.32 | 8/8 |
| Q2 | 8 | 2,551.06 | 9.58 | 24.70 | 4,025.17 | 16/16 |
| Q4 | 1 | 399.89 | 25.29 | 5.00 | 5,135.31 | 2/2 |
| Q4 | 2 | 404.53 | 15.53 | 5.17 | 7,778.23 | 4/4 |
| Q4 | 4 | 406.64 | 12.26 | 5.54 | 12,858.90 | 8/8 |
| Q4 | 8 | 404.37 | 8.64 | 5.71 | 23,219.48 | 16/16 |

All 60 streams equal their archived model-specific AR output IDs. At C8
both models record 254 batched rows over 37 dispatches and two singleton
calls per sample. Peak tracked GPU allocation is 84,403 MiB. The keeper
records at most 70 °C GPU temperature and the independent release checks
find both the GPU and owned process groups empty. Local replay verifies 41
text hashes, including 36 stage artifacts, and reproduces the eight cells.
SP18 still needs long-context cohort and final campaign evidence.
Plan `44ebacb04fc88258fbbef27a396fe1b5c99513ca6d4884ab327968b0d3e903af`.
[Sample data and receipt identity](g01-spark-fixed2048-cohorts-2026-12-11.json).

### Spark fixed-2K decode-service validation

The normal source `ca0b4c1a1` adds timing export to the shared client.
The masked rebuild reproduces all four audited Q4 prefill/decode SASS
hashes from `c469cfd5f`. The live client repeats two fixed PP2048,
chunk2048, TG32 samples per width and model, with the original weights,
AR, native RoPE, cache off and 4,096 positions. All 36 output streams
match their references. Each C8 sample records 256 emitted tokens from
37 batched calls and two single calls. The service metric divides total
emitted tokens by the sum of completed decode-call durations, counting
each batch once. End-to-end throughput includes prompt processing.

| Model | Users | PP per user (tok/s) | TG per user (tok/s) | Aggregate decode service (tok/s) | End-to-end output (tok/s) |
|---|---:|---:|---:|---:|---:|
| Q2 | 1 | 2,380.51 | 26.98 | 26.98 | 15.56 |
| Q2 | 8 | 2,544.01 | 9.44 | 67.99 | 24.56 |
| Q4 | 1 | 481.74 | 24.31 | 24.31 | 5.73 |
| Q4 | 8 | 497.68 | 8.56 | 61.48 | 6.84 |

This qualifies the ledger on the original Spark inference paths at the
stated widths. GPU peaks at 67 °C and sampled CUDA at 84,403 MiB. All 25
retrieved hashes, including 20 sealed artifacts, and the two independent
release scans pass. The original lock is released.
Plan `7f18b050dc792eb0cac6afeeb676d2966403d96787e5321549a127568aa03992`.
Registry `1836f9ef47e18c0e168f1bc5b018695a2387a1f5976a9623d7924f3955aed094`.
[Source data](g01-spark-fixed2048-decode-service-2026-12-12.json).
Run `python3 replay.py` from
`worktrees/g01-spark-serving/evidence/g01-spark-decode-service-native-model2k-20261212-r1/`.

### Point current-source cross-build

The read-only Point probe returns SSH exit 255 with no route and a failed
local neighbor entry. The existing HX 370 baseline remains the live
comparison reference. Local GPU-masked builds from `ab45d3baf` link
both clients. Both binaries have 32 nonempty HIP objects exclusively for
`gfx1150`. The first client configure refused a copied `gfx1151` setting,
and the second could not resolve the SDK from the moved toolchain file.
The corrected local toolchain pins the retained SDK path and gfx1150.
No inference was executed. Current Point weight loading, real dispatch,
memory, output and measured rates remain open.
Scope `worktrees/g01-halo-serving/evidence/g01-point-gfx1150-cross-build-20261211-r3/`.
See `architecture-review.json` for hashes.

The subsequent SSH probe reaches Point on the historical kernel. All four
baseline UD-Q4_K_XL shards retain their devices, inodes, byte counts and
modification times. An offline replay recovers the 2,048 physical IDs, the
128-token witnesses and the C1 median 479.881 PP / 10.440 TG. The historical
Fedora 43 ROCm image loads the new `gfx1150` bench with a private, hash-checked
library bundle and GPUs masked. The loader warns about libcurl symbol version
information and `--build-info` exits 0. The original lease is available,
while the active router's `llama-server` is a live KFD client. The router
continues serving. Point inference and the comparable performance run wait
for a coordinated free window.
Scope `worktrees/g01-halo-serving/evidence/g01-point-readiness-20261211-r7/`.

The refreshed `a3838f4c3` bench and server each contain 32 nonempty HIP
objects exclusively for `gfx1150`. Both masked builds and the architecture
review pass. The new bench also loads in the same pinned Fedora 43 ROCm
image on Point and reports `a3838f4c3`; the existing libcurl symbol-version
warning remains. The container runs with no GPU devices, model mounts or
network. The four shard identities and the archived 2,048-token input
replay again match. `llama-router` still owns the live KFD client at PID
2048. The original-weight Point run remains pending a coordinated handover.
Build `worktrees/g01-halo-serving/evidence/g01-point-gfx1150-cross-build-20261211-r4/`.

The unified `70b467743` source independently builds the bench and server
with the devices masked and confirms 32 nonempty gfx1150 objects each.
Bench SHA256 `6093283f4b6414f21f5b6a3f9e07b70f75e731296cdeefff900916aa798e5e12`.
Server SHA256 `be7e153fb5be27191f6927fc4aeafbf9e991c0b1d8eeeecb123ea9b62434ca95`.
R56 still observes router PID 2048 using KFD. This local build is ready
for a device-admitted Point comparison with the retained original weights.
Scope `worktrees/g01-unified-qualification/evidence/g01-unified-point-gfx1150-cross-build-20261212-r1/`.
Runtime `worktrees/g01-halo-serving/evidence/g01-point-readiness-20261211-r25/`.

R26 confirms on the same host and kernel that the router still owns
KFD PID 2048. The current native `synapse-lie-bench-report` replays the
unaltered historical five-width archive and separately compares its
C1 and C8 records, including physical token hashes, complete output,
phase timers and the measured samples. Both comparison cells are exact.
The negative C8 control changes one physical ID and recomputes the input
hash. The report rejects it for a physical input mismatch. The historical
C8 aggregate TG median is 32.837 tok/s, equivalent to 4.105 per user over
that shared decode interval. Use the filtered historical JSONL for the
same-suite C1/C8 qualification after Point ownership is available. Model
load and memory estimates remain separate from throughput and measured
host/device memory. Evidence
`worktrees/g01-halo-serving/evidence/g01-point-readiness-20261211-r26/`.

## Spark and Point

Spark r7 at ~2400 PP refers to the native affine4/group32 64K sample
(2384.32 / 30.65), including first sampling, rather than a fixed-2K
Antirez comparison. The retained separate original Antirez Q2 source
`7382bac210ab38cbccf4a419e580ca4d505c69bf` measures 2492.09 / 28.95 versus
its 2443.17 / 29.16 parent, C1 PP2048, chunk2048, TG32. The later cross-platform
candidate records Q2 1104.91 / 28.91 and Q4 173.07 / 22.99 at PP2048/chunk2048,
TG128. Those two latter runs are single samples. The Q4 direct four-warp
expert launches once per token, with grouped resident prefill unfinished.

A separate retained December 5 control, `spark-antirez-q2-reference-2k-20261205-r1`,
does fix the input, TG and allocation differences. Comparing its raw
`current.jsonl`, `reference.jsonl` and `tokens.txt` confirms identical physical
IDs, PP2048, chunk2048, capacity4096, C1, TG32 and KV8. It still changes the
client/measurement boundary:

| Retained Spark arm | Client and source | PP / TG |
| --- | --- | ---: |
| Reference rerun | Public shared-core `--suite core`, `7382bac21`, completed executor calls | 2438.21 / 26.69 |
| December port | Headless CUDA diagnostic, `8a64f5f38`, direct phase durations | 1119.87 / 22.23 |

The published r7, November 9 plain run, December 5 reference rerun and
December 5 direct diagnostic are four distinct records. The direct plan
records packed Q2 gate/up but does not establish that it selects the
reference's bounded shared Q8 pair, typed routed decode and HC projection
routes. The December matching protocol is the next comparison witness,
with both arms run through the same shared-core client and output/timer
contract plus actual dispatch. Profile separately to identify which
operator and CPU/device boundary explains the gap. A direct timing ratio
cannot identify the first bad commit.

The reference and local develop diverge at `17b4c9f0b046`, with 1,662
develop-only and 1,196 reference-only commits as of this audit. Preserve
the current changes and intake the matching staged implementation under
SP09/SP16/SP17 before assuming graph and long-context support. The
corresponding signal paths and prerequisites are recorded in the
[canonical Spark plan](../../DGX-SPARK.md). Keep SP12 and SP16–SP18 open.
Spark development SSH responded in the December 10 inventory. Exclusive
eligibility was not established. The reference service remains frozen.

A follow-up read-only `.158` inventory confirms both executable hashes.
The reference supports `--suite core` and reports the pinned native CUDA
build. The December 5 executable prints the direct `--backend antirez-q2`
usage and has no shared-core front end. `CMakeLists.txt` selects that direct
client for `LIE_CORE_ONLY`; with the full product it has the distinct
`synapse-lie-kernel-bench` target. A matching candidate needs the full
`synapse-lie-bench` build. The host `pkg-config` inventory lacks metadata
for OpenSSL, json-c, curl and ICU, among others. Check the retained build
toolchain before prescribing a new dependency or running a comparison.
The GPU query lists no compute clients at the observation time. That
observation confers no lease. Local hashes and command exits are under
`evidence/g01-spark-comparison-inventory-20261210/` in the roadmap worktree.

The December matched-protocol plan hash is
`c322c6f06e511647cc33d6ca9de08c73475c51b431b5a3268a2df016f101d620`.
The closed bundle JSON hash is
`dc13ccda74c1c71639330edc3f46a2acad8bd1cc4961a0aa6e90b5f8e911536d`.
Those files are in the retained cross-platform worktree inventory
`evidence/cross-platform-20261205/spark-q2-reference-2k-r1/`.

A local Git source archive from `8a64f5f385d5739a6e43a3d723c2dce201001788`
was built in the existing masked `.158` SDK, with `LIE_CORE_ONLY=OFF` and the
public `synapse-lie-bench` target. Both build and masked `--suite core`
identity checks pass. The original lock was released and independently
reacquired for two empty owned-process and GPU-client scans. The first
release checker expected uppercase Docker error text. A read-only rerun with
case-insensitive matching verifies closure and seven file hashes.

| Shared-core 2K ABBA arm | PP samples and median | TG samples and median |
| --- | ---: | ---: |
| `7382bac21` reference | 2394.00, 2406.84 · **2400.42** | 26.675, 29.807 · **28.241** |
| `8a64f5f38` candidate | 1118.02, 1124.89 · **1121.46** | 23.749, 29.522 · **26.635** |

Both use identical physical IDs, original Q2 weights and C1 PP2048/chunk2048,
TG32, capacity4096, KV8, serving cache disabled, and completed executor
call timing. Both pairs show a 53% PP loss. TG has greater spread. The
reference repeats the known output exactly. The candidate repeats its own
output and matches only 10 of 32 reference token IDs in each pair.
The source has a neutral kernel plan snapshot in
`src/cuda_qwen4exp_executor_optional.c`; the current public client therefore
has no final CUDA `kernel_dispatch` event. The reference reports 48
joined shared-Q8 prefill launches, 96 HC upmix and 96 HC down submissions.
The older direct diagnostic for the candidate shows packed routed gate/up
and down, separate shared prefill, several FP8 dense projections and native
F16 HC. Those counts describe that direct run. They prioritize actual
device tracing with the current public client before assigning a kernel
cause or adopting any candidate precision.

All four benchmark commands exit 0. The frozen reviewer exits 1 because it
expected a dispatch event from the candidate. The offline review verifies
timings and token identities from all 23 hash-checked artifacts. This
unprofiled comparison leaves cross-build output parity open. The original lease
is released and two external scans found no owned processes or clients.
Plan `fd6afc78deac954166c9bd5e034783b43bacdac99fbc4d0e2df2dce8c52a5820`,
keeper `c604d98350fca8f712a4b5ffd4191605ce193be98c1a25377aba3dfab410fb96`,
offline review `59a2e1881890cc627de5dcfd0a86bad3f064446a6bbae39a8343460c3cf8aacd`.
See `worktrees/eco-p00-roadmap/evidence/g01-spark-core-q2-model2k-20261210-r1/`.
SP12 and SP16–SP18 are still open. No Spark settings or services changed.

### Spark fixed2048 device trace

A separate TG1 Nsight Systems window on the same public core binaries,
input and weights passed both commands and the timing review. CUDA activity
records show the shared core spending 919.045 ms in 48 launches of
`qwen4exp_iq2_gate_up_grouped_register_prefill`. The reference spends
95.545 ms in 48 `iq2_gate_up_large_k128_warp_input_rows_prefill` launches
and 62.410 ms in 96 `iq2_gate_up_small_k32_scale_cache_parent_small_prefill`
launches. The 761.090 ms difference accounts for about 78% of the profiled
PP call delta (849.898 → 1824.733 ms). Routed Q2 down contributes another
~77.5 ms of device-duration difference (95.031 → 172.569 ms). Load, transfer
and other kernels are retained in the raw traces. The device-duration sums
apply to the profiled run. Use the separate ABBA for throughput.

The first intake targets the two original IQ2 leaves on the shared C17
validation path for the exact reached packed shape. The existing dispatch
remains the control. Direct parity checks and a measured dispatch witness
are required before adopting either leaf. The reported 10/32 cross-build
ID match still requires a separate diagnosis and SP12 remains open.

Plan `92f0c0c699157d5429e1dbc9cb7c037dbe696ddfc1f7b78d027a098fb180bece`,
review `dfae9b04dae3be338fb2e9228e866420c44e8ecd03673fdd98cd82ae889c92ea`,
strong `9ef1b7fc194c9015fa9f25250026a3756219f54566acaa5c2e103151054a91a4`,
independent release receipt `7b79973a4e1e934544d609c54f8d4014942207ee51d306dc8e2f139a0b9c13af`.
The original-lock check and two empty owned-process and GPU-client scans
passed. Read `worktrees/eco-p00-roadmap/evidence/g01-spark-core-q2-trace2k-20261210-r1/`
for the two commands, raw SQLite/NSYS archive and independent receipts.

### Spark fixed2048 IQ2 recovery slice

`feature/g01-spark-iq2-prefill@68a47c4b3` retains the measured K128
warp-input and K32 scale-cache leaves behind the default-off build option
`LIE_SPARK_IQ2_FIXED2048_PREFILL`. The C17 path validates original packed
IQ2 views, one fixed2048 chunk and 64-row item layout before CUDA
submission. It caps the selector at the source's measured envelope and
preserves the status from each submitted leaf. The preparation step
checks SM12.1 and launch resources during model admission.

The CUDA-masked Spark build and three local ASan/UBSan CTest contracts
pass. Initial configurations returned exit 1 for an incompatible
targeted-test flag, then exit 1 for the unavailable general-suite JPEG
dependency. The first targeted compilation returned exit 2 for missing
column-warp constants. R5 keeps the original 1×8 warp geometry and uses
the existing SDK to build the fixture with the focused core-only
configuration, then the normal client without general tests.
All attempts have independent retirement receipts. The synthetic fixture
in a separate exclusive window covers 16/32/48/64-row items, verifies
stock packed, specialized packed and raw grouped BF16 equality and
compares original bytes with the independent oracle. It exits 0.

The original Q2 GGUF then ran two public-core clients in ABBA order with
identical physical PP2048, chunk2048, native capacity4096, TG32, KV8, C1,
AR and cache off. The candidate executable SHA-256 is
`af2746a668ad2561efb18c3aa5f3bbcb5f3308672e9595dcc6b6dd2d76544f42`.

| C1 2K build | PP A / B | Median PP | TG A / B | Median TG |
| --- | ---: | ---: | ---: | ---: |
| Shared-core control `8a64f5f38` | 1115.98 / 1120.90 | 1118.44 | 29.149 / 29.260 | 29.205 |
| IQ2 candidate `68a47c4b3` | 1908.10 / 1924.78 | 1916.44 | 29.291 / 29.063 | 29.177 |
| Historical native reference `7382bac21`, separate window | 2394.00 / 2406.84 | 2400.42 | — | 28.241 |

Paired PP gains are 70.98% and 71.72%, and TG changes are +0.49% and
−0.67%. Both candidate sequences match every control ID. Both shared-core
builds still match only 10 of 32 native historical IDs. At these medians,
the remaining native-to-candidate PP gap is about 20.2%. Keep SP12 and
SP16–SP18 open. The scope does not admit a rollout to other chunks,
layouts or model families.

Four model commands, masked preflights and independent review exit 0.
The 20 artifact hashes and original-lock release verify. Model plan
`e80d78055077e0ac421d8847163e92939a216f2167040b02cf1dec7438e25e71`,
review `3c5b54c7cc6b0dbde0907d28643b3ceecf890ff4048d45ca7dae88c4a784131d`,
strong `cad6384a292241892c679ddf8c9f2412e1a7109a3e51fb9f942a8ebe45e948fd`,
independent release `baeb9af9ecea022604f2aff17b189654a78a3f6c3b0c8170dcf239ea6d828046`.
See `worktrees/g01-spark-iq2-prefill/evidence/` for the
`g01-spark-iq2-fixed2048-{build,fixture,model2k}-20261210-*` packets.
A separate TG1 device trace confirms the selected IQ2 leaves. The control
uses 48 grouped calls totaling 918.685 ms. The candidate uses 48 K128
calls totaling 96.018 ms and 96 K32 calls totaling 62.284 ms. Total IQ2
device time is 158.303 ms. The profiled PP call measures 1835.537 ms for
the control and 1073.687 ms for the candidate. The one output ID matches.
Routed Q2 down still accounts for 170.42 ms in the candidate against
95.03 ms in the earlier native trace. Neither trace supplies unprofiled
throughput.

Trace plan `3359630ca304033790ebd4e99adc21c7e352fedaaca21c60e25cc46e2e82f9d8`,
review `50b779d5f534a433fa3a96b4993e3c057228457778284fbb5f23729687325491`,
strong `280c82eec0045335942063e113b5d2e51302a7ad8dee7766d846be42b2b07bfb`,
release `feb46714eb6276b9dcb111f36f1a88beb92ea339a1da61f2d90b10e496f76973`.
Raw SQLite and Nsight reports are in
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-iq2-fixed2048-trace2k-20261210-r1/`.

#### Original weight policy restoration

Historical commit `5c58c51bd` forbids lossy model weight requantization.
The composed control reintroduced a 4,096 MiB Q8-to-FP8 staging budget and
permitted lossy F16-to-Q8 HC phase settings. Its retained trace includes
228 FP8 prefill calls. The matched native reference trace contains none.
`b4e6d6e84` restores the shared C17 policy, checks the weight owner's
admission and rejects the unsupported HC build/CLI masks. The negative
policy test and the normal and ASan/UBSan focused suites pass.

The original Q2 replay holds the IQ2 leaf and benchmark protocol constant.
The FP8-enabled control measures 1917.22 PP / 28.998 TG. The original-weight
candidate measures 1794.73 PP / 28.876 TG. PP decreases 6.77% and 6.01%
in the paired arms. All 32 generated IDs match across these four trials.
Both arms still match only 10 of 32 IDs in the historical native reference.
The fixed input cannot establish general numerical or task parity.
The remaining 25.2% PP gap to the native median is measured across
separate matched windows. Retain the original weight policy and diagnose
the residual timing and output differences.

Plan `c7440f39c7386abfaabd0600061b393a787c07adc23acba6d4b1377a1e44ea6b`,
review `609b083b9ff1613262a6e742792c16271526e7a7d5f3e729c2b6524b46a2beac`,
strong `e5ff3df73ea8dc6a1fb298d77fff83b7d4fbce011457319dc536ba598530cbd3`,
external receipt SHA256
`3b3dd010b2c40cb766dcc4115e2ed993d2e09c0b98b2c211c32e9493311e646d`.
See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-original-weight-model2k-20261210-r1/`.

#### Fixed2048 original Q2_K routed down

The C17 gate in `44e1b05af` and `8d0cc364c` admits the previously measured
`q2_down_native_code_window_prefill` geometry only for the original
fixed2048 packed route. The default-off build keeps other layouts and
decode on the existing path. The masked build and separately admitted
four-bucket GPU fixture pass stock BF16 equality, an independent original
Q2_K oracle and the sticky status control. The first compilation failed
the missing 48-row fragment guard and is retained separately.

| ABBA arm | PP A / B | Median PP | TG A / B | Median TG |
| --- | ---: | ---: | ---: | ---: |
| `b4e6d6e84` original precision with IQ2 leaves | 1805.67 / 1791.24 | 1798.45 | 28.970 / 28.972 | 28.971 |
| Add Q2_K down `8d0cc364c` | 1916.47 / 1931.28 | 1923.87 | 28.899 / 28.958 | 28.928 |

The paired PP increases are 6.14% and 7.82%. TG changes by −0.25% and
−0.05%. All 32 output IDs match the immediate control. The native
historical sequence first differs at token 11. The remaining positional
mismatch count includes the autoregressive continuation after that
divergence. The native throughput median remains 2400.42 PP, leaving the
candidate about 19.9% below it across the separate matched windows.

A distinct TG1 trace confirms 48 selected Q2_K down launches at 94.909 ms
total against 168.299 ms in the control. Both retain the 48 K128 and 96 K32
IQ2 calls and have no FP8 staging or FP8 dense prefill launch. The largest
remaining selected symbol is original Q8 dense prefill, 387 calls /
344.590 ms in the candidate. That device sum identifies a cost center.
It does not represent a standalone stage improvement or throughput.

ABBA plan `af4c0c42c48b04740968d541b38cbfab38cbb8af5cad5c335e3f85fb62e4d928`,
review `de6cc4124e30ad2203f41e1e11057a31dc2202e35c6b4cf17059275e4a872c14`,
20-artifact collection
`adffdc72870b83bf0d41d9e3fa79d9a3e98fd6901ff2df890138bf749737939e`,
external receipt `690e78b05300034f49d3a68231a353778a305fa0d399499017da7f0494749678`.
Trace plan `d280f2be1f0d302d40868f5048a1b091595258c7dddb538febded0cd9c9ea23a`,
review `3c639abedde713a69243bf72fed3aaac4daa23fa2f69cb2f0f6ff7688abded09`,
16-artifact collection
`d5c0d4af5c8dd67990c2fc38c9391a3b52e4e18c4bb2b4e2fa1a598b36a48114`,
external receipt `bf9b69b4ba4f21bd4b0f895ffa4823cf62ab4ddbdf0166bc649826a787e83864`.
The first post-release SSH check timed out. The second completes the
original-lock verification. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q2-down-*-20261210-*/`.

#### Original-format dense cuBLAS control

The Q2 down candidate's largest remaining device symbol is the original
Q8 dense prefill. The retained `LIE_DS4_CUBLAS_PREFILL_CANDIDATE` covers
a broader set of dense tensors. A GPU-masked build and separate fixture
verify all 44 synthetic FP64, guarded-output and immutable-input cases.
The original Q2 fixed2048 ABBA compares the same source, original weights
and routed leaves with only that option changed. Median PP/TG falls
from 1929.25/28.970 to 1009.83/28.377. Candidate PP is −47.87% and −47.45%
in the paired runs. Both candidate outputs match only 12 positional IDs
against their control and 29 against the native reference. Neither
quantity (12 or 29) measures task quality. Keep the broad selector off
and investigate the first differing score on the common physical history.

Plan `b99203dd49a9fe75dc72b711a6892fe3657e1ab3ba92ba6baeac8ceba18259f6`.
The verified build, fixture, model and independent original-lock receipts
are under `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-original-dense-*-20261210-*/`.

#### Fixed2048 original Q8 warp geometry

`ebf7222e9` recovers the small original Q8 fixed2048 warp geometry from
the measured October 26 LIE path. The guarded GPU fixture compares every
output byte with the current stock on five shapes and checks untouched
output and tails. A matched original Q2 replay moves median PP from
1924.19 to 1952.71, with gains of 1.17% and 1.79% and exact all 32 IDs.
The median TG is 28.941 → 28.817. The two positive samples fall below
the frozen 2% materiality threshold for this pair. Keep the candidate
available opt-in and retain the modest measured result with its limit.
The gap to the same-protocol native reference remains about 18.7%.

Plan `cb37ad47daf633360aa17fce3bfe337ea51a7ec61e764106bbf5d4c4fe7af801`,
review `31e7d09b57bf49d3a399836e6d4c9b4382374bcd75d15a7886c8c18465efbdd6`,
external receipt `722839df4aa87991d211cab050972c1257cb72d3b4a7b4d2d69dabb7dd1e6e8a`.
The first SSH submission timed out before stage. A read-only check
confirmed the same registry and absent stage, then the frozen replay
ran and released the original lock. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-warp-model2k-20261210-r1/`.

#### Largest reached original Q8 prefill group

A read-only regrouping of the verified packed-down TG1 device trace shows
that `dense_register_prefill` mixes Q8, F16 and F32 instantiations. The
actual unguarded original-Q8 GDN prefix shape M2048/N16384/K2560 alone
accounts for 131.485 ms across 36 128×16-grid calls in its candidate arm
and 133.428 ms in the control. The historical public HC86 composition
reports 62.397 ms for 36 calls to its prepared Q8 prefix library path.
This cross-run kernel gap motivates an isolated intake. It does not
establish attributable end-to-end gain. The other leading instantiations
include 84 unguarded Q8 `20×16` calls at 64.783 ms, and 96 native F16
`3×16×2` calls at 48.974 ms. The raw traces are in
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q2-down-trace2k-20261210-r1/raw-traces.tar.gz`.

`62e547505` adds an opt-in comparison for the original joined GDN Q8
prefix only. It retains the original weight source, prepares the BF16
multiplicands used by the existing Q8 MMA in a bounded C17-owned arena,
and uses FP32 cuBLAS accumulation on the admitted stream. The equivalent
BF16 operands preserve the existing conversion; the library reduction
order still needs numerical and model checks. Thirty-six prepared matrices
and 32 MiB workspace require 3,053,453,312 additional bytes. Other shapes,
attention, guarded launches and AR decode retain their previous dispatch.
The masked build and full-array fixture pass, with all 33,554,432 output
values exact against its sparse independent oracle. The separate unprofiled
original-Q2 ABBA preserves all output IDs, with PP 1952.29 → 1751.12
(−10.95% and −9.66%) and TG 28.853 → 28.826. The option remains off. The
targeted TG1 trace confirms replacement of the 36 original kernels
(121.482 ms) by 36 vendor GEMMs (62.891 ms). From the 2048-row embedding to
logit reduction, `cuLibraryLoadData` totals 296.200 ms versus 4.046 ms.
The separately profiled device span increases 1000.137 → 1267.553 ms.
The profiles identify deferred code loading as a major contributor to the
negative candidate even though its selected device leaf is faster.

`2d10a7cb1` ports the historical capture-only code preparation before READY.
It budgets 74 MiB of transient input/output storage, captures the original
GDN library enqueue, validates kernel-only nodes and destroys the graph
without instantiation or execution. Startup, exact outputs, peak memory,
throughput and timed code loading are checked in their own scopes.

The second unprofiled ABBA recovers PP 1951.54 → 2056.09 (+4.89% and
+5.83%), TG 28.786 → 28.850, and all 32 IDs in each pair. The separately
profiled run finds 36 vendor GEMMs at 65.033 ms versus 36 native Q8
work units at 122.557 ms. `cuLibraryLoadData` during the measured device
span drops from 296.200 ms in the unprepared candidate to 4.115 ms after
startup preparation. The matched trace reference has 3.845 ms. The candidate
records one begin/end capture before embedding, zero startup vendor GEMMs
and zero graph instantiation or launches in that interval. Load-to-ready
varies across both plain pairs (reference 29.551–31.219 s, candidate
29.738–30.677 s). This scope leaves a 14.34% PP gap to the 2400.42 matched
native reference and retains the option for explicitly selected builds.

Plan `7baa5f3190a06630191317123c8dbabb8c8e30e5b69bb5f89122befb0baf8393`
ABBA and plan `7085883870a23dd05213b1ddd539ee842cffda9b9b2abed170ad03706dc80c2c`
device trace pass all command, hash and release checks. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-gdn-code-{model2k,trace2k}-20261210-r1/`.
The local `code-prep-audit.json` and `runtime-attribution.json` are derived
from the sealed Nsight SQLite files.
The initial synthetic report, plain model receipt and separate trace are under
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-gdn-{fixture,model2k,trace2k}-20261210-r1/`.
The SQLite reduction is `attribute.py` beside `runtime-attribution.json`.

#### Native output divergence diagnostics

The direct state bench captured no logits on any of the historical,
original-weight shared-core or broad dense cuBLAS builds. All three
commands return exit 1 and report `Shared gather workers are still retiring`.
The keeper and artifact verification succeed. This message is observed
during teardown and the client retains only one error string. The primary
failure cannot yet be attributed to gather retirement. A separate public
core check compares top-1 at the same physical prefix computed as two
prefill chunks. Its result has a different scope from the original AR
history and from a complete logits probe. The public core check selects
native 2574, shared 2574 and broad dense 3766 at the same physical
frontier. Their one-by-one AR counterparts select 2574, 3766 and 3766.
This isolates a path-sensitive difference for the shared build. It does
not identify a particular kernel or establish any score margin. Prefill
diagnostic plan `288a30fddd5897a6c862445ffbccd06234c2c644df08469e97564ac01f1fb558`.
State diagnostic plan
`076835a578954a882b97317ca48128ceeef8f697ccb8a2b1c78bf57e864b649f`.

A subsequent diagnostic relinks the exact archived engine objects with a
client that explicitly continues after the first EOS. All three builds share
2,048 physical prompt tokens and the same ten AR-generated IDs before the
first divergent output. The ordered logits at physical frontier 2,058 are:

| Build | ID 2574 | ID 3766 | Top-1 gap | Selected ID |
| --- | ---: | ---: | ---: | ---: |
| Historical native | 22.875 | 22.875 | 0.000 | 2574 |
| Current original-weight shared core | 22.625 | 23.625 | 1.000 | 3766 |
| Broad original-format cuBLAS diagnostic | 22.750 | 23.875 | 1.125 | 3766 |

The native output uses the lower ID at an exact tie. The shared-core margin
changes on an identical AR history. The broad dense selector barely moves
that margin and remains off after its prefill loss. Per-layer attribution and
quality qualification remain pending. The diagnostic relink has no throughput
meaning. All three GPU commands and the external checks pass. The first
collector incorrectly decodes the binary input as UTF-8. `verify-r2.py`
excludes it from text output and still verifies its raw SHA256 against the
strong collection. See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-token11-exact-logits-20261210-r1/`,
plan `1f610bfa72d141f269157bb28b7bd51054980ce125dadf6d128ea476dd7fd8e3`.

The two diagnostic relinks retain those exact AR logits and capture 49
BF16 residual rows for each phase. On the final row of the first prefill,
all 49 boundaries and their 10,240 values agree. On the tenth AR decode,
the input embedding and layer-0 output agree. The first difference is the
zero-based layer-1 output, with 10,017 of 10,240 values different and
relative L2 difference 0.1710. At layer 47 the relative L2 is 0.08386.
The layer-1 span includes PLE in this model family. The capture has not yet
separated its effect from the remainder of the layer and from prior state.
All archive-object relinks and model calls pass. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-token11-layer-rows-20261210-r1/`,
plan `ae0946d11f0203834d9911b48866c04a7f8adb0326d0e3711009abec8faa1666`.

The next capture isolates the original PLE stage and again reproduces the
same scored output. Every captured PLE buffer agrees on the last prefill row.
On the tenth AR row, the first captured PLE input already differs.
The BF16 table has 2,557 of 2,560 words different and the incoming
convolution tail has 92,074 of 92,160 different. After PLE application,
9,980 of 10,240 BF16 residual words differ. Both status words agree.
Two model calls and independent release pass. The local receipt verifies
17 textual artifacts and the binary digests in the strong collection.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-token11-ple-rows-20261210-r1/`,
plan `4f3ba15d849d677aea007b2a5431d9050ba23620298a21a34c1ffbdd301c13eb`.

The shared State stores committed tokens chronologically. The Antirez
hash planner consumes lags from newest to oldest. The shared integration
passed the chronological array directly and also selected its oldest
token when extending a one-row forecast. `76d831b0a` adapts both paths
while preserving the shared State ABI. Before the fix, the corrected
row-plan and gather fixtures fail with distinct history tokens (CTest
exit 8). After it, row plan, gather stage, joined state binding and state
owner pass five repetitions in each normal and ASan/UBSan build. The
normal application configuration lacks local YAML; the focused core
configuration supplies the tested targets. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-ple-order-host-20261210-r1/`.
The subsequent original-model ABBA compares the prepared `2d10a7cb1`
build with the correction `76d831b0a` while keeping original-Q2 weights,
fixed2048 PP, TG32, AR, KV and all prefill options identical. Both controls
match 10 of 32 native IDs and both corrected runs match all 32. The PP
median is 2073.99 → 2054.66 (paired −1.305% and −0.561%) and the TG median
is 28.765 → 28.883. Both pairs pass the frozen 5% PP and TG guards. This
restores the observed sequence on the matched prompt. Other prompts,
long context and cohorts still require qualification.
All four commands and 25 collected hashes pass, with two independent
empty retirement scans. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-ple-order-model2k-20261210-r1/`,
plan `8d8298be60d4fa9bc7332e2ccec516c4b3957036987d27b31f5b03887701112f`.
The masked candidate build passed after an initial SSH timeout. The
retry checked the unchanged registry, absent stage and empty GPU.

The local `g01-spark-remaining-prefill-trace-audit-20261210-r1/inspect.py`
reduces the verified native reference and shared prepared trace. The
unmatched trace windows span 803.779 and 951.682 ms from first embedding
through first logit reduction. Routed IQ2 gate/up and Q2 down now account
for approximately 253 ms in both. The 96 original F16 HC up/mix consumers
take 101.459 ms on the shared candidate and 52.950 ms in the retained
native complete-tile module, excluding packing. Dense Q8 geometries and
grouped residual work also differ. This prioritizes a matched HC test
with original values, prepared code and the real owner/consumer path.
`16a46f79f` imports the complete-tile numerical leaf under a scoped
option, using the existing C17 validation and workspace loans. Its
immutable gate table charges 8 KiB. Three host HC contracts pass three
times in normal and sanitizer configurations. The CUDA-masked build
passes. Synthetic GPU qualification compares all 20,971,520 projected
and 5,242,880 mixed BF16 words against the existing original F16 route.
Every word and the guard checks pass.

The original Q2 physically matched fixed2048 ABBA compares the PLE
correction with and without the complete F16 leaf. PP median is
2066.74 → 2167.46 (+4.39% and +5.36%), TG 28.795 → 28.750, and all four
32-token outputs match the older native reference. The separate CUDA
trace measures 101.501 → 50.678 ms across 96 matching consumer calls.
The preserved native end-to-end reference is still 2400.42 PP.
Longer contexts and cohorts are still open. Keep the option scoped.
The fixture, model and trace verify 11, 25 and 17 collected hashes with
independent release. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-hc-complete-{fixture,model2k,trace2k}-20261210-r1/`.

#### Spark original Q8 recurrent output projection

`1c971bb32` extends the prepared GDN route to the original Q8 output
projection at M2048/N2560/K6144, alongside the input projection at
M2048/N16384/K2560. The source weights remain Q8. The scoped candidate
holds 1,132,462,080 additional bytes of model-owned BF16 multiplicands.
The dual-shape synthetic oracle compares 38,797,312 BF16 words and
passes every word.

The original Q2 C1 fixed2048 ABBA compares the post-PLE, complete-tile HC
control and the additional output projection. Median PP is 2164.78 →
2206.90 tok/s (+1.45% and +2.44% in the two pairs). TG is 28.777 →
28.733 tok/s. All four 32-token outputs match the same native reference.
The candidate remains 8.06% below the matched native PP of 2400.42.
These are qualification-build results for one prompt and depth.

In the separate TG1 trace 36 raw output projections are replaced by 36
vendor GEMMs and 36 operand-preparation calls. The raw group drops by
50.672 ms, while the added GEMM and preparation take 29.577 and 9.246
ms. The profiled prefill span moves from 941.671 to 928.243 ms. This
trace identifies the executed path. Run throughput comes from the
unprofiled ABBA.

The synthetic, model and trace check 11, 25 and 17 collected hashes
with independent release. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-gdn-output-{fixture,model2k,trace2k}-20261210-r1/`.
Model plan `d1c32007a48362520d4ec94914039a81daf56631adb380c95c0a10e84fa7e574`.
Trace plan `d15048335d3f203f5cd7c87a17246e1e9b19769ebc638ef01e9fbe383a0911f6`.

#### Spark exact-subset F16 HC-down fixture

`c29c9b52c` preserves the original F16 source and admits the one-component
consumer only for the fixed 2048×320×10240 prefill geometry when every
source value is finite and exactly representable in BF16. The source-byte
certificate is scoped to the creator's immutable resident view. The C17
inspection fixture covers all 65,536 F16 encodings and transactional read
failure. Three normal and three ASan/UBSan repeats pass after correction
of the fixture's interpretation of F16 non-finite decode results. The
first failing fixture is retained.

The masked build and independent release pass. In the separate synthetic
GPU window the output and split partials match all 7,864,320 F32 words
across four cases. Graph replay matches. The test verifies 40 rejected
loans, 13 detectable mutations and 32 guard regions. Ten stage hashes,
including the two binary arrays, verify after release.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-hc-f16-subset-{host,build,fixture}-20261210-r1/`.
The original-Q2 fixed2048 ABBA compares `1c971bb32` and `c29c9b52c`.
PP is 2210.55 → 2243.43 tok/s (+1.28% and +1.70% by pair). TG is
28.729 → 28.752 tok/s. All four 32-token outputs match the same native
reference. Four model commands pass and 20 stage hashes verify after
release. This candidate stays scoped. The matched native reference of
2400.42 remains 6.54% ahead when expressed as the candidate's shortfall
from baseline.

The sealed reviewer incorrectly labels its scope with the previous Q8
projection title. The plan, asset identities, executed arguments and
measured outputs bind this result to the F16 comparison. The retained
`offline-scope-review.json` verifies that binding against the sealed
review hash and preserves the original text. Model plan
`8fa8e2b9a475a16bf9f815e3162ab8e201153f11c1b1dcef476afd619506d0d1`.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-hc-f16-subset-model2k-20261210-r1/`.

The separate TG1 trace confirms 96 projection calls at the measured
shape. Projection device time is 49.254 → 34.242 ms, and the candidate
uses 0.609 ms for the 96 split-reduction calls. The main device span
from input lookup through first logits is 878.37 → 862.15 ms. The
historical native device span is 803.78 ms with its own trace receipt.
The largest directly paired remaining Q8 projection differences are
QSA N13952 at 34.8 versus 22.0 ms and QSA N2560 at 16.7 versus 10.4 ms.
Use those geometries for the next narrow investigation. The 16 stage
hashes and all four raw profiles verify independently. Trace plan
`a11c1943f8d666a501d1ece7cc9c092306eec82d6fdc13779ea03bba6937e402`.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-hc-f16-subset-trace2k-20261210-r1/`
and its `first-logits-attribution.json`.

#### Spark quality scope and QSA follow-up

The archived native `7382bac210` build and the corrected shared build
produce the same 32 output IDs for the retained fixed2048 prompt. The
repeat model checks establish output identity on that prompt. They carry
no measured task-quality result for other prompts, long context, tool
usage or cohorts. The earlier SP16 four-prompt checks are evidence of
their own source revisions and known task limitations. See
[SP16](../../DGX-SPARK.md#fixed-implementation-roadmap) and the [exact-input quality record](../../PROGRESS.md#sp16sp17-ds4-decode-selected-after-exact-input-quality--october-14-2026).

The QSA follow-up `ff94a388e` restores the measured M2048/N13952/K2560
cell of `7382bac210`'s vector full-grid pair-store implementation. The
current trace spends 34.8 ms in 12 original Q8 projections. The historical
trace spends 22.0 ms in the same shape. Each call consumes original Q8
codes and F16 scales plus BF16 input and output. Their unique logical
extents total 105,582,592 bytes per call. This is a lower bound from shape,
with cache and reload traffic unmeasured. The paired scope has no measured
memory-ceiling verdict.

The shaped CUDA leaf reuses the already admitted group-major code/scale
planes bound by the C17 joint QSA projection. It uses no additional weight
storage. Only the exact BF16 prefill, aligned loan and supported device
are eligible. The raw route covers guarded calls, tail shapes and
unavailable compatible planes. The change retains the FP32 K-order,
independent BF16 rounding and original Q8 weights. The two C17 host
contracts pass three times each normally and with ASan/UBSan. After the
GPU-masked CUDA build, the synthetic device oracle matches all
28,573,696 BF16 outputs against the same-build raw route. Output sentinels
remain intact. Both external release checks pass.

The original Q2 C1 fixed2048 ABBA compares `c29c9b52c` and `ff94a388e`
with the same PP2048, chunk2048, TG32 and cache-off setup. PP is
2265.76 → 2272.71, with paired changes +0.44% and +0.17% against the
frozen 1% gate. TG is 28.766 → 28.604. All four 32-token outputs match
the original native reference. All 20 stage hashes and the independent
release check pass. Keep the kernel opt-in pending useful system benefit.
Model plan `f0c9f2f00675e7505aa86dab22b7d93be208451ea5705c915d5f7595f6cc20a5`.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-qsa-{host,build,fixture,model2k}-20261210-r1/`.

The separate TG1 trace confirms the twelve selected QSA launches at
36.143 → 22.037 ms, matching the historical kernel's 22.048 ms.
The input-lookup-to-first-logits device span moves 869.529 → 847.492 ms.
The unprofiled TG32 medians correspond to 903.892 → 901.127 ms.
The two protocols have different instrumentation and output lengths.
The individual operator recovery is verified. The repeated model gain
does not clear its frozen acceptance gate. Trace plan
`f60c0b3758858b80aca61736dfcb83adba85fe2b1981105ebc0c263a9938d56a`.
The trace reviewer, 16 stage hashes, four raw profiles and external
release verify. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-qsa-trace2k-20261210-r1/`.

#### Spark direct typed GDN prefill

GDN projection packing takes 19.843 ms across 36 calls in the QSA candidate
trace. The native trace has no calls to that kernel in the same interval,
and the typed-plane consumer in `7382bac210` reads the projections directly.
The opt-in build at `6422f3ec0` adopts that layout for the exact 2,048-row
original-GGUF GDN prefill. The existing front, scan, back and convolution
tail retain their arithmetic. The C17 projection validator checks the
main and rate plane extents before submission. The compiled selector
requires the GGUF prefill geometry and compatible typed loans.

Three host contracts pass in normal and sanitizer builds. The independent
GPU fixture verifies 20 bitwise buffer pairs, including state and
frontiers, under guarded and unguarded execution. It also checks 60
mutations and 40 fault-guard cases. All 11 fixture stage hashes verify.

| Original Q2 fixed2048 C1 AR TG32 | Control | Direct typed GDN |
| --- | ---: | ---: |
| Prefill PP, median token/s | 2259.701 | 2291.198 |
| Decode TG, median token/s | 28.611 | 28.679 |
| Historical native output IDs, each sample | 32/32 | 32/32 |

Both orders improve PP by 1.292% and 1.495%, above the frozen 1% gate.
Both arms use the same physical IDs, weights, off-cache policy, preparation
options and CUDA device. The staged and direct consumers come from separate
builds. The model review and independent release verify 25 files.
Model plan `c7968988d008bef81c2f7a818c5ff4737bd60640b84b5e63b0b1216dad2386c1`.

A separate TG1 trace selects the typed front and back template in all 36
recurrent layers, drops all 36 fixed-geometry packs (20.278 ms in the
control), and retains the 36 convolution tails. The front plus back cost
rises from 32.396 to 35.448 ms. The device span from embedding through the
first logits falls from 866.492 to 846.123 ms. These are profiled timing
intervals. The trace review and independent release pass. Trace plan
`191401ca4f01e67cc8081f5c407e3d575b64a0c8d4d66cae0e6cf3a6c4142b4c`.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-gdn-typed-prefill-{host,build,fixture,model2k,trace2k}-20261210-r1/`.
The build option stays opt-in pending integrated qualification. The
candidate remains 4.55% below the matched native reference of 2400.42 PP.
The 32 matched IDs cover a single prompt. Model quality and the remaining
SP gates require broader evidence.

The archived NSight SQL replay compares the post-change device span of
846.123 ms with the native 803.779 ms. The two biggest scoped Q8 projection
differences are the N13952 input (36.405 → 22.048 ms from current to native)
and the N2560/K6144 output (17.435 → 10.440 ms). The first variant already
has a negative original-model promotion verdict. The output also needs a
guarded enqueue and an original packed-operand provenance check. Treat the
remaining projection, shared Q8 K640 and HC differences as separate causes
to verify. Device sums do not predict whole-model throughput.

#### Spark guarded Q8 QSA output

The grouped output path already owns the original Q8 code plane and
original F16 scales in its decode pack. `6606f2bc7` reuses that pack for
M2048/N2560/K6144 BF16 prefill. It consumes the existing upstream status
and sends work through the same stream. The guarded specialization
runs only on Spark and uses no extra model weights. The unguarded N13952
QSA candidate stays independently selectable.

The host contract passes normally and with ASan/UBSan. The sandbox
prevented LeakSanitizer from attaching, and its failure is retained.
The masked build reports 98 registers, zero stack and local memory,
1,024 static and 50,176 dynamic shared bytes for the selected kernel.
The synthetic GPU fixture verifies all 5,242,880 BF16 output words and
both output boundaries. A captured replay checks three fault states
and verifies suppressed output for both nonzero states. The older
N13952 helper also revalidates 28,573,696 BF16 values.

| Original Q2 fixed2048 C1 AR TG32 | Control | Guarded QSA output |
| --- | ---: | ---: |
| Median PP, token/s | 2297.723 | 2304.433 |
| Median TG, token/s | 28.739 | 28.521 |
| Native output IDs in each arm | 32/32 | 32/32 |

Four matched pairs change PP by −1.764%, +0.949%, +0.258% and −0.307%.
TG is lower in all four pairings, including −4.868% in the first.
The positive median PP does not clear the frozen per-pair 0.5% requirement.
Keep the variant opt-in. The eight model commands, review and 41 collected
hashes verify with independent release. Plan
`b4c500e082d718af6ed9fea9e02403628de07c5776acf38364cb9c430735c664`.

The separate device traces confirm twelve selected output kernels
at 16.565 → 11.260 ms and unchanged raw N13952 input dispatch.
The first-embedding-to-logits spans are 841.665 and 848.084 ms.
The model timings and profile therefore do not support a whole-prefill
gain. Trace plan
`31b2621fa837c73d795569a851ce474ff83c9a595e93ab8c603df7d77dac23ee`.
Independent release and four raw-profile hashes verify after retrying
one read-only SSH timeout. The trace workload was executed once.
Evidence in
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-q8-qsa-output-{host,build,fixture,model2k,trace2k}-20261210-r1/`.

#### Spark SP12 and retained SP16 inputs

The current original-weight policy prohibits lossy Q8-to-FP8 model
requantization. Both the common C17 policy resolver and the weight
owner reject a nonzero FP8 budget. The focused host policy test
rechecks that rejection and preservation of the unchanged destination.
The previous FP8 findings belong to the historical optional configuration,
whose open qualification is preserved under SP12. Original-Q2 recovery
uses the admitted original-precision path.

The four SP16 original 2048-token prompts were retrieved from the frozen
R38 evidence. The individual byte hashes match both the R38 plan and
the original prompt manifest. The same Q2 file stat is present in the
current Spark plan. Reuse these exact prompts to compare the native
reference with the recovered direct typed GDN configuration, keeping
TG512 EOS runs separate from speed measurements. The earlier cases
include incomplete answers and truncation, which remain quality limits.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-sp16-retained-inputs-20261210-r1/`.

The eight R2 original-weight requests on `.158` completed with exit 0.
The archived native `7382bac21` and recovered `6422f3ec0` returned identical
IDs and finish conditions in all four cases. Both report the default
runtime reasoning mode as on, with identical physical prompt IDs rendered
without a thinking prefix. The offline text review yields:

| Retained case | Tokens / finish | Task result in both arms |
| --- | --- | --- |
| SPSC ring | 512 / length | Partial. Cursor ownership and the writer's ordering are present. The reader section truncates. |
| Sorted library carts | 512 / length | Partial. A two-pointer merge and simultaneous-cart contention are present. The ordering discussion truncates. |
| Forecast horizon | 479 / stop | Pass. Explains sensitivity to imperfect initial conditions. |
| Quote and memo | 10 / stop | Partial. The quote is exact. The memo rewrite is absent. |

R1 exited before inference when the archived CLI rejected the `--thinking`
capability check. R2's post-workload report exited 1 on an undefined digest.
Independent release and two empty retirement scans passed. The 43 verified
artifact hashes and metadata-only token lookup permit local replay without
repeating inference. Run `python3 read-output-ids.py` and
`python3 review-output-text.py` under
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-sp16-retained-quality-20261210-r2/`.
See `offline-rubric.md` there and plan
`7b493de854b14a21b967d780997d9c2224f19d6bd9e268ae2b850dd4ac667651`.
This bounds the quality comparison to the retained prompts. SP16's broader
qualification remains open.

The December 11 expanded-cap comparison uses the latest Spark
`3f483474d` build and the same native `7382bac21` reference, original Q2
weights and the four frozen physical prompts. With a 1,024-token limit
and natural EOS, all 2,259 emitted IDs and all finish reasons match.
Every earlier 512-limit stream is an exact prefix.

| Retained case | Tokens / finish | Task result in both arms |
| --- | --- | --- |
| SPSC ring | 1,024 / length | Partial. Both cursor-ordering examples are present. The wraparound discussion truncates. |
| Sorted library carts | 746 / stop | Partial. The merge is actionable. An example contradicts sorted insertion by claiming that processing carts sequentially necessarily disorders the shelf. |
| Forecast horizon | 479 / stop | Pass. Explains sensitivity to imperfect initial conditions. |
| Quote and memo | 10 / stop | Partial. The quote is exact and the rewrite is absent at natural EOS. |

Eight requests exit 0. The independent release proves 45 artifact hashes
and two empty retirement scans. The first collection call failed shell
quoting. A corrected read-only collector and local replay succeeded.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp16-retained-quality-1024-20261211-r1/`.
Plan `4ba8ec1a29a7a4bf6dbafd19030c5f39871a18cdae980ce30990a84048f0112d`.
This is bounded non-regression evidence with shared limitations. SP16
also requires the other integrated quality conditions.

The uninstrumented integrated build `8b62dd334` replays the four physical
inputs against the sealed native receipt. It matches all 1,513 output IDs
and each finish condition. Two answers hit the 512-token cap, the forecast
stops at 479, and the quote-only answer stops at 10. The retained task
review therefore still applies. The four GPU commands, 28 hashes and
independent release pass. Bench SHA256
`4ed311e118f96ae2c20cefd0303e285e5982d2f2a842ca2f32a830b0ddba2237`.
Plan `8d5e6ff6a3f6e68ae77c0cd99d6f4751e997915ac22e7e4acf64fb13f7c6e04a`.
See `worktrees/g01-spark-serving/evidence/g01-spark-sp16-integrated-quality-20261210-r1/`.

The December 12 ring-only replay uses the same physical Q2 input,
`7382bac21` and `c469cfd5f`, C1 AR, chunk2048 and no cache. Both reach
natural EOS at 1,238 tokens with the cap raised to 2,047. All IDs agree
with each other and the first 1,024 match the earlier capped receipt.
The answer now covers reader and writer ownership, acquire/release on
the peer and own cursors, full and empty checks, and wraparound. Its
later prose contradicts the code for the peer cursor load and
overgeneralizes how C++ atomic operations map to x86. This is equivalent
behavior on the retained case with a shared explanation defect.

The independent release and local replay verify 18 files and two empty
scans. Released registry
`c2762d60b732d86d5f329578f03ebcb8441db108bfb75018a10604c2ff42be93`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp16-ring-eos-20261212-r1/`.
The broader retained library and memo quality gaps still apply.

#### Spark GDN arena eligibility under a bounded memory plan

The earlier enabled build charged all prepared Q8 GDN operands and
capture workspace as mandatory. `74019b14b` first admits the original
resident plan, including packed expert storage and the known device and
host costs. The optional GDN charge must fit the applicable memory domain
and leave workspace headroom. The shared core and the kernel diagnostic
pass the identical choice to the weight owner. When it declines the
prepared arena, original packed and encoded consumers retain their
admitted budget and the projection falls back to original Q8.

Host checks cover the budget boundary, discrete and shared memory,
overflow, failure without publication and forwarding the decision to weight
startup without changing the existing teardown contract. Three focused
CTests pass five repeats each in normal and ASan/UBSan builds. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-optional-gdn-memory-host-20261210-r1/`.
A GPU-masked CUDA build completes the shared benchmark, server and kernel
diagnostic. Independent release verifies seven files and the benchmark
identity. The first verification command used the wrong Python invocation
and was corrected without rebuilding. Plan
`30a2482fdd851350e8c3ae6e485c32af6d534e7dc4bb1f359773486d56845bd2`.
See `worktrees/g01-spark-iq2-prefill/evidence/g01-spark-optional-gdn-memory-build-20261210-r1/`.
The host proof bounds known allocations. On the original Q2 GGUF, the
same diagnostic binary admits 4,263,510,016 bytes of optional GDN state
at the wider budget. At 54,221 MiB it keeps the mandatory original
operands with 4,128,965,216 bytes of workspace headroom. It refuses
50,219 MiB before loading weights. The wider trial selects 36 prepared
calls for each of the 16384×2560 and 2560×6144 projections. The tight
trial selects the 72 matching original-Q8 calls in their place. Both
TG32 streams match the archived native IDs. These two samples qualify
the allocation choice in the tested C1 geometry. Keep other shapes
and runtime pressure in the SP17–SP18 matrix. All 29 artifact hashes
and independent release pass. See
`worktrees/g01-spark-iq2-prefill/evidence/g01-spark-gdn-memory-model2k-20261210-r1/`.

#### Spark combined release build and initial SP18 results

`aae707dd0` brings together G01's separate scheduler commits and the
release preset with the measured original-weight prefill paths. The
GPU-masked build checks all eleven preset choices in the actual CMake cache
and links the shared bench, server, kernel diagnostic and report. Eight
focused host contracts pass three times in normal and ASan/UBSan builds.
The build and release verify under plan
`290d93fe5d8117cdb7bf42eb7946777f91c7bae7d44cece90ab3b55a0364953d`.

Three original Q2 C1 samples at PP2048/TG32 report median executor
PP 2311.56, range 2286.43–2328.89. TG is 28.94, range 28.63–28.98.
The window exits 1 in the report step after inference succeeds. The native
and Python report parsers rejected the CUDA provider's aligned state format.
`1abefb5f0` binds it to the CUDA identity and preserves the unknown-format
and synthetic refusal cases. Normal and sanitized tests pass. Both native
report builds export the original hashed JSONL to JSON, CSV, SVG and PNG.
The Python parser accepts the same bytes and emits JSON and CSV. Its plot
step exits because matplotlib is absent from the local Python environment.
Evidence in `worktrees/g01-spark-serving/evidence/g01-spark-native-report-replay-20261210-r1/`.

The continuation reruns neither C1 inference nor its failed exporter.
Its strict C2 comparison detects divergent greedy output at index 2
between peers with identical physical input. The first alert records
31 batched calls, 62 rows and two single calls. Both streams and the
failure are kept. C4 and C8 did not start. No conclusion yet assigns
the drift to a specific kernel. Both failure windows have an
independently verified release. See
`worktrees/g01-spark-serving/evidence/g01-spark-serving-cohort2k-20261210-r{1,2}/`.

The direct CUDA diagnostic preserves the prompt and the first two
generated IDs. Serial chooses ID 248045 at the third token. Both
synchronized cohort rows independently choose 71093. This reproduces
the serial-versus-batched difference outside the shared-core scheduler.
The mixed shared-core run used the two different continuations for
otherwise identical requests. The whole diagnostic and the external
release pass with 17 artifact hashes. See
`worktrees/g01-spark-serving/evidence/g01-spark-cohort-first-drift-20261210-r1/`.
The next diagnostic captures the complete accepted BF16 logit vectors at
that frontier, before selecting the third token. The C2 peers have
bit-identical logits. Against C1, 247,962 of 248,320 BF16 words differ,
with maximum absolute error 31.9375 and relative L2 1.2971. ID 248045 is
42.75 in C1 and 10.8125 in C2. ID 71093 is 7.0 in C1 and 12.4375 in C2.
This locates the discrepancy before greedy selection. The first changed
layer remains to be identified. All 17 artifact hashes and independent
release pass. Plan
`50f270cbd58fc4f90d8738b39d5acfed836b368dc4e518ee7aff328836771d12`.
See `worktrees/g01-spark-serving/evidence/g01-spark-cohort-logits-model2k-20261210-r1/`.

The first layer witness adds ordered, pinned D2H copies after the embedding,
each of the 48 residual writebacks and PLE. Both modified files belong to
a diagnostic source archive built with the GPU masked and the existing
release preset. The original weights and both numerical paths are unchanged.
The C1 command preserves the third-token vector bitwise and writes 100
populated BF16 rows of 10,240 words each. It then exits with SIGSEGV and
an incomplete trial summary. The frozen driver stops before C2. Independent
release verifies two empty owned-process and GPU-client scans. The raw
C1 rows and the failed summary remain in the collection. The compact trial
summary keeps only the physical token counts and IDs. R2's build fails
on the now-unused formatter and independently releases. R3 removes that
formatter and its include. Both diagnostic sources pass strict C17 object
compilation locally. The build, release and both matched model commands pass.
See `worktrees/g01-spark-serving/evidence/g01-spark-cohort-layer-rows-model2k-20261210-r1/`.

The R3 readbacks preserve all three prior accepted BF16 logit vectors at
the identical physical frontier. Every captured prefill boundary agrees.
The decode embedding agrees across C1 and C2. The first changed decode
residual is after zero-based layer 0. Its 10,217 of 10,240 differing BF16
words have relative L2 0.81437 and maximum absolute difference 0.102539.
Both C2 peers agree exactly at all captured decode boundaries. The PLE
boundary already carries divergence. The diagnostic leaves open which
operator inside layer 0 first changes the result. The frozen review, all
19 collected artifacts and two external retirement scans verify. Plan
`760f265cda1a4d23d2c9ed4fb154a22ccc8b0c6c0b5e553b10ede3d6a727c3cf`.
See `worktrees/g01-spark-serving/evidence/g01-spark-cohort-layer-rows-model2k-20261210-r3/`.

The first witness also exposes an independent reporting defect. Successful
older logit diagnostics contain `(null)` for previously unnamed dispatches.
The R1 witness terminates before completing the report. A host fixture
reproduces undefined access to path index 23 in a 23-entry table under UBSan.
The enum already defines HC-complete, HC-F16-subset and QSA-prefill after the
last formatter entry. `969f900ba` binds names to their enum values and handles
unknown path or reason IDs explicitly. Both benchmark entry points use the
same formatter. Profile-report, decoder-schedule and recurrent-layer tests
each pass five times in normal and ASan/UBSan builds. This correction affects
post-trial telemetry. The layer-0 numerical investigation remains open.
See `worktrees/g01-spark-serving/evidence/g01-spark-profile-report-20261210-r1/`.

The layer-zero substage witness preserves the prior 50 activation
boundaries and all three accepted BF16 logit vectors. Both CUDA model
commands produce complete reports with the registered HC labels. The
HC input to GDN is bit-identical across C1 and C2. The GDN branch output
already differs at 2,557 of 2,560 BF16 words (relative L2 1.00375), and the
two C2 branch outputs match exactly. Both commands, the review, 19 collected
artifacts and independent release pass. Plan
`58fe201577bb8cb80eb8e66bd37a17321f16cba0b07786228a35fcead89f9c53`.
See `worktrees/g01-spark-serving/evidence/g01-spark-cohort-layer0-model2k-20261210-r1/`.

The retained GDN cycle shifts convolution windows in place and keeps the
accepted recurrence row for a later fold into the selected state. The
runtime switches the GDN bank after acceptance even though this cycle
never writes the alternate bank. Stabilizing the bank is a uniform-cohort
diagnostic. Production also needs committed state for transitions between
C1 and native cohorts, and for cohorts that change membership. The pending
row owner currently refuses to omit a stream with retained replay rows.

The diagnostic keeps the cohort bank unchanged after acceptance. Serial C1
retains its complete activation and logit identities. Both C2 peers recover
C1's third greedy ID, 248045. The layer-zero GDN discrepancy falls from
2,557 to 2 BF16 words, with relative L2 falling from 1.00375 to 1.91e-6.
The first HC writeback becomes bitwise equal. End-to-end BF16 logits still
differ, with relative L2 0.05672 and maximum absolute difference 0.5. This
confirms a stale-bank cause for the large recurrent error. The run exercises
an unchanged two-peer cohort for three generated tokens. Both model commands,
19 collected artifacts and the independent release checks pass. Plan
`7b40ece5d8bc81939c8817542432e5493a2bd2c95a478a550ceeb74e8afb3373`.
See `worktrees/g01-spark-serving/evidence/g01-spark-cohort-gdn-bank-model2k-20261210-r1/`.

`8173907ff` in `feature/g01-spark-serving` binds the active and alternate
state banks for each admitted slot. It uses the existing GDN tree final-state
write and a grouped convolution shift into the alternate bank. The accepted
GPU event gates publication and completed banks carry no pending replay.
The generic GDN cycle still supports lazy replay for other callers.
Host fixtures reject aliased banks, accept changing stream sets
`{11,22}` then `{22,33}`, preserve current banks before event retirement
and discard the alternate candidate on a failed commit. Sixteen focused
CTests pass three times each in normal and ASan/UBSan builds. The C17
runtime also passes a syntax check against fixture CUDA declarations.
The first legacy fixture failure
and the corrected reruns are retained in
`worktrees/g01-spark-serving/evidence/g01-spark-cohort-gdn-paired-host-20261210-r{1,2,3}/`.
The original .158 release has registry SHA256
`412ee8284e8cc5932933f2ca184fab4d9b4a4898360023d3af5d8894f34b824c`.
The initial SSH attempts time out before staging. A subsequent read-only
admission passes and the masked CUDA build compiles all four targets.
The original Q2 fixed2048/TG32 window completes three C1 and three C2
trials. All nine 32-ID streams match the native witness. Each C2 trial
records 31 batches, 62 batched rows and two single decode calls. C1 median
PP/TG is 2297.93/28.896. The aggregate counters establish mixed single
and batched decoding. Per-request cohort order remains unobserved by this
benchmark. C4 fails before output with the QSA device table loan guard.
C8 and cancellation were not reached. Independent release and offline
verification of all 18 collected files pass. See
`worktrees/g01-spark-serving/evidence/g01-spark-cohort-gdn-paired-model2k-20261210-r1/`.

`2f51b7ab4` fixes the C4 guard by lending and uploading the exact active
capacity prefix of storage reserved for the maximum cohort width. Five
normal and sanitizer tests pass three times. The independent masked CUDA
build and release pass. The original Q2 replay on that build completes
three samples at each width with PP2048, chunk2048, allocation4096, TG32,
AR and cache off. All 45 output streams match the native 32-ID witness.

| Requests | Exact streams | Median executor PP per request | Median executor TG per request | Median wall output including prefill |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 / 3 | 2,303.93 | 28.986 | 15.981 |
| 2 | 6 / 6 | 2,390.63 | 17.009 | 17.432 |
| 4 | 12 / 12 | 2,455.28 | 13.334 | 21.166 |
| 8 | 24 / 24 | 2,467.57 | 9.527 | 24.456 |

Rates are tokens/s. C1 PP spans 2,283.97–2,335.88 and TG spans
28.561–29.004. Every C4 sample records 33 batches, 126 batched rows and
two single calls. C8 records 37 batches, 254 batched rows and two single
calls. Per-request timings overlap. Aggregate wall output also includes
queueing and prefill and has a different denominator from executor TG.
The separate cancellation probe exits 1 before borrowing output. Its
natural EOS policy differs from the forced-length throughput trials,
whose first selected ID 248046 is a stop token. Retain the failure and
repeat the probe with the SP16 case known to emit 512 natural tokens.
Artifact verification and independent release pass. See
`worktrees/g01-spark-serving/evidence/g01-spark-cohort-gdn-paired-model2k-20261210-r2/`.

The repeat with the retained SP16 prompt admits both requests with natural
EOS. Seven native C2 decode batches run while the owner retains the
borrowed output. The peer produces 32 tokens and completes. The held
request stops at eight tokens while blocked, then retires on cancellation
after the borrowed bytes are verified unchanged. All twelve captured files
and both release scans pass. See
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-cancel-20261210-r1/`.

### Spark staggered HTTP decode membership

The original Q2 AR server on `2f51b7ab4` reproduced a failure with
two short requests at different decode positions. The first owner
batch combined one cached first token with a single forward. The next
batch entered the native collective at positions 48 and 46 and failed
before either request advanced. The provider reported
`Invalid duplicate multi storage span`. Both requests retired with
backend failure. Slot recycling also reported an error during shutdown.
The R2 workload exit is 1. Its eighteen captured files and two independent
retirement scans verify. Plan
`b76de4c39b112012511c85e0b04730a1eb3c0e47e66ff14c1da8304bdacd4965`.
R1 exited at masked startup with a missing `libllhttp.so`. R2 used the
library from the pinned build image in the private run directory.

`97af9ce2d` clears the two score aliases when the largest active cache
capacity is at most 2,048. The collective's dense storage contract
already requires empty aliases. Its sparse path retains the score
storage and existing kernels. The state-binding fixture fails on
`2f51b7ab4` with preallocated score aliases and passes on the corrected
source. Composition checks verify zero reported score bytes for dense
storage and continued rejection of a nonempty dense score loan. Six
focused tests pass three times each in normal and ASan/UBSan builds.

The separate `8b62dd334` fix preserves the provider diagnostic and
classifies a terminal failed-state window as a backend failure. The
executor then retires the shared runtime without recycling individual
slots. A refused start with a usable runtime keeps its original error
status. The focused lifecycle test reproduces the former failure and
passes three times each in normal and ASan/UBSan builds. Its failure
injection uses a synthetic runtime on the host.

The corrected server diagnostic uses a 4,096-record ring in its private
build overlay. The preceding 128-record trace dropped events during
the initial serial request. The ring expansion and linker witness
apply only to the diagnostic. Use the separate archived throughput
results for performance comparisons.

R3 replayed the same workload on corrected `97af9ce2d`. All 12 requests
completed. Stable IDs show A → A+B → A → A+C → A at dispatches
204, 213, 230, 239 and 256. B and C join at a different position and
retire before the next solo dispatch. A produces the identical 96 IDs
as its serial control. B and C match the corresponding eight-ID prefix.
Two later prompts each process 7,676 physical tokens across four chunks.
They acquire exclusivity in order and allow zero new decode dispatches
while held. The original model runs 46 full eight-row dispatches after
all eight rows have consumed their first token. The ninth HTTP request
returns 429 `queue_full`.

The trace has 670 events with zero loss. The server, driver and frozen
review exit 0. The independent replay verifies all 24 collected file
hashes. The two scans verify retirement and release of the original
Spark lock. Plan
`e647df546db39634565eb5688a407bfe708d6acecbd25e553606756901bb67fa`.
The replay checks original-weight AR serving and membership. The
terminal-error fix is a later commit with its own focused host evidence.

Raw folders under `worktrees/g01-spark-serving/evidence/` are
`g01-spark-sp18-membership-model-20261210-r1/`,
`g01-spark-sp18-membership-model-20261210-r2/`,
`g01-spark-sp18-membership-model-20261210-r3/`,
`g01-spark-short-qsa-cohort-host-20261210-r1/` and
`g01-spark-failed-cohort-retirement-host-20261210-r1/`.

### Spark original Q2 C1 long replay

The current build `2f51b7ab4` replays the original October 14 long-walk
corpus. The six physical input hashes, chunk2048, 262,144-token allocation,
TG128 and the three snapshot/two replay restore methods match the archived
`corpus-walk-v2` protocol. PP counts new input tokens only. Each frontier
has one observation and all 128 generated IDs match.

| Physical prompt | New tokens | October PP / TG | Development PP / TG |
| ---: | ---: | ---: | ---: |
| 8,192 | 8,192 | 1,127.08 / 19.96 | 2,243.68 / 28.19 |
| 16,384 | 8,192 | 1,133.46 / 20.45 | 2,184.90 / 28.11 |
| 32,768 | 16,384 | 1,107.52 / 20.27 | 2,108.66 / 27.72 |
| 65,536 | 32,768 | 1,067.14 / 19.84 | 1,977.95 / 26.91 |
| 131,072 | 65,536 | 992.78 / 19.74 | 1,764.10 / 26.65 |
| 262,015 | 130,943 | 860.35 / 19.13 | 1,367.81 / 25.85 |

Rates are tokens/s. The window takes 336.59 s. Sampled limits peak at
58,982 MiB device memory, 70 °C GPU and 78.3 °C platform temperature.
Fourteen collected files and independent release verify. This is a
same-protocol historical replay with one sample per frontier. The
fixed2048 gain comparisons use the separate scoped results. Source data
and plan identities are in [Spark qualification](g01-spark-qualification-2026-12-10.json).
Raw scope `worktrees/g01-spark-serving/evidence/g01-spark-sp18-long-c1-20261210-r1/`.

### Spark matched uninstrumented fixed2048 replay

The original Q2 GGUF and the retained 2,048 physical IDs are shared by
the native `spark-sharedpair-7382bac21` and integrated `8b62dd334`
binaries. The core bench uses C1, chunk2048, TG32 with fixed length,
capacity4096, AR, and cache disabled. Rates use the completed executor
intervals with two samples per arm in ABBA order.

| Arm | PP median and range, tok/s | TG median and range, tok/s |
| --- | ---: | ---: |
| Native reference | 2397.39 (2393.15–2401.64) | 29.291 (29.270–29.312) |
| Integrated | 2292.13 (2279.33–2304.92) | 28.539 (28.512–28.565) |
| Integrated change | −4.39% | −2.57% |

Both PP pairs favor the native reference, by 5.09% and 3.69% relative
to the native sample. All four 32-token streams match the retained
native output IDs and the four bench commands exit 0.
The frozen reviewer exits 1 because the integrated product still
reports a neutral kernel plan and omits the dispatch event. The
offline reviewer verifies the matched timing protocol and all 23
file hashes. Independent retirement and lock release pass. Treat the
timing and exact outputs as measured and keep dispatch attribution open.

The neutral response originates in `src/cuda_qwen4exp_executor_optional.c`.
The sibling `feature/spark-phase-specialization` has the model-owned HC
catalog in `ed1194dd3`. Audit its provider bindings and current numerical
eligibility before porting its observation contract. Use a separate
original-Q2 device trace on the current executable to localize the
remaining gap. Preserve the uninstrumented ABBA as the reference for
that investigation.

Plan `ac7f07bdd2c1d67b4d4086757beb788c402748285f6332e919fa9e638ddc3416`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp17-integrated-fixed2048-20261210-r1/`.

### Spark fixed2048 matched CUDA attribution

The separate CUDA-node traces use both exact ABBA executables, the same
original weights, the same 2,048 physical IDs and all 32 matching output
IDs. They locate prefill from the full-prompt embedding to the first
vocabulary reduction, and decode from that boundary through the final
reduction. Each arm records 32 matching reduction shapes, with 31 decode
forwards after the first token. The interval union includes CUDA kernels,
memory copies and memsets. It excludes process startup from both spans.

| Device trace, ms | Native | Integrated | Change |
| --- | ---: | ---: | ---: |
| Prefill span | 807.20 | 852.13 | +44.93 |
| Prefill CUDA activity union | 784.85 | 825.17 | +40.31 |
| Prefill without recorded activity | 22.34 | 26.96 | +4.62 |
| Decode span | 1094.05 | 1123.67 | +29.62 |
| Decode CUDA activity union | 1055.25 | 1083.32 | +28.07 |
| Decode without recorded activity | 38.80 | 40.35 | +1.55 |

| Selected kernel family, summed ms | Native | Integrated | Change |
| --- | ---: | ---: | ---: |
| QSA Q8 input N13952 / K2560 | 22.15 | 36.25 | +14.10 |
| QSA Q8 output N2560 / K6144 | 10.80 | 16.69 | +5.89 |
| Shared Q8 down N2560 / K640 | 6.74 | 10.36 | +3.62 |
| F16 HC injection N4 / K10240 | 22.27 | 26.94 | +4.67 |
| F32 router N512 / K2560 decode | 19.73 | 36.75 | +17.01 |
| F32 joined GDN N96 / K2560 decode | 6.92 | 9.68 | +2.76 |
| IQ2 gate/up decode | 135.96 | 144.24 | +8.29 |
| Q2 routed down decode | 96.88 | 96.00 | −0.88 |

The two QSA leaves account for 19.99 ms of additional kernel time.
The integrated path uses `dense_register_prefill` from the common
Q8 dispatch. The native path uses the lossless plane-backed vector
pair stores. The integrated path already carries the guarded and
unguarded exact QSA alternatives. The paired fixed2048 comparison below
tests both alternatives after the full-array and fault oracles. The prior
isolated inconclusive runs remain available as controls.

The decode gap is concentrated in the two original F32 projections.
The integrated Qwen dense caller selects raw DS4 `native_matvec_rows`.
The natively qualified `5230fe709` and `9b9ccf78c` use a separate
exact BF16-representable storage loan and FP32 accumulation only on
the two measured single-row output contracts. Carry the immutable
certificate, budget and raw fallback into the integrated owner when
adapting this path. This is separate from changing KV or quantizing
model weights. The trace shows comparable Q8 vocabulary-head timings,
and does not support prioritizing a head change for this gap.

Both profile executions, the phase-boundary checks, the four raw
Nsight artifact hashes and independent retirement pass. The complete
geometry and stage tables retain device timing and dispatch counts.
Use the uninstrumented ABBA for published rates. Plan
`ffb5360c84c3abdd2615f19c7d958dda4b29d21a76b56174f771581aaca92b26`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp17-integrated-trace2048-20261210-r1/`.

### Spark paired exact QSA prefill

Two binaries from the same `8b62dd334` source differ only in the two
QSA prefill options. The candidate runs the original Q2 weights and
the retained 2,048 physical IDs in one chunk, C1 AR, TG32 and cache
off. Before loading the model, the GPU oracle checks all 28,573,696 BF16
entries for N13952/K2560, all 5,242,880 entries for N2560/K6144, both
output guards and all three guarded graph fault cases.

| ABBA arm | PP tok/s | TG tok/s |
| --- | ---: | ---: |
| Control A | 2309.82 | 28.570 |
| Paired QSA A | 2328.76 | 28.473 |
| Paired QSA B | 2359.44 | 28.509 |
| Control B | 2311.03 | 28.494 |
| Control median | 2310.42 | 28.532 |
| Paired QSA median | 2344.10 | 28.491 |

PP gains of 0.82% and 2.09% clear the positive-pair threshold. The
median gains 1.46%, above the prespecified 0.5%. TG changes by −0.34%
and +0.05% within the prespecified 1% loss limit. All four 32-token
streams match the native IDs. Offline review recomputes timing and
validates 28 collected hashes. The keeper and two independent release
scans pass. The measured candidate is an experimental build.

Plan `8129171bf0a3a803be38e7ddf6b1eeea19e616064d0f0a23e0253c81ace58a0f`.
Candidate binary `a4e6a59d7f645c4f72e2d33e1f78376a7d14a63fc82caf7a35e2365d82641797`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp17-qsa-paired-model2048-20261210-r1/`.

A separate candidate-only device trace records 12 launches of each
expected specialization, all between the full-prompt embedding and first
vocabulary reduction. QSA input takes 21.67 ms and guarded output takes
10.95 ms, against 36.25 ms and 16.69 ms in the integrated control trace.
The trace preserves all 32 IDs. Its model exits 0 and the frozen reviewer
exits 1 because Nsight prints template arguments as explicitly cast
integers and booleans. Independent release passes. Offline review
validates both collected trace hashes, SQLite integrity, both launch
geometries and the original physical input. The reviewed trace proves
the selected path. Throughput figures come from the separate ABBA.

Plan `6310b405fd19b9b695fb160e02707f4ca26bd0048ddbea08faeace3862e350bc`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp17-qsa-paired-trace2048-20261210-r1/`.

The separate continuation guard uses the same two binaries in ABBA,
the retained corpus, 2,048-token chunks and TG128. All twelve output
streams match the 1,536 historical IDs. At 8K, 16K and 32K paired
median PP improves from 2244.74 to 2302.07, 2181.86 to 2232.14 and
2106.26 to 2157.79 tok/s. Median TG changes by −0.01%, −0.01% and
−0.04%. All four commands exit 0. The first release parser asks for
a fixture outside this scope. The corrected independent reviewer
validates 26 hashes and two empty retirement scans for the same run.
`1bc584084` enables both measured kernels in the Spark release preset,
with existing phase, geometry, layout and device guards. Q4 CUDA and
longer contexts remain separate qualification gates.

Plan `9af148aae1270f8b9aa274ab2a60deae69d38d44e7c84b1cf37d4123f874e333`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-sp17-qsa-paired-walk32k-20261210-r1/`.

### Spark exact GDN and PLE weight views

`7382bac21` contains `d17394b3d` and requires exact BF16 views for
the GDN and PLE operands. The integrated `8b62dd334` lacked that ancestry
and called the rounded converter in `prepare_bf16_views`. Its retained
model output comparisons still match within their recorded scope.
`0e02a42e2` restores exact certification at that caller and leaves the
explicit rounding API and E4M3 decoding available to their callers.
The independently retained native Q2 run loads the original weights
with the exact guard. The new integrated build and real-model replay
are separate gates.

Four CPU contracts pass three times under normal and ASan/UBSan builds.
The weight fixture rejects a late inexact value without any allocation
or upload and verifies the exact counterpart. The retained exact-F32
storage fixture from `5230fe709` also builds and passes with today's
exact converter in both modes. It checks full-width values, joined
fallback, the bounded plan and rollback on failure. Its GPU owner
integration remains separate. These are host contracts.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-exact-bf16-views-host-20261210-r1/`
and `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-donor-host-20261210-r2/`.

The CUDA masked build of `1bc584084` exits 0 and passes both client
identity checks and the independent release check. Bench SHA256
`78aaaf8cadf14d3acb353abd3c3d2fd0c0915b431a48f035385981e4f09600c9`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-exact-bf16-qsa-build-20261210-r1/`.

The rebuilt binary then completes the four retained original-Q2 C1 AR
quality prompts with 2,048 physical IDs each. It matches all 1,513 native
output IDs and finish conditions. The first two cases reach the 512-token
limit and the requested memo rewrite is still incomplete, as in the
native reference. All four commands and independent release pass. Offline
review validates 28 collected hashes. This is the natural-stop quality
scope. The fixed-length rates above belong to the separate QSA ABBA.

Plan `8bbd16ffe9a6b35d6914b06a9b13dc52acec799d632756382ca4a884044385e3`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-exact-bf16-qsa-quality-20261210-r1/`.

### Spark exact F32 decode integration

`e9f17acad` adapts the retained exact storage implementation and GPU
operator from `5230fe709` and the measured output gates from `9b9ccf78c`.
The original Qwen C17 router and GDN pass their existing spans through
the shared dense dispatcher. Only single-row decode with K2560 and
either 512 F32 router logits or 96 BF16 joined rates selects a certified
sidecar. Reconstructing the high 16 bits preserves the source values.
The device leaf retains F32 accumulation and the original output dtypes.

The common resource admission prices the sidecar separately after the
GDN prefill selection, including host staging and the complete host,
device and shared physical budgets. The source stream drains each upload
before staging reuse. The weight owner retains the original allocations,
checks creator and view identity and retires the additional arena with
its other weight resources. Source matrices with inexact or nonfinite
values leave their original route available.

Seven CPU contracts pass three times under normal and ASan/UBSan builds.
They cover full exact contents, source corruption, missing headroom,
joined-view adjacency, wrong creator, rejecting retirement, and the
phase, active row and output-type boundaries. Build candidate and control
from this same source with the exact option ON and OFF. The GPU operator
oracle precedes the four timed model arms. The loaded device symbols are
checked in a separate trace.

Host evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-model-host-20261210-r3/`.
The first masked build reaches the shared admission target and exposes
the misspelled CUDA device-attribute call. It releases independently.
`7876501c2` corrects the call. The second masked build produces distinct
same-source OFF and ON executables. `cuobjdump` reports 32 registers and
zero local memory or static shared memory for both exact kernels.
The build and two owned-resource scans pass.

| Artifact | SHA256 |
| --- | --- |
| OFF benchmark | `f267a1c48f311cbb377cbf1a1adef09abcf2058a09d8b995c0d77485cfba1bbd` |
| ON benchmark | `760e3d03c2b3456bd37c4d24f36542199afa9ed284ec5e02ca5e1ed1a9bd0a64` |
| Raw/compact GPU oracle | `d4f9ab16e032bef9ec25124eaf71c0b8405aa66c44bd88c6793bc5461f0d8f47` |

Build evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-model-build-20261210-{r1,r2}/`.
The first GPU oracle exits 0 before model loading, with all 48 exact
frames and 108 rejecting controls. Its runner treats eight JSONL resource
records and their summary as a single JSON object. The same
two builds and fixture proceed to a new frozen window with a JSONL
reader and independent raw frame verification.

The second window completes the numeric oracle and all four unprofiled
Q2 requests on 2,048 physical IDs, chunk2048, C1 AR, TG32 and cache off.
It preserves all 128 output IDs. Both decode pairs improve and both
prefill pairs remain within the prespecified 1% bound.

| Matched original Q2 | OFF median | ON median | Change |
| --- | ---: | ---: | ---: |
| PP tok/s | 2343.16 | 2331.89 | −0.48% |
| TG tok/s | 28.534 | 29.046 | +1.80% |

The initial profiler process changes process group before the window
finishes. The keeper stops it after the unprofiled comparison. The
recovery verifier confirms the recorded process identities are dead,
the original lock is released and two scans find no GPU client or live
owned process. It verifies all 31 text artifacts and the oracle's binary
hash. The offline review independently recomputes the four rates and
matches all output IDs and frozen timing thresholds.

A separate candidate-only device trace uses the ancestry-aware keeper
and completes with the same physical input, 32 output IDs and 31 decode
forwards after the first token. It observes 1,488 `kernel<true>` router
launches in 19.02 ms and 1,116 `kernel<false>` joined GDN launches in
7.01 ms. Both shapes execute after prefill. The retained raw paths in
the earlier integrated device trace spent 36.75 and 9.68 ms on those
same call counts. The paired throughput comparison above uses only the
uninstrumented processes. Local review checks both raw trace artifacts
and the 48 full oracle frames independently from the remote summaries.
The final device window releases with two empty owned-resource scans.

Model plan `387cf469ed300b79ea68b5da688f661ee668ec21eea33e08f5af855113c0e0d5`.
Trace plan `610211ab28a9df7724189be98a6adfced7aa7ff6189eb7b23eed02d26a44400b`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-model2048-20261210-r2/`
and `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-decode-trace2048-20261210-r1/`.
The ON build subsequently repeats the four retained original-Q2 C1 prompts
with 2,048 physical IDs per request, chunk2048, cache disabled and a
512-token output limit. The review matches all 1,513 generated IDs and
all four native finish conditions. Two answers reach the length limit at
512 tokens and the other two stop at 479 and 10. The retained memo case still
omits the rewrite. The pass establishes repeatability for these inputs.
Independent release and local review verify all 28 collected hashes.

Quality plan `93ab003d467686c2916eaa25ee6bea58737ecc6fb9ff23223d791540c798a11c`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-natural-quality-20261210-r1/`.

The CUDA diagnostic built from the same commit compares broad and
1,494 MiB host caps with the same original weights and fixed physical
2048/chunk2048/TG32 inputs. The broad cap admits 143,523,840 optional
device bytes. The tighter host cap falls back to the original F32 path.
The host dispatch counts agree for both shapes and all 32 output IDs
agree with each other and the retained core run. Both arms reserve the
same 4,263,510,016-byte prepared GDN prefill and each dispatches 72 GDN
prefill calls. A separate 54,429 MiB device-cap metadata check declines
the sidecar and retains the GDN charge, with 83,555,880 bytes of reported
workspace headroom. It does not execute a forward. The independent
release and both empty ownership scans pass.

Pressure plan `8dcd6f28730b9fa125b5d47a56404f9d5d62d3694f08335cce5d1732e2d051fa`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-exact-pressure-20261210-r1/`.

The separate allocation trace uses the same diagnostic binary and original
inputs. Its last device allocation before the 2,048-row embedding
requests 725,614,592 bytes, 0.646 ms before the kernel begins. The SQLite
receipt verifies CUDA allocation and retirement for the same address.
The measured extent sets the device caps for three unprofiled forwards.

| Route | Device budget (MiB) | Workspace headroom (bytes) | Forward |
| --- | ---: | ---: | --- |
| Original F32, forced by the qualified host cap | 55,114 | 801,830,440 | Exit 0 |
| Exact compact F32 | 55,114 | 650,431,664 | Exit 3, forward status 7 |
| Exact compact F32, headroom control | 55,202 | 742,706,352 | Exit 0 |

Both successful arms match all 32 reference IDs and execute 72 prepared
GDN prefill calls. This isolates an admission regression in the diagnostic
build. The plan charges the optional view before the runtime computes the
forward workspace. The release preset remains off pending a workspace-aware
decision that preserves the raw path under pressure. The initial comparison
SSH attempt exits 255 before connection. A read-only check finds the
unchanged registry and absent stage, and the same plan succeeds on retry.
Both test windows independently release.

Allocation plan `1944357a468d9a2b73a5ea8a813c747b9cc78aa22f80d9a12cd8a9cea93c0963`.
Boundary plan `477a23dcd46778f27015980c4b1734040b89de44a33b84c3a23146b2bb284e2e`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-f32-workspace-{allocation,boundary}-20261210-r1/`.

An offline replay reuses the matched original native trace and the
uninstrumented-build CUDA-node trace after QSA and exact F32 integration.
Both have the same weight metadata, physical inputs and 32 output IDs.
Device PP span is 807.20 ms native, 852.13 ms before the changes and
832.56 ms after them. Device decode spans are 1,094.05, 1,123.67 and
1,108.48 ms. These are individual traces from different revisions.
The 96 N4/K10240 original-F16 HC injection calls use 22.27 ms with the
native input-reuse leaf and 27.61 ms with the current scalar route.
The native function is present in `7382bac21` through `7282c21ff`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-residual-fixed2048-offline-20261210-r1/residual.json`.
Point, Halo recovery and the full Spark gates remain open.

### Spark original F16 HC injection prefill

`2377ba06e` restores the F16 HC injection leaf and its full-output
fixture from the retained native source. The common CUDA dense
dispatcher selects M2048/N4/K10240 original F16, BF16 input and F32 output
only during prefill. The existing per-output FMA and reduction order is
preserved. Four focused normal and sanitizer host contracts pass three
times. Both masked build variants pass and release independently.
The measured ON binary's targeted SASS extraction shows scalar FMA and
shuffle reductions with no local loads/stores or CTA barriers.

| Same-source Q2 C1 AR | OFF median (tok/s) | ON median (tok/s) | Change |
| --- | ---: | ---: | ---: |
| PP2048, chunk2048 | 2334.54 | 2352.78 | +0.78% |
| TG32 | 28.476 | 28.457 | −0.07% |

Both PP pairs improve (+0.89% and +0.67%) and both TG comparisons
stay within the frozen 1% loss limit. All 128 IDs match. The GPU
fixture matches 9,768 original-scalar and CPU-oracle words in 18
frames. A separate CUDA-node trace observes all 96 selected calls on
512 blocks by 128 threads during prefill, totaling 22.93 ms. The raw
frame and trace hashes verify locally. Both device retirement scans
pass. The experimental exact F32 decode sidecar is off in both arms.
The timing applies to this fixed2048 scope.

Build plan `145d1471f86c0c130664e6d3bdb048eec7dd7dcf5430cf52c162c586faf93263`.
Model plan `0d5005536abd9b26016cc6fc9e135874f0907d762182799f63b8a80af6f1fe72`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-hc-inject-{build,model2048}-20261210-r1/`.

The same ON executable produces all 1,513 retained native output IDs
with the same finish conditions on four original fixed2048 natural-stop
cases. Two cases reach 512 tokens and the other two stop at 479 and 10
tokens. The previously incomplete memo rewrite remains incomplete. The
independent review and release verify 28 collected hashes. The release
preset enables the measured M2048 prefill route. The benchmark and
quality evidence use `2377ba06e` with the same option enabled explicitly.

Quality plan `a801777f928460494b6a50af2e65fa5ca8d81529bfc70c408d9edf8b8deceb6f`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-hc-inject-natural-quality-20261210-r1/`.

### Spark parallel HC write and normalization

`41bb5d70b` adapts both retained CUDA schedules from `7382bac21` for
full 2048-row prefill. The grouped path preserves the original 11-route
FMA order and fused BF16 residual update. The single-branch path retains
both BF16 rounding boundaries. Both keep the same ordered PSS reduction,
all four streams and sticky-fault behavior. Three host contracts pass
three times in normal and sanitizer modes. Both masked build variants
independently release. The compiled kernels use 40 registers, 6,480
static shared bytes and zero local bytes each. A disassembly of the
SHA-verified candidate confirms FP32 FMAs and shuffle reductions with
no local loads or stores in either qualified kernel.

| Same-source Q2 C1 AR | OFF median (tok/s) | ON median (tok/s) | Change |
| --- | ---: | ---: | ---: |
| PP2048, chunk2048 | 2356.55 | 2375.68 | +0.81% |
| TG32 | 28.470 | 28.495 | +0.09% |

Both PP pairs improve (+0.62% and +1.00%). All 128 output IDs match.
The GPU oracles verify complete residual, PSS and normalized outputs
in 52 grouped and 40 single-branch cases, including naturally aligned
gamma views that cannot use vector loads, in-place residuals and
sticky-fault suppression. The separate device trace observes 46 grouped
calls at 48.58 ms and 48 single-branch calls at 28.65 ms, both entirely
in prefill. The earlier integrated trace on those physical tokens spent
53.01 and 29.64 ms respectively. The last two trace values describe
different instrumented processes. The table uses the unprofiled pairs.
All 37 collected hashes and two empty release scans verify.

Build plan `4e38e5102eb33a767f8fb5fed8faae44990ec122b6edd71e3d96ea5af96bb8dc`.
Model plan `9de92570e1fa4fe9f13870544c14f32e2c0add989cb9d1f47b8a1688081b6192`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-hc-parallel-{build,model2048}-20261210-r1/`.

The same ON binary matches all 1,513 retained native output IDs and
all four finish conditions on the original fixed2048 natural-stop cases.
The same two cases reach the output limit and the same memo rewrite
remains incomplete. Independent release verifies 28 collected hashes.
The release preset selects both measured prefill schedules at `f4b10a599`.
The timing and quality runs use `41bb5d70b` with that option enabled explicitly.
Quality plan `3cc3d86fa07b7eb6f69e73564d2c2f0f8c8aae7ec1c56dd5ef9f4225515d1d6b`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-hc-parallel-natural-quality-20261210-r1/`.

### Spark exact F32 workspace reclaim

`d87b05bce` gives the actual runtime workspace priority over the optional
exact FP32 storage. One runtime owns the compact cache loan across its
request slots. It invalidates its captured pointers and retires the cache
before it spends the released admission charge. Subsequent requests and
replacement runtimes use the original FP32 views after retirement.

| Original Q2 PP2048, chunk2048, C1 AR TG32 | Device cap (MiB) | Cache charged at admission (bytes) | Cache still resident after the forward (bytes) | Router and joined-rate enqueues |
| --- | ---: | ---: | ---: | --- |
| Raw reference | 55114 | 0 | 0 | 336 raw |
| First runtime with reclaim | 55114 | 143523840 | 0 | 336 raw |
| Replacement runtime on the same weights | 55114 | 143523840 | 0 | 336 raw |
| Compact headroom control | 55202 | 143523840 | 143523840 | 336 compact |

All four 32-ID streams match the original reference. Each retains 72 prepared
GDN prefill enqueues. The combined binary uses the same HC prefill selections
as the prior C1 benchmark. The boundary test covers C1 at the retained two
caps. Its four trials address fit and dispatch. The timed comparison uses
separate requests with matched conditions and a single cache-option change.

Build plan `8861a1930c63e10f888f5f6492b49016d04b1a8736c9332a70dab9a344ee1870`.
Diagnostic SHA256 `918621714c71732ce47e6c747f18c912bdd74edb284e2cfe831299fd24d7a2af`.
Boundary plan `49700188db086edb6631dd8e952aefbf7b92f6f42e7afe10d7329bda7dbe78b8`.
Independent release and local review verify all 21 collected hashes.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-native-f32-reclaim-boundary-20261210-r1/`.

After the boundary gate, fixed2048 ABBA compares same-source builds with
both previously qualified HC prefill paths. The original-Q2 AR C1 input
uses identical 2,048 physical IDs, chunk2048, 4,096 capacity, TG32 and
disabled cache. The exact FP32 storage option is the sole arm switch.

| Rate (tok/s) | OFF median [min, max] | ON median [min, max] | Median change |
| --- | ---: | ---: | ---: |
| PP | 2353.46 [2332.98, 2373.94] | 2369.44 [2346.74, 2392.15] | +0.68% |
| TG | 28.390 [28.381, 28.400] | 29.041 [29.027, 29.055] | +2.29% |

TG improves by +2.21% and +2.38% within the two pairs. All 128 fixed-length
IDs match. The ON executable also matches 1,513 IDs and four finish reasons
in the retained natural-stop quality cases. Two cases still hit the cap and
the same memo rewrite remains incomplete. The frozen performance guards,
quality checks, 47 collected hashes and independent release pass. These
rates compare the same source with the option off and on. A repeat against
the retained native binary is needed to quantify the remaining gap.

Timed ON SHA256 `d0205a8672801367fdcf6e065d2ad9174b5ede09ca82050eb59c649b84e84466`.
Timed OFF SHA256 `80bf02a2592054e9cf06e79545e9512b571724edfacc03ba0318e15ba8971da8`.
Plan `7752f5c9930e207bc924b9d9b82d668c01bb2f2f8eda105bf8835b4d5df05b03`.
Release registry SHA256 `dbed5a27fb5be233309fd34e9b070aa94cee56267614ca2878b9f9c62c18c38f`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-native-f32-reclaim-qualified-20261210-r1/`.
The release setting includes a Q2/C1 admission guard. The masked build and
replay of that commit, plus the wider SP qualification, remain separate gates.

### Spark retained native versus integrated at fixed 2K

Eight unprofiled arms on one Spark compare the retained `7382bac21`
native executable with the measured `41bb5d70b` integrated executable.
They use original Antirez Q2, the same 2,048 physical IDs and chunk,
4,096 context capacity, C1 AR, TG32 with EOS ignored and cache off.
The order is ABBA followed by BAAB with four samples per arm and no timed
warmup. PP and TG use completed executor call boundaries. Both qualified HC
prefill options are on in the candidate. The exact F32 decode sidecar is off.

| Metric (tok/s) | Native median [min, max] | Integrated median [min, max] | Median change |
| --- | ---: | ---: | ---: |
| PP | 2398.05 [2362.33, 2416.39] | 2372.27 [2362.72, 2384.96] | −1.07% |
| TG | 29.144 [28.624, 29.216] | 28.482 [28.431, 28.515] | −2.27% |

PP pair changes are +0.96%, −1.58%, −1.62% and −1.18%. TG is lower in all
four pairs (−0.68%, −2.35%, −2.40%, −2.19%). All eight 32-ID streams match
the retained IDs. The PP ranges overlap and the test defines no timing
equivalence threshold. The TG samples separate across the two binaries.
These fixed-2K results leave a measurable decode gap and do not qualify
long contexts or other formats. The [earlier exact F32 experiment](#spark-exact-f32-decode-integration)
gained 1.80% TG in a separate same-source test. Resolve its measured workspace
admission boundary before testing it on top of the combined candidate.

The keeper and independent release pass. Offline review reproduces both
medians from raw timers and verifies 36 stage and 41 collected hashes.
Native binary SHA256 `37ae0cef7729f9d4a4255307f84fe15623f4713fdfe8911a8170701786cd91af`.
Integrated binary SHA256 `84e82665774b9c366efac8e08c8ad4a8cc5c0c7b2c9dc43eafd6efe199f97b1d`.
Plan `bfef7db7b5dc67ff6f3984cc0b683e659b5881582da9323e68a1b3983c31d7b5`.
Release registry SHA256 `d928b4a3ba34ab878f864e7aab66f3e41c469b5aff074db221d3cb66e45db0bb`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-native-current-fixed2048-20261210-r1/`.

### Spark guarded release preset versus native at fixed 2K

The rebuilt default `1908d8a84` and retained native `7382bac21` repeat the
same original Antirez Q2 physical PP2048, chunk2048, C1 AR TG32, 4K context
capacity, cache-off workload. ABBA followed by BAAB gives four unprofiled
samples per arm. All eight streams match the original 32 output IDs.

| Rate (tok/s) | Native median [min, max] | Guarded preset median [min, max] | Median change |
| --- | ---: | ---: | ---: |
| PP | 2386.49 [1985.46, 2437.09] | 2374.31 [2353.53, 2405.96] | −0.51% |
| TG | 29.213 [29.122, 29.268] | 28.940 [28.889, 29.028] | −0.93% |

PP pair changes are +18.54%, −0.32%, +0.56% and −2.51%. The slow native
sample stays in the measurements. TG is lower in all four pairings
(−1.30%, −0.93%, −0.32%, −0.93%). All 41 collected hashes, timer recomputation
and independent release pass. This comparison sets no timing-equivalence
threshold. The retained-precision and long-context, cohort and Q4 gates
remain independently scoped.

Build plan `a7996001beb795334fb7cd56798ece50cc9fa9906596a5f2dbc149daebdb2efe`.
Rebuilt preset SHA256 `8858668d6738cc7bbd75428de82daff3e1943bf0e5dbef82b23014eca5d4643f`.
Replay plan `d59b8632c493e279b456af8ff68dfb83c857f2a170f590dc5212547b60a72104`.
Release registry SHA256 `e29c1509a1ef046c88e7d7b2679c2e594afd6aed3d0e5da451f88060b538b141`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-native-selected-f32-20261210-r1/`.

### Spark shared Q8 prefill with device copy accounting

The guarded preset `1908d8a84` runs a separate CUDA-node trace at the same
physical PP2048, chunk2048, C1 AR TG32, 4K context capacity and cache-off
scope. The local review compares it with the retained native `7382bac21`
trace. Both raw SQLite hashes, the 2,048 input IDs and 32 output IDs match
their sealed receipts. The measured interval starts at the physical prompt
embedding and ends at the first logits reduction.

| Device activity | Native, ms | Guarded preset, ms |
| --- | ---: | ---: |
| Gate/up projections | 9.109344 (48 launches) | 16.634720 (96 launches) |
| SwiGLU | 0.942720 (48 launches) | 0.733088 (48 launches) |
| Same-stream pair input/output copies | 3.434080 (96 copies) | 0 |
| Gate/up incl. SwiGLU and pair copies | 13.486144 | 17.367808 |
| Shared down separately | 6.741920 (48 launches) | 10.341568 (48 launches) |

The previous kernel-only comparison omitted the historical pair's 48 input
copies (10,485,760 bytes each) and 48 output copies (2,621,440 bytes each).
The selected preset's gap is 3.882 ms for this operation including the copies,
and 3.600 ms for the independent shared-down operation. These values are
single-trace device activities and do not replace the repeated PP/TG results.
The exact-source join operates at M2048, N640 per projection and K2560.
The native cache holds 6,553,600 bytes of rounded operands per layer,
reusable logits, private input/output staging and cuBLAS scratch. Test the
aligned runtime loans with the native FP32 accumulation and rounding contract,
then verify the selected kernel, budget, cancellation and repeated performance.

The independent release verifies all nine strong-collection hashes and two
empty GPU and owned-process scans. Plan `86a705575467502399124d922315ed35d2bb8f8cf9151547c2cf1aae7210b3d2`,
release registry SHA256 `32efdfea45ba31e1a95dff229899c4b764d8c8d092a0e12785a19e99d239c00d`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-shared-q8-selected-trace2048-20261210-r1/`.

### Spark joined Q8 direct-loan oracle

`8784858ae` restores the historical fixed M2048/N640/K2560 prefill leaf
with direct caller loans. The GPU-masked build produces an sm_121 binary
and verifies the disassembly. Cache preparation and SwiGLU use 18 and 17
registers with zero local bytes. The separately admitted synthetic fixture
checks 3,276,800 rounded BF16 operand words, 2,621,440 FP32 logits and
1,310,720 BF16 activations. Direct and staged outputs match bit for bit.
The sparse CPU oracle independently checks all logits and allows one BF16
unit for the activation's `expf` difference. Two CUDA kernel graph nodes,
sticky output suppression, replay and nine refusal checks pass.

All four GEMMs use `cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_tn_align8`
with grid 64x2x1 and block 256x1x1, as in the retained reference. The trace
contains one 10,485,760-byte device copy and one 2,621,440-byte device copy,
both in the staged control. This scope proves fixed-operand behavior. The
production dispatch, weight ownership, budget, state identity and complete
matched-model PP/TG are pending.

Build plan `b303d5434887cfc42ac659f98e8fe45447cc05b9d94737b08596a59998094bf7`.
Fixture SHA256 `21a4510bbbb29892cdebfac4ade4107f8cfbd0c95b298e28bfdf563782d6662d`.
Oracle plan `ecf8ed80b8cbf01a41f4f959bf03d22a352c9bf6a630e3562b5864cc2c3ad69b`.
Independent release verified eight strong collection hashes and two empty
scans with registry SHA256 `2985f176ef531ac4c355a4d56b96e2b543fa055b9c8db36b2f6a9a80f9dd6299`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-pair-oracle-20261210-r1/`.

### Spark joined Q8 runtime and memory pressure

`ce604b52d` selects the joined arithmetic in the C17 runtime under the
qualification option. C1 original Q2 at chunk2048 borrows the ordered GDN
cuBLAS workspace. A mandatory workspace can reclaim the 314,572,800-byte
operand cache. Reconstruction into the not-yet-written shared-down loan
feeds the same GEMM and therefore retains the joined prefix identity.
Separate arithmetic retains its original identity.

| Fixed2048 C1 AR TG32 case | Device cap, MiB | Joined enqueues | Resident weight bytes |
| --- | ---: | --- | ---: |
| Separate control | 55,114 | 0 | 53,363,106,304 |
| Joined, after reclaim | 55,114 | 48 transient | 53,363,106,304 |
| Joined, replacement runtime | 55,114 | 48 transient | 53,363,106,304 |
| Joined, retained cache | 55,650 | 48 resident | 53,821,202,944 |

All 128 output IDs match the retained reference and 72 prepared GDN calls
remain in each trial. The masked build produces verified ON/OFF public
bench, diagnostic and server binaries. The first independent build verifier
expects the bench's synthetic flag in the server schema and exits 1. The
adjusted verifier passes against the same released build. The boundary
verifies all 15 stage hashes and 20 collected hashes. Both release checks
have two empty GPU/owned-process scans. These runs qualify the memory
boundary and do not supply paired throughput measurements.

Build plan `82753e9b90d8ddc58678aff88f44bf10aff17d932653d8e1e61b22188fbbddc9`.
Boundary plan `104668d7f70c99b8220128a056deaa7f86f6b9670f8251c1c6213e26739f5a59`.
Boundary registry SHA256 `f6b92635e4521808b705df6058a04f8ec66ffdef2cc8e7fffbb17bc9fff98cab`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-pair-boundary-20261211-r1/`.

### Spark joined Q8 repeated public bench

Both executables are compiled from `ce604b52d`, varying only the joined
shared Q8 candidate. Original Antirez Q2 physical PP2048, chunk2048, TG32,
C1 AR and 4K context capacity are fixed with the cache disabled. ABBA and
BAAB give four unprofiled samples per arm.

| Rate (tok/s) | Separate median [min, max] | Joined median [min, max] | Median change |
| --- | ---: | ---: | ---: |
| PP | 2,377.95 [2,368.96, 2,393.04] | 2,398.07 [2,377.14, 2,418.34] | +0.85% |
| TG | 28.999 [28.953, 29.036] | 29.012 [28.944, 29.178] | +0.04% |

Paired PP changes are +0.35%, +0.80%, −0.05% and +2.01%. No decode pair
loses 1%. All eight 32-token streams match. The median gain leaves one
negative PP pair against the predeclared requirement that each pair improve.
Keep the option experimental. Offline review recomputes all samples and
verifies 36 stage hashes and 41 collected hashes. The independent release
verifies two empty scans.

Plan `80d54d33eaee2e6380b68bb5b040ab3b727f56e44464df2d776a9e98898eb093`.
Release registry SHA256 `c75ee9c5bb966064f0958d4d6c4bdf4d8cca6291e14262d9e9475d5f42003ac1`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-pair-abba-20261211-r1/`.

The separate public-bench device trace runs the same original Q2 input and
matches all 32 output IDs. Local SQLite replay finds 48 GEMMs (10.480 ms)
and 48 SwiGLU calls (1.020 ms) between first embedding and first logits.
All 48 operand preparations occur before this interval. No corresponding
device-to-device copy appears during it. The separate-pair trace spent
17.368 ms on gate/up and SwiGLU. Shared down retains 48 separate launches
at 11.008 ms on the candidate and is outside this change. The offline
review verifies nine stage hashes from original bytes, including the
carriage returns in the raw Nsight progress log. Independent release passes.

Trace plan `9f6394d51e6b0d1b9778e9e4effa79fc6a72c845c89bbad8c015369f34d06157`.
Trace registry SHA256 `60d67acbaef604b707c6dd5c2fc8e59a5f05891057de72831000c4df3251a538`.
Evidence `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-pair-runtime-trace-20261211-r1/`.

### Spark packed Q8 shared down at fixed 2K

`dd0a76796` adds a separately selectable M2048/N2560/K640 shared-down
path. It uses the original packed Q8 model view, the existing BF16 output
loan and the native tensor-core schedule with a fault guard. Four host
tests pass three runs each under normal and ASan/UBSan builds. Masked
build R1 fails CMake configuration because the GPU fixture requires
core-only. R2 builds the fixture separately and verifies the ON/OFF
benchmark, diagnostic and server binaries. Both builds release.

The fixed-operand GPU oracle compares 5,242,880 BF16 entries with the raw
original Q8 down projection and verifies redzones and guarded graph
replay. A subsequent trace on original Antirez Q2 physical PP2048,
chunk2048, C1 AR TG32 matches all 32 reference output IDs. Local SQLite
review verifies 48 packed down kernels between first embedding and
first logits, each after its joined GEMM and SwiGLU. Shared down takes
6.947 ms in this trace, versus 11.008 ms for the general path in the
preceding trace. These operator durations come from separate profiling
runs. Both 48-call arms retain the selected activation path and the latest
trace has zero pair-sized D2D copies in the prefill interval. All 12 hashes
and two independent empty retirement scans verify.

Build plan `aed359b8d7714894597b871cfc2a02d5815f4d38399de9a377d824bb3a60701c`.
Oracle and trace plan `c17dbd27afbb7ca0abe450aef3608771dffce4b12067389eb2605508a98048bb`.
Trace release registry SHA256 `45fb3b33e8cf28f00f73543dc1fae6a8ce338a9544cf115c2a8a7da62c994722`.
See `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-down-oracle-trace-20261211-r1/offline-review.json`.

The unprofiled public-bench ABBA and BAAB compare the same source with
the joined Q8 gate/up enabled in both arms. The workload is original
Antirez Q2 physical PP2048, chunk2048, C1 AR TG32, 4K allocation and cache off.

| Rate (tok/s) | General median [min, max] | Packed median [min, max] | Median change |
| --- | ---: | ---: | ---: |
| PP | 2,400.26 [2,236.20, 2,403.20] | 2,404.29 [2,390.95, 2,423.29] | +0.17% |
| TG | 29.018 [28.987, 29.037] | 28.963 [28.927, 29.078] | −0.19% |

Paired PP changes are +6.92%, −0.14%, +0.86% and +0.45%. The first control
is unusually slow. The predeclared median per-order gates pass (+3.39% ABBA,
+0.65% BAAB), as do the −1% bounds on each PP and TG pair. All eight streams
match the reference across all 256 output IDs. Offline replay verifies 36
stage hashes and 41 collected hashes. The independent release passes. The
timing result applies to this component with the joined pair enabled.
The performance of the combined candidate against the native reference and
its release preset eligibility are separate gates.

Plan `8465a42f15a615c34435ed5e47f349ed3e9140c33a0de2e49e908857ea318c02`.
Release registry SHA256 `de3a283c17b7e92938a5a2b82d869607a930d368bdea14eace70c0c05b8d3c56`.
See `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-down-abba-20261211-r1/offline-review.json`.

The candidate with both Q8 changes enabled reproduces four native quality
prompts at 2,048 physical IDs and a 512-token generation cap. The 1,513 output
IDs, all four finish reasons and the existing case limitations match. Two
responses reach the cap. The fourth response quotes the sentence and leaves
the memo rewrite incomplete. The review verifies 28 file hashes. The first
read-only preflight checked a previous label and exited before admission.
The corrected probe, four original-model calls and independent release pass.

Quality plan `ff4e768e5aab5a2186ea905458a9a3de025a2ae88258d77d66af1489bb062a78`.
Release registry SHA256 `783992bbd666c8563f26b85e5887d7097e3d87f30af7115f5a10c7386fe82b4b`.
See `worktrees/g01-spark-serving/evidence/g01-spark-q8-shared-down-quality-20261211-r1/offline-review.json`.

### Spark combined Q8 versus native at fixed 2K

The retained public bench for `7382bac21` and the combined `dd0a76796`
bench run the identical original Q2 physical input and parameters
PP2048, chunk2048, C1 AR TG32, 4K allocation and cache off. Each arm has
four unprofiled samples, split ABBA and BAAB.

| Rate (tok/s) | Native median [min, max] | Combined median [min, max] | Change |
| --- | ---: | ---: | ---: |
| PP | 2,410.07 [2,322.83, 2,425.89] | 2,409.57 [2,397.75, 2,426.76] | −0.02% |
| TG | 29.153 [29.039, 29.208] | 28.968 [28.963, 29.029] | −0.63% |

Median PP is within the frozen −1% bound. Both orders pass the −1.5%
paired median floor for each rate. In order, median paired PP changes
are +1.83% and −0.21%. Decode is consistently lower in all four pairs
(−0.82%, −0.26%, −0.74%, −0.32%), within the test's bounds. All 256
timed output IDs match. The finding is short fixed-2K C1 recovery under
the stated bounds. The integrated long-context, cohort and Q4 gates
remain open alongside the SP12 format-specific scope.

Plan `c0823504cd62e6721884e4fb53dfbe3cdd732a0b9cab1335d46cd6bcca988ab2`.
All 41 collected hashes and both empty retirement scans verify.
Release registry SHA256 `6b59f969bcabfdade8e0f65f47f6892086f5aa952b3f27e975dbf5fd501c4355`.
See `worktrees/g01-spark-serving/evidence/g01-spark-native-combined-q8-fixed2048-20261211-r1/offline-review.json`.

### Spark combined Q8 versus native through 256K

The same native and combined executables run the original Antirez Q2
six-frontier `corpus-walk-v2` at C1 AR, chunk2048 and TG128, with 262,144
allocated positions and native RoPE. The physical ID hashes and appended
token counts match at each frontier. Capture and restore or replay have
their own clocks outside PP and TG. The table shows one consecutive walk
per arm in native-then-candidate order.

| Physical prompt | New tokens | PP native → candidate | TG native → candidate | PP change |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8,192 | 2,370.96 → 2,344.25 | 28.79 → 28.51 | -1.13% |
| 16,384 | 8,192 | 2,293.62 → 2,274.78 | 28.66 → 28.34 | -0.82% |
| 32,768 | 16,384 | 2,237.26 → 2,204.58 | 26.98 → 27.84 | -1.46% |
| 65,536 | 32,768 | 2,106.14 → 2,055.69 | 27.62 → 27.15 | -2.40% |
| 131,072 | 65,536 | 1,957.54 → 1,828.17 | 27.13 → 26.85 | -6.61% |
| 262,015 | 130,943 | 1,761.52 → 1,411.63 | 26.23 → 26.02 | -19.86% |

All 768 generated IDs and all six prefill-logit hashes match. At the final
frontier the timed append costs 74.34 s natively and 92.76 s in the candidate.
The preceding replay takes 63.24 s and 66.25 s respectively. The candidate
also spends 2.37, 3.13 and 6.23 s capturing the three shorter snapshots,
versus 0.04, 0.06 and 0.11 s in the native build. Capture and replay overhead
add to wall time separately from the reported PP loss. The two commands
take 290.72 and 327.94 s. One pair establishes the observed gap and leaves
its repeatability and full attribution open.

The archived and integrated histories diverge at `17b4c9f0b`. AArch64 call
sites in the hashed native executable confirm its attention owner calls the
matrix refinement path and has native full-warp scoring and the compact
prefix selector as other branches. The hashed candidate calls the generic
scorer and selector. The native refinement gate accepts 256-row aligned
prefill from 131,328 physical positions through 262,144. Its linked
implementation calls the tile32x128 carrier, retained vector4 compaction,
rescore and guarded selectors. This threshold matches the steepest drop.
Attribute the operator cost with a deep-context trace and restore the
qualified refinement and arena ownership under an isolated comparison.
The linked call sites establish eligibility. The current two runs have no
device-level attribution. The final prefill interval has sampled GPU
temperatures of 64–70 °C native and 62–72 °C candidate, with no sampled GPU
utilization below 50%. GPU clock and power telemetry are absent.

Both workloads and the independent release verify. All 18 collected hashes
match. Plan `8c25e9f1690af92f6bf17e0ef09e46645b1e82a0690c230e3f714b4c875001ab`.
Release registry SHA256 `3103f520c253086a388d7fe762adcced6d79085a1e993c18f890d5b4891b5b12`.
The initial read-only SSH probe times out before a connection. Fresh
admission and both masked build checks pass in the actual measurement window.
See [frontier data](g01-spark-native-combined-q8-walk256k-2026-12-11.json)
and `worktrees/g01-spark-serving/evidence/g01-spark-native-combined-q8-walk256k-20261211-r1/`.

### Spark deep QSA refinement through 256K

Original Antirez Q2, C1 AR, native RoPE, chunk2048 and TG128. The
same-source ABBA switches only deep QSA refinement. The table shows
PP/TG in tokens/s. OFF and ON are medians of two walks. The archived
native column is one earlier matched walk.

| Frontier | New tokens | Archived native PP / TG | Refinement OFF PP / TG | Refinement ON PP / TG |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8,192 | 2,370.96 / 28.79 | 2,350.03 / 28.46 | 2,357.58 / 28.52 |
| 16,384 | 8,192 | 2,293.62 / 28.66 | 2,277.07 / 28.40 | 2,279.75 / 28.42 |
| 32,768 | 16,384 | 2,237.26 / 26.98 | 2,202.54 / 27.97 | 2,207.24 / 27.98 |
| 65,536 | 32,768 | 2,106.14 / 27.62 | 2,049.26 / 26.44 | 2,057.48 / 27.23 |
| 131,072 | 65,536 | 1,957.54 / 27.13 | 1,830.40 / 26.96 | 1,829.57 / 26.93 |
| 262,015 | 130,943 | 1,761.52 / 26.23 | 1,409.14 / 26.10 | 1,757.29 / 26.08 |

At 262,015 positions the two paired PP changes are +24.65% and +24.77%.
The ON median reaches 99.76% of the earlier native PP observation. TG
changes by about −0.09% in each pair. The two 128K pairs change −0.22%
and +0.13% PP. The 128K ON median remains 6.54% below the earlier native
observation. This frontier ends before the first eligible 131,328-position
tile. Median final-prefix restore/replay is 66.37 → 66.33 seconds and
remains outside the PP and TG timers. The separate earlier native
observation supplies a reference and has no repeated-trial spread.

All four walks exit 0. Both pairs match all 768 output IDs and six
prefill-logit hashes. The local replay also matches the archived native
IDs and logits at all six frontiers. All 26 collection hashes and both
external release scans verify. Plan
`b6552ba9328b87b0aa4b80b847172f4ba2f90de85be0aa59152cac93e0932fe1`.
[Raw rates, variance and receipt identities](g01-spark-deep-qsa-refine-walk256k-2026-12-11.json).

The separate fixed-BF16 oracle matches published selection IDs and
statuses at 131,328 and 261,888 positions, including a non-vector pitch,
upstream and position faults, recovery and replay of the seven-node CUDA
graph. Its numeric stage exits 0. The first Nsight attempt uses the
installed version's default capture-end shutdown, so its program exits
143 before the final output check. It releases cleanly. The repeat sets
`--capture-range-end=stop` and retains all four device traces, including
the exact carrier, retained filter, rescore and both selectors. Summed
kernel time is 3.233 → 1.678 ms at 131,328 and 7.800 → 3.321 ms at
261,888. These are isolated synthetic device times. Local SQLite replay
matches all four trace hashes and stage counts. All 26 stage artifacts
and both release scans verify. The product option remains opt-in pending
qualification of the default preset.
See `worktrees/g01-spark-serving/evidence/g01-spark-deep-qsa-refine-oracle-trace-20261211-r2/`.

The original-model CUDA trace uses the same Q2 ON binary, physical input
and output budget at frontier 262,015. It starts from empty to capture
the whole path. All 128 output IDs and the prefill-logit hash agree with
the matched campaign. Matrix carrier, retained vector4 compaction, rescore,
fallback selector and fast selector each launch 6,132 times in that order
on one stream during prefill. The counts cover 511 full tiles across 12
attention layers. The benchmark exits 0. The sealed reviewer exits 1
because it expects 127 single-row embeddings. The trace also includes
the untimed final-frontier forward. The offline review verifies the
101,122,048-byte SQLite SHA256
`010040d4effe5c6c41c716428fedb54e91516f78658d4b805a6fab9f1f37e1ae`
and all 128 embeddings. Independent retirement checks pass. The trace
does not supply throughput numbers. Run
`python3 evidence/g01-spark-deep-qsa-refine-model-trace-20261211-r1/replay-dispatch.py`
in `worktrees/g01-spark-serving`.

The retained native binary's disassembly bounds matrix refinement to
131,328–262,144, so it cannot explain the earlier 128K advantage. The
same binary calls the native context-width policy and full-warp scorer
and contains the small-register selector. The pinned source chooses
32 query rows from 98,304 through 131,072 and enables the register
selector for the reached 256-row tiles with ratio four and budget 2,048.
These are reachable source paths. Obtain a matched device trace before
assigning the measured gap. The read-only disassembly is in
`worktrees/g01-spark-serving/evidence/g01-spark-native-qsa128k-dispatch-20261211-r1/`.

### Spark release-preset QSA comparison

The two masked client sets use the full application build from
`dgx-spark-cuda-release`, with the same common toolchain and application
overrides. The engine's Q8 shared gate/up and shared down options retain
their preset values. The exported CMake settings agree except for QSA
refinement. The independent verifier checks the six executable hashes,
build identities and shutdown of the masked build container.

The first archive included 2 GB of retained documentation and evidence.
It was retired before compilation and its plan, hash and release receipt
remain in `g01-spark-preset-qsa-build-20261211-r1`. Its oversized local
archive was removed after retirement. The following source-only build
uses the same pinned source, retains 45,236,829 bytes of build inputs
and verifies. An initial SSH timeout before that stage is retained.
Build plan `1a59965f119bb2c58b396e06d96d50d2ca2738668a4ee65bcd5e2101c9891177`.

The comparison preserves the six original frontiers through 262,015,
chunk2048, output TG128, native RoPE, capacity 262,144 and the prior
temporary checkpoint policy. The frozen gate requires all generated IDs
and prefill logits to match the historical native witness. It checks
equal checkpoint policy in the matched arms, at least 10% PP gain in
both final-frontier pairs and a final candidate median within 3% below
the single historical native result. Below the refinement boundary,
each PP pair may lose up to 2%. For TG the median floor is −2% at every
frontier, with a −2% pair floor except −6% at 64K. The earlier control
TG differed 5.02% between repeats at that frontier. The earlier ABBA
showed a final gain of 24.65–24.77% and PP differences within 0.45%
at the lower frontiers. These bounds qualify this composition and
leave full product and Spark SP closure to their own evidence.

The local gate rehearsal passes the previous comparison and rejects
four injected output, restore, prefill and decode faults. The new
comparison uses plan
`8934276bd4cf5e34da6f8fc438d958afb7e4b4ceafc6456c070a245e6c76c76d`.
All four walks pass. The offline replay verifies 26 hashes and exact
native output IDs and prefill logits at every tested frontier. From
control to refinement, median PP at 262,015 positions rises from
1,393.65 to 1,738.34 tok/s (+24.73%), and median TG changes from
26.151 to 26.108 tok/s. The two PP pairs gain 24.74% and 24.73%. At
131,072 positions the changes are −0.20% and +0.01%. The two independent
process and GPU scans pass. All frozen thresholds pass.

`ccad66c5c` enables the option in `dgx-spark-cuda-release`. The control
and tested candidate build settings differ only in that option. The
generic CMake default remains OFF. Runtime selection requires the
qualified GB10, Q2, C1, KV8, depth and tile conditions with sufficient
workspace. The 128K attribution and recovery use the separate comparison
below. Broader quality and serving qualification remain open.
Evidence is in `worktrees/g01-spark-serving/evidence/g01-spark-preset-qsa-walk256k-20261211-r1/`.

### Spark matched 128K device attribution

The retained native binary and the release-preset candidate both trace
the same original Q2 replay and 65,536-to-131,072 append. Both agree on
physical inputs, all 512 output IDs and the four prefill-logit hashes.
The scorer's CUDA kernel sum grows from 4.152 to 6.133 s. The selector
grows from 1.021 to 1.502 s. Their combined increase is 2.461 s, or
92% of the 2.675 s difference between the two profiled device windows.
The native binary launches the full-warp QT16/QT32 scorer and register
emit64 selector. The preset uses the generic scorer and another
selector. This separates the measured 128K costs from the restored
deep refinement path.

Both original-model traces exit 0. Independent release, all 19 stage
hashes, the four raw profiles and local SQLite replay pass. Plan
`d08f0aa172c3f9ab1b7b2b999466cd88a7edc9d357062792682c35ccc795af80`.
See `worktrees/g01-spark-serving/evidence/g01-spark-128k-native-preset-trace-20261211-r1/offline-review.json`.
The scorer and selector are restored from the native source in local
commit `1c6e4702c`, under independent build switches. Four host contracts
pass three times in normal and sanitizer modes. LeakSanitizer cannot
run under the first sandboxed invocation. The untraced repeat uses
leak detection and passes. The four masked bench and server compositions
and fixed-operand CUDA fixture build and independently release.

The fixture verifies ten cases and 40 graph replays. Both leaves match
the generic control for all score words, selected IDs, counts, statuses
and tail guards. Tests independently vary the context, use an odd pitch,
and verify ties, upstream and position faults. All six stage hashes
and both release scans pass. The model timing gate remains separate.

The first original-model runner reaches four successful masked checks
and stops before inference on an undefined timer reference. The
independent release verifies two empty scans. R2 corrects the runner
and retains the same benchmark and binary identities. Its twelve
model commands include four fixed2048 sentinel runs and two
reverse-order four-arm corpus walks to 128K.

The corrected comparison passes. The matched 64K-to-128K append gives
median PP 1,813.72 (control), 1,908.84 (scorer), 1,836.74 (selector) and
1,933.28 tok/s (both). Each change wins in both orders. The combined
paired PP gains are +6.42% and +6.77%. Combined TG is 26.840 versus
26.882 tok/s. All 2,048 long output IDs, 16 prefill-logit hashes and
128 short output IDs match the archived witnesses. The short PP pairs
are +0.79% and −0.28%. All 55 stage hashes and the independent release
pass. The combined device trace verifies 1,524 QT16 calls, 1,548 QT32
calls and 3,072 register emit64 calls. CUDA kernel sums for the scorer and
selector are 4.151 s and 1.025 s. All 256 archived IDs, two prefill-logit
hashes, 11 stage hashes, the raw SQLite replay and independent release pass.
Trace plan `4ed84551813f3b3cb7ebcc167d950ea9251b5015803b3e24aed5364c64a45e3f`.
`604e2a104` selects exactly the measured combination in the local Spark
release preset. The 128K walk and trace compare the sampled outputs and logits.

See `worktrees/g01-spark-serving/evidence/g01-spark-native-qsa128k-build-20261211-r1/`,
`g01-spark-native-qsa128k-oracle-20261211-r1/` and
`g01-spark-native-qsa128k-model-20261211-r2/` in that evidence directory.
Replay `python3 evidence/g01-spark-native-qsa128k-candidate-trace-20261211-r1/offline-review.py`
from the Spark worktree.

Three long task prompts exercise separate deep-QSA OFF/ON quality
qualification using the already built release-preset servers. They check
late correction, ordered ledger recall and typed tool arguments. The
checker requires matched physical input IDs, zero cache reuse,
more than 64 prefill chunks and independent expected answers for each
arm. Local rehearsal checks refusal of answer regressions, different
physical inputs and two failing arms. The first runner exits before inference
when the server cannot load `libllhttp.so` outside its build container.
Independent release passes. R2 pins the already archived dependency from
the prior membership run and keeps the servers and fixtures identical.
Both arms pass all three tasks. The paired inputs contain 243,062,
243,074 and 243,402 physical tokens. All 103 output IDs and the three
finish reasons match. Independent release passes with two empty owned
process and GPU scans. Local regrading agrees with all six sealed verdicts
and verifies the raw input and output witnesses. Plan
`51253de3a8663f05be7b3505c0ef48522b37bf988834e2b4f98a8c3e45dd2295`.
Run `python3 evidence/g01-spark-deep-qsa-task-quality-20261211-r2/offline-review.py`
from the Spark worktree. This sample covers the three stated tasks.

The corresponding scorer and selector experiment uses three physical inputs
of 113,745, 113,757 and 114,085 tokens in the eligible band. The two
`1c6e4702c` servers vary only the two native leaf options. Each passes the
late correction, ordered ledger sum and typed tool argument checks with
the same input IDs and no reuse. All 119 output IDs and finish reasons
match. Independent release verifies 17 stage hashes and the private raw
archive. Local regrading agrees with all six sealed verdicts. Plan
`7d4e6445a4cb27409b78572779dec8d2c8e77323721badf5257f379fe9536a9c`.
Run `python3 evidence/g01-spark-native-qsa128k-task-quality-20261211-r1/offline-review.py`
from the Spark worktree.

### Spark combined preset versus native through 256K

Two walks per arm in ABBA order compare retained native `7382bac21` and
the measured combined `1c6e4702c` preset. The arms use the same physical
prefixes, original Q2 weights, native RoPE, chunk2048 and TG128. All
3,072 generated IDs and 24 prefill-logit hashes match the archive.
Each pair uses the same snapshot or replay policy at every frontier.

| Physical frontier | Native PP / TG | Combined PP / TG | PP change |
| ---: | ---: | ---: | ---: |
| 8,192 | 2,345.38 / 28.60 | 2,328.37 / 28.41 | -0.73% |
| 16,384 | 2,292.88 / 28.47 | 2,258.51 / 28.36 | -1.50% |
| 32,768 | 2,228.77 / 28.11 | 2,181.63 / 27.90 | -2.11% |
| 65,536 | 2,114.28 / 27.50 | 2,094.75 / 27.11 | -0.92% |
| 131,072 | 1,930.73 / 26.90 | 1,934.50 / 26.82 | +0.20% |
| 262,015 | 1,766.03 / 26.06 | 1,738.12 / 26.10 | -1.58% |

The frozen PP and TG median floors are −3% and −2%. Both rates meet
their floors at every tested point. Median whole-walk time is
292.77 → 305.63 s (+4.39%). Median saved-state capture
takes 0.20 → 11.10 s. Restore and replay take 93.92 → 94.75 s.
Capture uses the same byte extents at 8K, 16K and 32K. In the first pair,
the 32K capture of 670,431,416 bytes takes 96.68 → 5,032.51 ms. The
individual phase timers keep capture and replay outside PP and TG.
The end-to-end checkpoint regression remains open.

Source comparison against `7382bac21` identifies two missing transport
paths in `src/cuda_qwen_checkpoint.c`. The retained build has ordered
`cudaMemcpyBatchAsync` on the eligible toolkit and device, plus a bounded
fresh-destination write-prefault path with an ordinary warm-buffer fallback.
The current build copies the component list serially into pageable host
storage. The prior retained prefault experiments reproduce expensive cold
reads and show byte-exact results when preparing writable pages first.
Isolate prefault and batch copy on the current source, preserving the
state layout, completed-frontier checks, buffers and error retirement.

All four commands, 26 hashes and the two independent retirement scans pass.
Plan `6a124604a04ab6a0d8638324fca57f65e5c8b4c11fdb7c912f90d2c32bd0af63`.
Replay `python3 evidence/g01-spark-combined-preset-native-walk256k-20261211-r1/offline-review.py`
from the Spark worktree. The [data](g01-spark-deep-qsa-refine-walk256k-2026-12-11.json)
include both paired orders and all separate walk timers.

### Spark automatic checkpoint capture through 256K

Two walks per arm compare the retained native `7382bac21` with
`77ab92b56` through the public corpus-walk entry point. The preset uses
automatic writable-page preparation for eligible original-Q2 captures.
The walks use the same physical Q2 C1 AR prefixes, capacity 262,144,
native RoPE, chunk2048 and TG128. The snapshot budget is 1 GiB.
The three captured frontiers are 8,192, 16,384 and 32,768 positions.

| Physical frontier | Native PP / TG | Automatic PP / TG | PP change |
| ---: | ---: | ---: | ---: |
| 8,192 | 2,354.27 / 28.57 | 2,325.09 / 28.38 | -1.24% |
| 16,384 | 2,284.09 / 28.42 | 2,257.29 / 28.29 | -1.17% |
| 32,768 | 2,226.55 / 27.99 | 2,179.78 / 27.84 | -2.10% |
| 65,536 | 2,105.78 / 27.49 | 2,095.41 / 27.05 | -0.49% |
| 131,072 | 1,946.06 / 27.01 | 1,936.00 / 26.82 | -0.52% |
| 262,015 | 1,765.52 / 26.18 | 1,735.99 / 26.05 | -1.67% |

The full-invocation medians are 292.06 → 295.77 s (+1.27%). Snapshot capture
takes 0.20 → 0.21 s and restore or replay takes 93.90 → 94.73 s. The previous
serial-capture preset measured 11.10 s for capture in its separate paired
scope. All 3,072 output IDs and 24 prefill-logit hashes match the native
archive. Every frontier passes the −3% PP and −2% TG floors. Both
candidate captures are below 0.50 s and the whole-walk median is within
the preregistered +2% ceiling. Peak throughput and cohort support have
their own acceptance cases.

The four commands, all 26 artifact hashes, offline review and
independent release pass. Plan `0f9b99600ea40c04b624541111012ba0a7e2cfe826d164b5e5acb80b743c2352`.
[Paired rates and receipt identities](g01-spark-auto-checkpoint-walk256k-2026-12-11.json).


### Spark original Q4 long-context admission

The current `3f483474d` C1 bench walks the original Q4 weights on the
retained SP18 physical corpus, native RoPE, chunk2048 and TG128. At the
128K point the keeper stops the workload with exit 125 when two
platform sensors reach 85 °C. The GPU is 74 °C at the trip and peaks at
75 °C. Four frontiers finish with finite logits and all 128 output
tokens each.

| Frontier | Input tokens in timer | Prefill scope | PP | AR TG |
| ---: | ---: | --- | ---: | ---: |
| 8,192 | 8,192 | Corpus walk | 395.61 | 22.32 |
| 16,384 | 8,192 | Corpus walk | 397.81 | 23.28 |
| 32,768 | 16,384 | Corpus walk | 395.12 | 24.79 |
| 65,536 | 32,768 | Corpus walk | 390.55 | 24.16 |
| 131,072 | 131,072 | Cold prefill | 387.61 | 24.24 |

The 65,536-token prefix is replayed in 166.47 s before the 128K
sample starts. Replaying the hash-verified rows recovers snapshots of
255,097,016, 393,541,816 and 670,431,416 bytes at 8K, 16K and 32K.
These three sizes fit 116,652,216 fixed bytes plus 16,900 bytes per token.
That model projects 1,224,210,616 bytes at 65,536 tokens, above the
native benchmark's fixed 1 GiB capture cap. The actual row records no
retained state and selects replay. This explains the untimed repeated
prefill before the thermal trip. A bounded shared-core comparison with
an explicit snapshot budget can verify real reuse at that frontier.
Replay `replay-snapshot-budget.py` in
`worktrees/g01-spark-serving/evidence/g01-spark-gate-up-default-q4-cold256k-20261211-r1/`.
The incomplete application log also contains a workspace-capacity error. Source inspection shows that a successful
resize can leave this diagnostic set when a later interruption
ends the benchmark. The recorded thermal trip determines
the keeper exit. No complete 128K or 256K sample is available from
this window.

Two independent empty scans and 10 collected file hashes verify.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-current-q4-walk256k-20261211-r1/`.
Plan `e9de33ef45c4ae246840cc4b3746466884381a639b42c5f88da768195de8ead7`.
The cold 128K request uses the same physical prefix, allocation, chunk
and output limit. It starts with the platform sensors below 44 °C and
completes without earlier frontiers or replay. It returns 128 IDs
with finite logits. The workload takes 355.14 s, reaches 80,708 MiB
of owned CUDA allocation and peaks at 74 °C on the GPU. The 13 files,
offline replay, native CSV/SVG/PNG export and independent release pass.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-current-q4-cold128k-20261211-r1/`.
Plan `2ba3f9bc370743f02a0f7b131a992aaa958bf3d9e263b56874eb9dc67fea6635`.
The 128K row times the whole prompt. The 128K incremental point, 256K
and long-context cohorts remain open.
[Matched scope and receipts](g01-spark-q4-context-2026-12-11.json).

The later `af8ce890a` default repeats the approach on one cold original-Q4
request with 262,015 physical IDs, 262,144 positions, C1 AR, chunk2048 and
TG128. This avoids replay of earlier frontiers. After 267.79 s two platform
sensors reach 85.2 °C against the 85.0 °C limit. The GPU is 73 °C at the
trip and peaks at 74 °C. The keeper exits 125, the child receives SIGTERM,
and the bench records an interrupted prefill with no completed sample.
Peak owned CUDA allocation is 80,086 MiB. Offline review verifies ten
file hashes and 250 thermal samples. Independent retirement scans are
empty and the release registry SHA is
`8f33ccbdf496cb6d08f06ef2673f15fc40efb33a78e6f869bab495bb702eae9b`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-gate-up-default-q4-cold256k-20261211-r1/`.
Plan `4008b8cf89601cc9f0619e72a950aa76b0489813700a71f1fe4ec6de897775d0`.
A future thermal-safe incremental comparison needs explicit attribution
of any cooldown, checkpoint or replay cost. The continuous cold 256K
result and the long-context cohorts remain open.

The `af8ce890a` shared-core 64K check admits an explicit 1.5 GiB
snapshot budget and reconstructs physical IDs using the archived corpus
and the model's metadata-only tokenizer. All six archived frontier hashes
match. Original Q4 C1 AR uses a 262,144-position allocation, chunk2048
and TG128. The cold 65,536-token point is 447.45 PP / 24.29 TG. The
1,224,194,128-byte capture takes 10.809 s. The 67,584-token point restores
65,536 tokens in 63.77 ms and computes the 2,048-token suffix at 434.28 PP /
24.62 TG with zero replay. Capture and restore are outside PP/TG.
Complete wall time is 184.24 s. At 64K all 128 output IDs equal the
prior native Q4 witness. The distinct timer contracts preclude a rate
comparison to that native run. Maximum platform temperature is 81.7 °C,
GPU peak is 72 °C and peak owned CUDA allocation is 78,540 MiB.
Independent release and local replay verify 13 hashes. This proves the
64K replay can be avoided with the measured checkpoint. A longer
checkpoint chain must qualify its actual state sizes, pauses and output
integrity under the existing thermal limit.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-core-snapshot64k-20261211-r1/`.
Plan `6977be668b4073b95961f39acb6f6c43325e7f361e77be9360ad345dfb13a1ea`.
Released registry SHA256 `1376def9acb2c6d1b2782064e2abcd876793e5ba1bfdcc17955e48874c13b8f1`.

### Spark original Q4 paced walk through 256K

Development bench `0032f15e9` on original Q4, C1 AR, native RoPE, chunk2048 and TG128. The first point starts cold. The other points restore the full prefix with zero replay. The 120 s diagnostic waits occur after job retirement. PP/TG time the new suffix and decode. The complete invocation includes checkpoint capture, restore and pause durations.

| Physical prompt | New tokens in PP | Restored tokens | PP (tok/s) | AR TG (tok/s) | First token (s) | Restore (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 65,536 | 0 | 443.23 | 24.23 | 158.73 | 0.00 |
| 131,072 | 65,536 | 65,536 | 429.04 | 24.37 | 174.06 | 81.25 |
| 196,608 | 65,536 | 131,072 | 413.04 | 23.99 | 189.77 | 103.41 |
| 262,015 | 65,407 | 196,608 | 373.36 | 23.77 | 175.47 | 110.51 |

Whole invocation 1090.27 s includes 360.01 s of measured pauses. Peak platform temperature 83.9 °C, GPU 74 °C and CUDA allocation 82,946 MiB. The first 64K and 128K output streams match their retained
Q4 references. The device guardian retains its 85 °C platform limit.
The cold, unpaced 256K failure and the outstanding long-context cohorts
remain separate. All 13 hashes and both release scans verify.
[Rates, timings and receipt identities](g01-spark-q4-paced-2026-12-11.json).
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-core-paced256k-20261211-r1/`.
Plan `0ae5dcbcf4e77d0e732155316b8da14d247ba6ee3cfdb28aab1cb613d32e32f0`.
Released registry SHA256 `88ccb0e0e30fc319a224d87ed777fef7d814bd7e50771c26938ecffcbc526523`.

### Spark current default paced Q4 repeat through 256K

The selected `b0e99e683` binary repeats all four paced frontiers with
the retained physical history, timer boundary, 120-second pauses and
85 °C guard. The frozen reviewer now compares all 512 emitted IDs to
the earlier paced run. Host rehearsal replays all four references and
detects a changed token at the last frontier. Plan
`0dd581ac3cd2dec9a25aa0d730682cc33623bb1eb083e2a18ba94cce70aeed6d`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-default-paced256k-20261211-r1/`.
The run and offline review pass. All 512 IDs match the four retained
streams. The first point starts cold and the other three restore with
zero replay.

| Physical prompt | Retained → current PP, tok/s | PP change | Retained → current AR TG, tok/s |
| ---: | ---: | ---: | ---: |
| 65,536 | 443.23 → 478.69 | +8.00% | 24.23 → 23.99 |
| 131,072 | 429.04 → 460.67 | +7.37% | 24.37 → 23.99 |
| 196,608 | 413.04 → 440.64 | +6.68% | 23.99 → 23.51 |
| 262,015 | 373.36 → 393.76 | +5.46% | 23.77 → 23.30 |

Whole invocation 1,046.19 s includes 360.01 s of measured pauses.
Peak platform temperature is 81.3 °C. Peak GPU temperature is 72 °C
and CUDA allocation is 82,946 MiB. All 13 hashes verify and two
independent scans find empty owned groups and GPU clients.
Registry `cae6ffa5619dd322796704f12154ce104a85fabd7a5687f8d7462621c21b26b7`.
Replay `python3 replay.py` from the scope. There is one sample per
frontier per binary, with the older run seeing a higher temperature.
Keep the observed 1.0–2.0% lower TG open for a repeated comparison.
This result qualifies the current paced C1 walk. The unpaced request,
long-context cohorts and fixed-2048 gain comparisons have separate scope.

#### Spark Q4 direct decode device-code comparison

Read-only inspection verifies both paced bench SHA256 identities and
extracts SM121 code for ordinary Q4 gate/up and the two direct MXFP4
down output variants. Their instruction counts are 432, 200 and 200
in both binaries. All three code hashes change. Gate/up moves from
43 to 40 allocated registers and the two down variants from 34 to
36. The disassembly shows changed register assignments and
instruction scheduling. The detectors see zero stack, shared and
local bytes for these functions in both builds.

The source diff retains directly decoded values and the ordered down
accumulation. It factors the down leaf during the matrix experiment
and adds aligned-word prefill specializations in the same CUDA file.
The separate Q8 GDN selector preserves its former singleton result.
Neither source inspection nor the disassembly quantifies the kernel
time. A fair attribution uses identical prefill and generated histories
with just the direct decode kernel restored or constrained to its
earlier code, then observes the reached symbols, kernel time and
phase throughput. Keep the aligned prefill gain independently.

Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-paced-c1-decode-code-20261211-r1/`.
Evidence `device-code.jsonl`, `device-code-full.jsonl` and `resource-usage.jsonl`.

#### Spark matched Q4 direct decode restoration

The retained current fixed-2K trace attributes 216.33 ms to gate/up
and 87.90 ms to direct down across 1,536 calls each, 23.33% of the
1,304.20 ms decode interval. An isolated bench relink embeds the
earlier and current modules without recompiling either. Both module
payloads and the three expected pairs of SM121 code hashes verify.
The production grouped prefill launch is shared by the two arms.
The private selector switches the direct single-row launches before
graph capture. R1 stops at link time because the host lacks the build
libraries. R2 relinks in the pinned GPU-masked build image and
verifies both asset identities, container retirement and release.

The bounded original Q4 C1 AR ABBA uses matched physical PP2048,
chunk2048 and TG32. Each process runs one excluded warmup and two
timed samples. Prefill logit hashes and all 256 measured output IDs
agree with the original retained fixture. Host call witnesses
confirm the selected direct route for every process.

| Phase | Current median, tok/s | Retained direct median, tok/s | Paired changes |
| --- | ---: | ---: | --- |
| Prefill | 493.11 | 492.92 | +0.066%, −0.040% |
| Decode | 25.562 | 25.900 | +1.168%, +1.672% |

Separate traces reach 48 aligned grouped gate/up launches and 3,072
direct decode launches on both paths. The disputed gate/up sum
decreases 216.32 → 201.61 ms. Down decreases 88.11 → 87.23 ms.
The decode device span decreases 1,305.41 → 1,280.21 ms. These
sums exclude the unprofiled throughput samples. The restored direct
code recovers a decode cost on this fixed-2K path. The normal build
and its longer replay are recorded below. Cohort acceptance has its
own scope.

All commands and local replay pass. Peaks are 64.0 °C GPU and
71.3 °C platform. Two retirement scans find empty owned groups and GPU
clients. The keeper seals 38 stage files and the release verifies
39 text hashes. The local replay independently verifies both raw
SQLite hashes. Build plan
`3b70036ddd89750d6c6bca3746294956546e39149b1b3d30515afb1d7b195edd`
and workload plan
`2e5f7d354374583601898ea9ec9ab34ccf5795f0f214ab1b9169872dfc9e2289`.
Released registry
`108e527f8175deaa4f938eab12898e14feb1efda04f6604ea27c3a5f7992b5b2`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-decode-restore-model2k-20261211-r1/`.
Replay `python3 offline-review.py` from that scope.

#### Spark normal build with restored Q4 C1 decode

`feature/g01-spark-serving@c469cfd5f` selects the restored code for
ungrouped original-Q4 single-row decode only. The existing host dispatch
fixtures pass in normal and sanitizer builds. The first LeakSanitizer
attempt fails under the sandbox tracer. A retry with leak detection
enabled passes. The bench, server and fixed-operand fixture build with
GPUs masked on Spark. Relocations verify the C17 route and launcher.
The compiled single-row gate/up and F32 down kernels reproduce the
earlier SM121 instruction words exactly. The aligned grouped gate/up
and two-output grouped down instruction words match the newer control.
These are static comparisons of four named functions. The device
fixture and original-weight execution are recorded separately below.

Bench SHA256 `79fa1bdc498fb1be487ca0d989545b9f9792a9554e5f2b76cd8a0c2daaf94fa0`.
Plan `14adb62deadcf69b1619e64c1fa6568bc5acbb3b3e1c1e3181167b5664f5691c`.
Build exit 0. Thirteen files and both independent release scans verify.
Registry `db6889a27cbd336fe2dccf55019995d76a0ef9f902847d7e3630885d7f407d98`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-c1-source-build-20261211-r1/`.
The independent receipt and grouped instruction comparison are in
`post-release.json` and `grouped-sass-comparison.json`.

#### Spark matched normal Q4 C1 decode at fixed 2K

The compiled fixture's `--decode-c1` case matches all 7,040 BF16
activation and 28,160 F32 output words against the existing direct
path. It runs before inference. The two normal binaries use original
Q4 C1 AR, the same physical PP2048, chunk2048 and TG32, and default
dispatch. Each process runs one excluded warmup and two timed samples.

| Phase | Control median, tok/s | Restored median, tok/s | Paired changes |
| --- | ---: | ---: | --- |
| Prefill | 492.12 | 492.60 | +0.307%, −0.004% |
| Decode | 25.623 | 25.932 | +1.120%, +1.044% |

Each pair passes the frozen −1.0% PP floor and +0.5% TG floor. All
256 measured IDs and the prefill and decode logit hashes agree with
the retained witness. The separate traces reach 48 aligned grouped
prefill launches and 1,536 launches of each named direct kernel per
build. Actual gate/up time is 215.73 → 203.27 ms. Direct down time is
87.86 → 88.48 ms. The total device decode interval is 1,293.35 →
1,286.51 ms. The traced intervals and the unprofiled TG ratios serve
different measurement purposes. Broader task quality, cohorts and
the paced continuation through 262,015 tokens are separate checks.

The frozen review, 44 text hashes, two raw trace hashes and two empty
independent retirement scans pass. Peak GPU and platform temperatures
are 63.0 °C and 71.4 °C. Plan
`e49669f24e4dee541020f690d0febe64ba4d5d6da0cfa0d33a7d1eb97ffbffcf`.
Released registry `1d124c5d6ae828ef3bde6bb37489068a4ea17b737670209e4a6d48062de00572`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-c1-source-model2k-20261211-r1/`.
Replay `python3 offline-review.py` in the scope.

### Spark restored single-row decode through 256K

`c469cfd5f` repeats the four original-Q4 C1 AR frontiers of `0032f15e95`
and `b0e99e683` with the same physical inputs, chunk2048, TG128 and
three 120-second pauses. All 512 output IDs match the two references.
The first request starts cold, and the other three restore without
prefix replay. PP/TG use incremental phase timers. There is one
sample per frontier per build.

| Physical prompt | Earlier PP / TG | Aligned PP / TG | Restored decode PP / TG |
| ---: | ---: | ---: | ---: |
| 65,536 | 443.23 / 24.23 | 478.69 / 23.99 | 478.56 / 24.30 |
| 131,072 | 429.04 / 24.37 | 460.67 / 23.99 | 461.04 / 24.28 |
| 196,608 | 413.04 / 23.99 | 440.64 / 23.51 | 440.65 / 23.84 |
| 262,015 | 373.36 / 23.77 | 393.76 / 23.30 | 393.71 / 23.53 |

Against `b0e99e683`, PP varies by no more than 0.081% and TG increases
1.00–1.41%. The final TG is still 0.98% below `0032f15e95`. A single
observation per build at each frontier leaves the residual within an
unknown long-run spread. The complete invocation is 1,047.47 s,
including 360.00 s of pauses. Peak platform and GPU temperatures are
79.8 °C and 71 °C. Peak CUDA allocation is 82,946 MiB. The runner,
offline replay, 13 hashes and both empty release scans pass.
[Matched rates and identities](g01-spark-q4-paced-2026-12-11.json).

Plan `1454d834b6b129e23327076d649793200d00a46fb223dd141c9f800ad4c742b4`.
Registry `168fa984e11284e778b338cff1a1d0f741f3faac7dd112ea635e1ada17c66780`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-c1-source-paced256k-20261211-r1/`.
Run `python3 replay.py` then `python3 compare-paced.py` from that scope.

#### Spark restored Q4 C1 kernel build at C8

An independent ABBA compares `b0e99e683` to `c469cfd5f` on original Q4
physical 8,192-token requests, eight users, chunk2048 and TG128 AR.
Each arm cools for at least 120 seconds and enters under the same
44.5 °C platform threshold. It uses native RoPE and KV reuse is off.
Every arm reaches width eight. All 4,096 emitted IDs match their
retained C1 continuations.

| Timer | Control | Restored C1 code | Pair changes |
| --- | ---: | ---: | ---: |
| Per-user PP, tok/s | 488.783 | 488.776 | −0.095%, +0.092% |
| Per-user TG, tok/s | 8.010 | 8.022 | +0.463%, −0.158% |
| Aggregate full-request TG, tok/s | 6.789 | 6.791 | −0.009%, +0.072% |

Each reported arm-level per-user rate is a median across eight users.
There are two runs per binary. Paired effects change sign. The result
qualifies reached width and output parity for this cell and finds stable
timing at the observed variation. Reserve the measured decode recovery
claim for the separately qualified C1 geometry.

Both preflights, four runs, 37 hashes, frozen and local review, and two
independent empty scans pass. Plan
`82e21dc7ffc77210dadf0d335d8e12aaa1fa5d56df5790ea39e187ed7f7a73b7`,
registry `121806d9401249d76291ced265c27b051633a83d30acd590c6505b3aa5fe8024`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-c1-source-c8-20261211-r1/`.
Run `python3 replay.py` from that scope to verify rates and IDs.

#### Spark restored Q4 C1 decode on original-model HTTP

Normal servers `b0e99e683` and `c469cfd5f` each receive three fixed
cold original-Q4 prompts over private loopback. The server uses C1,
AR, native RoPE, chunk2048 and cold-exclusive admission, with serving
cache disabled. The tasks check a late correction, an ordered total
and a typed tool result. All three pass on each arm. The emitted 119
IDs per arm, physical inputs, task scores and finishes match the
earlier sealed task witness. Local replay regrades the raw responses
and checks retired-request records. All 21 text hashes, the raw
request archive and both independent retirement scans pass. This is
task evidence for the three requests covered here.

Plan `407ae5b80aa0cd0a8fbe89679df09b2f2e9ec21de7431f9698889cf2c944f66f`.
Registry `e8be65f2def5580d1e226b22fc74043517824f661dd8fa2594596dca96b5fc91`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-c1-source-task-quality-20261211-r1/`.
Run `python3 offline-review.py` from the scope.

### Spark original Q2 and Q4 long cohorts

One cold shared-core AR observation per cell on build `0032f15e9`,
native RoPE, chunk2048 and TG128. The bench inherits the core's FAIR
schedule. The HTTP server's cold-exclusive policy is a separate scope.
The PP and TG columns are medians over
users. Aggregate TG divides all generated tokens by the full sample
wall time. TTFT includes scheduler wait and the prompt computation.
All cells demonstrably reach their requested decode batch width.
The archive C1 comparison matches the physical prompt and the output
limit. Its native corpus-walk transport and allocation differ.

| Model | Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | Aggregate end-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | Match user 1 | Match archived C1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q2 | C2 | 131,072 | 1,962.68 | 15.90 | 1.81 | 132.39–133.65 | 63,612 | 2/2 | 2/2 |
| Q2 | C4 | 65,536 | 2,133.58 | 11.82 | 3.82 | 120.10–123.55 | 63,031 | 4/4 | 4/4 |
| Q2 | C8 | 32,768 | 2,245.16 | 8.39 | 7.71 | 110.49–117.90 | 64,441 | 8/8 | 8/8 |
| Q4 | C2 | 32,768 | 450.02 | 14.99 | 1.66 | 141.07–145.72 | 83,719 | 2/2 | 2/2 |
| Q4 | C4 | 16,384 | 454.88 | 11.06 | 3.27 | 131.17–144.97 | 84,275 | 1/4 | 0/4 |
| Q4 | C8 | 8,192 | 456.25 | 7.46 | 6.33 | 112.58–144.74 | 85,071 | 8/8 | 0/8 |

All six commands exit 0. The final review exits 1 on Q4 C4 peer parity.
For its common 81-token generated history, user 1 next emits ID 271 and
users 2–4 emit ID 198. Those three match the archived C1 through token
index 116. The Q4 C8 peers agree with one another and first differ
from the archive at index 99. Q2 preserves all 14 archived streams.
The native exporter produces CSV, SVG and PNG for five cells. It
rejects the Q4 C4 drift. Retain the six raw logs and the original
failure. These observations leave SP18 open.

The whole window lasts 1131.91 s including cooldowns and startup.
The peak sampled platform temperature is 84.5 °C. All 49 files and two
external release scans verify. Plan `0771ae8874c444c72227a9ca52e68aa88c900bc3d8f7f4163044c9674de63ceb`.
Released registry SHA256 `a8ef7e72bd82f12de973d0971ef11fc8e7f20d4d1833d809b4444e960dfabd0a`.
[Per-user timings and release evidence](g01-spark-long-cohorts-2026-12-11.json).
Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp18-long-cohorts-20261211-r1/`.

#### Q4 C4 matches the prior failure before the sampler

The diagnostic with plan
`0a0a57fff3d33beed7076ebe8e4b973443126ea20f1e31ee0c43d783b8dd219c`
reproduces all 512 outputs of the prior sample. At the first peer mismatch,
physical position 16,465, all four slots received the same 81 generated
IDs. Slot 0 scores token 271 at 22.125 and token 198 at 22.000. Slots 1–3
all score token 198 at 22.250 and token 271 at 22.125. The final BF16 rows
differ in 242,041 of 248,320 words, with relative L2 distance 0.07336.
The GPU produces the argmax of each captured row. The next witness
examines the prefill frontier and first decode calls to determine when the
rows first differ. The later position 16,501 has different histories and
cannot establish a new same-history divergence.

The first diagnostic's successful C1 request takes direct greedy argmax
and bypasses the initial capture hook. Its review exits 1 before C4.
The second diagnostic's C4 command and review exit 0. All 15 collected
hashes, the eight raw BF16 rows and both release scans verify. The
release registry SHA256 is
`623e0676c992b53d6d4c42ab051f4a247afcaa10a91256f1688bec8c73fdf753`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-logit-replay-20261211-r2/`.

#### Q4 first decode drift with identical prefill logits

The follow-up captures both direct greedy and cohort device logits
with the same original Q4 16K input. All five BF16 rows are exact at
the final prefill, physical position 16,384. At the first decode,
C4 reaches widths 1, 2, 3 and 4 across its slots. The width-one row
matches C1. The other three match one another and differ from C1 in
245,024 of 248,320 BF16 words (relative L2 0.15472, max 3.27344).
The chosen ID is 9039 for all. The width-two row for slot 0 at the
next position remains exact to C1. By the third decode all four
rows differ from C1 with identical prior IDs. This is the first
observed divergence before the previously captured token split.

The diagnostic exits 0 and independent release verifies 29 hashes
and two empty retirement scans. It has no throughput scope.
Plan `50040e13122b42c3351a748c310efddde94275320a8ae95d3e500e8a26fd8da7`.
Released registry `ac4a4f1b8ca9954c147859151b5f93af719057674830bd77849052d7e90c4d4a`.
Replay `python3 evidence/g01-spark-sp18-q4-early-replay-20261211-r1/replay.py`
from `worktrees/g01-spark-serving`.

#### Q4 first changed residual after recurrent layer 10

The next original-model witness reproduces the first two emitted IDs,
effective widths 1/2/3/4 and all first-decode BF16 logit hashes at the
same position. The width-one C4 row matches C1 at every measured cut.
The other three rows agree with one another. Layer indices are zero-based.

| Cut in execution order | Changed BF16 words per joined row | Relative L2 |
| --- | ---: | ---: |
| Embedding, layer 0 GDN input, packed projection and recurrent output | 0 at each cut | 0 |
| Layer 0 GDN dense output projection | 1 / 2,560 | 3.36e-9 |
| Layer 0–9 residuals and PLE output | 0 at each cut | 0 |
| Layer 10 residual | 530 / 10,240 | 3.64e-4 |
| Final logits | 245,024 / 248,320 | 0.15472 |

Layer 0's one changed word has an absolute difference of 1.49e-8.
Equal residual bytes through layer 9 leave the incoming HC partials
and recurrent history open. At layer 10, compare those boundaries
and the GDN, FFN, expert routing and HC write-back outputs before
attributing the drift to one operation. This is a fixed-history
correctness witness. The first-decode copies force eager execution
at that position and yield no throughput comparison.

The first masked build was superseded before inference because its
two cohort probes selected serial scratch. The second reads the active
producer buffers. The runtime commands and frozen review exit 0. The
independent verifier and local replay match all 34 artifact hashes and
both empty GPU/owned process scans.
Plan `5fd03081bf7f3c3938c9a1af649f7829fe6484ab9bb2f2102689a09bc9f4c877`.
Released registry `6db420e6c898bab7b32966d1221c9e94f3b4e9b50e8e5cc7a4ffbde3125e86b4`.
Replay `python3 evidence/g01-spark-sp18-q4-stage-replay-20261211-r2/replay-stages.py`
from `worktrees/g01-spark-serving`. SP18 stays open.

Run `python3 evidence/g01-spark-sp18-q4-stage-replay-20261211-r2/prepare-layer10.py`
in the same worktree to regenerate the follow-up probes. The private overlay
preserves the controls and captures HC partials, GDN boundaries, FFN input,
ordered routing and FP32 expert results at layer 10. C17 syntax checks and the
normal/ASan/UBSan/LeakSanitizer host copy fixture pass. The first sandboxed
sanitizer run records the ptrace limitation.

#### Q4 first layer-10 drift at the GDN output projection

The masked build and same-history C1/C4 replay both pass. The typed
offline review independently verifies all 34 receipt hashes and retains
all 640 output IDs, widths, first-decode logits and earlier control cuts
from the previous witness. The three joined rows agree with one another.
The width-one row remains exact to C1. At zero-based layer 10, the
incoming HC partials and GDN input, packed projection and recurrent
value output agree bitwise. The first changed cut is the dense GDN
output projection at two of 2,560 BF16 words (maximum 0.00048828125).
The residual after GDN differs at one word and the FFN input at 13.
Ordered expert IDs and FP32 route weights remain equal. The residual
after the FFN differs at 530 words. There is amplification within the
layer even with the same expert selection.

The Q8 dispatcher for N2560/K6144 in this release build selects the DS4
four-warp leaf for one row and a Spark split-K leaf for the joined rows.
The DS4 source already has row-batched entry points with separate
accumulators. Candidate scope is decode with contiguous BF16 input and
BF16 output at widths 2–8 for that shape. The local C17 test covers
selection, prefill, F32 output, shape, alignment and stride exclusions.
The planned device comparison will distinguish a projection-order
effect from any remaining later divergence. No throughput is measured
by the eager diagnostics.

Original stage-witness build plan
`938c6e49f7b5c491fc7803f95f10e47c303447351fe7c90273a157dbd3b37579`.
Replay plan `c97186772f8444c2a70a5b011b7cd47de9a17c1f8f0e35807ac90b6ef60d6349`.
Released registry `26cbe6d29a49f2be57be7475b550504fd4f38bdfd7d4c2e235808da592f25541`.
Replay `python3 evidence/g01-spark-sp18-q4-stage-replay-20261211-r2/review-layer10.py evidence/g01-spark-sp18-q4-layer10-replay-20261211-r1`
from `worktrees/g01-spark-serving`.

#### Q4 first-decode and continuation parity with one reduction order

The private intervention changes only the N2560/K6144 contiguous BF16
decode selection to admit the existing raw DS4 four-warp Q8 path at
widths two through eight. The normal and sanitized C17 fixtures check
the width-one control and reject unsupported phase, F32 output for
the additional widths, stride, alignment and nearby shapes. A separate
masked CUDA build passes with the same core preset and capture overlay.

The two original Q4 C1/C4 16K commands and reviewers pass. C1 matches
its earlier 128 output IDs, first-decode logits and controls. All four
C4 rows match C1 at all 66 first-decode cuts, with widths 1/2/3/4, and
all four 128-ID sequences now match C1. The control reported a C4 peer
split at output index 81 and a first split from C1 at index 117 for
the other three rows. This corrects the retained first-decode and
continuation case. The eager first-decode instrument supplies no
throughput result. Qualify integrated Q4 and shared Q2 shapes with
guards, broader cohorts and an uninstrumented comparison before default
selection. Both external release scans and all 34 receipt hashes pass.

Intervention build plan
`9344ddfffa3a187855adaec36bd1ce60a39af00d162a9c7dcc5ee7cc8746d8c4`.
Replay plan `d1dbea0adf43377a2e2cc459892d12df85d22638a7c378f36df094b012d99d48`.
Released registry `662718ba28bdae5ba7791b2c514746d5a8eb484ae06f33d7abbf8a666caa5850`.
Replay `python3 evidence/g01-spark-sp18-q4-stage-replay-20261211-r2/review-layer10.py evidence/g01-spark-sp18-q4-gdn-ds4-replay-20261211-r1 --match-gdn-ds4`
from `worktrees/g01-spark-serving`.

The subsequent original Q4 C1/C8 check at physical 8K restores all 1,024
C8 output IDs to the same-build C1 and archived walk, covering the old
failure at index 99. The shared Q2 C1/C4 check at physical 64K retains
all 512 C4 output IDs against both C1 references and the previous C4.
In both cohorts the requested batch width is reached. The four commands
and reviewers pass with all 36 hashes and two empty retirement scans.
The selector and the shape/guard regression are committed as `e059f4d7e`.
Normal and ASan/UBSan C17 dispatch tests pass three times each. The first
masked production bench builds but the fixture configuration exits 1
because its CMake switch requires a separate core-only build. The retry
uses separate build directories and retains both receipts. This cohort
scope provides single numerical observations. The repeated fixed2048
guard remains separate. Plan
`39d3dac67ae23ff17bb1b2e0871de38d7ca057ad8c423d7755eeb27726d8bcfc`.
Released registry `5306ff02273eec14d12221edb1980664288f5c063bed041dca1ee989237b20da`.
Replay `python3 evidence/g01-spark-sp18-gdn-ds4-cohorts-20261211-r1/replay.py`
from `worktrees/g01-spark-serving`.

The GPU-masked rebuild finishes both targets with the fixture configured
as core-only. The independent release verifies all ten text artifacts,
both binary identities and two empty retirement scans. Build plan
`a5a0bcc4e9a7e9b83f5fc14266dbfa71794cbecdd73e17e38d2277bfc9419043`.
Registry after release
`070575c30f8fe356eb94ad1a950e515ab113c81358548388f0617e63c9a18504`.

### Spark fixed-2K GDN correction guard

The fixed-2K scope qualifies the original BF16 operands at widths 2–8
with four-warp Q8 decode, including CUDA graph replay and the sticky
guard. The unprofiled original Q2/Q4 runs use physical PP2048,
chunk2048, capacity 4,096, C1/C8 AR TG32 and cache off. The candidate
and control use the same timed client with the reduction selection as
the only runtime source change. All 2,304 generated IDs match.

| Model and cohort | Median PP control → candidate | Median TG control → candidate | Programmed rate bounds |
| --- | ---: | ---: | --- |
| Q2 C1 | 2,386.29 → 2,374.68 | 28.844 → 28.760 | Pass |
| Q2 C8 | 2,548.73 → 2,542.41 | 9.568 → 9.494 | Pass |
| Q4 C1 | 455.31 → 442.49 | 25.545 → 24.105 | Fail |
| Q4 C8 | 463.79 → 463.98 | 8.687 → 8.623 | Pass |

Rates are per job, in token/s. The short C8 aggregate counters prove a
peak-width lower bound of seven in every arm. The earlier cohort replay
proves that width eight is reached. The two Q4 C1 pairs differ in
direction. PP changes −5.96% and +0.28%. TG changes −11.91% and +0.63%.
The first candidate is slow in both phases. All four C1 runs execute 32
singleton calls and their starting platform temperatures are 49.0–49.3 C.
The narrow cohort selector excludes C1. Repeat Q4 C1 with resident
weights and reversed process order before attributing the slowdown.
The scope exits 0 and the rate verdict remains failed. The independent
replay verifies 94 total files, including 89 sealed hashes, and both
retirement scans pass. Plan
`0f3cd109f834167b7e042fc8c9163af82e638730cb9ea79ff505b3603d805fdf`.
Released registry
`5333769216b97a6d07c53b7b0b15e84085f107d5af5cdf6969bc0d5e183790ad`.
Replay `python3 evidence/g01-spark-sp18-gdn-ds4-fixed2048-20261211-r1/replay.py`
from `worktrees/g01-spark-serving`.

The Q4 C1 follow-up uses the same original model, binaries and fixed
PP2048/chunk2048/TG32 inputs. The control now runs first and last. Each
of four processes excludes its first request and collects three further
requests with resident weights and both inference caches off.

| Metric | Resident control median | Resident candidate median | Change in each pair |
| --- | ---: | ---: | ---: |
| PP tok/s | 459.787 | 460.081 | −0.045%, +0.017% |
| TG tok/s | 25.980 | 25.961 | +0.034%, −0.225% |

Both rate limits pass. The four recorded warmups yield 459.03–459.99
PP and 25.698–25.785 TG. All 512 output IDs match the archived C1
sequence. The earlier slow first candidate is preserved, and its
cause remains unassigned. The resident samples and repeated first
requests bound Q4 C1 variance for this comparison. All four commands,
30 collected hashes including 25 sealed files, independent replay and
two release scans pass. Plan
`bddee5faf147b6c708ed6292f4781bf63d51587f10a930a0c416d1e8b6d2cdaa`.
Released registry `daca2914c92bf586c867d62e07a543cc10818dc240021a7a89c8c8b6f20a38ab`.
Replay `python3 evidence/g01-spark-sp18-q4-gdn-resident2k-20261211-r1/replay.py`
from `worktrees/g01-spark-serving`.

### Spark corrected long-cohort replay

The public bench at `e059f4d7e` runs original Q4 C1/C4 at 16,384
physical tokens and original Q2 C1/C8 at 32,768. It reaches width four
and eight and matches all 512 and 1,024 cohort output IDs against both
C1 controls. The Q4 divergence at indices 81 and 117 is absent. The
Q2 cohort also matches the previous C8 build. All four commands,
37 file hashes, the independent replay and both empty retirement scans
pass. The first status query times out. The second observes the same
running keeper and one owned GPU client. The work completes and
releases without a retry.

A separate integrated replay reaches C2 at 131,072 physical Q2 tokens
and at 32,768 physical Q4 tokens per user. All 512 cohort IDs match the
same-build, archived C1 and earlier C2 references. All four commands,
37 collected hashes, offline replay and two empty retirement scans pass.
The current native CUDA reporter and its sanitized build both export the
C2 reports. An earlier reporter from the Halo worktree lacks the CUDA
snapshot parser carried on the Spark branch. These cohorts add correctness
and resource observations from one cold sample per cell.

The table also includes the earlier diagnostic build with the same
reduction. Each row represents one cold AR cohort with chunk2048,
TG128, native RoPE and cache off. PP/TG are per-user medians and
end-to-end TG includes prefill and queueing.

| Model | Users | Physical prompt per user | PP tok/s | TG tok/s | End-to-end TG tok/s | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | C2 | 131,072 | 1,960.82 | 15.63 | 1.80 | 132.52–133.78 | 63,612 | 256/256 |
| Q2 | C4 | 65,536 | 2,133.37 | 11.28 | 3.80 | 120.11–123.54 | 63,306 | 512/512 |
| Q2 | C8 | 32,768 | 2,244.70 | 8.28 | 7.70 | 110.44–117.84 | 64,441 | 1,024/1,024 |
| Q4 | C2 | 32,768 | 449.93 | 14.98 | 1.66 | 141.10–145.74 | 83,719 | 256/256 |
| Q4 | C4 | 16,384 | 454.55 | 11.72 | 3.29 | 130.81–144.61 | 84,275 | 512/512 |
| Q4 | C8 | 8,192 | 444.53 | 8.10 | 6.23 | 114.67–148.71 | 85,071 | 1,024/1,024 |

SP18 remains open. See [measurements and receipts](g01-spark-gdn-cohort-parity-2026-12-11.json).
Integrated plan `1bbe5af0b6814c17efe5758f651961e8e13fc61abbfff94f7c24c84d81a5ec98`.
Released registry `1bad419ff38fe36f2ec7aa69fb44424fc8dce19f5baeed354d8233dfe2f0e4bd`.
C2 plan `4aa0099aed4038efc529ae14fb8dc7df6549214cb2e017e3bc643392ed20e1c3`.
C2 released registry `c8f50aaf4469ce2360cb5b6d83f249f27cf08a01ac61441c314f5038b1583f17`.
Replay `python3 evidence/g01-spark-sp18-gdn-ds4-long-cohorts-20261211-r1/replay.py`
and `python3 evidence/g01-spark-sp18-gdn-ds4-c2-20261211-r1/replay.py`
from `worktrees/g01-spark-serving`. Rebuild the six exported rows with
`python3 evidence/g01-spark-sp18-gdn-ds4-c2-20261211-r1/cohort-data.py`.

### Spark original Q2 deep C4 and C2 cohorts

The normal `c469cfd5f` bench loads the original Antirez Q2 weights and
executes cold AR with native RoPE, chunk2048, TG128 and cache off.
Both cases reach the full requested decode width. All 768 emitted IDs
match across peers and agree with two sealed original Q2 C1 runs over
the exact same physical prefixes. Those C1 references use incremental
prefill, so the numerical comparison does not imply a same-timer speed
comparison. The two cohort rows each describe one cold run.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | End-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 131,072 | 1,966.69 | 11.95 | 1.84 | 263.60–267.49 | 67,679 | 512/512 |
| C2 | 262,015 | 1,632.77 | 15.30 | 0.78 | 318.36–321.00 | 68,193 | 256/256 |

The first arm peaks at 81.9 °C platform and 74 °C GPU. The second peaks at
80.0 °C platform and 73 °C GPU. Both workloads, the frozen review, the
22 collected file hashes and the independent replay pass. Release proves
the original lock and two empty owned-process and CUDA-client scans. The
992.90-second scope includes cooling before both arms. This extends SP18
coverage and retains the other tracked SP acceptance gates.
[Samples and references](g01-spark-gdn-cohort-parity-2026-12-11.json).
Plan `c7155f8fe5d090a342214e1614a8a1cc5f4098c9d3c6ca8cec06e5d00e0e5229`.
Strong collection `c0e617ee556e3e2a0626d06e120e41739dee973da7096f4ea749155748b2c98a`.
Registry `a1e799b95c8adb08d0e84effb186a1f96ba5e7e0dd5016cf2b9da4fdb9c23765`.
Replay `python3 replay.py` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q2-deep-cohorts-20261212-r1/`.

### Spark normal original Q4 16K C4 and 64K C2

Each row is one cold AR cohort on normal build `c469cfd5f`, original
Antirez Q4, native RoPE, chunk2048, TG128 and cache off. Both reach the
requested decode width. C4 matches the earlier C1 reference at the same
16K physical prefix. C2 matches the same-build paced C1 first frontier
at 64K. Whole-request output rates include prefill. The retained C1
sequences establish token parity for these cases.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | End-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 16,384 | 486.26 | 11.03 | 3.48 | 122.47–135.46 | 84,275 | 512/512 |
| C2 | 65,536 | 478.30 | 13.85 | 0.90 | 269.71–274.15 | 84,911 | 256/256 |

Platform peaks are 77.1 °C and 82.1 °C. Both workloads, all 22 collected
hashes, the independent replay and two empty retirement scans pass. The
694.22-second scope includes cooling before both arms. Wider SP18
qualification remains open.
[Samples and references](g01-spark-gdn-cohort-parity-2026-12-11.json).
Plan `a413b98e3734390d3be1dd23dbd1e8a1dff443c043a5674cf3c9de8a65d08751`.
Strong collection `ea7b910d04b333aa131012607ad5436dd33ea0dbd00860826afecc40932154c6`.
Registry `77d6eb51facc8349a30fd1407721882c0a3f0951ec218057d38ec3a83e78a958`.
Replay `python3 replay.py` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-final-cohorts-20261212-r1/`.

### Spark original Q4 matched C1 and C8 at 16K

The normal Spark build `c469cfd5f` runs one cooled original-Q4 sample per
width at identical physical 16K inputs, native AR, chunk2048, TG128 and
cache off. The C8 dispatch reaches eight rows. Its 1,022 batched rows
and two single calls account for all 1,024 generated tokens. All C8 IDs
agree with the fresh same-build C1 run and the archived C1 sequence.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | End-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 16,384 | 486.90 | 25.15 | 3.30 | 33.66 | 77,342 | 128/128 |
| C8 | 16,384 | 487.28 | 7.82 | 3.58 | 239.74–270.03 | 86,429 | 1,024/1,024 |

End-to-end throughput includes the serialized prefills. This is a
correctness and scale measurement with one cold observation per width.
The benchmark reporting follow-up `ca0b4c1a1` adds a separate aggregate
decode-service field from completed shared executor calls. It passes
normal and sanitizer host fixtures for summary and legacy inputs.
These frozen GPU samples were recorded before that field was added.

GPU peaks at 73 °C and the platform at 81.4 °C. Two SSH observations
time out and the same keeper completes normally. The 22 collected
files and two empty retirement scans verify. The 587.89-second window
includes cooling before both arms. Wider SP18 qualification remains open.
[Matched samples](g01-spark-gdn-cohort-parity-2026-12-11.json).
Plan `c8093e5bc6f10deceb9e90cda1d439736715de8d05838150cd26c89c3c4b0f80`.
Strong collection `83bea7620b8625420c439b97590552282778e2525c1ceeb3547cc696feb64295`.
Registry `db4f861ffe076183f7853f20d7242d0dbe287384cf2781b1fcba3190767badd7`.
Replay `python3 replay.py` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-16k-c8-20261212-r1/`.

### Spark original Q4 C2 at 128K

The normal `c469cfd5f` build runs one cold original Q4 AR cohort at
physical chunk2048, TG128 and native RoPE with cache off. The C17
client submits two 131,072-token prompts. Each executes 64 chunks.
The decode ledger records 127 two-row calls and two single-row calls.
All 256 output IDs agree with the archived same-build C1 frontier on
the same physical input. The paced C1 suffix protocol serves as an
output witness. The timing below covers a cold full prompt per user.

| Users | Physical prompt per user | Median PP per user (tok/s) | Median TG per user (tok/s) | Aggregate end-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2 | 131,072 | 470.18 | 14.28 | 0.45 | 553.06–557.63 | 88,082 | 256/256 |

The end-to-end denominator includes both prefill intervals. Platform and
GPU peaks are 83.9 °C and 75.0 °C. Ten sealed artifact hashes and 15
retrieved files verify. External release confirms the original lock
and two empty owned-process and GPU-client scans. SP18 remains open.
Plan `f9ae0c2a19d00f4262d099b01457a3d069403bff42dfe4089c91e8812e6b66be`.
Registry `578a2c9d96562aefa2088711ead374ac942069826f3c52ce5f9100ea5934a1c4`.
[Cohort data](g01-spark-gdn-cohort-parity-2026-12-11.json).
Run `python3 replay.py` from
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-128k-c2-20261212-r1/`.

### Spark original Q4 C2 at 256K

One cold original Q4 AR cohort on the normal `c469cfd5f` build uses
native RoPE, chunk2048, TG128 and cache off. Each request contains
262,015 physical tokens in a 262,144-token context and completes 128
prefill calls. The last call contains 1,919 prompt tokens. The ledger
records 127 two-row decode calls and two single-row calls. Both streams
match all 256 output IDs against the same-build paced C1 witness on
the same physical input. The paced C1 timing uses an incremental walk.

| Users | Physical prompt per user | Median PP per user (tok/s) | Median TG per user (tok/s) | Aggregate end-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2 | 262,015 | 440.76 | 13.83 | 0.21 | 1,173.92–1,189.00 | 92,563 | 256/256 |

The end-to-end sample lasts 1,198.24 s with both prefills included.
The keeper takes 1,330.77 s including setup and cooling. Platform and
GPU peaks are 84.9 °C and 76.0 °C. Ten sealed artifact hashes and 15
retrieved files verify. The release checker verifies the original lock,
unchanged model metadata and two empty owned/GPU-client scans. The
single cold cohort qualifies this geometry and output parity. SP18
remains open for its remaining release cases.
Plan `b47e7df230897532c1f5fabb0e47ef95c9d978df4946c82eed899dc0e14443e6`.
Strong collection `520ba0c72994e179858c1924139f5a937fd5ec302521e602725e54cc5a8de058`.
Registry `038398bcca6dc020672f3b0ce6535d1551e58b04858e2f7896b5e79400d20cc4`.
[Cohort data](g01-spark-gdn-cohort-parity-2026-12-11.json).
Run `python3 replay.py` from
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-256k-c2-20261212-r1/`.

### Spark original Q2 matched C1 and C8 at 128K

One cold observation per width on development build `ca0b4c1a1`,
original Q2 native AR, chunk2048, TG128 and cache off. Each user has
131,072 physical input tokens. The decode service rate divides emitted
tokens by the sum of completed decode-call durations. End-to-end includes
both prompt and decode work.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | Aggregate decode service (tok/s) | End-to-end TG (tok/s) | TTFT (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 131,072 | 2,046.46 | 26.72 | 26.72 | 1.86 | 64.06 | 55,722 | 128/128 |
| C8 | 131,072 | 1,958.22 | 7.67 | 59.33 | 1.85 | 527.16–536.58 | 78,257 | 1,024/1,024 |

C8 reaches all eight rows. Its 133 batches contain 1,022 rows, with
two additional single-row calls. The aggregate decode-service numerator
and timer are 1,024 tokens and 17.257942807 s. The wall time including
all prompts is 552.72 s. All C8 outputs match this run's C1 and both
retained C1 references. Platform peaks at 83.9 °C and GPU at 75.0 °C.
The original lock and external retirement checks pass. Seventeen sealed
artifact hashes and 22 retrieved files verify. SP18 remains open.
Plan `bc573b9ef7141ca5a9a76becd57d5ce8c2dcee7cf7117b6e9e70e0cecddf1942`.
Strong collection `37d586ce261837420a087018a3a8d3be7a52e9987c5f480772c4901c9f0513fa`.
Registry `44e333809c62720be3c31dc0dc2a54b901c0043c33b1210cc6a93f6e92a54ebb`.
[Measurement data](g01-spark-q2-128k-c1-c8-2026-12-12.json).
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q2-128k-c1-c8-20261212-r1/`.
The native JSON, CSV, SVG and PNG exports and hashes are in
`worktrees/g01-spark-serving/evidence/g01-spark-q2-128k-native-exports-20261212-r1/`.

### Spark unified original Q2 at 128K C1, C2 and C4

One cold observation per width on development build `715e22041`,
original Q2 native AR, chunk2048, TG128 and cache off. Each user has
the same 131,072 physical input tokens. Decode service sums completed
decode-call durations. End-to-end includes all prefill and decode work.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | Aggregate decode service (tok/s) | End-to-end TG (tok/s) | TTFT (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 131,072 | 2,039.99 | 26.68 | 26.68 | 1.85 | 64.26 | 55,722 | 128/128 |
| C2 | 131,072 | 1,958.03 | 16.40 | 32.71 | 1.81 | 132.71–133.97 | 63,612 | 256/256 |
| C4 | 131,072 | 1,958.98 | 12.25 | 48.12 | 1.84 | 264.57–268.50 | 67,679 | 512/512 |

All 896 IDs match both retained C1 runs. All C2 and C4 IDs also match
this build's C1. The maximum measured platform and GPU temperatures
are 82.1 °C and 74.0 °C. Minimum GPU firmware headroom is 15.0 °C.
All three runs and the offline replay exit zero. The original lock,
two retirement scans, 24 sealed hashes and 29 collected files verify.
Plan `6c97b4f00f12620d4ae8097941aeccfd684d654fcc4c5452332ccdb321fedee1`.
Strong collection `f703f509fb32535ae1792c2cf0df89cb539808fbc9582da62636fb2847bd641e`.
Registry `5cb4122996f7b66456962b007a5e881311694b5d401e2937e5252dfca26a218c`.
[Measurement data](g01-spark-q2-128k-unified-c1-c2-c4-2026-12-12.json).
Run `python3 replay.py | cmp - offline-review.json` and
`python3 measurement-data.py | cmp - measurement-data.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-unified-q2-128k-20261212-r1/`.
Native JSON, CSV, SVG and PNG reports are under `exports/` in that scope.

### Spark reference inference restored

The owner explicitly authorized restoration on the reference Spark.
The last R23 release remains intact. Its transient unit disappeared
across boots and the original service plan binds the earlier boot.
The persistent systemd unit `synapse-lie-qwen156.service` runs as
`paperboy` and starts the original R23 supervisor with an independent
plan whose only field change is the current boot ID. The 15 release
artifacts, original model metadata, GPU lock identity and bind
addresses are checked. The supervisor holds that same lock throughout
its live service. The API binds the existing LAN address and the
management API remains on loopback. Existing model, service assets,
and firewall configuration require no changes.

The first readiness probe runs out of time while the model is still
loading. The second probe observes `READY`. A separate LAN client
finds `qwen3.8-flash-next-lie` and completes `6 × 7` with the exact
visible answer `42`, finish `stop`, 64 prompt tokens and 47 completion
tokens. The API call takes 2.029 s. The smoke verifies serving only.
Actuator says `UP` and the unit is then enabled at boot. The repaired
service is live on R23, separate from G01 candidate benchmarking.
The boot-start setting has been verified without another reboot.
Original plan `f625e701f56b0e2c947c2dfd7ea46890e94e31d3d2f8ecff27833214d2bddaa2`.
Fresh plan `e5c6952065fb25ac69d47ca89c053fb51763f0943fe61c3ccb414787ffde4d52`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark156-inference-restore-20261212-r1/`.

### TensorFold aggregate decode and current Spark C8

The published single-Spark TensorFold recipe's default export is NVIDIA
QAD FP4 with FP8 KV and MTP. Its v1.2.7 recipe reports 230.1 prose and
206.8 code tok/s at five streams in the `bench_streams.py` comparison.
The separately retained v1.1.4 sparkDash test reports 156.1 and 217.6 at
five streams. The two tables use different prompts and decode counting.
Treat them as separate performance references. The recipe documents
batched draft heads, shared target rounds, pending recurrent rows,
side-stream shared experts, and an exact two-stage verify head. The
verify-head patch's 5.38 → 1.97 ms is its operator timing in that recipe.
[Public settings, counters and patch list](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold#performance).

In the recipe's own v1.1.4 → v1.2.7 benchmark the reported change is
167.9 → 230.1 tok/s for prose and 141.3 → 206.8 tok/s for code at C5.
The recipe keeps the NVIDIA QAD export and the repeated short prompts
within this A/B. The helper adds the server's individual decode rates.
The older sparkDash table adds rates from each stream's first to its
last visible token. Neither rate uses a single cohort wall clock.
The same model family also has an INT4-AutoRound C8 reference at 200.9
tok/s (prose). That export routes five experts per token. The QAD
export and the LIE original Antirez checkpoints route ten. Record the
export, draft mode and denominator with each figure.
[Current recipe and verify-head patch](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold#what-the-patches-are) ·
[Rate aggregation](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/main/tools/bench_streams.py) ·
[Historical INT4 C8](https://mia-ai.net/models/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold#performance).

The retained same-export native-versus-TensorFold AR comparison uses
MLX affine4/group32, C1, KV8, no drafts, the same physical IDs and its
own 2,048 generated-token timer. At 65,536 tokens it measures 28.31
versus 31.59 TG with exact IDs. That is a historical C1 pair. The current
original Antirez Q2/Q4 results use a separate weight format and shared
C17 benchmark. An exact cross-runtime cohort comparison requires the
same weight export, tokenized inputs, AR mode, cache precision and timer.
[Historical matched control](https://github.com/synapse-linux/synapse-lie/blob/ab06d7d4ccbed0275fcb1b16a78771b994af083c/docs/PROGRESS.md#matched-nativeoriginal-ar-at-64k--2026-10-08).

A December 12 read-only `.158` inventory confirms the same Vontra
MLX snapshot still resolves all 22 shards and has its config and index.
The old TensorFold source capsule, original C-entry evidence and the
R20 64K pair directory exist. This preflight reads file metadata.
Before a new cohort run verify the executable, module, model and
input identities and both engines' timer boundaries. The archived
entry accepts width as an input, but R20 qualifies only one slot.
Start with a common C1/C5 matrix using the exact same export,
greedy AR, physical PP2048/chunk2048 and fixed output length.
A new reference pairs with the archived TensorFold version, so the
public QAD-FP4/MTP headline remains a separate workload.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-mlx-reference-inventory-20261212-r1/`.

Each original-model column below pools the two unprofiled `ca0b4c1a1`
PP2048/chunk2048/TG32 results. Service time divides completed executor
calls and includes device and provider costs on those calls. C8 has 78
calls across the two repetitions, with 512 committed rows. The timing
separation does not attribute GPU operator costs.

| Original model | C1 ms/call | C8 ms/call | C8 rows/call | C1 service tok/s | C8 service tok/s | C8/C1 service |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 37.30 | 96.54 | 6.564 | 26.81 | 67.99 | 2.536× |
| Q4 | 41.30 | 106.76 | 6.564 | 24.21 | 61.48 | 2.539× |

[Unprofiled samples](g01-spark-fixed2048-decode-service-2026-12-12.json).

#### Matched MLX fixed-2K launch and early-stop control

The retained native C/CUDA executable from source `328d2fe3` still
matches its archived SHA256. The original Python entry, adapter, source
manifest and pinned v0.6.1 image are present on .158. The frozen plan
matches the same Vontra MLX snapshot by metadata for all 22 shards and
checks the original engine tree. Both engines use a single offline,
owned container and private compiler cache. The Python adapter records
the start offset of each request against the existing trial clock.
All numerical code and per-token timestamp calls are retained.

The first 2,048 IDs of the historical 8,192-ID input end inside the
user's filler text and omit the actual tutorial instruction and assistant
boundary. All four C1/C5 arms and both masked admission plans exit zero,
with one emitted token per request. All 48 streams produce only
`248046` (`<|im_end|>`), and the fixed-length reviewer exits one.
There is no decode interval. An independent audit replays the output
and verifies the two empty retirement scans, scope container removal
and original model metadata. This is a preserved prompt failure.

Plan `f0ee3f80ad9ed2538610ba8ecec0d9b30b18309ef9bab0729d969e3487d0ea67`.
Registry `fea5589749cc46e0f844ea7db00d9bc1a86476696a93842730d7d13d75f8c795`.
Run `python3 eos-audit.py | cmp - early-eos-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-mlx-matched-cohorts-20261212-r1/`.

#### Matched MLX fixed-2K C1 and C5

R2 takes the first and last 1,024 IDs of the historical 8,192-ID
prompt to preserve system text, the tutorial instruction and assistant
boundary. On .158, the retained LIE `328d2fe3` native executable and
TensorFold v0.6.1 use the same historical Vontra MLX affine4/group32
snapshot, 2,048 physical IDs, chunk2048, greedy AR, TG128, 4,096 context
positions, five slots and INT8 KV. Prompt reuse is zero. Each cell has
three measured repetitions after one warm-up. All 48 streams match
all 128 IDs, including the 12 warm-up streams.

| Width and metric | LIE native median (min–max) | TensorFold v0.6.1 median (min–max) |
| --- | ---: | ---: |
| C1 decode (tok/s) | 31.96 (31.84–32.09) | 35.22 (35.21–35.33) |
| C5 decode while all five are generating (tok/s) | 91.75 (91.65–92.32) | 94.25 (94.00–94.28) |
| C5 summed per-stream first-to-last rates (tok/s) | 77.17 (77.08–77.60) | 72.94 (72.77–72.98) |
| C5 decode, first to last token of the cohort (tok/s) | 63.09 (63.04–63.38) | 55.35 (55.04–55.47) |
| C5 complete requests (tok/s) | 58.81 (58.75–59.05) | 50.37 (50.08–50.50) |
| C5 median per-request TTFT (s) | 2.429 (2.423–2.431) | 3.609 (3.584–3.643) |

The common trial clock counts 127 post-first tokens per request from
the earliest first token to the latest last token. The overlap rate
counts only post-first tokens between the latest first token and the
earliest last token. At C5, this covers 6.66 s and 611 tokens for LIE,
and 6.52 s and 614 tokens for TensorFold, using medians. TensorFold
leads by 10.2% at C1 and by 2.7% in the C5 overlap. The C5 first-token
spread is 3.24 s on LIE and 4.77 s on TensorFold. LIE leads by 14.0%
from first to last token and 16.8% over the complete cohort. TTFT and
complete-request rates include host and scheduling costs. The result
covers historical MLX AR at C1/C5. The current Antirez Q2/Q4 C8 and
current TensorFold QAD FP4/MTP cases still require their own matched
receipts.

The added sum row replays the original per-stream token timestamps
with the sparkDash formula on both engines. It uses their archived
client-side timestamps. The public v1.2.7 helper consumes server-side
decode statistics. In the archived matched test changing the interval
changes which runtime leads. Retain all three rates and end-to-end
throughput in cross-engine comparisons.

All six child commands and review exit zero. The independent audit
rehashes 44 collected files, including the 40-file stage seal, checks
unchanged model metadata and confirms two empty retirement scans.
Plan `0792dd628a7ba8fecb94d8ff03ede50adc488481d7dfd1ac5efc5735da80e112`.
Strong collection `ef0fc394337707845b619abf9e14c92d230f377af936539149f9321c3daa645d`.
Registry `3316064d3cc7bb70518823d92b4216b9b42d2324f9d332f93b4686a187857150`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-mlx-matched-cohorts-20261212-r2/`.
From that same directory the summed rates can be reproduced after the
replay with:

```bash
python3 - <<'PY'
import json
from statistics import median

with open('post-release.json') as receipt:
    files = json.load(receipt)['files']
for engine in ('native', 'original'):
    records = [json.loads(line) for line in files[f'{engine}-c5.jsonl'].splitlines()]
    if engine == 'native':
        requests = [row for row in records if row['event'] == 'request']
        cohorts = [requests[i:i+5] for i in range(5, 20, 5)]
    else:
        cohorts = [row['requests'] for row in records if row['event'] == 'trial'][1:]
    assert len(cohorts) == 3 and all(len(cohort) == 5 for cohort in cohorts)
    samples = []
    for cohort in cohorts:
        stamps = [row['token_ns'] for row in cohort]
        assert all(len(times) == 128 and times[-1] > times[0] for times in stamps)
        samples.append(sum(127e9 / (times[-1] - times[0]) for times in stamps))
    print(engine, median(samples), min(samples), max(samples))
PY
```

#### Spark CUDA profile of full decode rounds

The released Nsight scope uses the same normal `ca0b4c1a1` binary,
original weights, physical PP2048, chunk2048, TG32 and native AR. The
embedding width identifies each forward and 48 router-logit packs verify
its layer coverage. The first sampled token per request comes from
prefill. C1 has 31 width-one forwards. C8 has 24 width-eight forwards
and two forwards at each width from one to seven. All 576 output IDs
match the unprofiled witnesses. Every request uses the same physical
prompt. Route overlap still needs measurement, and diverse prompts
remain a separate test case.

| Model and width | GPU forward span p50 (ms) | GPU forward span mean (ms) | Kernel and transfer interval union (ms/forward) | MoE gate/up and down (ms/forward) |
| --- | ---: | ---: | ---: | ---: |
| Q2 C1 | 39.57 | 40.05 | 34.84 | 7.89 |
| Q2 width 8 | 108.96 | 109.07 | 99.50 | 45.38 |
| Q4 C1 | 43.02 | 43.31 | 39.01 | 9.09 |
| Q4 width 8 | 120.92 | 121.15 | 111.29 | 54.71 |

Gate/up and down explain 37.49 of the 69.02 additional span ms on Q2
and 45.62 of 77.83 on Q4, about 54% and 59% respectively. Divide the
full-width kernel totals at the operator boundary. Q2 spends 24.74 ms
on gate/up and 20.64 ms on down, including the fused shared Q8 slot.
Q4 spends 36.50 ms on routed gate/up and 18.21 ms on routed down.
The largest single opportunity in this Q4 trace is gate/up. The selected cohort kernel
decodes the 144-byte Q4_K blocks via byte loads for each token and
expert. The aligned header and code transport already used in grouped
prefill is an independent decode candidate. Screen it with original
formats, unchanged lane reductions, and representative fixed and
mixed route IDs before committing to expert grouping. The next common groups
are the scalar dense projection (9.79/9.84 ms at width eight) and the
GDN tree (6.86/6.94 ms). The interval union includes CUDA transfers
within each forward. At width eight the kernel sum equals the union
of kernel intervals in the trace. Neither the per-kernel durations
nor the instrumented spans replace the unprofiled throughput figures.

The exact Q2 witness is `lie_ds4_spark::moe_mv` with 48 gate/up and
48 down calls per forward. The C17 path can build an expert route plan,
but the selected CUDA narrow leaf reads the route ID by
`(token, slot)`. In `kernels/cuda/qwen4exp_q2_experts.cu` the leaf
takes only the plan's status counts, so the member groups cannot share
weight decode inside this kernel. On Q4 the trace shows the specialized
width-one kernel replaced by the direct Q4_K/MXFP4 gate/up and down
variants at width eight. The existing Q4 grouped operator is admitted
only for full-chunk prefill by the C17 plan. Both C1 captures record
58 CUDA Runtime graph-launch events over the whole scope. Neither C8
capture records a graph-launch event. These counts establish a dispatch
difference. The profile does not price the independent effect of graph
replay, effective memory bandwidth or how many routed experts overlap.

One Nsight sample per cell cannot establish a production timing gain
or a matched TensorFold C8 ratio.

Plan `004521099193fce55a99c7fba288b5ff5ecb4219d3cf48e8b571f21d61cb9997`.
Strong collection `1449dbc2790216024bd8cadd9bc4295e177ad89bf99df94ee5acba6cdfa72613`.
Registry `276e1d8c0bed30c0d71448cedef3cd6c44bb11899b77441df377a107f66a8bcc`.
All 28 sealed artifacts, eight local binary trace hashes and two empty
release scans verify. Run `python3 replay.py | cmp - offline-review.json`
in `worktrees/g01-spark-serving/evidence/g01-spark-decode-cohort-trace2k-20261212-r1/`.

#### Spark original Q4 live route overlap

Replaying the retained `631c8496c` CUDA trace after automatic F16 HC
selection still gives 48 Q4 gate/up and 48 down launches per full
decode round. The 24 width-eight rounds average 123.015 ms of device
span and 105.180 ms in the kernel interval union. Gate/up takes
36.619 ms per round (29.77% of the span) and down 18.106 ms (14.72%).
F16 HC takes 2.608 ms. The decoded operator and prefill's grouped
transport use separate leaves.

A same-object diagnostic relinks the normal bench and copies the expert
IDs immediately before direct gate/up. It uses two original Q4 C8 AR
cohorts at physical PP2048, chunk2048, TG32 and cache off. One set
uses the retained common prompt and the other the eight retained mixed
prompts. The GPU fence makes their elapsed times diagnostic. The two
sets match all 512 output IDs against the earlier receipts. Both reach
24 width-eight forwards with 1,152 layer observations and two forwards
at each narrower width from two to seven. Every recorded gate and up
base is 16-byte aligned, with activation stride 2,560.

| Width-eight route measure | Common prompt | Mixed prompts |
| --- | ---: | ---: |
| Median distinct routed experts per layer (of 80 picks) | 40 | 70 |
| Routed picks in groups of at least four | 33.55% | 1.44% |
| Logical unique gate/up payload per round, median (GB) | 3.716 | 6.163 |
| Gate/up payload counting every routed pick (GB) | 7.078 | 7.078 |

The model has ten routed picks per row. Both tensors use 640 rows of ten
144-byte Q4_K blocks per expert, with 48 layers. The distinct-pick
accounting gives a lower logical footprint for perfect weight reuse.
The per-pick accounting prices repeated requests before cache reuse.
Neither measures physical DRAM bytes. The fixed trace gives about
193 GB/s in per-pick bytes divided by gate/up duration. Actual achieved
bandwidth and a bandwidth ceiling remain unmeasured for this leaf.
Picks sharing a group of four are common in the repeated-prompt case and
rare in the mixed case. A transport-only probe therefore evaluates both
cases and leaves routing, FP32 reductions and BF16 output untouched.

Both masked commands and both original-model captures exit zero. The
33-file stage seal, 33 independently collected files and two retirement
scans verify. Plan `8e3c906d3446452f5013718751c40e528a42e6f21906cf872d59095ff4591d5d`.
Strong collection `7f7112de38e3680a37523592b77e6bd4c2a60860046a3f601f54c1c0a809b595`.
Registry `019264978ab9eec7b8dad77bd87520f6ac608584e2f2e2912c3f68466e0f895c`.
The inputs and all route IDs are in
`worktrees/g01-spark-serving/evidence/g01-spark-live-q4-routes-20261212-r1/`.

#### Spark direct Q4_K aligned transport on observed decode routes

The private probe uses the captured layer routes with deterministic
synthetic original-format Q4_K blocks and BF16 input. Both leaves use
the same grid, lanes, reduction, FP32 arithmetic and SwiGLU BF16 store.
Only the candidate reads the 16-byte header and four code bytes using
the aligned transport already present in grouped prefill. The retained
production and fixture-control `sm_121` SASS instruction sequences
match exactly. The candidate uses 400 instructions versus 432, with
30 FFMA instructions in each and two 128-bit global loads added.
The compiler reports 40 → 39 registers and zero spills in both.

| Workload geometry | Distinct experts per layer | Control median (ms) | Aligned median (ms) | Median paired latency gain | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common C2 p50 | 17 | 0.1691 | 0.1478 | 12.48% | 8/8 |
| Common C4 p50 | 27 | 0.3758 | 0.3436 | 8.49% | 8/8 |
| Common C8 p10 | 31 | 0.6281 | 0.5444 | 13.30% | 8/8 |
| Common C8 p50 | 40 | 0.7784 | 0.7228 | 6.95% | 8/8 |
| Common C8 p90 | 53 | 0.8035 | 0.7471 | 6.95% | 8/8 |
| Mixed C2 p50 | 20 | 0.2452 | 0.2296 | 6.24% | 6/8 |
| Mixed C4 p50 | 34 | 0.4285 | 0.4047 | 5.53% | 8/8 |
| Mixed C8 p10 | 64 | 0.8434 | 0.7948 | 5.65% | 8/8 |
| Mixed C8 p50 | 70 | 0.8884 | 0.8440 | 4.88% | 8/8 |
| Mixed C8 p90 | 75 | 0.9350 | 0.9032 | 3.19% | 7/8 |

Each cell has two excluded warm-up pairs and eight alternating measured
pairs. All 422,400 BF16 words agree, including shared-slot zeros. The
oracle rejects one bit change in every cell. All ten cells satisfy the
screen of at least six positive pairs and a paired median gain of 1%.
These are warm, isolated gate/up timings using the captured routing.
The full-original-model test needs a same-binary control and candidate,
the existing C1 and prefill paths as guards, and a separate trace proving
that the new leaf reaches the supported direct C8 route. The current
production selection stays in place until that test.

R1 fails the masked build because the CUDA options file is relative to
the build directory. R2 compiles but the SASS selector also matches the
C1 name. R3 fixes the mangled-name boundary and completes all ten cells.
Both failed scopes independently retire before the subsequent attempt.
The R3 review binds all 75 sealed artifacts, 48 collected text files
and 20 locally replayed binary witnesses. Two independent scans confirm
retirement. Plan `2df85fc7703f5b5918ef017fc39a9f45033822dedea86769e5decfe2522f0ace`.
Strong collection `6692ee325e846fd05ea61773152007ccd446ca78dd9f36982ab3fda3e9d22e60`.
Registry `dae48dc48c80219d1c4b0da853768d8240c3ccceecf6912c66727245afa4128b`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-cohort-gate-words-20261212-r3/`.

#### Spark original Q4 C8 with aligned direct gate/up loads

One private relink of the normal `631c8496c` Spark build compares
aligned direct gate/up with the original same-binary leaf. The original
bench relink is byte-identical to the retained baseline. The candidate
object repeats the 400-instruction `sm_121` sequence from the passed
synthetic screen. The arms use original Q4, fixed physical PP2048,
chunk2048, C1 or C8 AR, TG32, 4,096 positions and cache off. Two marked
warm-ups, three ABBA groups and two mixed C8 traces complete. All 3,200
emitted IDs, finishes and measured-group decode row counts match.

| Workload | Median decode service (tok/s) | Change in opposing pairs | Median PP change | Median end-to-end change |
| --- | ---: | ---: | ---: | ---: |
| C8 common prompt | 64.17 → 66.21 | +3.40%, +2.96% | −0.09% | +0.25% |
| C8 mixed prompts | 59.67 → 60.74 | +1.15%, +2.46% | +0.00% | +0.21% |
| C1 control | 25.71 → 25.56 | −0.47%, −0.70% | +0.07% | −0.11% |

The middle of the mixed C8 trace reaches 24 full-width rounds per arm.
Each has 48 gate/up and 96 F16 HC launches. The selected gate/up time
falls from 44.767 to 42.121 ms per round. Full device span falls from
125.848 to 123.385 ms. The gate/up saves 2.646 ms and the rest of the
span adds 0.182 ms. The traces verify that the aligned leaf appears
only inside two-to-eight-row decode forwards. Separate unprofiled
samples establish the throughput result. Both C8 medians clear the 0.75%
gate, both pairs improve and the C1 and prefill controls stay within
their 2% limits.

All 112 stage hashes, 107 independent text files, four raw traces
and two empty retirement scans verify. One live inspection times out.
The second inspection observes the same supervisor and completed phases.
Plan `4f56a09efadc3d6af905848a2e86d48bf466b8001dfc7f4dc6b4841883aa924b`.
Strong collection `edb29321a4bf6a8eff6152e8a2793bb3f72ee0f68b64a51f88873b1b2923aaaf`.
Registry `37c735e028c504df1f4d3ce504f4f16e63c4b1e6e3cc47dd0700291c7565f29d`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-cohort-words-model2k-20261212-r1/`.

`b4dddc394` selects aligned words automatically for direct Q4 decode
with two through eight rows and both encoded bases aligned to 16 bytes.
The original byte transport remains the fallback. The focused C17
fixture covers both width bounds, out-of-range widths, prefill, either
misaligned base and diagnostic opt-out. It passes three times in normal
and ASan/UBSan/LeakSanitizer builds. See
`worktrees/g01-spark-serving/evidence/g01-spark-q4-cohort-words-auto-host-20261212-r1/`.
The unified branch imports the change at `715e22041`.

The normal unified `715e22041` build then compiles bench and server
with the GPU masked and checks their separate build receipts. One C1
and two C8 original Q4 AR runs at PP2048, chunk2048 and TG32 preserve
all 544 expected IDs. With the opt-out unset, the C8 trace reaches
1,152 `gate_up_aligned_words` launches across 24 full-width decode
forwards. The explicit opt-out selects all 1,152 original `gate_up`
launches in the same geometry. F16 HC remains at 96 launches per round
in both traces. Gate/up takes 36.368 → 33.281 ms per round and the
device span takes 114.966 → 111.823 ms. These two profiled runs establish
the selected normal path. Use the separate ABBA above for throughput.
The server receipt covers compilation and identity.

A read-only replay of those same 24 full-width forwards in the default
trace prices `gate_up_aligned_words` at 33.281 ms and routed `down` at
18.211 ms per round (48 launches each). The Q8 vocabulary projection
at grid `[3880, 1, 1]` takes 2.952 ms (one launch per round). At this
AR geometry, routed gate/up and down occupy 46.0% of the 111.823 ms
device span. Keep routing and weight transport the primary targets for
this AR workload. The TensorFold verify-head change applies to a
different workload. Its contribution on LIE requires the target head,
draft head, verifier and accepted rows timed within the same MTP round.
Run `python3 review-ar-costs.py | cmp - ar-costs.json` in the same unified
Spark evidence scope below.

All 30 sealed hashes, both executable hashes, four raw trace hashes,
local replay and independent release pass. Plan
`67826c9d7a93e859b625e574d696ec14bd927024bf26134a99b805f3271909b7`.
Strong collection `fa0fb1a0198b2ed3ee80a2a79d3e201efbfd1fec01666271ef8f46fc04e02469`.
Registry `50d884d5e6065e1e46a4dca3d74611d4d0c4bd4dedbfdd07e9551401ca25a039`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-unified-qualification/evidence/g01-unified-spark-q4-default-20261212-r1/`.

#### Spark Q2 grouped decode at fixed routing

The `.158` CUDA fixture compares the selected per-token DS4 expert
leaf and the existing grouped Spark leaf with identical synthetic
packed IQ2_XXS gate/up and Q2_K down weights, BF16 activations, shared
Q8 and route IDs. There are ten routed experts per row and 512 available
experts. Concentrated routes reuse the same ten experts across rows.
Dispersed routes use disjoint sets of ten. Both leaves run against the
same independent decoded-weight oracle, followed by CUDA event timing
in per-token/grouped/grouped/per-token order. Each arm warms up for
eight calls and times 64. Timing excludes initial route-plan creation,
packing and the oracle. The second fixture poisons the output before
every oracle call to cover unwritten cells and reverses the matrix order.

| Rows | Distinct routed experts | Down per-token → grouped (ms/call) | Gate/up per-token → grouped (ms/call) |
| ---: | ---: | ---: | ---: |
| 2 | 10 | 0.0757 → 0.0881 | 0.1140 → 0.3478 |
| 2 | 20 | 0.0787 → 0.1336 | 0.1191 → 0.7936 |
| 4 | 10 | 0.1482 → 0.0903 | 0.2226 → 0.3466 |
| 4 | 40 | 0.1588 → 0.3435 | 0.2634 → 1.4623 |
| 8 | 10 | 0.2896 → 0.0882 | Grouped result fails the oracle |
| 8 | 80 | 0.5083 → 0.8278 | 0.5499 → 2.4198 |

These are medians of the two measurements per arm in the second
fixture. The first run agrees on the direction of every pair. In
the second run, down with concentrated routes saves 38.68–39.45% at
four rows and 69.31–69.78% at eight. The same down leaf costs
62.69–62.99% more at eight dispersed rows. Down passes its oracle in
all six cases. In the eight-row concentrated case, 81,683 of 225,280
down elements differ in bits within its tolerance. The gate/up candidate
fails at zero-based row 7, route 2, output 152. It returns 0.00161743164
against 0.00170898438 with tolerance 0.0000367028809. The original
fixture finds the same failing value. All valid gate/up timing pairs
also regress.

Keep the current production dispatch. To evaluate a down-only policy,
first capture the actual per-layer expert member counts at widths 4
and 8 on the known 2K Q2 workload and a distinct-prompt cohort. Reuse
the route plan's existing item lengths and separate the diagnostic
from throughput. Use representative route patterns in another paired
operator test before changing dispatch. The Q4 and MTP paths remain
separate comparisons. The fixture establishes an operator crossover
and a gate/up correctness failure. No model forwards ran.
[Routing-byte methodology](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/price-moe-floor-from-timed-routing-bytes.md).

Both masked builds and legacy CUDA oracles exit 0. Both matrix exits
are 1 because of the gate/up result. Each independent post-release
check rehashes 29 sealed artifacts and sees two empty GPU and owned
process scans. The second build is `f7bfa0452`, binary SHA256
`5c0504d3a142cbcd06332c5686cb5481b22e410e3232c42ebda98df53f60cec9`.
The scopes are under `worktrees/g01-spark-serving/evidence/`.

| Scope | Frozen plan | Strong collection | Registry after release |
| --- | --- | --- | --- |
| `g01-spark-decode-grouped-fixture-20261212-r1` | `e3fbdb191f89550a2f1c1500fce59c1e11e623a4a407da29ee1f543d3c1c19ea` | `3cc5e6cfa6a28c7561b68a0886e14bb924e943d67df0fc3d85f3b8ec9d73cccf` | `0ed39ac1c4ebc7a0ea222eb5b41f92131a2fbb9255a670ca0503a1f76e7cb0e3` |
| `g01-spark-decode-grouped-fixture-20261212-r2` | `f9bf6754c05bd7153163385db5ad8720cb6dfab1ff1d98f50f6e4a16ae7e8114` | `68ee625f7bbd56183936ae68388ad1ff16e32c312f43ae391bbb27e17c7a86eb` | `53c6fb70fe042d7580786a077ae45d50e717c171e3eff70d7ffeddc2f3915743` |

Replay locally with `python3 replay.py | cmp - offline-review.json` in
each scope. A fresh GPU run uses
`test-qwen4exp-ds4-moe-decode --cohort-timing 8 concentrated` for the
discriminating case. The first source archive also carried the tracked
documentation and evidence. The repeat uses a 51 MiB build-only
archive from the committed tree.

#### Spark original Q2 live route overlap

The private C17 CUDA witness records the route planner's picks, item
sizes and members after the GPU writes them. The diagnostic relink first
reproduces the retained `ca0b4c1a1` binary byte for byte, then replaces
only the benchmark client object and adds the two witness wrappers.
Each arm uses 2,048 physical IDs per user, chunk2048, TG32, native AR
and cache off. Fixed arms use the archived counting prompt. Mixed C4
uses the four archived SP16 task inputs. Mixed C8 adds four different
2,048-token spans from the archived Q2 corpus. Inputs and their provenance
are frozen before staging.

| Prompts | Users | Full-width forwards | Distinct experts per layer (min / median / max) | Duplicate routed weight visits in an ideal grouping | Routed pairs in groups of at least four |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 4 | 28 | 13 / 25 / 40 | 36.05% | 13.40% |
| Fixed | 8 | 24 | 21 / 40 / 73 | 49.18% | 34.73% |
| Mixed | 4 | 28 | 27 / 38 / 40 | 5.78% | 0.05% |
| Mixed | 8 | 24 | 54 / 70 / 79 | 13.31% | 0.90% |

The shared Q8 slot is excluded from duplicate counts. One visit to an
original routed expert represents 844,800 encoded gate/up bytes and
645,120 encoded down bytes. At full width eight, charging each route
independently gives 5.721 GB per forward. Charging each distinct expert
once per layer gives a median of 2.919 GB for fixed prompts and 4.945 GB
for mixed prompts. These logical counts describe reuse opportunity.
Physical cache traffic, transfers and DRAM bandwidth require separate
measurements. Run `python3 estimate-route-weight-visits.py | cmp - logical-weight-visits.json`
in the R2 scope below.
An independent replay rebuilds every one of the 6,528 recorded item
lists and full layer sequences from raw picks. The six cohorts complete
1,152 output tokens. All 768 captured output IDs match the archived
fixed witness or the corresponding mixed control. Elapsed times from
the instrumented executable are excluded from throughput results.

The first masked link exits on a C17 enum declaration error. In R2 both
masked commands and all six model commands exit zero. The frozen review
exits one after looking for `engine` in the core benchmark identity,
whose provider field is `provider`. The corrected read-only replay exits
zero and independently checks the masked `engine` field. A separate
post-release audit rehashes 48 retrieved files and seven additional
binary or generated artifacts under the original lock, with two empty
ownership scans. The original command exits and failed review are
preserved.

R2 plan `e425eea951ae5dc22ad11c5f4a49ed86a83c7b436a20a32ea572f88d5c4602d7`.
Registry after R2 release
`28a3ffc93859b96bc5a6d7fe779236c5c9a2de12562e3cac0fc9bbeb4172bada`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-live-q2-routes-20261212-r2/`.
Run `python3 recover-review.py | cmp - offline-review.json` and
`python3 exemplars.py | cmp - route-exemplars.json`. The latter freezes
twelve real route matrices at p10/p50/p90 of distinct expert count.

#### Spark Q2 down replay using observed routes

The numeric fixture replays all twelve matrices with the same synthetic
packed Q2_K and shared Q8 weights and BF16 activations in both arms.
Only the route IDs come from live inference. The read-only masked
relink reproduces the previous fixture binary before replacing its
client object. The new fixture rejects four malformed inputs before any
CUDA call. The original C1 oracle and all twelve matrix oracles pass.
Times are medians of two CUDA event samples per arm, in ABBA order.

| Prompts | Users | Percentile of expert count | Experts | Per-token → grouped (ms/call) |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 4 | 10 | 20 | 0.1485 → 0.1394 |
| Fixed | 4 | 50 | 25 | 0.1457 → 0.1817 |
| Fixed | 4 | 90 | 32 | 0.1486 → 0.2695 |
| Fixed | 8 | 10 | 30 | 0.3140 → 0.2377 |
| Fixed | 8 | 50 | 40 | 0.3545 → 0.3690 |
| Fixed | 8 | 90 | 52 | 0.3869 → 0.5242 |
| Mixed | 4 | 10 | 35 | 0.1514 → 0.2733 |
| Mixed | 4 | 50 | 38 | 0.1642 → 0.3523 |
| Mixed | 4 | 90 | 40 | 0.1723 → 0.3613 |
| Mixed | 8 | 10 | 64 | 0.4479 → 0.6512 |
| Mixed | 8 | 50 | 70 | 0.4666 → 0.6784 |
| Mixed | 8 | 90 | 74 | 0.4721 → 0.7488 |

At eight rows and 30 experts, down saves 24.00–24.62% in the two pairs.
This concentration occurs at 143 of 1,152 full-width fixed layer
observations and at zero mixed observations. The fixed C4 sample at
20 experts gives variable paired savings of 0.81–11.16%. Every other
sample loses. The six mixed samples are 40.35–114.95% slower over their
individual pairs. Grouped outputs can differ in bits within the
independent tolerance. Keep the existing per-token dispatch. Any
future conditional dispatch requires a stable profitability boundary,
bounded selection cost, original-weight output and quality checks, and
a fixed-2K throughput comparison with real mixed inputs.

The first masked link succeeded. Its runner stopped on a build receipt
field mismatch before CUDA. The second scope fixes that read, verifies
all work, seals 70 artifacts and passes two independent release scans.
Source `c55a66e45` and plan
`598b77bcf0dd5140a8349a24c44d786f1c1e20714dc6c9f1bd0dbbb8b38c35bc`.
Strong collection `f28cbda86736ff353c844831b95266bbbd69dc08db7b8c834fd6087227c7bf7e`.
Registry `3c87321758a7b40faa15c3ba60395d9f1c15a76ab89c65c42f4763fec9badcf7`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-q2-observed-down-20261212-r2/`.
This is operator evidence with synthetic operands and actual expert IDs.

#### Spark common narrow F16 decode cost

The previously hash-verified Nsight SQLite traces also show 96 F16
`scalar_mm` launches per full C8 forward. They take 8.610 ms on Q2
and 8.653 ms on Q4 with a two-block `[1, 2, 1]` grid and 128 threads
per block. The C17 HC injection binds F16 K10240/N4 operands into this
path. The baseline uses the existing N4 split path at one row. The
cohort diagnostic below distributes work at widths two through eight
with the same FP32 accumulation and shuffle order.

The separate 48 F32 scalar launches have the same grid and take
1.175/1.183 ms per forward. The F16 and F32 totals are device profile
durations. Run `python3 analyze-narrow.py | cmp - narrow-decode-geometry.json`
in `worktrees/g01-spark-serving/evidence/g01-spark-decode-cohort-trace2k-20261212-r1/`.

#### Spark exact F16 HC projection in decode cohorts

The opt-in `c690671ba` selector applies to original F16 K10240/N4
with FP32 output in decode at widths two through eight on Spark.
One warp per input row and output column preserves the original
dequantized operands, lane order, FP32 FMA and shuffle reduction. The
legacy CUDA oracle passes. All seven cohort fixture outputs match the
scalar control bit for bit, including padded odd-width strides. At
width eight, the two 512-call CUDA-event pairs save 75.37% and 75.48%
in this synthetic operator timing.

The same bench binary uses original Antirez Q2/Q4, the archived 2,048
physical IDs, chunk2048, capacity4096, native AR, TG32 and cache off.
The C8 cells use ABBA with two samples per arm. C4 has one observation
per arm. Decode service uses completed executor calls. End-to-end
includes all cold prompts. The diagnostics use one repeated prompt.

| Model | Cohort | Aggregate decode service OFF → ON, tok/s | Decode gain | Prefill change | End-to-end gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | C4 | 51.59 → 55.94 | +8.41% | −0.59% | +2.91% |
| Q2 | C8 | 68.50 → 72.65 | +6.05% | +0.38% | +2.37% |
| Q4 | C4 | 46.77 → 50.00 | +6.89% | −0.13% | +0.80% |
| Q4 | C8 | 61.30 → 64.92 | +5.91% | +0.32% | +0.91% |

Both C8 ON samples for each model exceed both OFF samples. All 2,560
unprofiled output IDs agree with the archived controls, and all 512
profiled IDs agree. In separate Nsight traces the new geometry is
`[4, 8, 1]` with 32 threads, 96 calls per full-width forward, and zero
F16 generic scalar calls over the 24 full-width forwards per model.
Compared to the archived device traces, the F16 operator total changes
8.610 → 2.568 ms per Q2 forward and 8.653 → 2.649 ms per Q4 forward.
The timing table uses the unprofiled same-build controls. The prefill
and C1 dispatch rules exclude the experiment.

The C8 speedup reduces the dense-projection cost. Routed gate/up and
down are still the largest cost groups in the retained control profiles.
The mixed-prompt comparison below tests the same leaf and its controls.

R1 stopped before CUDA because the full-build configuration enabled
the core-only fixture option. R2 compiles the full bench and the
fixture in separate masked builds. All model commands, 76 sealed
stage hashes, four local trace hashes, software replay and both
external release scans pass. No reservation remains.
Plan `8fee923e7940adec381151a6fd8251c2b2cef63073e99458211748062e19e79a`.
Bench `4d447cff54cb32e3b1dbbfa25f3812e144df0f6257414205a1dd12cb649a0ab7`.
Strong collection `9b4b13e3d1972ea42a0955696e6ee03661b308c8651b99a5660e65cfb3fb7d74`.
Registry `4747cbedfedf3e998b8c2c779544149f8c9a92a870f93f41c249ab5bcf05ce73`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-f16-hc-cohort-20261212-r2/`.

#### Spark exact F16 HC with eight different prompts

The masked relink reproduces the sealed `c690671ba` bench byte for
byte before replacing only its client input object. CUDA code is
identical across the two arms. Each model gets four C8 AR observations
in ABBA order, eight different frozen physical inputs of 2,048 IDs,
chunk2048, TG32 and cache off. Each observation reaches 37 joint
decode batches and 254 joint output rows. The benchmark includes
another two rows from single calls.

| Original model | OFF decode service samples, tok/s | ON samples, tok/s | Slowest ON vs fastest OFF | End-to-end median gain |
| --- | ---: | ---: | ---: | ---: |
| Q2 | 51.78, 64.61 | 68.48, 68.61 | +6.00% | +8.64% |
| Q4 | 48.41, 57.25 | 60.07, 60.25 | +4.93% | +1.93% |

All 2,048 output IDs and finish reasons agree across the arms. Q2
also reproduces the archived per-user output IDs. Median prefill
changes +3.25% and +0.33%; these samples vary across the controls and
the experiment selects a decode-only leaf. Both models pass the
frozen selection gate, including every ON sample above every OFF
sample for decode. Retain the OFF spread and use the conservative
endpoint comparison above. The workload provides fixed-length output
parity and mixed-prompt timing. Task quality, longer contexts, MTP,
and matching TensorFold's checkpoint and timer remain separate.

All phases, 51 sealed artifacts, local replay, two external release
scans and original model metadata verify. Plan
`462b61b4211ea29b5d7f706892162ef8b483951232cc45dd5dc97cac7fc1666b`.
Mixed bench `9eb138686b564e6d43175ad679da99c304569d3e3c8a6eaf471ee3faa0a552e7`.
Strong collection `21d5763b0974841bbdaa7a76d2f303f59ab45c4ac5153fa7483913a0189c21ed`.
Registry `0b9390cd32acffe537f1fa429aa8a1fea66e0ada4c8aeec267818b1c67d6fc98`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-f16-hc-mixed-20261212-r1/`.

The automatic selector in `631c8496c` binds this leaf for exact
original F16 K10240/N4 FP32-output cohort decode at two to eight rows
in the Spark build. The separate C1 split8 and prefill paths retain
their existing admission conditions. The focused real C17 dispatcher
fixture passes three repeats each in normal and ASan/UBSan builds.
The initial host command cannot find system CMake. The repeat uses
the previously pinned cached binary. See
`worktrees/g01-spark-serving/evidence/g01-spark-f16-hc-auto-host-20261212-r2/`.

#### Spark normal build selects the exact F16 HC path

The `631c8496c` build configures the Spark release preset with GPUs
masked and compiles both public clients. The runner's R1 metadata check
incorrectly requires the bench-only `synthetic` field in the server
receipt. R2 verifies the hashes, but the stand-alone host cannot run
the server because it lacks the container's `libllhttp.so`. Both scopes
retire before inference. R3 reuses the same binaries, the server
build-info generated by that executable inside the pinned container,
and a fresh masked bench preflight.

The public bench runs four original-model calls with no optimization
override, physical PP2048, chunk2048, TG32, native AR and cache off.
Both C1 and both C8 streams agree with the archived per-model IDs
(576 total). The Nsight SQLite replay shows 96 row/column kernel launches
per full-width decode round and 24 such rounds per model.
The grid for each launch is `[4, 8, 1]` with 32 threads per block
and there are zero generic F16 scalar calls during those rounds.
The selected leaf totals 2.595 ms per Q2 round and 2.608 ms per Q4
round. The C8 times come from device traces. The separate mixed-prompt
ABBA above supplies the unprofiled throughput comparison. The normal
server binary qualifies its masked build and identity here.

The R3 review, 28 sealed stage artifacts, four raw local CUDA trace
hashes, C1 and C8 output replay, original model metadata, and two
external release scans verify. `.158` is released.
R3 plan `4a4d5101c1433862bd688398a21adf45ce27587493ac2788727f1c64fedb2a24`.
Bench `e09be2359d8a7f00dde0e91f8b82764d7701b43f30123155c7f244aa080759d8`.
Server `1aa54def5061224c0fa5355649f21fd6f776b61984123c1775b2bcd28df84f5f`.
Strong collection `cdd0ede4f04492fa05294c2c49f5e9807c2c5e8cb4cca7c5a9b34ac259fc9927`.
Registry `035dc38e1655f00b62884aac5a07715d6e4330883a191965ca1802b888397f11`.
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-f16-hc-auto-20261212-r3/`.
R1 and R2 failure/release receipts remain in their corresponding scopes.

### Spark original Q2 matched C1 and C4 at 256K

One cold observation per width on development build `ca0b4c1a1`,
original Q2 native AR, chunk2048, TG128 and cache off. Each user has
262,015 physical input tokens. Decode service uses completed executor
calls. The end-to-end rate includes each user's full cold prefill.

| Users | Physical prompt per user | PP per user (tok/s) | TG per user (tok/s) | Aggregate decode service (tok/s) | End-to-end TG (tok/s) | TTFT (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 262,015 | 1,876.36 | 25.88 | 25.88 | 0.89 | 139.65 | 58,616 | 128/128 |
| C4 | 262,015 | 1,633.01 | 11.32 | 44.79 | 0.78 | 635.46–643.47 | 76,569 | 512/512 |

C4 reaches four rows. Its 129 batches contain 510 rows and two other
calls generate one row each. The combined decode service handles 512
output tokens in 11.431058429 s. The wall time including all prompts
is 654.69 s. Every output matches this run's C1 and both retained C1
references. Platform reaches 82.0 °C and GPU reaches 74.0 °C under the
legacy frozen 85 °C guard. All 17 sealed hashes and 22 retrieved files,
original model metadata and two empty retirement scans verify. This
closes the C4 geometry check. SP18 has further release gates.
Plan `71ecf0590560bc5e57955b52e0a20ba2ef3ec1f0e4caf63f7bd7671d68a76e89`.
Strong collection `87bf9e63f4105b2eba46bbec50566b7212145729ef0c9da153195e5cd2702108`.
Registry `67d815592291a69c6094aa622c98471e49763a3c680e93eb07aef8c5b029ae75`.
[Measurement data](g01-spark-q2-256k-c1-c4-2026-12-12.json).
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q2-256k-c1-c4-20261212-r1/`.
The native JSON, CSV, SVG and PNG exports and hashes are in
`worktrees/g01-spark-serving/evidence/g01-spark-q2-256k-native-exports-20261212-r1/`.

### Spark original Q4 C4 at 128K thermal stop

The released `c469cfd5f` run attempts one cold original-Q4 AR cohort
with four sequences, 131,072 physical tokens per user, native RoPE,
chunk2048, TG128 and cache off. At the stop the two ACPI readings
`temp1_input` and `temp6_input` reach the 85.0 °C platform guard.
The GPU reads 74.0 °C at that sample and peaks at 76.0 °C across
the scope. The keeper exits 125. No completed cohort timings or output
parity are available. The C4 cell remains open.

Eleven retrieved hashes and two empty owned-process and CUDA scans
verify the release. `python3 replay.py | cmp - offline-review.json`
reproduces the retained negative receipt with replay exit 1 and compare
exit 0. Plan `6a8e9f6b0c41824380f8441c18fa67a3a7de1a819390957c9e8453d4964b5e2b`.
Registry `e3612dc56d340f4a6cc241d4a8ad5007e7742bcf6a1290ca18372176fa9da0ce`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-128k-c4-20261212-r1/`.

The completed original-Q4 C2 runs at 128K and 256K also have native
JSON/CSV/SVG/PNG exports. `export.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-deep-c2-native-exports-20261212-r1/`
records the exact command and hashes. The report leaves aggregate decode
service blank because these sealed receipts predate that counter.

### Spark original Q4 C4 at 128K

The repeat uses the same original Q4 AR weights, `c469cfd5f`, physical
131,072 tokens per user, native RoPE, chunk2048, TG128 and cache off.
The keeper uses 100 °C ACPI with the GPU firmware headroom guard.
The legacy 85 °C stop remains recorded above.

| Users | Physical prompt per user | Median PP per user (tok/s) | Median TG per user (tok/s) | Aggregate end-to-end TG (tok/s) | TTFT range (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4 | 131,072 | 468.78 | 10.57 | 0.45 | 1,105.37–1,119.30 | 92,061 | 512/512 |

The 129 decode batches account for 510 rows and two single calls
complete the 512 outputs. All four streams match the same-build paced
C1 control. The cold cohort takes 1,131.22 s. Platform temperature peaks
at 85.7 °C and GPU temperature peaks at 77.0 °C. The smallest measured
firmware GPU headroom is 11.0 °C. All ten sealed hashes, fifteen
retrieved files and two ownership checks pass. The archived binary
predates the native aggregate decode-service counter. SP18 has
further release gates.
Plan `8797ee095a62ab281fc530f05e6d3b7bd13f3355cf2a678bffc56a63d0bbc356`.
Strong collection `d061778aa2add7e45bd89e82fe780e0189e52c9737750eef1d8baf9f0dbe06b8`.
Registry `69e197204db6761f68055c6aa8259b736f57b423146cedce364776867b565e6f`.
[Measurement data](g01-spark-q4-128k-c4-2026-12-12.json).
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-128k-c4-20261212-r2/`.
Native JSON, CSV, SVG and PNG exports are under
`worktrees/g01-spark-serving/evidence/g01-spark-q4-128k-c4-native-exports-20261212-r2/`.

### Spark original Q4 continuous C1 at 256K

The normal `c469cfd5f` build processes all 262,015 physical tokens in a
single original Q4 AR request, with native RoPE, chunk2048, TG128 and
cache off. Same physical input and binary as the paced C1 output witness
and the retained cold C2 at that depth. The earlier interrupted
continuous test used a different binary and the legacy 85 °C guard.
The current scope verifies the continuous request at the 100 °C ACPI
profile and preserves both historical protocols.

| Users | Physical prompt per user | Median PP per user (tok/s) | Median TG per user (tok/s) | Aggregate end-to-end TG (tok/s) | TTFT (s) | Peak CUDA (MiB) | IDs matching C1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 262,015 | 440.57 | 23.51 | 0.21 | 594.74 | 83,518 | 128/128 |

The 128 physical prefill calls compute the full prompt with no replay.
The request takes 600.18 s, excluding the keeper's initial cooling.
The platform and GPU peaks are 83.9 °C and 75.0 °C. The smallest measured
firmware headroom is 12.0 °C. All ten sealed hashes, fifteen retrieved
files and the lock and ownership checks pass. This is one cold sample.
Plan `c04f181e5ebb05524d2069de21a0e932a2f0c851679d11044326ad6f833b500e`.
Strong collection `b74c670b57ad1828f2222432caea65ee0d2c41d60f0aa40dbf4611a3605901e1`.
Registry `fd8735e693d4e274d0a08cf2747f92d1e88ab13b135612ce144e1395b6c377ae`.
[Measurement data](g01-spark-q4-256k-c1-2026-12-12.json).
Run `python3 replay.py | cmp - offline-review.json` in
`worktrees/g01-spark-serving/evidence/g01-spark-sp18-q4-256k-c1-20261212-r1/`.
The native JSON, CSV, SVG and PNG exports are under
`worktrees/g01-spark-serving/evidence/g01-spark-q4-256k-c1-native-exports-20261212-r1/`.

### Spark original Q4 C1 device guard

Two same-source `dd0a76796` builds run original Antirez Q4 on the
development Spark at physical PP2048, chunk2048, C1 AR and TG32.
They agree on all 32 output IDs. Both report 48 direct routed prefill
enqueues, zero packed expert bytes, no grouped route and no FP8 staging.
One control and one candidate measure 141.40/23.15 and 142.35/25.57
PP/TG tok/s, respectively. Neither a repeated timing comparison nor a
historical Q4 receipt is available here. The C17 Q4 MoE uses the ungrouped
routed leaf and decode-mode dense projections during prefill. Profile both
groups to assign the cost.

Both workloads, 18 hashes, two retirement scans and local replay pass.
Plan `14d94578c79606a47a86e2343bee5ab9c2b8756082a266770a75a4d6e35b56e5`.
Run `python3 evidence/g01-spark-original-q4-guard-model2k-20261211-r1/offline-review.py`
in `worktrees/g01-spark-serving`.

The CUDA attribution run uses the same original Q4 input and binary. The
prefill logits and all 32 output IDs match the guard. The device interval
runs from the 2,048-row embedding to the first one-row decode embedding.
The kernel intervals do not overlap and their union is 14,292.64 ms.

| Family | Launches | Kernel time, ms | Share |
| --- | ---: | ---: | ---: |
| Routed Q4_K gate/up | 48 | 9,605.62 | 67.21% |
| Routed MXFP4 down | 48 | 4,010.96 | 28.06% |
| Shared Q8 gate/up | 96 | 66.40 | 0.46% |
| Shared Q8 down | 48 | 12.53 | 0.09% |
| Shared activation and publication | 96 | 3.47 | 0.02% |
| Remaining model kernels | 1,904 | 593.65 | 4.15% |

The two routed launches use 2,048 token rows and 11 route slots per
layer. The gate/up source reconstructs original Q4_K weights per row,
and the down source uses original MXFP4. Reusing the weights over groups
of admitted rows is the next gate/up experiment. Preserve the existing
decode leaf and verify routing, BF16 activation, output and resource use
with a fixed-operand oracle before a matched original-Q4 timing gate.
The attribution does not measure hardware memory bytes or predict the
benefit of a replacement.

R1 omits the keeper's descendant tracking and aborts with exit 125 when
Nsight's child starts using the GPU. Its first external check fails.
The ownership audit and repeated release check find no process or GPU
client. R2 uses the existing process-tree gate. The profile, 11 hashes,
offline SQLite replay and independent release all pass. Plan
`f9ccc5223293d5161a0573ce907f4c1ad98ab8c3771fd539c4a8087a479d0e6e`.
Run `python3 evidence/g01-spark-original-q4-pp2048-device-20261211-r2/offline-attribution.py`
in `worktrees/g01-spark-serving`.

#### Grouped Q4 fixed-operand comparison

The GB10 fixture uses the ordinary route planner on 13 and 2,048 rows.
It reuses the original Q4_K and MXFP4 decoding across four routes at a
time and keeps the original F32 sum order and BF16 boundaries for each
route. All 72,547,200 BF16 words match the direct control, including
partial groups and shared-expert sentinel rows. Faults from an invalid
route or a sticky upstream status leave both grouped outputs untouched.
The ordered CUDA-event pairs at 2,048 rows are 331.210 → 123.845 ms and
318.471 → 123.615 ms, including the route planner in the grouped arm.
These are synthetic operator times. The packed weight bytes in the fixture
are deterministic test inputs. Original-model performance and quality
remain open. The masked build, both commands, collected hashes and two
external release scans pass. Plan
`40e7ff669173482696933e8895fada6e2c1f90da186cd99ff82820bc8588230a`.
See `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-prefill-oracle-20261211-r1/`.

#### Grouped Q4 original-weight comparison at 2K

The same `953b874a2` binary runs C1 AR on original Q4 with physical
PP2048, chunk2048, TG32, native RoPE and capacity 4,096. The ABBA timing
uses one warmup per arm and zero reused tokens. Only the diagnostic
grouped route changes. CUDA inference keeps the original encodings and
resident weight bytes.

| Arm | PP median, tok/s | TG median, tok/s | PP samples, tok/s |
| --- | ---: | ---: | ---: |
| Direct | 141.77 | 25.867 | 140.02, 143.52 |
| Grouped | 316.82 | 26.230 | 316.63, 317.02 |

The two matched PP changes are +126.13% and +120.89%. Decode stays
on its direct path, with the same number of host enqueues and graph
captures. All four output streams and both logit hashes match the
archived original-Q4 control. Grouped prefill accounts for 96 host
enqueues per arm including warmups. All commands, the 25 hashes and
independent two-scan release verify. The diagnostic remains opt-in.
Plan `71cdfc9655360f105624fb0cf655ecbf2d7e0a710a005c2b4a63e640f538e3e3`.
See `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-model2k-20261211-r1/`.

The paired loopback server check submits the same original Q4 cold
prompts at 3,393, 3,405 and 3,733 physical tokens. Both arms pass late
correction, an ordered ledger sum and typed tool arguments. The outputs
match all 119 emitted IDs and finish reasons. Independent regrading
checks the preserved prompts, outputs, HTTP responses and witness
records. The collection verifies 21 hashes and a compressed archive.
Both external release scans pass. Plan
`a2117de24f98dc6b7fe1ac4f7a182b1057c6f763106687a7c86cd64dfb3af273`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-task-quality-20261211-r1/`.

The local Spark release preset at `8d5c7f53b` selects both grouped
operators at 2,048 prefill rows. On one traced original-Q4 binary, the
48 gate/up launches sum to 9,882.83 → 2,841.25 ms and the 48 down
launches sum to 4,194.82 → 3,178.14 ms. Grouped route planning accounts
for 0.84 ms. First prefill embedding to first decode embedding is
14,850.37 → 6,767.25 ms. Each trace executes 3,072 direct routed decode
kernels, with identical archived output IDs and logit hashes. The Q4
2,047-row control uses direct prefill. The Q2 control retains its
original output IDs. At 2,048 rows MXFP4 down accounts for 47.20% of
the remaining prefill kernel time. Timings in this paragraph use the
profiled device interval. The rate table uses the earlier unprofiled ABBA.
All four commands, 28 sealed stage hashes, replay of both device traces
and independent release pass. Plan
`be0de71077344af6ab03a8fcb78b6a7d7a38366a65b79f6fcc3107aa4d97c95a`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-default-device-20261211-r1/`.

All 48 grouped down launches use a 640 × 7,684 grid of 128-thread blocks.
With 22,528 routes, 513 expert IDs including the shared sentinel, and four
routes per consumer group, at most 6,016 groups can contain work. At least
1,067,520 blocks per launch therefore cover empty groups. This 21.7% lower
bound describes launch geometry. A separate timing comparison is required
to attribute any of the operator cost to it. An explicit four-route plan
would use a conservative grid bound of 6,145 groups and require another
50,688 bytes for route items. Keep existing group membership, reduction
order and fault behavior in the fixture for that comparison.

With `6667b7eaa`, the paired `nsys` traces reach 6,145 groups through the
compact plan and 7,684 through the existing plan. Each arm reaches 96 routed
prefill kernels and 3,072 direct decode kernels. Gate/up device time changes
2,725.482 → 2,710.308 ms, and MXFP4 down changes 3,049.330 → 3,019.838 ms.
The original Q4 output IDs and prefill and decode logit hashes match the
archive in both arms. The 2,047-row Q4 and original-Q2 controls pass with the
compact flag enabled. All 28 artifact hashes and both release scans verify, and
the downloaded SQLite traces reproduce the grid and timing sums.
Plan `9e9778df2dc908bad38ffba85c3e36bffc795342c3f09adec6252ba092d424b4`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-compact-routes-device-20261211-r1/`.

The unprofiled same-binary ABBA measures 316.478 → 318.007 PP and
26.054 → 25.954 TG tok/s at fixed physical PP2048/chunk2048/TG32 with one
excluded warmup per arm. All four output streams and the full logit hashes
match the archive. Paired PP rises 0.329% and 0.638%. TG decreases 0.435%
and 0.328%. The device trace retains the same direct decode path. Keep the
compact choice opt-in and repeat the decode timing guard before promotion.
All 20 stage hashes, the local timing replay and both release scans pass.
Plan `e640a4216987a01870a9496de559d74a049a9874d336450f9ee08dc9d9fedb9a`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-compact-routes-model2k-20261211-r1/`.

#### Spark original Q4 grouped prefill at partial chunks

One retained C1 receipt uses the first 2,047 physical tokens of the
same 2,048-token corpus. Its execution counters record 48 direct
routed prefill enqueues at 141.97 PP tok/s. The archived full chunk
records 48 grouped enqueues at 456.61 PP tok/s in the instrumented
run. The two shapes and trace conditions differ. Treat these rates
as evidence of a dispatch boundary before measuring its cost at the
same physical input. The original Q4 C8 deadline repeat also produces
a real 7,676-token prompt with a 1,532-token final chunk.

`feature/g01-spark-serving@ad0d72115` adds an opt-in for original Q4
prefill from 1,024 to 2,047 rows. The C17 planner and enqueuer share
the row condition, size the existing route loans for the actual row
count and reuse the paired scalar Q4_K and MXFP4 leaves. The default
tail still uses the direct route. The experimental matrix instruction
remains limited to the separate 2,048-row diagnostic. Shared Q8
projections retain the existing selection, preserving isolation of
the routed operator experiment.

Four CPU tests pass normally and with sanitizers. They cover the
route layout, grouped launch selection, workspace and sticky errors.
The prepared GPU comparison uses the exact archived 2,047- and
7,676-token inputs, one candidate binary, chunk2048, C1 AR, TG128,
cache off and opposite process orders. It checks the reached route
counters, both logit hashes and output IDs, with a prefill gain floor
of 10% and a decode guard of −2% in each pair. The reviewer accepts
matching synthetic records and refuses a changed decode hash. The
rehearsal uses the already released Spark RAM predecessor locally.

Both unprofiled ABBA comparisons pass on `.158`. Each process completes
one excluded warmup and two timed requests. The routed enqueue counts
confirm the selected path. All 2,048 measured output IDs and both
logit hashes per measured request agree. PP measures the whole prompt.

| Physical input | ABBA pair | PP off → on (tok/s) | TG off → on (tok/s) | PP change |
| ---: | :---: | ---: | ---: | ---: |
| 2,047 | A | 136.698 → 470.564 | 25.398 → 25.412 | +244.24% |
| 2,047 | B | 136.274 → 471.384 | 25.336 → 25.395 | +245.91% |
| 7,676 | A | 322.613 → 479.822 | 25.547 → 25.634 | +48.73% |
| 7,676 | B | 322.180 → 480.907 | 25.493 → 25.518 | +49.27% |

The keeper and workload exit zero. The independent collector verifies
53 sealed hashes, both build identities, 57 collected files and two
empty GPU and owned-process scans under the original lock. Plan
`6ef9f53b55d0a79b06a0f475a735cb90d99f4c051ee7ad54b018ad683e025b48`.
Release registry `1037c56ea98f920ba5947f89c59068f4547c55dce822f94c6afb7d343ccc4b7c`.
Run `python3 replay.py` from the scope to reproduce the acceptance.
A read-only status check timed out during the run. The next check
rejoined the same keeper and the independent release check passed.
These two inputs cover tails of 2,047 and 1,532 rows. The three
retained HTTP tasks pass on the same server under both settings.
Late correction, ordered arithmetic and typed tool output match all
119 original output IDs per arm and preserve finish reasons.
The independent replay checks the raw requests and outcomes, 41 files
and two empty retirement scans. The quality window uses plan
`65b2b54797e29ccf64400df580a5b1b59e78486c1d39d32fd475fa3e8309e7bd`.
Release registry `03b3d0b7b76bddcf19a5e0d52015737488ea62f1435019b649fc8cba5dce71d0`.
Its first local bind failed because an older native fixture lacks an
image field. The corrected bind compares that field between the
retained container plans and pins the same current binary and model.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-tail-quality-20261212-r1/`.
The lower boundary check uses the first 1,024 IDs of the sealed 2,047-token
input and the same verified bench. The two measured PP pairs are
136.227 → 462.429 and 136.133 → 461.022 tok/s. TG changes −0.069% and
+0.537%. All 1,024 measured output IDs and both logit hashes per request
agree. Offline replay verifies 27 sealed hashes, 32 collected files and
the independent release under the original lock. Plan
`d7d27a67e5acff262f37074010840f43e64042b97bbe7108358eb2e6b8e23d5e`.
Release registry `1e309ac867639f0de01ab06a29d9a4933c2ee60efb13ff89494f28a2d4bc7f6d`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-tail-minimum-20261212-r1/`.

Commit `162ab9784` selects the measured 1,024–2,047-row rule when the
original Q4 grouped prefill is enabled. Explicit tail disable preserves
the full 2,048-row selection. Four focused CPU contracts pass normally
and with ASan, UBSan and LeakSanitizer. The initial sandbox run exits 8
because LeakSanitizer requires process inspection. The unrestricted CPU
replay passes all four. The masked rebuild of bench and server passes.
The rebuilt bench compares the untouched default with explicit disable
on two physical prompts. Grouped launch counts confirm actual selection.

| Physical input | ABBA pair | PP off → default (tok/s) | TG off → default (tok/s) |
| ---: | :---: | ---: | ---: |
| 1,024 | A | 136.39 → 462.08 | 25.43 → 25.28 |
| 1,024 | B | 134.73 → 462.03 | 25.35 → 25.34 |
| 7,676 | A | 321.23 → 477.51 | 25.38 → 25.46 |
| 7,676 | B | 321.54 → 479.83 | 25.54 → 25.18 |

All 2,048 measured IDs and both logit hashes per request match the
earlier opt-in build too. All 53 sealed hashes, the frozen paired review,
the cross-build replay and two independent release scans pass. Plan
`f5f0f1e1db1a12cd482f90f83a380e84cd1118ce01098e4128d30411d482aa6a`.
Release registry `d3f6c1520f9f271108eebc4fab81535f51ed3436e3a7c9606a69455bf65251d6`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-tail-default-20261212-r1/`.
Run `python3 compare-opt-in.py` after `python3 replay.py`.
[Matched measurements](g01-spark-q4-grouped-tail-default-2026-12-12.json).

Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-grouped-tail-20261212-r1/`.
Run `python3 prepare.py --prepare` for the pinned input receipts and
source package. The first input replay read the payload from the
frontier record. The corrected replay reads the corpus payload and
checks its hash against the frontier record. The initial local source
archive included unrelated tracked files. The current archive uses
the same build inputs as the retained CUDA qualification.

#### Spark original Q4 stage costs after both two-output selections

The newer trace at the selected `af8ce890a` gate/up route changes the
ranking. At original Q4 PP2048, the first prefill-to-first-decode
embedding interval is 4,440.88 ms, with 4,404.80 ms of kernel activity.
The sealed SQLite hash and selected dispatch counts verify.

| Actual operator | Launches | Kernel time (ms) | Share of kernel time |
| --- | ---: | ---: | ---: |
| Q4_K grouped gate/up | 48 | 2,092.83 | 47.51% |
| MXFP4 grouped down | 48 | 1,681.60 | 38.18% |
| Dense register prefill | 363 | 276.13 | 6.27% |
| Remaining 41 kernel symbols | 1,925 | 354.23 | 8.04% |

MXFP4 down decodes original 17-byte blocks, uses BF16 activations and
executes scalar FP32 FMAs. For a 640 × 2,560 expert and ten routed
slots, the useful rate is approximately 1.916 TFLOP/s in this phase.
This calculation charges the work once per valid route and makes no
claim about DRAM traffic. A CPU check of all 4,096 wire scale/code
pairs finds 4,072 finite weights exactly representable in BF16, including
eight subnormal combinations. The other 24 are nonfinite in the existing
F32 decoder. A blocked BF16 matrix-instruction experiment for MXFP4 down
can therefore preserve finite weight values, subject to subnormal
handling and the existing failure path. Compare the changed reduction
order to full operands before measuring original-model output or speed.
Q4_K gate/up has a different scale-and-minimum contract and a larger
measured cost. Qualify its operand delivery independently. Obtain actual
route-group counts and a device traffic witness before pricing bandwidth.

Replay `python3 evidence/g01-spark-q4-original-prefill-attribution-20261211-r1/review.py`
in `worktrees/g01-spark-serving`.

The isolated GB10 device oracle uses the existing BF16 matrix-instruction
helper with original MXFP4 block geometry, K640/N2560, and one through
four active rows. The synthetic dyadic fixture matches 25,600 scalar
outputs and leaves inactive output slots unchanged. It rejects the
nonfinite and subnormal operand test cases before publishing results.
The masked preflight and reviewed device command exit zero and both
external retirement scans pass. The fixture establishes operand
delivery for these synthetic inputs. Real-activation error, fallback
behavior inside the model, output parity and PP remain open.
Plan `9b370f4c1c1c7a8d3ad772e99c431325fcfd9fe88b3039602f3470647c308b06`.
Registry `24004453ef71dbcb6281ea83df3b3292c214483810fcce15d22a1bde2f2cbde1`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-mxfp4-mma-device-20261211-r1/`.

The integrated diagnostic `06a5f1e7c` offers the matrix leaf only
for the original-Q4 grouped 2,048-row BF16 prefill, with a scalar
fallback for unsupported operands and an unchanged default selector.
Two focused host contracts pass normally and with ASan/UBSan.
The GPU-masked bench, server and integrated fixture compile. The
sealed PTX has the new symbol and its BF16 matrix instruction.
The build and two retirement scans pass. Build plan
`320a063143596821d7146aa2cc7d71235d88410b0244cbf060fc166d3f27f1e1`.

The integrated fixture fails the predeclared mixed tolerance before
the exceptional-operand checks. At word 4,099,245, the scalar BF16
reference is `baa8` (−0.0012817383) and the matrix result is `baab`
(−0.0013046265). Absolute error is about 0.00002289 versus a bound
of 0.00002025. Separate read-only trace verification sees both the
scalar and 40-block matrix launch. The fail-fast result identifies
one failing value and leaves the rest of the distribution unknown.
Both retirement scans pass. The candidate stays opt-in. Before another
model timing run, diagnose dot-product cancellation against wider
accumulation on the same captured operands. Keep the original bound
for the failed test. Device plan
`f33d27f2bdb54d75ed8b758cb5e7df5798a4b331fcbee1472339e5b668cc482a`.
Registry `c1c9dd5e394c4ad76fe92b2efa5abe67d48f0e9eb66ed077d9ec05f59f7917da`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-mxfp4-mma-integrated-fixture-20261211-r1/`.

The repeat captures all 640 synthetic MXFP4 weights and BF16 inputs
behind that same first failure, for pair 1,601, channel 685 and
expert 82. The independently summed dot is −0.00127862254 and
rounds to `baa8`. Replaying the scalar lane order also rounds to
`baa8`. The absolute products sum to 109.22342, roughly 85,423 times
the magnitude of their signed sum. This confirms severe cancellation
for this output. The matrix result is farther from the wider sum.
Other output errors and the frequency on original model inputs remain
unmeasured. The capture intentionally preserves the fixture's exit 1.
The scope wrapper exits 0 after validating the reproduced failure and
its operands. The initial external reader expected the old success
schema. The corrected reader verifies all sealed hashes and two empty
retirement scans.
Plan `6c4cecd1087b06e222cdc0cb2a37193ebc2935b9e2ae3dd343108106377dcf9b`.
Registry `8374aca77ec6bc6089f0c0091e380fc83cc182ddc3a1c5b906cf9eabff44f78d`.
Replay `python3 evidence/g01-spark-q4-mxfp4-mma-operands-capture-20261211-r1/review-operands.py`
from `worktrees/g01-spark-serving`.

#### Spark original Q4_K aligned gate/up transport

The grouped gate/up stage represents 47.51% of the retained Q4 PP2048
kernel time. Commit `6732ced5d` screens a transport-only change for the
standard paired-output BF16 prefill. The grouped shape, encoded weights,
scalar FMA sequence, warp reduction and output rounding are preserved.
The experimental variant requires both encoded bases to be 16-byte
aligned. The C17 test verifies selection and the 2-byte-aligned fallback
with the diagnostic flag set. Normal and ASan/UBSan contracts pass.

The sealed SM121 PTX shows 56 → 0 static byte-load instructions and
zero → four vector 128-bit header loads. The retained and rebuilt
controls have the same examined opcode counts. All three have 96
explicit round-to-nearest F32 FMAs and 80 warp-reduction shuffles.
The instruction counts describe the code, before dynamic execution.
Replay `python3 evidence/g01-spark-q4-gate-word-loads-20261211-r1/ptx-compare.py`
from `worktrees/g01-spark-serving`.

The fixed-operand device proof matches 72,547,200 BF16 words against
direct scalar execution. It also checks both guard failures and
verifies five actual launches of the aligned variant within the
2,048-row synthetic test. Independent artifact and release checks
pass. The 13-row synthetic control uses the existing general route.
Build plan `ed971c510f5afdf07b5779637738d875f77f80fc1d4fe50a08a266d634196ec6`.
Device plan `a1509425547b7401278840690f75d25d1edfbb9a9785b31eec1cf910eaa8f630`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-word-loads-fixture-20261211-r1/`.

The original Q4 C1 comparison uses the same public-bench binary with the
standard paired gate/up and paired MXFP4 down geometry in both arms. Raw
physical PP2048, chunk2048 and TG32 are held fixed. Four timing processes
run in ABBA order with one excluded warmup and two retained repetitions
per process. Separate device captures verify all 48 aligned gate/up
launches in the candidate and zero in the control. Both use 3,072 direct
expert decode launches. Full prefill and decode logit hashes and output
IDs match the archived Q4 witness.

| Metric | Paired control | Aligned loads |
| --- | ---: | ---: |
| Unprofiled PP, median tok/s | 442.71 | 491.94 |
| Unprofiled TG, median tok/s | 25.670 | 25.592 |
| Gate/up kernel sum in the device trace, ms | 2,276.67 | 1,817.28 |
| Down kernel sum in the device trace, ms | 1,673.68 | 1,681.59 |

Paired PP gains are 11.21% and 11.01%. The two TG differences
of −0.36% and −0.27% pass the frozen −1% guard. The trace attributes
459.40 ms to gate/up. It uses separate requests from the throughput
comparison. Independent replay verifies 39 text hashes and two raw
traces. Both external retirement scans pass.
Plan `e899a18d08d4124e3550ad75b5ab6619c92b5dcf2ee229668b472841a171668b`.
Registry `f2ea14e6d8561935847f604bc1747d9059fb58563917463079b85db551c7c0b2`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-word-loads-model2k-20261211-r1/`.

The separate paired normal HTTP servers pass the late correction,
ordered total and tool-result tasks at 3,393, 3,405 and 3,733
physical prompt tokens. Every request starts cold, reaches one
full chunk, and matches all 119 emitted IDs across the two arms.
The independent regrade reads the sealed raw requests and outputs.
All 17 artifacts and two empty retirement scans verify.
Plan `61c14a5e34b438e66c2d3108454574f2d5a93318b6bb81e1df6040f318866795`.
Registry `775df62b5c764adf38ad531190a181dc2c4f738f87e73f49ba72b1bc6a0553d7`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-word-loads-quality-20261211-r1/`.

The local source selection `b0e99e683` enables the aligned leaf for
the qualified original Q4 grouped prefill when both bases meet the
alignment contract. Host normal and ASan/UBSan tests cover automatic
selection, the opt-out and the unaligned fallback. The masked rebuild
and independent release verify the bench SHA256
`a12f124b61b35ac1685b318d2698bc829be385947dfeaaf707de2f906df9580a`.
The rebuilt bench is then checked at the same physical PP2048, chunk2048,
AR C1 and TG32. The normal arm runs without diagnostic environment overrides.
The control specifies the aligned-transport opt-out alone.

| Metric | Explicit opt-out | Rebuilt default |
| --- | ---: | ---: |
| Unprofiled PP, median tok/s | 444.39 | 493.25 |
| Unprofiled TG, median tok/s | 25.627 | 25.650 |
| Gate/up kernel sum in the device trace, ms | 2,274.42 | 1,816.90 |
| Down kernel sum in the device trace, ms | 1,678.79 | 1,681.26 |

The unprofiled ABBA again verifies the exact archived logits and token IDs.
Paired PP gains are 10.99% and 10.78%. Separate captures show zero and 48
aligned prefill launches, with 3,072 direct decode launches per arm.
All 39 text hashes, two raw trace hashes and two empty retirement scans pass.
Build plan `cff0ba7325b83f8b780827e172179395763a2e63e24b8829db1b8fd14db32ce0`.
Device plan `263fc56a420021aa486803bd3ca9888e005df101d97eeb94eb4c5109ad8bd3e0`.
Registry `569a0fb11bd8422d0d25875022a3ff0266c378889a2b93e26b8b306875dc697b`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-gate-word-loads-default-model2k-20261211-r1/`.

#### Spark current default C1 and C8 parity

The same sealed `b0e99e683` binary runs original Q4 at physical 8K
and original Q2 at physical 32K with the public core, AR, chunk2048,
TG128 per sequence, native RoPE and serving cache off. Each model uses
one same-build singleton and one eight-sequence cohort. The frozen
input hashes and archived emitted IDs bind the earlier matched
histories for both widths.

| Model and width | Median per-user PP | Median per-user TG | End-to-end aggregate tok/s | TTFT range, s |
| --- | ---: | ---: | ---: | ---: |
| Q4 8K C1 | 486.87 | 23.09 | 5.72 | 16.84 |
| Q4 8K C8 | 483.51 | 7.39 | 6.64 | 106.57–137.07 |
| Q2 32K C1 | 2,237.43 | 27.72 | 6.64 | 14.66 |
| Q2 32K C8 | 2,249.14 | 8.39 | 7.72 | 110.21–117.60 |

PP and TG are per-user phase rates. The aggregate divides the full
cohort output by end-to-end wall time, including prompt processing.
Each C8 arm reaches eight decode rows. All 2,304 generated IDs match
their same-build singleton and the archived matched histories. The
earlier Q4 C8 rate of 8.10 per-user TG and this 7.39 value come from
separate single-process windows. They leave the Q4 C8 speed comparison
open. The new receipt verifies functional parity and records native
latencies. The aligned prefill fix retains its matched fixed-2048 gain.

All four commands and independent replay pass. Thirty-one strong
artifacts and 36 collected hashes verify. The keeper closes in 456.35 s
with peak GPU 71.0 °C and platform ACPI 79.3 °C. Both external
scans are empty and the original lock is reacquired and released.
Plan `b602a705e59778eed99f732b50e2a9aabb2caad3cfee7fbd58a5dd535d1635b3`.
Registry `b8b7eb9b5e9dadbe0961b7bac87bd35548e273563dbaf83a0432132bdeb356b6`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-current-aligned-cohort-20261211-r1/`.

#### Spark matched Q4 8K C8 repeat

The earlier parity binary `0032f15e95` and current `b0e99e683` use
original Q4, the same 8,192 physical input IDs, chunk2048, eight users
and AR TG128 with cache off. Each metric takes the median of two arm
observations. The per-user rate first takes the median across users
within an observation.

| Metric, tok/s | Earlier control | Current | Paired changes |
| --- | ---: | ---: | ---: |
| Per-user PP | 455.84 | 486.14 | +7.36%, +5.93% |
| Per-user TG | 8.053 | 7.954 | −1.55%, −0.91% |
| Aggregate including prefill | 6.384 | 6.757 | +6.27%, +5.39% |

Decode is slightly slower in both orders. The earlier 7.39 TG value
from an unmatched window overstates the difference. More prefill
throughput improves end-to-end goodput for this workload. The two
controls differ by 0.44% PP and 0.95% TG. Both candidate arms start at
44.5 °C, while the controls start at 42.8 and 43.8 °C. These runs do not
isolate a causal change in decode, and the historical fixed-2048 gain
comparisons remain separate.

R1 retains an 85 °C stop on the last control. R2 exits before inference
with the platform idle at 43.8 °C under a 43 °C start threshold. The
completed R3 uses at least 120 seconds idle and at most 44.5 °C on
entry with the original 85 °C stop. All four commands, all 4,096 IDs,
eight-row dispatch, 37 hashes, and two independent retirement scans pass.
Plan `fd64f2c41bc807c7031bc9d7521b6162a2b2524669e2391b422fb380bbcc029c`.
Release registry `86a84fc86a317890a57d054af5ac355a0a1955eee44ae549d62ebaf5d75b628e`.
Run `python3 replay.py` in
`worktrees/g01-spark-serving/evidence/g01-spark-q4-c8-matched-20261211-r3/`.

The follow-up verifies both frozen source archives against the build
receipts for the two timed binaries. The build option lists differ
only in build ID. The GDN projection source and CUDA Q8 kernel are
byte-identical. Their C17 shape selectors differ by a comment. All
four R3 arms issue 133 batches with 1,022 batched rows and two single
calls. The parity binary still contains stage-capture hooks in other
translation units, while the current binary changes the Q4 prefill
transport. This rules out a changed GDN selector as the direct A/B
variable. Neither source equivalence at that boundary nor equal batch
counts establish equal execution timing.

Plan `27ffcf20ed14367070aab1db28017e290e72e9687e02f2dd3ddfddc872cc1ba3`
isolates the prefill transport on the same `b0e99e683` binary. All four
arms reuse the R3 inputs, output budget and cooling guard. A disables
aligned gate/up word loads and B leaves the normal selection enabled.
The existing driver polling records optional SM clocks and board
power along with the thermal guards. The throughput arms remain
unprofiled. Per-user PP is 439.94 → 488.25 tok/s and per-user TG
is 7.998 → 8.018 tok/s. The PP gain is 10.93% and 11.03% in the
two orders. TG varies by +0.12% and +0.39%, with a 0.26% control
spread. Full-request aggregate TG rises from 6.180 to 6.783 tok/s.
All 4,096 output IDs and decode batch counts match. Median SM clock
in the final 15 sampled seconds of each process is 2,392 MHz. Peak
platform temperature is 82.0 °C. These measurements qualify the
transport at C8 and leave the earlier cross-binary TG difference
unattributed. All 36 hashes and two empty retirement scans verify.
An initial SSH collection timeout precedes a successful retry on the
same release. Release registry
`fd79ddbcafe2c2a6cc2da9b47b29049d0a2aefa4c6f9795129c3a080da3cf10d`.
Source audit and replay
`worktrees/g01-spark-serving/evidence/g01-spark-q4-c8-gate-isolation-20261211-r1/`.

#### Spark original Q4 MXFP4 down transport rejection

Commit `f1bfb9cc2` replaces the five byte reads per lane with one
coalesced warp read per encoded K group and redistributes the same
scale and code bytes. It preserves the accumulator and the reduction
order. Selection requires the 2,048-row grouped BF16 prefill, the
standard route tile and a four-byte-aligned down weight loan. The host
fixture checks opt-in selection, the alignment fallback and the paired
route opt-out. Host CTests and ASan/UBSan pass. LeakSanitizer could
not run under ptrace. The original sanitizer error is retained.

The SM121 PTX comparison counts 10 → 0 static byte loads and seven
indexed shuffle instructions in the new leaf. Both leaves keep 32
explicit FP32 FMA and 40 butterfly shuffles. The synthetic CUDA fixture
matches all 72,547,200 BF16 words against direct scalar execution and
both sticky-error controls pass. A local replay confirms five aligned
down launches. Build plan `305423c84f99b978e7faf1274ef2aad4399e54669cabba3a2c338cd6a903ab22`.
Fixture plan `284cda5e747c113297fc1d4b548b2efb599494b9789bb879a7af2471af926422`.

Original Antirez Q4 on the same rebuilt binary uses physical PP2048,
chunk2048, TG32 and C1 AR. The unprofiled ABBA holds the accepted gate/up
default fixed. There are four timed samples per arm after warmups.

| Metric | Retained scalar | Coalesced down reads |
| --- | ---: | ---: |
| Median prefill, tok/s | 491.78 | 485.59 |
| Median decode, tok/s | 25.579 | 25.588 |
| Down kernel sum in a separate trace, ms | 1,676.10 | 1,734.32 |

Paired PP falls 1.27% and 1.30%. Full logit hashes and all generated
IDs match the archived reference. The candidate reaches all 48 aligned
down launches and both arms keep 3,072 direct decode launches. Device
time rises by 58.22 ms in the affected kernel family. The instructions
alone leave the stall source undetermined. The independent regrade checks
39 text hashes, two raw traces and two empty retirement scans. The runtime
experiment is reverted at `d7579a847`. The source and measured receipts
remain available for comparison with a different hypothesis.
Plan `c2ed632251ee21a22a1570f5a010ccc2105247f5dae56cab4d3284f57a7bc994`.
Registry `09ec486f6f63697188c9ae37fbc3e129b16e5e5cec7cb0a64c6cf86258484e62`.
Scope `worktrees/g01-spark-serving/evidence/g01-spark-q4-down-word-loads-model2k-20261211-r1/`.

### Halo seven decoders and eight cold prompts

The original Q2 server runs two AR and two MTP cases with the cold-exclusive
policy. Each case completes eight requests and returns HTTP 429 to request
nine. The two MTP traces preserve FIFO order, no decode dispatch while an
exclusive owner holds the prefill, eight decode rows, and retirement of all
eight requests. The late cold prompt spans four chunks. Each of the eight
all-cold prompts also spans four chunks.

| Case | Recorded events | Dropped events | Lossless scheduling check |
| --- | ---: | ---: | --- |
| Seven decoding, then cold, AR | 203 | 59 | Pending |
| Eight cold, AR | 241 | 61 | Pending |
| Seven decoding, then cold, MTP | 168 | 0 | Pass |
| Eight cold, MTP | 208 | 0 | Pass |

The footer's record counter includes attempted writes. The frozen review
exits 1 for the AR losses. The scheduler ring loses events when its 128
entries are pending. The initial local collector also exits 1 because it
retains the predecessor label. The corrected collector verifies all 190
hashes. The isolated replay passes both complete MTP traces. Independent
retirement passes and the node is released.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-cold8-late1-20261211-r1/offline-review.json`.

R2 repeats only the original AR cases. The shipped scheduler objects are
relinked with a qualification-only consumer. It copies events under the
existing scheduler lock and writes them after trace shutdown. Synthetic host
checks capture 350 events with zero drops in normal and ASan/UBSan builds.
The two AR traces contain all 262 and 302 events. Each reaches eight
decode rows, retires all eight requests and gives HTTP 429 to request nine.
The uninterrupted exclusive spans contain zero decode events and no other
cold-prefill dispatch. Each late/all-cold prompt spans four chunks. All 16
physical prompt streams and 1,536 generated IDs match R1.

The sealed review and its local replay pass with 103 collected hashes.
Independent retirement confirms two empty owned-process and KFD scans.
Plan `f90a25fc3fb07e49d056441eb0ed2567adf97e91054c17f716ef225cde47674c`.
Release SHA256 `0223ddfa681e8c78e5e1f0e2e76db542bd5e4819cab657e1d84690995d3c00e6`.
Use the uninstrumented policy measurements for latency and throughput.
Run `python3 evidence/g01-halo-serving-cold8-late1-20261211-r2/replay-ar.py`
in `worktrees/g01-halo-serving`.

### Halo original 8K C8 release protocol

The Q2 and Q4 December 5 cohort plans and their release and
strong-closure links verify. The same 1,585,993-byte corpus yields all
eight 8,192-ID slices of the published C8 report. The SHA256 of the
historical frontend source matches both plans. Its cohort arguments
are specific to that historical benchmark client.

The pinned frontend relinks against the integrated `fb3c37da5` core and
passes masked build identity. Its embedded HIP image is byte-identical to
that of the corresponding integrated benchmark client. The Q2 replay
uses the original four measurements with the standard shared core and the
historical timer boundaries. The cold-exclusive HTTP server policy has
separate original-model checks.

All four Q2 commands, independent review and external release pass.
All 37 stage hashes and 32 per-user output streams match their
respective witnesses. Values use the historical harmonic aggregation.

| Q2 C8, 8K | Release PP / aggregate TG | Integrated PP / aggregate TG | PP change | TG change |
| --- | ---: | ---: | ---: | ---: |
| AR | 1,083.65 / 88.38 | 1,136.00 / 88.59 | +4.83% | +0.23% |
| MTP | 1,153.84 / 79.99 | 1,148.87 / 80.09 | −0.43% | +0.12% |

Two samples per mode. The AR release PP samples span
1,015.93–1,161.04 tok/s, which includes both integrated samples.
MTP remains slower than AR in aggregate TG under this workload.
Plan `457df497cc2d6209d1a4e08dd786febb6787495631cecef079ac8c3fe7d63696`.
Release SHA256 `e07cba3df0d9bbd5b209942a021398ec55fa2bb102de39d580b1d342db05ec57`.

#### Current Halo Q2 C8 replay

The latest `67bce4242` uses the retained frontend relink and matches its
parent HIP image. Both modes use eight distinct physical 8,192-token
prompts, chunk2048, TG128, 16,384 allocated positions, native RoPE and
cache off. Each table cell is the harmonic mean of two observations.

| Mode | Released PP / aggregate TG | Current PP / aggregate TG | Current end-to-end aggregate TG |
| --- | ---: | ---: | ---: |
| AR | 1,083.65 / 88.38 | 1,127.20 / 89.27 | 14.65 |
| MTP | 1,153.84 / 79.99 | 1,144.50 / 80.20 | 14.56 |

All 32 output streams match the corresponding released outputs, and
AR and MTP agree throughout. MTP aggregate decode is 10.16% slower than
same-build AR, close to the already observed release pattern. MTP
offers 686 drafts and accepts 330 in each run. Its 92 batches and seven
single rows take 12.72–12.82 s in the aggregate decode timer. AR uses 133
batches and two single rows in 11.46–11.48 s. Dividing the aggregate
timer by the total dispatch count gives 128.45–129.48 ms for MTP and
84.88–85.05 ms for AR. These are elapsed decode averages over the mixed
dispatches. Separate verifier, predictor and state costs before choosing
a C8 change. Preserve the release-matched timer and the current C1 gains.

All commands, review replay, 37 stage hashes and independent retirement
pass. Plan `5eff0b91c7ffd40822a6dcb39b8ccc2500427ec7971355989c25ef2642502ee6`.
Release `5c6a36fa8d5664ed324d451247a6d364145fa8e44b944c5c653f90546d4b2634`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q2-combined-c8-8k-20261211-r1/`.

#### What Halo C8 MTP batches

The compiled unified provider calls a batched proposal head and then
passes each admitted chain to a common `ForwardBatch` target for eligible
greedy text. Nonzero temperature, a grammar constraint, DRY or logit bias
exclude the vector verifier. Ineligible cohorts call `DecodeStep` per
session, and the Q4 path has an initial serial seed guard. This explains
where predictor and target work can still run per session. The source
does not identify the dispatch used in the archived timing run, where
the batch witness was explicitly disabled.

The common target still processes all proposed positions to check their
logits and update state. The gain depends on sharing the loaded weights
across positions and keeping enough accepted rows to amortize the draft
and verification work. AR at C8 already shares weights across the active
users. For many Q8 weight geometries, `DenseBatch`
splits over-width projections into launches of at most eight rows.
The HC paired projection also slices at eight. The exact IQ2 wide cohort
can combine gate/up, while routing setup and the down projections still
work on slices. The large output Q8 shapes have different limits. A multirow
target therefore reduces whole forward calls while leaving operator-level
repeated work to measure. The cost of the draft head, SSD n-gram reads,
verification and rejected-state reconciliation all belongs in the complete
decode timer. The source establishes launch structure. Device traffic
and the reached cost distribution require separate measurement. The
retained gfx1151 `FETCH_SIZE` calibration measured approximately
0.50 of known payload and failed its 0.95–1.05 gate. Use the stage
trace to attribute launches and synchronization. Leave DRAM bandwidth
unresolved until a calibrated counter is available.
[Counter calibration](../../../config/q2-counter-calibration-results.json).

The archived Q2 8K C8 replay commits 1,024 tokens in both modes. AR
uses 135 scheduler calls at 84.88–85.05 ms per call. MTP uses 99 at
128.45–129.48 ms, accepting 330 of 686 proposals (48.1%). Output per
call rises 7.59 → 10.34. At that observed output width, an average
MTP call needs about 115.9 ms to match observed AR. A 150 tok/s ceiling
would require about 69.0 ms per call at the same width. These are
budgets derived from the observed throughput. The matched C1 profiles
already show that a third, fully accepted verification row increases
routed-expert and HC compute. That result does not quantify the C8
cost or establish its device-memory traffic. See the [fixed-width
C1 device profile](#current-provider-fixed-width-verification-at-8k).

The normal unified client has been relinked with the pinned historical
C8 frontend and its entire HIP image matches the ordinary unified
bench. The diagnostic template keeps the archived physical inputs,
chunk2048, TG128, and cache off. It compares automatic AR, automatic
MTP and forced serial MTP via reached target-width and predictor
witnesses and exact output IDs. Run the existing window to completion
before binding the next GPU admission. The device witness and any
follow-up profiler attribution stay separate from uninstrumented rates.
Local replay `python3 attribution.py | cmp - attribution.json` in
`worktrees/g01-unified-qualification/evidence/g01-unified-halo-c8-mtp-witness-20261212-r1/`.
`python3 rehearse.py` confirms an archived record with disabled tracing
carries no target proof. Simulated positive markers distinguish multi-position
target calls from single-position cohorts. A grouped target marker in the
forced serial arm is rejected. This tests the reviewer only.

The live original-Q2 8K C8 witness confirms grouped verification. AR
logs 121 target calls at eight users and eight rows. Automatic MTP logs
76 target calls at eight users and 16 rows, and one at eight users and
15 rows. Across all widths, 92 automatic MTP calls verify more rows
than active users. The forced serial arm logs no grouped target or
predictor marker. AR, automatic MTP and forced serial all match the
archived 1,024 IDs. Automatic MTP keeps the archived 330/686 acceptance,
and forced serial accepts 331/679. All 32 sealed hashes, the frozen
review, independent replay and two retirement scans pass. The witness
measures reached dispatch. Use the separate payload and stage profile
for cost attribution.
Plan `44bdc43b39b9afa52342d6d98af4af711ae9d7bb8ea9fdf950bd784d5dc4d2b5`.
Release `5cd1628f1493240e192b0c5581c7f6169e28cf39ffc9a45b4deb735e060ccbba`.
Run `bash finish.sh` to collect the closed scope and reproduce its review.

#### Halo C8 target rows and serial completion

The provider submits one common target forward for eligible greedy
cohorts. It commits the accepted rows from that forward. On rejection,
`Executor::Rollback` restores the selected recurrent, convolution and
PLE frontier and truncates the logical target position. The sampled
eager-correction branch can run a separate one-token target forward.
That branch and the per-session fallback are separate from the eligible
greedy cohort. The source does not replay every accepted proposal through
an independent target decode in the common greedy path.

`CompleteBatchRows` selects each sequence's logits and invokes
`FinishDecode` in request order. The [per-user trace](#halo-q2-c8-proposal-stability)
corrects the initial GPU-only reading. In the composed provider,
`defer_head` or `has_batch_drafts` disables `gpu_greedy`.
For these speculative multi-user rows, `SelectBatchLogits` downloads
both rows per user and synchronizes before the host decision.
The kept frontier is copied from host logits. Eight width-two chains
request 8 × 2 × 248,320 F32 words, or 15,892,480 logical bytes,
versus 7,946,240 for eight plain rows. The eligible singleton tail can
use the GPU argmax and download a kept frontier in `Executor::Rollback`.
These are source-derived payloads. Transfer costs and physical bandwidth
cannot be inferred from them.

A separate diagnostic relink of the historical cohort frontend retains
the entire HIP device image at
`29ef543298c856f2046855c26a7384faf1814cef8fd0d13441c27532340cdc2d`.
Host disassembly confirms the wrappers at the real decode and provider
call sites. The bounded observer brackets 16 full C8 batches per arm
with ROCtx ranges for the decode call, draft rounds, target and
per-session completion. The outer remainder includes draft catch-up
and host handoffs. The paired original-Q2 8K AR and MTP template keeps
the physical IDs, TG128 and cache off. Its review checks complete output
IDs before calculating stage times, the union of device activity, copy
directions and synchronization counts. The reviewer also correlates
kernel dispatch with its HIP enqueue so device work that finishes in
a later phase can be attributed to the submitting phase. The local ROCm help check
confirms selected-region and trace support on the target host.

The first reviewer rehearsal omitted the token hash from its simulated
plan. The corrected replay accepts retained output logs and synthetic
overlapping intervals, and refuses a missing target marker. Four
focused host tests pass in normal and sanitizer builds. The first
sanitizer run exited in LeakSanitizer under ptrace. The unrestricted
CPU retry passes with LeakSanitizer active. Reproduce in
`worktrees/g01-unified-qualification/evidence/g01-unified-halo-c8-mtp-phase-20261212-r1/`
using `python3 rehearse.py`. The observer source, build identity and
host test logs are in the sibling `g01-unified-halo-c8-mtp-phase-build-20261212-r1/`.
Use the uninstrumented matched runs for throughput and this trace for
attribution only.

The recorded Q2 C8 runs complete with 16 captured full-width cohorts per
mode and all 1,024 archived IDs per arm. These times are medians of
instrumented wall-clock ranges in milliseconds.

| Range | AR | Automatic MTP | Difference |
| --- | ---: | ---: | ---: |
| Entire decode call | 89.56 | 145.09 | +55.53 |
| Target forward | 88.36 | 128.91 | +40.55 |
| Proposal head | 0.00 | 3.52 | +3.52 |
| Completion | 0.69 | 8.61 | +7.92 |
| Remainder | 0.53 | 3.98 | +3.45 |

The target accounts for most of the increased time. The mean sum of its
kernel durations rises from 82.41 to 121.52 ms over the same captures.
Q2 expert down increases from 10.90 to 20.92 ms as launches double
from 48 to 96. The wide target shares IQ2 gate/up across the 16 positions
and still runs the down path in two eight-row slices. Small GEMM adds
6.59 ms, Q8 projections and activation quantization 5.47 ms, and IQ2
gate/up with grouping 5.32 ms. Completion sync calls rise from eight to
13 at the median, and GDN rollback kernels account for 4.83 ms of mean
completion GPU time. Target slices and dense projections are the first
throughput candidates. The uninstrumented replay needs approximately
13 ms saved per MTP cycle for AR parity at the observed acceptance.

All 37 sealed hashes, the frozen reviewer, independent replay and two
retirement scans pass. Plan
`422d8f1ecc65ccf58d9871b1af78496dc81264c1b86ee35e3bd515d7b9af70fe`.
Release `b6f12948c45b04a34634260d9a0455290d0fc39f5a05cc43955ebe454f2157b0`.
After `bash finish.sh`, use `python3 summarize.py | cmp - target-summary.json`
in the phase evidence directory for the operator breakdown. The recorded
symbol and timing deltas quantify work and waits. DRAM traffic remains
unresolved under the failed counter calibration.

#### Halo Q2 C8 IQ2 gate cost

The [submission replay by layer](g01-halo-c8-iq2-trace-2026-12-12.json)
matches each target interval to its HIP submissions, then to GPU
kernel dispatches by correlation ID. Each of the 16 full cohorts per
mode has 48 alternating group and gate/up pairs. The sums below are
mean kernel times per cohort, in milliseconds.

| Work | AR, 8 positions | MTP, 16 positions | Increase |
| --- | ---: | ---: | ---: |
| Construct expert groups | 0.430 | 0.465 | 0.035 |
| Fused IQ2 gate and up | 14.264 | 19.548 | 5.284 |

The mean gate cost rises in all 48 layers. The increase ranges from
39.15 to 238.86 µs per layer. AR uses the grouped vector path. MTP
already uses `Iq2CrossSliceGate<true>` with common weight fragments
when a group has multiple active positions. The difference includes
the width change and the different implementation. A direct claim
about either one in isolation would require a fixed-width control.
The group construction itself accounts for under 1% of the added
kernel time in this family.

The [separate route capture](g01-halo-c8-down-2026-12-12.json)
covers 76 full batches. Splitting each expert after eight positions
as in `group_moe_batch` yields 139,245 singleton and 59,969 double
groups out of 265,102. Together they account for 75.15% of groups
and 44.40% of routed slots. This is a count derived from the observed
IDs. It provides no timing split by group size.

```sh
python3 tools/qualification/report-g01-c8-rollback.py --iq2 \
  ../g01-unified-qualification/evidence/g01-unified-halo-c8-mtp-phase-20261212-r1 |
  cmp - docs/development/validation/g01-halo-c8-iq2-trace-2026-12-12.json
```

#### Halo Q2 C8 short IQ2 groups

The [operator screen](g01-halo-c8-short-screen-2026-12-12.json) tests
whether the gate/up kernel spends time handling up to eight positions
when an expert group often has just one or two. It reuses 48 recorded
sets of 160 expert IDs, one per layer, with synthetic IQ2 weights and
activations. The control is the original `Iq2CrossSliceGate<true>`.
The test specializes the unrolled loops for occupied positions.
Singleton groups keep the vector dot, larger groups reuse fragments.
All paths include Q8_1 packing, group construction and both projections.

| Synthetic comparison | Control ms | Candidate ms | Change by order | Faster samples |
| --- | ---: | ---: | ---: | ---: |
| One position | 19.653 | 19.405 | −1.26% / −1.29% | 47/48 |
| One or two positions | 19.781 | 18.936 | −4.22% / −4.31% | 48/48 |

These are sums of 48 medians with six alternating pairs per sample.
Each observation times six warm graph replays. The candidate must
improve in both orders before a full-model check. Both pass 96 cases
each across widths 9–24. The checks include exact packed bytes and
output words, guarded buffers, route coverage, duplicate slots, inactive
experts and unchanged weights. Static VGPR use rises from 100 to 112
and 105 respectively, with zero private scratch in the three bodies.
The 0.845 ms saved by the second variant applies to this operator
screen. The [full-cohort trace](#halo-q2-c8-iq2-gate-cost) and the
[unprofiled call budget](#halo-q2-c8-input-crossover) measure different
intervals.

The [original-weight check](g01-halo-c8-short-2026-12-12.json) relinks
the exact same probe object against the archived cohort frontend and
core build `6226944e0`. It selects the second variant only at widths
9–16. The separate host witness records 4,128 successful submissions
to this route, including 3,648 at width 16. Timings exclude that
witness. Eight distinct December 11 inputs of 8,192 physical tokens use
native RoPE, capacity 16,384, chunk 2,048 and no KV reuse. Each stream
generates 128 greedy tokens with EOS ignored. PP and aggregate TG
divide the cohort totals by the corresponding core phase times.


| Arm | PP | TG | Decode ms per call |
| --- | ---: | ---: | ---: |
| AR control | 1170.69 | 89.99 | 84.29 |
| MTP off 1 | 1148.99 | 80.40 | 128.65 |
| MTP on 1 | 1135.46 | 78.78 | 131.30 |
| MTP on 2 | 1132.24 | 78.85 | 131.18 |
| MTP off 2 | 1140.73 | 78.30 | 132.11 |

All 6,144 IDs including the witness match the archive. Every MTP arm
accepts 330/686 drafts and executes 99 scheduler calls. AR uses 135.
Mean MTP TG across individual runs changes from 79.35 to 78.81.
One pair loses 2.02% and the other gains 0.71%. PP varies by −1.18%
and −0.74% even though the modified kernel is decode-only. These pairs
fail the predeclared requirement that decode time fall in both orders.
Leave the variant out of production. Two pairs cannot establish a
systematic prefill change or a causal role for register pressure.
The off runs would need to save 15.44 ms per call on average to
match this AR control at 99 calls. The isolated speedup is small
relative to that gap.

Both scopes passed review and independent retirement checks, with
24 synthetic and 55 original-weight hashes verified. Reproduction
starts from the sealed evidence in the unified worktree.

```sh
runs=../g01-unified-qualification/evidence
python3 tools/qualification/report-g01-c8-inputs.py --abba SHORT_IQ2 "$runs/g01-unified-iq2-gate-short-c8-20261212-r1"
```


#### Halo Q2 C8 run order

Across five matched comparisons the last MTP control is consistently
slower than the first. Compare endpoints **within each row**. The
experiments used different executables. The second column measures
the change in decode rate between the final and initial controls.
The third compares the sum of decode times of the middle two runs
with the sum for the two controls. A negative time change is faster.

| Diagnostic | Last vs first control TG | Middle vs outer decode time |
| --- | ---: | ---: |
| Recurrent views | −2.81% | −1.73% |
| HC up | −2.71% | −1.93% |
| Q8 output | −3.08% | +0.03% |
| Fixed Q2 down | −2.75% | +0.93% |
| Short IQ2 groups | −2.61% | +0.66% |

**Review failed. Use these results for diagnosis only.** The [run-order control](g01-halo-c8-order-2026-12-12.json) keeps the
same short IQ2 binaries and December 11 inputs. The instrumented
execution still exercises the variant once and is excluded from all
rates. An AR control follows. The four timed MTP executions all
disable the variant. The keeper also samples read-only hardware
monitors about once per second throughout each command. The only
runtime differences between the four commands are the output paths.
Each consumes 8 × 8,192 physical input tokens, chunk 2,048, native
capacity 16,384, no KV reuse, greedy TG128, EOS ignored. The table
uses aggregate tokens divided by core phase seconds.


| Phase | AR | Off 1 | Off 2 | Off 3 | Off 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 1169.91 | 1147.85 | 1138.90 | 1134.23 | 1133.29 |
| Decode | 90.18 | 80.33 | 78.31 | 78.30 | 78.13 |

The keeper records GPU edge temperature, graphics clock, package
power telemetry (PPT) and CPU Tctl. These medians cover seconds
70 to 78 from command start. The earlier interval from 25 to 55
seconds is retained in the JSON. Both intervals use process time.
Neither identifies precise prefill or decode boundaries.

| MTP | PPT W | SCLK MHz | Edge °C | Tctl °C |
| --- | ---: | ---: | ---: | ---: |
| Off 1 | 139.78 | 2896.0 | 80.0 | 88.4 |
| Off 2 | 121.16 | 2820.0 | 79.0 | 79.4 |
| Off 3 | 120.18 | 2847.0 | 78.0 | 78.8 |
| Off 4 | 120.02 | 2822.5 | 78.0 | 78.6 |

**Rejected control.** The frozen reviewer exited 1. Its local replay
failed on the same count assertion. The table above is diagnostic.
All six commands generated exactly the expected 1,024 IDs per run.
All four MTP timings used 92 batch and seven single dispatches.
Off 1 nevertheless advanced 688 batched rows and accepted 329 of
687 proposals. Off 2–4 advanced 687 and accepted 330 of 686. Stream
7 (index 6) accounts for the difference. It took 79 advances, 78
drafts and 49 accepts in Off 1, compared with 78, 77 and 50.
Both histories commit 128 tokens. The logs cannot locate the first
different proposed ID or establish its cause. The other seven streams
have identical per-user counts.

From Off 1 to Off 4, TG falls 2.74% and PP falls 1.27% with the
selector fixed. Off 2–4 have a 0.23% TG range relative to their
minimum. All four middle intervals show PPT near 140 W, while the
last three late intervals show 120–121 W and lower clocks. Temperature
is lower there too. The system exposes automatic GPU performance
selection. The post-run read found no power cap value in the sampled
hwmon interface. A clock correlation cannot identify a firmware limit.
The timing intervals can straddle phase changes.

Do not subtract this drift from other measurements. No variant was
required to see a decline, and the altered speculation counts preclude
a matched-work causal attribution. Before evaluating small gains again,
trace proposal and verifier IDs, logical positions, batch membership and
frontier selection for the affected stream. Align power sampling with
phase boundaries, check repeated controls under sustained load, then
counterbalance the two orders. Keep diagnostic traces out of timing
runs. Preserve the count and output gates.

The keeper retired the failed scope and verified 54 artifact hashes.
Two external scans were empty. The frozen review, stderr and status
remain in `worktrees/g01-unified-qualification/evidence/g01-unified-q2-c8-order-20261212-r1/remote/`.
The postmortem requires the failed verdict and exact mismatch. It
does not replace the original reviewer or authorize another run.

The separate [short AR selector comparison](#why-short-ar-prefill-trails-mtp)
has a different context, binary and runtime. Replaying all 12 C1
timing logs shows a change in PP between the two unmodified AR
controls of −0.27% on Q2 and −0.29% on Q4. The paired AR improvements
are 6.32% and 6.70% on Q2, 6.15% and 6.42% on Q4. The C8 variation
does not measure uncertainty in the C1 tests.

Replay from the roadmap checkout. This verifies the order control
and the five earlier comparisons, including the identity of the
unchanged timing binary, ordered prompts, GPU witness, selector
values, output IDs, proposal counts, elapsed times and release seals.

```sh
runs=../g01-unified-qualification/evidence
python3 tools/qualification/report-g01-c8-inputs.py --order-control "$runs/g01-unified-q2-c8-order-20261212-r1"
```


#### Halo Q2 C8 proposal stability

The December 12 diagnostic isolates one correctness issue in the
predictor. It cannot establish a throughput improvement. The matched
[unprofiled crossover](g01-halo-c8-inputs-2026-12-12.json) still shows
474/544 accepted and 100.42 vs 87.09 AR on the December 4 input, then
330/686 and 79.16 vs 89.33 AR on the December 11 input. Four streams on
the former repeat just two IDs. The target pays for rejected positions
as well as accepted ones. On the second input 99 calls must average
115.79 ms to break even. They averaged 128.72 and 132.62 ms. The
instrumented full-cohort comparison above assigns the largest increase
to the wider target forward.

**Controller audit.** In LIE's composed ROCm engine at `6226944e0`,
`Session::DecodeBatchImpl` sets `batch_drafts = 1` for `vector_mtp`
and skips both `lie_qwen_mtp_batch_choose` and
`lie_qwen_mtp_batch_observe`. See
`adapters/gufo-state/qwen-mtp-predictor-batch-exact-target-edits.json`
and `src/models/qwen_mtp_batch.c`. In this cohort the vector path
proposes one draft whenever eligible. The automatic label in the
earlier runs describes the choice of execution path. It does not show
adaptive width selection. A subsequent predictor catch-up uses retained
hidden rows with successor tokens in `lie_qwen_draft_replay`.
`lie_qwen_decode_finish` commits the retained target prefix. Only an
eager sampled correction can enter the separate correction replay branch
there. The diagnostic observes greedy commits and target widths, with
no sampled cycles or correction replays.

Two external source controls establish design differences. There is no
matched external speed result in this audit.

* [ds4 Qwen3.8](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c#L78130-L78184)
  checks the first token and one or two proposals in a shared pass.
  The automatic second draft needs eight consecutive first-draft hits
  to engage. Exact sampling can need a replacement after rejection.
  The [server switch](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4_server.c#L16039-L16042)
  gates the Qwen speculative batch route on Metal. Its
  [selector](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c#L84296-L84346)
  compares speculative cycle time with plain time times one plus
  acceptance, periodically probing both. This gate excludes the
  tested ROCm platform. The [Qwen prefill contract](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/SPECULATIVE_DECODING.md#L142-L158)
  distinguishes predictor KV and index preparation under SSD streaming
  from resident weights that skip those projections by default.
  This can change prefill cost without generating drafts during prefill.
  The [single-session checkpoint](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c#L78254-L78269)
  preserves recurrent state at each possible acceptance boundary. An
  [exact replacement](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c#L78397-L78414)
  can require another forward step for the replacement token.
  Even on Metal, [server admission](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4_server.c#L14072-L14110)
  excludes requests that ignore EOS from that speculative batch path.
  The LIE C8 trials ignore EOS to ensure the output lengths agree.
  Comparing those trials to ds4 with an MTP flag alone could silently
  compare different algorithms.
* [Gufo batch policy](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/mtp_policy.hpp#L210-L305)
  prices expected retained tokens per millisecond by concurrency and
  context. It includes zero proposals and revisits widths. The
  [engine](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2685-L2724)
  consults that policy for eligible greedy groups. It supports
  [GPU greedy decisions](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2028-L2048)
  and KV-only predictor work. The [Qwen3.8 extension](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/models/qwen38_flash_next/extension.cmake#L1-L16)
  binds this shared family engine. Its [batch forward](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2838-L2886)
  processes the retained chains together. The [ROCm rollback](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/executor_passes.cpp#L1031-L1078)
  can keep the full chain or restore a shorter valid prefix.
  LIE embeds the earlier `f783fedb` with
  local ownership edits. A width-zero experiment must price predictor
  maintenance and transitions as well as a separate pure AR control.

The distinction also applies to the depth setting. In the composed
`Session::PrepareDecode` the ds4 cycle selector requires both
`!defer_head` and no explicit batch width. Setting
`LIE_QWEN_MTP_DS4_DEPTH=2` fixes the eligible singleton policy.
Changing that variable alone cannot enable adaptive multi-user
selection. Each batched replay still enters `MtpForwardBatch`
when the predictor needs to catch up. The pinned `MtpBatchItem`
has no per-item KV-only field. Current Gufo passes
[a per-row proposal flag](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2730-L2741).
For a compatible fused QKV projection and a wholly cache-only batch
it [skips queries, attention and the FFN](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L345-L425).
This is a candidate for an isolated comparison. No benefit for the
fixed-width cohort has been measured from that shortcut.

**Before repair.** The [original trace](g01-halo-c8-drafts-2026-12-12.json)
used the December 11 ordered physical IDs, eight 8,192-token inputs,
chunk 2,048, capacity 16,384, greedy TG128, ignored EOS, no cache and
depth two. All commands completed. The frozen review and its local
replay failed because the reviewer required device picks for every
speculative decision. This was an incorrect assumption. The subsequent
offline audit keeps the failed result and checks host decisions against
the next reference token. All four outputs match, yet there are three
different proposal trajectories.

| Run | Groups | Accepted / offered | Host / GPU decisions | First difference from run 1 |
| --- | ---: | ---: | ---: | --- |
| 1 | 99 | 330 / 686 | 682 / 4 | Control |
| 2 | 99 | 330 / 686 | 682 / 4 | None |
| 3 | 99 | 331 / 685 | 681 / 4 | Group 54, user index 1 at 8267, 11 rejected vs 12620 accepted |
| 4 | 98 | 330 / 686 | 683 / 3 | Group 73, user index 0 at 8293, 33458 accepted vs 532 rejected |

Both first differences have identical group layout and anchor tokens.
The prior groups retained 12 and 11 rows respectively. The earlier
untraced stream-seven mismatch has no equivalent event record to prove
the same cause. Equal accepted totals alone miss the fourth run's change.

**Storage repair.** In the pinned executor `mtp_h` aliases `xn`.
When more than eight predictor rows remain and the remainder modulo
eight differs from one, the old gather bound `tail.inject` to `mtp_h`.
The HC combine writes normalized output to `xn` while other blocks can
still read injection partials there. The
[upstream gather](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L477-L505)
informed the MIT adaptation in `cb4ab43c6`. Gather into `base.inject`
in stream order, skipping self copies. Each selected source index is at
least its destination and later sources strictly increase. The change
adds no buffer and keeps tensor types. The state-access recipe changes
SSD identity to avoid reusing state from the old binding.

The extracted gather under ASan/UBSan exercises 9,837 synthetic layouts
with two through eight sessions. All 8,333 compact cases expose the
alias before the repair (expected exit 1), zero after (exit 0).
The composed recipe check covers both guarded and earlier variants.
Five focused CTests pass in normal and sanitizer builds. LeakSanitizer
under ptrace required an unrestricted host rerun, which passed.
The sentinels detect overlap. They do not measure a GPU race frequency.

**After repair.** The [diagnostic relink](g01-halo-c8-inject-2026-12-12.json)
replaces only the provider batch object, preserving the instrumented
frontend, build ID `6226944e0` and HIP image
`203ce4ed69528f2ac1513fc00303d284f279a8665792113193a826a4e108a32a`.
The binary hash changes. The new reviewer rejects the old traces for
draft variation. Each of four new trials matches the first original
trajectory, including all rejected IDs, 99 groups, 694 per-user
advances and 686 offers. The 1,380 target positions give 1,024 committed
IDs (694 + 330) and 356 rejected positions. No accepted token needs
another target advance in this observed path. All 4,096 emitted IDs
match the reference. This establishes repeatability for this sample
only. The [clean build comparison](#halo-c8-clean-build-after-the-predictor-repair)
below covers Q2 and Q4 timings with AR controls. A controlled timing
comparison of the repair itself and broader quality checks remain open.

All paths below are under `worktrees/g01-unified-qualification/evidence/`.
The upstream file audit is in `g01-mtp-upstream-audit-20261212-r1/`.
The host and relink records are in `g01-unified-mtp-inject-host-20261212-r1/`
and `g01-unified-mtp-inject-build-20261212-r1/`. The two diagnostic
scopes below both have successful external retirement, two empty owned
and KFD scans and 37 and 38 verified hashes respectively. The first
retains review exit 1, the second exit 0. Plans, executable identities,
strong closure and release hashes are in the linked reports. Replay
offline from the unified checkout with the retained evidence.

```sh
python3 tools/qualification/report-g01-c8-inputs.py --draft-trace evidence/g01-unified-q2-c8-draft-trace-20261212-r1
python3 tools/qualification/report-g01-c8-inputs.py --compact-inject evidence/g01-unified-mtp-inject-c8-20261212-r1
```

#### Halo C8 clean build after the predictor repair

The clean development build at `37cad5b94e1632ab085c6c655e3da88d80841f97` uses
the [compact injection repair](#halo-q2-c8-proposal-stability) and
the original December 5 C8 frontend. On each model, replay the December
11 physical prompts and model-specific flags in AR, MTP, MTP, AR order.
Q4 runs first. All eight prompts have 8,192 tokens, chunk 2,048, capacity
16,384, native RoPE, greedy TG128, ignored EOS and no cache reuse.
Q4 reuses the 102,400,491,520-byte encoded backing. Q2 selects no such
backing. The timed binary has no draft trace or dispatch wrapper.
The shared-core phase counters remain on, matching the prior protocol.

PP and TG are aggregate tok/s, dividing 65,536 prompt or 1,024 generated
tokens per trial by their respective phase seconds. Pool token and time
totals over both trials. The table gives MTP relative to AR and counts
per MTP trial. Individual timings expose order effects. Process time
includes startup and retirement outside the phase counters.

| Model | AR PP | MTP PP | AR TG | MTP TG | TG change | Accepted/drafted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 1,157.87 | 1,182.05 | 72.12 | 70.56 | -2.17% | 344/667 |
| Q2 | 1,130.54 | 1,132.51 | 87.26 | 78.26 | -10.31% | 330/686 |

| Trial | PP | TG | Decode calls | ms/call | Process s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 AR-A | 1,128.26 | 71.27 | 135 | 106.42 | 92.85 |
| Q4 MTP-A | 1,176.97 | 70.26 | 94 | 155.04 | 92.27 |
| Q4 MTP-B | 1,187.18 | 70.85 | 94 | 153.75 | 90.13 |
| Q4 AR-B | 1,189.08 | 72.98 | 135 | 103.93 | 93.47 |
| Q2 AR-A | 1,110.09 | 87.03 | 135 | 87.16 | 82.82 |
| Q2 MTP-A | 1,133.08 | 78.08 | 99 | 132.48 | 82.88 |
| Q2 MTP-B | 1,131.95 | 78.44 | 99 | 131.86 | 82.84 |
| Q2 AR-B | 1,151.76 | 87.49 | 135 | 86.70 | 80.13 |

At fixed calls and output length, break-even time is total AR decode
time divided by MTP calls. The difference is the mean cost per call
that MTP would need to save to reach parity for this input and schedule.
Totals below span both trials.

| Model | AR calls | MTP calls | MTP ms/call | Parity ms/call | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 | 270 | 188 | 154.40 | 151.05 | +3.34 |
| Q2 | 270 | 198 | 132.17 | 118.54 | +13.63 |

All 8,192 emitted IDs match their respective archived runs. Per-user
offer and acceptance counts repeat within each pair. The earlier
instrumented Q2 trial observed 292 acceptances among 615 proposals
in 77 eight-user groups, including 76 groups that offered eight drafts.
On those same histories the offline C17 chooser with the initial cost
table, capped at one draft and without exploration or timing updates,
chooses one draft for 22 of the 76 full offers. This checks whether the
existing controller can distinguish inputs. A changed schedule would
alter both the histories and costs. No rate follows from that simulation.

MTP trails AR on both sets of eight inputs. PP changes by
+2.09% on Q4 and +0.17% on Q2.
In each case check both orderings before assigning a prefill effect
to MTP. Two trials per mode cannot isolate hardware drift. These are
same-build mode comparisons. There is no paired timing comparison for
the storage repair itself, C1, sampling or a different engine here.
Exact greedy outputs on these inputs do not establish general task
quality. Keep the throughput investigation open.

**Build and reproduction.** In
`worktrees/g01-unified-qualification/evidence/`, the
`g01-unified-mtp-inject-full-build-20261212-r1/` logs contain
the masked provider, bench and server commands. The provider repeats
the earlier unhandled MXFP4 enum and narrowing warnings. The
`g01-unified-mtp-inject-full-cohort-20261212-r1/` relink matches
the clean bench HIP image. Whole-image equality with the previous
Q8 build failed. The follow-up allocated-section equality check also
failed. In all 46 gfx1151 images the executable code, read-only data
and notes match. Differences include dynamic linking tables, symbols
and debug data. Preserve `relink.exit`, `compare.exit` and the narrower
`code.py` result. The December 11 frontend and the current phase
controls are checked directly. No binary identity across builds is
assumed.

The [full results](g01-halo-c8-clean-2026-12-12.json) retain every trial.
The recorded scope `g01-unified-mtp-inject-full-c8-20261212-r1/`
includes the plan, original logs, reviewer and independent release.
Offline rehearsal used synthetic sensor rows and confirmed rejection
of a changed output. The initial fixture used an obsolete asset key
and the pre-bind rehearsal needed the token hash. An initial read-only
backing check used an undefined path alias. All three are corrected
in the local evidence scripts. The first status request preceded
admission. No duplicate job was submitted. All 62 sealed hashes, the
independent review, local replay and two empty retirement scans pass.
Peak recorded CPU 93.625 °C. Plan `846744d09f747b2e19e7327fe0dd86f57db9536a80be465e31caeaa7e125d74f`.
Bench `68b50c9b4d11499d73c06b6f7a99dc96b702045baf52722e06528451bc708b9c`.
Strong `0250e9fde7589659dec2ec4113ff16261b3e4a0e27e65180855bf0243756f636`.
Release `bb9015312981e9a428ecb16db14e1d4b4d9736c93c44f3f1a4a0afc1de7f5efb`.

```sh
python3 tools/qualification/report-g01-c8-inputs.py --full-inject evidence/g01-unified-mtp-inject-full-c8-20261212-r1
```

#### Halo C8 adaptive MTP verification

**Question.** Does each accepted prediction cost a second ordinary
target step? In the [diagnostic replay](g01-halo-c8-vector-trace-2026-12-12.json)
each greedy request starts at its next uncommitted position. A target
pass covers the anchor and any proposal together. A rejection leaves
the anchor committed. An acceptance advances two positions, so the next
anchor skips the accepted token. The replay verifies this using the
actual group order, member offsets, rollback requests, next reference ID,
completed advances and eight final streams. The host verifier exposes
the decision only. No replacement replay occurs on these greedy paths.
Sampled rejection needs its own accounting.

| Model | Scheduler calls | User advances | Accepted / offered | Positions evaluated | IDs emitted | Seed sizes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q2 | 127 | 962 | 62 / 134 | 1,096 | 1,024 | None |
| Q4 | 99 | 703 | 321 / 622 | 1,325 | 1,024 | 2 to 8 |

Per user, advances + accepted = emitted. Advances + offered = target
positions. Q4 seeded seven arriving groups through individual calls.
The trace counts those separately from scheduler calls. These counts
measure logical rows, with no inference about DRAM bytes or peak bandwidth.

**What differs from the upstream engines.** The
[ds4 selector and Gufo comparison](#halo-q2-c8-proposal-stability)
give source revisions and backend restrictions. In ds4 the Qwen batch
selector on Metal compares the cost of speculation with the cost of
plain decoding times one plus the acceptance probability. Its C1 policy
can chain a second proposal after a streak of eight first-draft hits.
The vector route in LIE does not inherit that C1 setting.
In Gufo `4e65a5962` the
[batch selector](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/mtp_policy.hpp#L210-L305)
chooses a budget for the group. The
[ROCm head](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L707-L730)
returns a token and its confidence. After the stop and lookup checks,
[the greedy batch gate](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2790-L2815)
can drop the last candidate for an individual user below
[0.60](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/mtp_policy.hpp#L18-L29)
before target verification. A rejected token in our trace reveals
nothing about its proposal confidence. A threshold experiment needs
the actual head scores, subset mapping and cost of obtaining them.

LIE's embedded Gufo `f783fedb` plus local edits returns just the greedy
ID in this batch path. At `394d78ea5`, the opt-in
`LIE_DIAG_QWEN_BATCH_COST_AWARE=1` connects `Session::DecodeBatchImpl`
to `lie_qwen_mtp_batch_choose` and `lie_qwen_mtp_batch_observe`.
It can offer zero or one draft per eligible user. Width changes and
changes in group size skip updating the timing estimate on the transition.
The trace includes those observations. Both models changed in both
directions with eight eligible users. The other route keeps one draft
when eligible. Only the diagnostic binary emits draft events and control
observations. Its times below are host intervals with tracing overhead.

| Model | Drafts per user | Eight-user groups | Target bracket median ms | Whole observation median ms | Outside target median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | 0 | 101 | 86.14 | 89.95 | 3.73 |
| Q2 | 1 | 10 | 126.56 | 141.12 | 14.93 |
| Q4 | 0 | 6 | 130.91 | 135.79 | 4.76 |
| Q4 | 1 | 64 | 133.65 | 148.44 | 14.54 |

Compute the outside interval per observation before taking its median.
It includes preparation, predictor work, completion and logging.
The adaptive decision selects a different population at each width.
These are neither isolated kernel timings nor a random assignment.
The larger Q2 target interval warrants attention even if the predictor
gets cheaper. The groups with zero proposals still maintain predictor
state through `DraftCatchUpBatch` and `MtpForwardBatch`. This route
runs the predictor body including attention and FFN even when no head
is needed. Gufo can skip that work on a compatible KV-only group.
The [historical Q2 predictor descriptors](../MTP-GUFO-COMPATIBILITY-2026-10-18.md)
show Q8_0 Q/K/V with the same 2,560 input columns. Confirm stacking on
the actual loaded model before relying on a KV subview. Preserve index
pooling, position and rollback. Invalidate the unused residual until a
full body recomputes it from retained hidden rows. Test a return to
one proposal, a single remaining user and snapshot restore independently.
The [earlier replay contract](../../reference/STATE.md#opt-in-qwen-predictor-cache-replay)
already defines residual validity and rewind checks. Reuse those C17
rules. Turning on that entire experiment would also change prefill and
snapshot compatibility, confounding a decode-only comparison.

**Untraced Q2 control.** The [mirrored comparison](g01-halo-c8-vector-cost-2026-12-12.json)
uses two sets of eight original prompts, 8,192 physical IDs per user,
chunk 2,048, capacity 16,384, greedy TG128, native RoPE, ignored EOS and
no cache reuse. Each trial starts a fresh process with zero warmups.
The December 11 mixed inputs match the first 65,536 IDs of the diagnostic
corpus. The December 4 set has four output streams with only two distinct
IDs. Three repeat exactly every two positions. The fourth matches at
124 of 126 offsets. The sets are historical inputs, with no claim about
representative agent traffic. Match outputs within each set only.
Each direction compares AR, fixed MTP and adaptive MTP. The second
direction reverses all six cases. PP and TG use core phase time in
aggregate tok/s. Pool summed tokens over summed phase time across both
trials. Proposal counts also sum both trials.

| Cohort | Mode | PP | TG A | TG B | Pooled TG | TG vs AR | Accepted/drafted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | AR | 1,160.06 | 89.98 | 87.72 | 88.84 | Control | None |
| Mixed | Fixed MTP | 1,133.69 | 78.15 | 78.17 | 78.16 | -12.02% | 660/1372 |
| Mixed | Adaptive MTP | 1,137.86 | 83.21 | 83.22 | 83.21 | -6.33% | 124/268 |
| Repetitive | AR | 1,176.92 | 86.97 | 87.11 | 87.04 | Control | None |
| Repetitive | Fixed MTP | 1,125.83 | 101.14 | 98.91 | 100.01 | +14.90% | 948/1088 |
| Repetitive | Adaptive MTP | 1,157.22 | 98.24 | 98.75 | 98.50 | +13.16% | 920/1052 |

At each observed schedule, parity is the total AR decode time for
2,048 emitted IDs divided by that schedule's call count. This is a
cost budget at unchanged acceptance and batch packing. It cannot
predict a different schedule. Both columns use decode phase time.

| Cohort | Mode | Calls | ms/call | Parity ms/call | Target positions |
| --- | --- | ---: | ---: | ---: | ---: |
| Mixed | AR | 270 | 85.38 | Control | 2,048 |
| Mixed | Fixed MTP | 198 | 132.34 | 116.43 | 2,760 |
| Mixed | Adaptive MTP | 254 | 96.90 | 90.76 | 2,192 |
| Repetitive | AR | 270 | 87.14 | Control | 2,048 |
| Repetitive | Fixed MTP | 162 | 126.40 | 145.24 | 2,188 |
| Repetitive | Adaptive MTP | 166 | 125.26 | 141.74 | 2,180 |

On the mixed inputs, one fixed MTP trial advances users 694 times.
The verifier evaluates 686 extra positions together with those anchors.
It accepts 330 (48.1%) and discards 356. The 1,024 committed tokens
cost 1,380 target positions. Fewer scheduler calls (99 versus 135)
cannot offset the higher mean time per call. Adaptive MTP increases
throughput by 6.46% over fixed MTP but still needs to save 6.13 ms
per call at its observed schedule to match AR. On the repetitive inputs,
fixed MTP accepts 474 of 544 offers (87.1%) per trial, reducing calls
to 81. No per-token bandwidth estimate is needed for either comparison.

Adaptive TG versus fixed in A / B order is +6.47% / +6.45%
on mixed and -2.87% / -0.15% on repetitive inputs. Against AR
the respective pairs are -7.53% / -5.13% and +12.96% / +13.36%.
The adaptive route fails the predeclared requirement to exceed both
controls in both orders beyond control spread. Keep it off by default.
The pooled PP changes against AR for fixed / adaptive are
-2.27% / -1.91% on mixed and -4.34% / -1.67% on repetitive
inputs. Two trials per mode do not isolate startup, clock drift or
a causal prefill difference. All 12,288 greedy IDs match the archived
references. Task quality, sampling, C1 and Q4 timing with this option
remain unqualified.

**Reproduction.** Both binaries retain the build ID of `37cad5b94`
and its HIP image. Only the provider engine object was replaced
to test `394d78ea5` with the historical C8 frontend. The trace binary
links an additional observer. The linked JSON files record the bench,
object and device image identities. CPU checks and masked relinks are
under `evidence/g01-unified-mtp-price-20261212-r1/` in the unified
worktree. The initial CPU build included two unavailable provider
targets. Seven focused tests passed three times normally and with
ASan/UBSan and leak detection outside ptrace. The recipe check passed.
The masked relink retains the libcrypto version warning. A shadowed
variable in the diagnostic review fixture and a delimiter error in the
local timing preparation were fixed before admission.

Both windows closed with successful independent reviews, local replay
and two empty external scans each. The trace has 26 verified artifacts.
The timed run has 87 and a peak CPU reading of 91.625 °C.
The plans and closure hashes are recorded in the corresponding reports.
The checks in `evidence/g01-c8-vector-replay-20261212-r1/` also reject
changed widths, contexts, row counts, omitted or duplicated observations
and wrong acceptances on both models. Replay from the unified checkout
with the retained evidence.

```sh
python3 tools/qualification/report-g01-c8-inputs.py --vector-trace evidence/g01-unified-mtp-price-trace-c8-20261212-r1
python3 tools/qualification/report-g01-c8-inputs.py --vector-cost evidence/g01-unified-mtp-price-q2-c8-20261212-r1
```

#### Halo vector predictor KV maintenance

This [diagnostic](g01-halo-c8-vector-kv-2026-12-12.json) tests one part
of the [Gufo comparison](#halo-q2-c8-proposal-stability). In a greedy
batch with zero proposals the predictor still needs to record each
known token for a future round. The old path computed an attention
output and feed-forward output that no head consumed. The opt-in path
uses the original Q8_0 K/V rows, preserves the indexer and its pooling
order and skips the predictor's query, attention output and feed-forward
work. The main model still processes each anchor.

Build `25eb42d45` in the unified checkout enables the experiment with
both `LIE_DIAG_QWEN_BATCH_COST_AWARE=1` and
`LIE_DIAG_QWEN_BATCH_KV_ONLY=1`. Both default off. The pinned historical
C8 frontend and trace observer match the earlier control. Each diagnostic
matches its own parent HIP image, but the two builds have different
image hashes. This comparison checks correctness and selection only.
Inputs and target references are the December 11 mixed cohort above.
A compact group may catch up on multiple previously committed rows per
user. Re-entry counts a proposing group immediately after a compact one.

| Model | Compact groups | Catch-up rows | Resumed proposal groups | Accepted / offered | Target positions | Output IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 103 | 851 | 8 | 62 / 134 | 1,096 | 1,024 |
| Q4 | 9 | 87 | 4 | 321 / 622 | 1,325 | 1,024 |

All 756 proposals including the rejected IDs match the earlier trace
at the same user and prefix. Both decision hashes match. Neither trace
has a replacement replay. For Q2, 962 user advances plus 62 accepted
tokens yield 1,024 IDs. Adding all 134 proposed rows to the same 962
advances explains all 1,096 target positions. The extra 72 positions
are rejected proposals. For Q4, 703 advances plus 321 accepted tokens
yield 1,024 IDs. There were 301 rejections.

Among complete eight-user groups with zero proposals the median host
interval outside the target changed from 3.73 to 1.49 ms for Q2
(101 groups) and from 4.76 to 1.67 ms for Q4 (six groups). This
interval includes logging and synchronization. The target bracket
itself was 86.14 and 86.17 ms on Q2. With one proposal per user the new
Q2 trace spent a median 126.52 ms inside the target and 142.15 ms on
the entire observation (ten groups). The 2.24 ms difference in the
zero-proposal observations alone cannot establish recovery of the
6.13 ms per-call budget in the previous untraced study. The populations
and timers differ. All 26 artifact hashes, independent review, local
replay and external process and KFD checks passed. Maximum observed
CPU temperature was 93 °C.

The trace verifies logical rows and greedy decisions. It cannot measure
weight traffic. No confidence gate or prefill change is included. This
test leaves sampling, external cache restore and C1 unqualified. Compare
untraced off/on runs from one build before attributing a speed change.
Keep AR and fixed MTP controls, the reversed order, both input sets
and the existing quality gates.

Seven focused CPU tests passed three times normally and with ASan/UBSan.
Guard composition, syntax, a full masked provider, bench and server build
passed. The offline KV check initially missed a duplicate group in
isolation. It now rejects that fixture. A status query before the
admission file existed returned 1. The original submit stayed active
and a later query confirmed admission. Local logs in the unified checkout
are under `evidence/g01-unified-vector-kv-20261212-r1/`,
`evidence/g01-unified-vector-kv-build-20261212-r1/` and the diagnostic
scope below.

```sh
python3 tools/qualification/report-g01-c8-inputs.py \
  --vector-kv evidence/g01-unified-mtp-price-trace-c8-20261212-r1 \
  evidence/g01-unified-vector-kv-trace-c8-20261212-r1
```

#### Halo Q2 C8 predictor maintenance cost

The [December 12 comparison](g01-halo-c8-kv-cost-2026-12-12.json)
measures the cost of the [KV-only change](#halo-vector-predictor-kv-maintenance)
without tracing. All 16 trials use the same uninstrumented build
`25eb42d45` with the historical cohort frontend. Eight users each get
8,192 physical input tokens, chunk 2,048 and 128 greedy output IDs at
capacity 16,384. Prefix reuse is off. KV-only refers to internal predictor
maintenance on a zero-draft batch. It leaves prefix reuse settings alone.

The second order reverses all eight trials. Each PP and pooled TG value
divides total tokens by total phase seconds over both trials, in tok/s.
Counts span both orders. Use the individual trial rates to see drift.
Four users in the repetitive set emit just two distinct IDs each.
This is a performance control with unusually predictable output.

| Cohort | Mode | PP | TG A | TG B | Pooled TG | TG vs AR | Accepted/drafted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | AR | 1,162.98 | 89.87 | 87.90 | 88.87 | Control | None |
| Mixed | Fixed MTP | 1,134.08 | 78.19 | 78.08 | 78.13 | -12.08% | 660/1372 |
| Mixed | Adaptive MTP | 1,139.90 | 85.04 | 84.21 | 84.62 | -4.79% | 124/268 |
| Mixed | Adaptive KV-only | 1,133.45 | 84.80 | 84.65 | 84.73 | -4.66% | 124/268 |
| Repetitive | AR | 1,176.46 | 86.98 | 87.66 | 87.32 | Control | None |
| Repetitive | Fixed MTP | 1,163.12 | 101.57 | 99.04 | 100.29 | +14.85% | 948/1088 |
| Repetitive | Adaptive MTP | 1,156.90 | 97.99 | 98.37 | 98.18 | +12.44% | 920/1052 |
| Repetitive | Adaptive KV-only | 1,157.32 | 98.05 | 98.63 | 98.34 | +12.62% | 920/1052 |

| Cohort | Mode | Calls | ms/call | AR parity ms/call | Target positions | TG spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | AR | 270 | 85.35 | Control | 2,048 | 2.24% |
| Mixed | Fixed MTP | 198 | 132.38 | 116.39 | 2,760 | 0.13% |
| Mixed | Adaptive MTP | 254 | 95.29 | 90.73 | 2,192 | 0.99% |
| Mixed | Adaptive KV-only | 254 | 95.16 | 90.73 | 2,192 | 0.18% |
| Repetitive | AR | 270 | 86.87 | Control | 2,048 | 0.77% |
| Repetitive | Fixed MTP | 162 | 126.06 | 144.78 | 2,188 | 2.55% |
| Repetitive | Adaptive MTP | 166 | 125.66 | 141.29 | 2,180 | 0.39% |
| Repetitive | Adaptive KV-only | 166 | 125.46 | 141.29 | 2,180 | 0.58% |

On mixed input, fixed MTP saves 72 scheduler calls but incurs 712 rejected
positions over two trials. At this observed schedule, parity with AR would
require **15.99 ms less per call** on average. Accepted drafts retire in the
original target batch. The [stage trace](#halo-c8-target-rows-and-serial-completion)
shows why processing more positions per call costs time even when the
scheduler issues fewer calls. The repetitive case keeps 948 proposals and
rejects 140. This reverses the throughput ranking on the same binary.
Neither cohort measures a physical bandwidth limit.

The predeclared test requires the KV-only arm to beat each control in
both orders by more than that control's spread (max/min minus one).
Its pooled PP loss against adaptive must stay within the adaptive PP
spread. On mixed input its TG changes by −0.27% and +0.53% against
adaptive (spread 0.99%). On repetitive input it gains 0.07% and 0.26%
(spread 0.39%). Pooled PP changes by −0.57% and +0.04% respectively,
within the two PP spreads of 1.17% and 0.05%. Neither case passes TG.
Leave both options off. Output equality protects this greedy fixture.
Task quality and other sampling modes remain separate gates.

**Replay.** From the roadmap checkout run the following against the
unified worktree's closed inventory.

```sh
python3 tools/qualification/report-g01-c8-inputs.py --kv-cost \
  ../g01-unified-qualification/evidence/g01-unified-vector-kv-q2-c8-20261212-r1
```

All 16,384 output IDs and 111 artifact hashes match. Reviewer,
independent post-release checks and local replay passed. The first
reporter invocation incorrectly required the periodic CPU reading
to stay below the maximum of a separate live guard stream. Trial
`mtp-dec11-compactb` recorded 87.000 °C and 86.875 °C respectively.
The corrected report validates both streams against 100 °C and retains
both maxima. The campaign peak was 94.250 °C. Nothing was rerun or
removed. Regression checks cover both orderings of the sensor readings,
the limit, missing samples, paired throughput gates and control drift.

Plan `64264c0c739b3792630e83e80c0133fd6b737f20ef546cc986d12a412380b3b7`.
Bench `02f259d17b21b11a8005e7ce399f76c0ec989bd7222347e5292a8bfa9693aaed`.
Strong `7056104b2d5ebf0a2e606deb2d6a3b28c4139088b7071887b62248e503bb5729`.
Release `de4ab8652b8e25edbf40e5257700ce34460e6fc0563d3631973c7f779ece1ace`.

#### Halo C8 draft confidence

The [fixed greedy trace](g01-halo-c8-confidence-2026-12-12.json) tests
the hypothesis that many rejected proposals can be identified before
running the target. It observes both original models on the December 11
mixed cohort. It never removes a proposal. Instrumentation invalidates
timing. The [separate uninstrumented comparison](#halo-q2-c8-predictor-maintenance-cost)
measures Q2 with the same physical inputs.

Gufo `4e65a5962` uses [different thresholds](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/mtp_policy.hpp#L18-L29)
for different decisions. For greedy grouped speculation a score below
0.85F can stop extending the chain. For a jointly planned batch a score
below 0.60F can also [remove the final proposal](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/engine.cpp#L2790-L2815)
after stop and lookup handling. The shared target then verifies the
retained chains. The [ds4 Metal controller](#halo-q2-c8-proposal-stability)
instead compares the observed costs of entire cycles. Neither source
comparison establishes a matched external performance measurement.

The isolated diagnostic at `0c830c770` instruments the greedy vector
head of `25eb42d45`. It keeps the original argmax and ID remapping.
The numerical leaf derives from the MIT Gufo confidence reduction.
Q2 uses 460 subset and 221 full-vocabulary scores. Q4 uses 272 and
367. The subset normalizes over 99,328 logits and the full head over
248,320. The 16 and 10 winning table entries respectively pass the
device mapping check. Match the head's winning ID and base position
to the corresponding target commit. Keep scalar proposals separate.

| Model | All accepted / offered | Vector accepted / scored | Scalar accepted / unscored | Below 0.60F rejected | Below 0.60F accepted | At or above 0.60F accepted / scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 330 / 686 | 327 / 681 | 3 / 5 | 242 | 72 | 255 / 367 |
| Q4 | 344 / 667 | 333 / 639 | 11 / 28 | 218 | 75 | 258 / 346 |

Q2 commits 694 anchors plus 330 verified proposals in 99 scheduler
calls. The target evaluates 1,380 positions. Q4 commits 680 plus 344
in 94 calls and evaluates 1,347 positions, including startup groups
seeded individually. Both traces have zero correction replays and match
all 1,024 reference IDs per model. The saved per-row records distinguish
accepted target rows from predictor state maintenance.

**Eight-row boundary.** Hold arrivals, positions and subsequent proposals
fixed and remove only vector proposals below 0.60F. At eight users, Q2
would retain 949 of 1,231 rows in 77 groups (9–15 per group), Q4 would
retain 851 of 1,103 in 69 groups (10–16). No full cohort drops to eight
rows. Across all group sizes only 3 of 86 wide Q2 groups and 3 of 80
wide Q4 groups cross that boundary. The filter can reduce row work while
leaving two slices for operators limited to eight rows. Actual scheduling
would change, including the need to recover accepted tokens forgone.
This calculation cannot establish a speedup or predict a launch count.
Check the mixed-width target path and the cost of scoring before any
promotion. Keep current defaults.

**Checks.** Before model execution on gfx1151, all 18 fixed-logit cases
passed against FP64 with maximum absolute error 1.921e-8. Three invalid
layouts were refused. Ten synthetic corruptions of the reviewer inputs
were rejected locally. The initial local summary printer assumed every
phase specified its exit list. The launcher uses zero by default and the
unchanged plan passed validation. The two independent joins agree on all
1,320 scores. Peak recorded CPU 94.125 °C. All 32 artifact hashes, the
review, independent replay and two empty retirement scans pass.

From the unified checkout, reproduce the offline checks with the closed
scope below. The private masked build and command receipts are under
`evidence/g01-unified-vector-confidence-20261212-r1/`.

```sh
tool=tools/qualification/qwen-mtp-confidence
python3 -B "$tool/test_analyze.py"
python3 -B "$tool/report.py" evidence/g01-unified-confidence-trace-c8-20261212-r1 \
  3230517238471c94c0bc5705e45246b63235384204e6a6ffa5a768a882971ee5
```

Bench `cb2d47fede4dafdc962485425aa76e389a6d7a4db85ce450acb4fa0f123ef153`.
Strong `c2088b1378dfb6e45d7d04954d2e83f9f72deade9e024e43f1b446457d45b41d`.
Release `192c8bf2cd2a891d74b72c539e6ff7e5f960b12e2629d2c44b2eef44e506400e`.

#### Halo C8 applied draft filter

The [applied filter trace](g01-halo-c8-filter-2026-12-12.json) tests
the single greedy proposal case of the [Gufo gate](#halo-c8-draft-confidence)
at LIE `77b40bd85`. The current head returns its winning ID and top
probability. A vector candidate below 0.60F leaves just the initial
token (anchor) for that user. The predictor has already caught up to
that anchor. Other sessions keep their own widths. Scalar heads remain
unscored. This experiment excludes chain extension, sampling and the
separate adaptive price selector. It does not import Gufo's full controller.

The unfiltered rows below come from the earlier
[score trace](g01-halo-c8-confidence-2026-12-12.json). The two frozen
plans have identical physical inputs and reference outputs. Both use
eight 8,192-token prompts, 2,048-token chunks and 128 generated IDs per
user. Use these instrumented runs only for logical work and parity.

| Model | Gate | Calls | Anchors | Offered | Accepted | Rejected | Target positions | Acceptance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | Off | 99 | 694 | 686 | 330 | 356 | 1,380 | 48.10% |
| Q2 | On | 108 | 745 | 399 | 279 | 120 | 1,144 | 69.92% |
| Q4 | Off | 94 | 680 | 667 | 344 | 323 | 1,347 | 51.57% |
| Q4 | On | 103 | 731 | 404 | 293 | 111 | 1,135 | 72.52% |

Anchors plus accepted drafts equal 1,024 committed tokens in each row.
Anchors plus offered drafts equal the number of positions processed by
the target. A rejection therefore costs a position even in a shared pass.
`Session::DecodeBatchImpl` groups the chains in `ForwardBatch`, then
`lie_qwen_decode_finish` retains the verified prefix. `Rollback` can
return immediately for a complete match or restore state for the retained
prefix. Calling it does not by itself imply a repeated forward pass.
The sampled eager replacement in `src/models/qwen_session_control.c`
never ran here. Predictor catch-up on prior hidden states is separate.
These counts do not measure memory traffic.

On Q2 the gate removed 339 proposals, including 82 matching the following
reference ID. On Q4 it removed 312, including 76 matches. Subsequent
positions change, so subtracting the discarded matches from the original
acceptances would give a wrong count. The actual reduction in accepted
tokens was 51 for each format. Every full group still exceeded eight
positions, over 83 Q2 groups and 72 Q4 groups. Acceptance rose while
both formats required more calls. Timing must include the probability
reduction and the cost of those calls.

The 18 HIP numerical checks and three invalid-layout refusals passed.
All 2,048 output IDs matched, with zero eager correction replays.
Peak CPU readings were 93.25 °C on Q2 and 91.375 °C on Q4. The keeper
sealed 32 files and both external retirement scans were clear. Before
admission a synthetic rehearsal failed because an archived input carried
an earlier build identity. The offline fixture now uses its own archived
identity. The model reviewer still checks the exact new binary. Seven
synthetic corruptions were refused. In the unified qualification worktree
at `ee51f5049` or later run the following check on the retained scope.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/report.py --filtered \
  evidence/g01-unified-filter-trace-c8-20261212-r1 \
  3c680bfd86a870bc5d23db6d2ff3ecb1cb32eefa11d27c1e9f1b276ebd14e1c6
```

#### Halo C8 target partitions and Q8 staging

The [pass replay](g01-halo-c8-filter-widths-2026-12-12.json) reconciles
every `LIE_QWEN_MTP_BATCH_WITNESS` with the corresponding target commits.
Scalar calls include initial Q4 seeding and the tail. Each vector pass
contributes one partition per eight positions, rounded up, for an
operator using the eight-position split.

| Model | Gate | Scalar calls | Vector passes | Vector positions | Passes over 8 | Partitions at 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q2 | Off | 7 | 92 | 1,369 | 86 | 178 |
| Q2 | On | 8 | 100 | 1,131 | 89 | 189 |
| Q4 | Off | 36 | 86 | 1,283 | 80 | 166 |
| Q4 | On | 39 | 92 | 1,066 | 83 | 175 |

This explains a limit of pruning by individual probability alone.
At eight active users even one retained draft requires a second
partition. Narrower passes can **increase** the total partition count.
Check the actual widths and cost before adopting a policy. The partition
count is arithmetic. It predicts neither kernel dispatches for a fused
operator nor bandwidth. At `77b40bd85` the relevant examples are
`DenseBatch` for K6144/M2560 Q8 outputs and the Q2 expert down loop in
`MoeBatch`. The latter runs after the wide IQ2 gate/up. It does not
describe Q4 routed down.

Gufo `4e65a5962` also [uses an eight-row block](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L15-L24)
for selected operations. Its [wide Q8 path](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L786-L867)
can reuse the staged input on matching source and shape, and admits
32-row chunks for many more output shapes. Its [routed reuse](https://github.com/gufo-org/gufo/blob/4e65a596212dcc9e19c7918fc7c02923432e6202/src/families/qwen/qwen4exp_engine/rocm/batch.cpp#L926-L970)
specifically checks Q4_K or Q5_K gate/up. Transferring that check would
not cover IQ2_XXS. Reusing an input requires validating its lifetime
and contents across scratch writes. Grid equality alone is insufficient.

The [separate Q8 replay](g01-halo-c8-q8-staging-2026-12-12.json) uses the
earlier instrumented Q2 AR and fixed MTP capture. It verifies all
submitted kernel counts and sums in 16 full passes per mode. It is
independent of the filtered trace.

| Target | Positions | Q8_1 pack calls | Pack ms | Q8 projection ms |
| --- | ---: | ---: | ---: | ---: |
| AR | 8 | 489 | 0.867 | 22.370 |
| Fixed MTP | 16 | 633 | 1.398 | 27.312 |

These are mean kernel sums per target pass. The 5.473 ms increment
splits into 0.531 ms of activation packing and 4.942 ms of projections.
The entire measured quantizer kernel time is small against the
[target increase](#halo-c8-target-rows-and-serial-completion).
The [isolated K6144 output tile](#halo-q2-c8-target-q8-output)
already produced opposing changes across orders on original Q2.
Neither shape reuse nor that tile alone has demonstrated recovery.
No calibrated DRAM measurement is available.

Run the width replay from `worktrees/g01-unified-qualification` at
`ed1a5e118` or later and the staging replay from the roadmap checkout.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/compare.py \
  evidence/g01-unified-confidence-trace-c8-20261212-r1 \
  evidence/g01-unified-filter-trace-c8-20261212-r1
python3 -B tools/qualification/report-g01-c8-rollback.py --q8-staging \
  ../g01-unified-qualification/evidence/g01-unified-halo-c8-mtp-phase-20261212-r1
```

#### Halo Q2 C8 filter timing

The [untraced comparison](g01-halo-c8-filter-cost-2026-12-12.json)
measures the cost of the [applied filter](#halo-c8-applied-draft-filter).
One HIP build at `77b40bd85` runs all four modes. The binary SHA256
is `25a1043803e89b2aae39169c44c61767ebb2618e4d38cb43d98553bd8a71477a`.
The adapter uses the pinned Gufo engine with local changes. This test
isolates the greedy confidence rule on a fixed one-draft path. The adaptive
control chooses whether to draft. Neither arm reproduces the complete
upstream policy.

Each trial uses eight original Q2 prompts of 8,192 physical tokens,
chunk and capacity 2,048, context 16,384, 128 greedy outputs per user,
EOS ignored and prefix reuse off. Eight combinations of cohort and mode
run once each and then in reverse, without a warmup. A and B are the
two orders. Mixed means the December 11 inputs. Repetitive means the
December 4 inputs, with four users producing just two distinct IDs each,
three of them alternating. These are aggregate tok/s. Pooled PP and TG
divide 131,072 and 2,048 tokens respectively by their total phase times
in seconds over both trials. Counts span both trials. Drafts excluded
before target verification do not enter the accepted/drafted denominator.

| Cohort | Mode | PP | TG A | TG B | Pooled TG | TG vs AR | Accepted/drafted |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | AR | 1,161.00 | 90.01 | 88.07 | 89.03 | Control | None |
| Mixed | Fixed MTP | 1,132.18 | 78.71 | 78.63 | 78.67 | -11.64% | 660/1372 |
| Mixed | Adaptive MTP | 1,138.09 | 84.70 | 83.95 | 84.32 | -5.28% | 124/268 |
| Mixed | Filtered MTP | 1,131.67 | 85.46 | 84.50 | 84.98 | -4.55% | 558/798 |
| Repetitive | AR | 1,180.33 | 87.93 | 87.59 | 87.76 | Control | None |
| Repetitive | Fixed MTP | 1,154.92 | 102.30 | 99.86 | 101.06 | +15.16% | 948/1088 |
| Repetitive | Adaptive MTP | 1,158.19 | 99.24 | 98.67 | 98.95 | +12.75% | 920/1052 |
| Repetitive | Filtered MTP | 1,156.34 | 98.72 | 98.22 | 98.47 | +12.20% | 852/916 |

| Cohort | Mode | Calls | ms/call | AR parity ms/call | Target positions | TG spread |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | AR | 270 | 85.20 | Control | 2,048 | 2.20% |
| Mixed | Fixed MTP | 198 | 131.48 | 116.18 | 2,760 | 0.10% |
| Mixed | Adaptive MTP | 254 | 95.62 | 90.57 | 2,192 | 0.90% |
| Mixed | Filtered MTP | 216 | 111.58 | 106.50 | 2,288 | 1.14% |
| Repetitive | AR | 270 | 86.43 | Control | 2,048 | 0.39% |
| Repetitive | Fixed MTP | 162 | 125.09 | 144.05 | 2,188 | 2.44% |
| Repetitive | Adaptive MTP | 166 | 124.68 | 140.58 | 2,180 | 0.58% |
| Repetitive | Filtered MTP | 174 | 119.53 | 134.12 | 2,112 | 0.52% |

With the same output count, AR parity is the time available per call
at the AR rate, given the observed number of calls. On mixed input the
filter changes pooled TG by +8.02% against fixed MTP,
+0.77% against adaptive MTP and -4.55% against AR.
The mean call is shorter and calls rise from 99 to 108 per trial.
The filtered path spends 111.58 ms per call across both orders.
It would need 106.50 ms at that call count to tie AR.
Both orders reproduce the mixed fixed and filtered diagnostic counts.
Timing includes prediction, verification and finalization. The separate
[phase trace](#halo-c8-target-rows-and-serial-completion) isolates where
the fixed path spends time. No DRAM bandwidth estimate follows from these counts.

On repetitive input the corresponding changes are -2.56%,
-0.49% and +12.20%. Keep the filter opt-in.
The preregistered gate requires a TG gain over each control in **both**
orders exceeding that control's spread (maximum divided by minimum
minus one). The PP guard allows a pooled loss against fixed MTP only
within that control's PP spread. Mixed PP misses this guard by a small
margin with a 0.04495% loss against a 0.04081% spread. Repetitive PP
passes with a 0.123% gain against a 0.035% spread. Scoring runs
after prefill. These two observations per mode cannot establish a causal
effect on PP or a general quality result. All 16,384 greedy output IDs
matched their references. Q4 has a diagnostic trace only in this comparison.

Plan `e24f26ad4cd17605f7e427524c8933fb13517e7d8e7ec82c5c9030262e4c272d`.
Peak CPU 91.25 °C across both recorders. Independent review, the
111 artifact hashes, local replay and two retirement scans passed.
Strong closure `0274e9dea6c5f793ef2d97128d8bd59363d8592ef41dae15d3725511c7d685ca`,
release `7332b67bce503bb047c4df2e2ba286cf406643998841d1c6b5663a7da4fab1c6`.
Replay from the roadmap checkout with the captured sibling directory.

```sh
python3 -B tools/qualification/report-g01-c8-inputs.py --filter-cost \
  ../g01-unified-qualification/evidence/g01-unified-vector-filter-q2-c8-20261212-r1
```

#### Halo C8 target cost by width

The [December 12 target intervals](g01-halo-c8-target-widths-2026-12-12.json)
use the same host observer and physical inputs from four closed trace
windows. The columns count target positions across **eight active users**.
Each cell shows median milliseconds per shared forward and the number of
calls in parentheses. A dash means no sample. Preserve the observed
widths, including single samples. In particular there is no nine-position
Q2 measurement at full occupancy.

| Model | Policy | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | Adaptive | 86.14 (101) | — | — | — | — | — | — | 124.53 (1) | 126.56 (10) |
| Q2 | Adaptive KV-only | 86.17 (101) | — | — | — | — | — | — | 124.16 (1) | 126.52 (10) |
| Q2 | Fixed | — | — | — | — | — | — | — | 124.22 (1) | 126.55 (76) |
| Q2 | Filtered | — | — | 100.96 (6) | 105.00 (15) | 109.06 (30) | 114.18 (17) | 118.63 (11) | 124.66 (2) | 126.15 (2) |
| Q4 | Adaptive | 130.91 (6) | — | — | — | — | — | — | 129.91 (1) | 133.65 (64) |
| Q4 | Adaptive KV-only | 130.96 (6) | — | — | — | — | — | — | 130.25 (1) | 133.84 (64) |
| Q4 | Fixed | — | — | — | — | — | — | — | 130.61 (1) | 134.09 (68) |
| Q4 | Filtered | — | 102.86 (1) | 106.96 (5) | 113.08 (7) | 117.01 (26) | 122.29 (19) | 125.50 (11) | 131.53 (3) | — |

The clock starts after planning the packed offsets and stops at entry
to batch completion, after the target stream synchronizes. It includes
host submission, staging and any outstanding work on that stream. Each
group repeats the timestamps on every user row. The replay counts the
interval once, checks that the rows agree, and excludes scalar and
partial cohorts. The reports include min, max and median absolute
deviation. These diagnostic observations come from distinct executions
and different generated positions. They cannot establish a controlled
per-kernel speedup or a throughput claim.

The Q2 eight-position adaptive target is cheaper than the wider ones.
The earlier [Q2 operator replay](#halo-q2-routed-down-replay) saved only
0.38 ms at sixteen positions by removing the slice boundary. The extra
dot products remain. Assigning the entire target increase to the second
launch would therefore overstate the opportunity.

Q4 shows an inversion. The eight-position adaptive step is more
expensive than most filtered groups at ten to fourteen positions.
Both variants of predictor maintenance show it. In the composed provider
at `77b40bd85`, `Executor::ForwardBatch` excludes every MTP-enabled
session from `ordinary_ar`. With eight anchors and no draft, the narrow
Q4 branch of `MoeBatch` therefore visits each user separately. More
than eight positions can use the wide route. The following comparison changes
only expert dispatch for complete groups where the existing C17
controller chose zero drafts. The predictor still needs its own state.

Replay in the unified qualification checkout.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/target_widths.py evidence
```

#### Halo Q4 zero-draft target

[Dispatch and decision replay](g01-halo-c8-plain-q4-2026-12-12.json)
covers the original Q4 C8 adaptive greedy path at `301952cbd`.
Eight users each start with 8,192 distinct-position corpus tokens,
chunk 2,048, capacity 16,384, TG128, cache off. C17 already decides
whether to propose another token. When it assigns zero proposals to
the group, all rows contain only the current target token. The opt-in
`LIE_DIAG_QWEN_BATCH_Q4_PLAIN=1` lets those rows share the existing
narrow Q4 expert work, keeping predictor state maintenance intact.
The switch defaults off. It leaves groups containing proposals alone.

| Diagnostic | Q4 control | Q4 candidate | Q2 exclusion with switch on |
| --- | ---: | ---: | ---: |
| Proposed / accepted | 622 / 321 | 622 / 321 | 134 / 62 |
| Scheduler calls | 99 | 99 | 127 |
| New dispatch groups / layer visits | 0 / 0 | 9 / 432 | 0 / 0 |
| Full groups, 8 positions | 6 | 6 | 101 |
| Median target ms, 8 positions | 130.91 | 107.49 | 86.07 |
| Full groups, 16 positions | 64 | 64 | 10 |
| Median target ms, 16 positions | 133.76 | 133.56 | 126.35 |

The six full Q4 groups at width eight take 130.69–131.58 ms in the
control and 106.92–108.30 ms with grouping. The median drops 17.89%.
Three smaller groups also use the new path. Each reached all 48 layers.
The decision sequence matches across the Q4 pair. This gain affects
only a fraction of the 99 calls. The target intervals include host
synchronization. Use the separate timing run for aggregate rates.

All 3,072 greedy output IDs match the respective archived model controls.
Task quality, sampling and other workloads remain open. Independent
review, all 32 hashes, two empty retirement scans and local replay
passed. The first preparation stopped before admission on a changed
HIP image hash. All 47 embedded AMDGPU ELF objects have identical
`.text`, `.rodata` and notes against the filter build. Differences
are confined to compiler unit identifiers, associated symbol and hash
tables, string lengths and debug information. Both new executables
carry image `b20580d0fee22bedcd052e162450773be025a377675da8b5f2b5efde2baf1c70`.
See `evidence/g01-unified-narrow-resume-20261212-r1/images/` in the
qualification checkout. The benchmark binary and plan, closure and
release hashes are in the dispatch replay.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/plain_q4.py evidence/g01-unified-q4-plain-comparison-20261212-r1
```

#### Halo Q4 zero-draft timing

[Unprofiled ABBA receipts](g01-halo-c8-plain-q4-cost-2026-12-12.json) with phase rates in tok/s.

Each run uses the same Halo development binary at 301952cbd, eight mixed
prompts of 8,192 tokens, chunk 2,048, capacity 16,384, greedy TG128, cache
off. Adaptive MTP stays on. Only the Q4 expert dispatch for eligible
groups with zero drafts changes.

| Trial | Grouped experts | PP | TG | Accepted/drafted | Calls |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Off | 1,176.11 | 68.65 | 321/622 | 99 |
| 2 | On | 1,188.08 | 69.66 | 321/622 | 99 |
| 3 | On | 1,182.98 | 70.11 | 321/622 | 99 |
| 4 | Off | 1,183.56 | 69.41 | 321/622 | 99 |

Pooled aggregate decode changes from 69.03 to 69.88 tok/s (+1.24%). Pooled
prefill changes from 1,179.82 to 1,185.52 tok/s. Each rate divides all
tokens by the corresponding total phase time.

Both paired TG gains must exceed the control spread. Each PP loss must
stay within its own control spread. The spread is the larger control rate
divided by the smaller one, minus one. Compare trial 2 with 1 and 3 with 4.
TG changes by +1.46% and +1.01% against a 1.10% spread (fail). PP changes
by +1.02% and -0.05% against a 0.63% spread (pass). The candidate misses
the predeclared follow-up gate. The switch remains off by default.

All 4,096 output IDs match the archived greedy reference, with identical
per-user proposal and acceptance counts. Two pairs provide a screening
result only. This experiment compares two adaptive modes and cannot
establish a gain over AR.

The original plan, binary, strong closure and release hashes are in the
receipts. All 38 artifact hashes, independent review, two retirement
scans and local replay passed. Replay in the qualification checkout.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/plain_q4.py evidence/g01-unified-q4-plain-cost-20261212-r1
```

#### Halo Q4 C8 wide target cost

The [dispatch and routing replay](g01-halo-c8-q4-wide-2026-12-12.json)
separates the fixed one-draft verifier from the zero-draft experiment.
Both use original weights with the same lossless backing. The
[clean comparison](#halo-c8-clean-build-after-the-predictor-repair)
measured 72.12 AR and 70.56 fixed MTP aggregate tok/s on eight mixed
8,192-token inputs, chunk 2,048, capacity 16,384, greedy TG128, cache off.
The diagnostic executables at `301952cbd` retain the same HIP image.
They reproduce the reference IDs and proposal counts. Observer overhead
invalidates throughput comparisons using either diagnostic.

**Profile.** Scope `g01-unified-q4-wide-profile-20261212-r1` passed the
frozen review, 37 hash checks and external retirement. AR used 135 calls.
MTP accepted 344 of 667 drafts in 94 calls. Both streams of eight users
matched all 2,048 reference IDs in total. The profiler sampled 16 full
cohorts per mode (zero-based ordinals 4 through 19). Match each device
kernel to its host submission in the target range, even if it finishes
later. The table gives mean sums of kernel durations in ms per sampled
target, for 48 layers. The two gate components add to the first row
before rounding.

| Operator | AR, 8 positions | Fixed MTP, 16 positions |
| --- | ---: | ---: |
| Q4_K gate/up combined | 24.160 | 33.196 |
| Gate/up, one position per group | 15.046 | 15.953 |
| Gate/up, shared groups | 9.115 | 17.244 |
| MXFP4 down | 12.437 | 18.104 |
| SmallGemm, grid X 327680 | 6.846 | 12.229 |
| GDN kernel | 4.970 | 9.053 |
| Route grouping | 0.431 | 0.463 |

The largest measured increase among these operators is 9.036 ms in
gate/up, including 8.129 ms in its shared groups. The narrow route
launches `mul_mat_vec_moe_grouped` with grid Y 80. The wide one launches
`mul_mat_vec_moe_batch` with grid Y 32. Both the shape and the work
change. An isolated same-shape test is needed to price a kernel change.
The median wall time in ms for the full decode call was 112.994 → 152.280,
for the target 111.550 → 135.932, proposals 0.001 → 3.554 and completion
0.827 → 8.358. Medians are independent. The windows omit smaller groups
and tails. These numbers do not estimate DRAM traffic or the speed of a
complete generation.

**Failed review and offline audit.** Scope
`g01-unified-q4-routes-20261212-r1` completed inference (exit 0).
Its frozen reviewer required exactly 48 wide calls per wide witness.
Review, supervisor and local review replay exited 1. Both external scans
were empty, the strong failure closure and release verify, and the
separate replay checks all 19 sealed files and 1,024 generated IDs.
The original review remains failed.

The observer covers every wide Q4_K gate/up call, including calls outside
the target. Before witnesses 12 and 78 there is one width-nine call and
then 48 calls of width 16 and 12 respectively. Across 80 wide witnesses
the replay checks 3,840 same-width target layers and accounts for both
extra calls separately. The independent profile also shows a full decode
with 49 grouping launches and only 48 inside its target. In the composed
ROCm `Executor::MtpForwardBatch`, a nine-position catch-up retains the
one-row tail to preserve scalar rounding and can issue one wide
`MoeBatch`. This is consistent with the two calls. The routing observer
does not identify their caller. Add explicit phase markers before
attributing either call to the predictor.

For all 68 targets of width 16, the replay reconstructs the distinct
positions per expert from ten slots per row, retaining duplicates within
a mask and splitting after eight positions. It verifies all 522,240 slot
assignments. The distribution counts descriptors, not elapsed time.

| Positions per descriptor | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Descriptors | 128,198 | 54,827 | 20,353 | 11,709 | 6,862 | 4,881 | 3,591 | 10,970 |

Pairs account for 54,827 of 113,193 shared descriptors (48.44%).
The profile led to the [gate/up comparison](#halo-q4-c8-compact-expert-dispatch) on identical captured routes
with synthetic weights, preserving arithmetic order and checking output
coverage and exact values. That test includes the entire projection sequence
and extra dispatch cost. The profile alone qualifies no speedup.

Replay in the unified qualification worktree at `6cabf7ff4` or later,
with the three sibling evidence scopes including the zero-draft control.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_analyze.py
python3 -B tools/qualification/qwen-mtp-confidence/q4_profile.py evidence/g01-unified-q4-wide-profile-20261212-r1 | cmp - docs/development/validation/g01-halo-c8-q4-wide-2026-12-12.json
```

#### Halo Q4 C8 compact expert dispatch

The [wide target profile](#halo-q4-c8-wide-target-cost) motivates two
independent tests of the Q4_K gate/up projection at width 16. The
[sealed comparison](g01-halo-c8-q4-gate-2026-12-12.json) keeps the
synthetic timing screen separate from the model replay. The baseline
first scans the compact list for shared experts and then for singleton
experts. The pair variant dispatches three kernels, for pairs, larger
groups and singletons. The one-pass variant uses the shared fragment
dot for every group, including singletons. Both keep Q8_1 inputs, the
two 32-lane reductions in a 64-lane wave, the gate activation and the
original masks. No prefill, AR or draft policy changes.

**Synthetic screen.** Each scope uses one gfx1151 binary with its own
control, AMD clang 22, K=2,560, M=640, ten expert slots, 512 experts
and two independent synthetic Q4_K projections. Each projection has
512 × 640 × 10 blocks of 144 bytes. Expert reuse changes which bytes
are requested per target. Memory traffic and saturation are unmeasured.
Each arm checks 5,427,200 output words across 53 fixtures, with poisoned
buffers and two rejected mutations per fixture. Cases cover singleton
and pair extremes, overflow, negative IDs, duplicates and 48 lists
recovered from the earlier route observer. The sample takes layer i
from full-width cohort floor(68 × i / 48) in zero-based order. Its
3,513 descriptors contain 1,825 singletons and 832 pairs.

Time from HIP events covers the complete projection sequence for
48 layers, excluding formation of the common lists and activation
packing. The pair-only stress case repeats one list. The captured case
varies lists but reuses a synthetic weight set. Each arm warms once
before 16 matched pairs with alternating order. Times in ms are medians,
and changes are medians of paired elapsed-time changes. Lower is better.

| Variant | Inputs | Original | Candidate | Change | Control first / last | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Split pairs | Pairs only | 33.894 | 34.216 | +0.92% | +0.91% / +0.94% | 2/16 |
| Split pairs | Captured | 32.521 | 33.806 | +3.99% | +4.03% / +3.97% | 0/16 |
| One pass | Pairs only | 34.024 | 33.585 | −1.30% | −1.30% / −1.28% | 16/16 |
| One pass | Captured | 32.533 | 31.352 | −3.65% | −3.68% / −3.61% | 16/16 |

The original shared and singleton kernels use 71 and 39 VGPR.
The pair and larger-group kernels use 62 and 87. The single pass
uses 71. All compiler listings show wave64 with zero VGPR spills.
The extra split lost in both orders. Only the single pass qualified
for an original-weight comparison.

**Original Q4 comparison.** A qualification-only C17 wrapper on
`301952cbd` selects the two passes (A) or one pass (B) by
`G01_GATE_SINGLE_PASS=0/1` in the same binary. Both arms build the
same device lists. Only gated Q4_K at 16 positions, stride 80 and
the above dimensions is intercepted. The marker identifies the host
choice once per process. It cannot count actual device launches.
Each run uses eight mixed physical 8K prompts, capacity 16K, TG128
per stream, greedy fixed one-draft MTP and serving cache off.
Aggregate decode divides the emitted tokens by the decode interval.
Pooled rates use total tokens divided by total phase time.

| Run | PP (tok/s) | Aggregate TG (tok/s) | Accepted / offered | Calls |
| --- | ---: | ---: | ---: | ---: |
| A1 | 1,192.74 | 71.105 | 344 / 667 | 94 |
| B1 | 1,180.14 | 71.304 | 344 / 667 | 94 |
| B2 | 1,186.23 | 71.312 | 344 / 667 | 94 |
| A2 | 1,177.51 | 70.926 | 344 / 667 | 94 |

All 4,096 emitted IDs match their references. Control and candidate
pooled PP were 1,185.08 and 1,183.17. Changes of −1.057% and +0.740%
fit inside the 1.294% control spread. Aggregate TG rose from 71.015
to 71.308 (+0.412%). Both changes (+0.280% and +0.544%) exceed the
0.252% control spread, narrowly in the first pair. This passes the
predeclared follow-up gate only. Keep the default unchanged until a
normal build confirms selection, repeatability and correctness. The
[earlier AR 72.12](#halo-c8-clean-build-after-the-predictor-repair)
comes from a separate run. This comparison cannot establish an AR
speedup, C1 benefit or general quality parity.

The three local scopes in the unified qualification worktree are
`evidence/g01-unified-q4-gate-bins-20261212-r1/`,
`evidence/g01-unified-q4-gate-one-20261212-r1/` and
`evidence/g01-unified-q4-gate-one-model-20261212-r1/`. The replayer
at `da916857d` verifies 24, 24 and 38 files respectively, including
the link to the previous route capture. All three reviews and external
release checks passed. The previous width-nine review failure remains
recorded in the preceding section. Replay from the unified worktree
with the local evidence and this report present.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/test_analyze.py
python3 -B tools/qualification/qwen-mtp-confidence/q4_gate.py evidence/g01-unified-q4-gate-one-model-20261212-r1 | cmp - docs/development/validation/g01-halo-c8-q4-gate-2026-12-12.json
```

#### Halo Q4 C8 integrated projection

The [normal provider follow-up](g01-halo-c8-q4-integrated-2026-12-12.json)
tests the small gain above at `b766f096211f1e9b36a00c7a0cb261d9eddb9d18`.
This build contains both implementations. The opt-in
`LIE_DIAG_QWEN_Q4_GATE_ONE=1` reaches the single pass on gfx1151 for
full-width Q4 verification only. The original split remains the default.
Neither setting changes the number of proposals. The guarded batch
recipe requires the target scope, 16 positions and MXFP4 down.
The C17 plan checks Q4_K gate/up, K=2,560, M=640, stride 80, 512 experts
and ten routed slots. Both projections use the original grouped list.

The provider, benchmark and server built locally with GPUs masked.
The historical C8 frontend relink retains the benchmark's entire HIP
image. Two C entry observers pass every argument through to the
selected implementation. They report the first successful full-width
host call for each route. Missing or contradictory markers fail the
replay. A marker cannot establish device issue counts. The benchmark
still includes observer cost. Compare A and B within this executable.

**Host and compiler checks.** The nine host tests, including the actual
launchers with stubbed GPU operations, passed three times each in normal
and ASan/UBSan builds. The first sanitizer invocation exited 8 because
LeakSanitizer rejected tracing. The same tests passed outside tracing
with leak detection enabled. The composed recipe guard passed. In
separate masked HIP listings the single pass occurs on gfx1151 only.
The single, shared and singleton instruction streams match the synthetic
screen (1,972, 2,003 and 440 instructions respectively, no VGPR spills).
This comparison omits labels, directives and comments. The gfx1150
listing contains the two split kernels. Hardware qualification on
Point still requires its own free window.

The narrow wave64 extraction audit verifies the pinned reference and
both local substitutions. The full audit exits 1 on the older
`moe_vector.hpp` vector section, including MXFP4 changes outside
the original excerpt. The parent `fd4319777` reproduces the failure
and that header is unchanged. Keep this provenance difference open.
The scoped result does not qualify every older numerical port.

**Matched model test.** Both arms use the eight original mixed 8K
inputs, chunk 2,048, context capacity 16,384, greedy fixed MTP, TG128,
identical lossless row backing and serving cache off. Each model command
has a 249-second limit, with a CPU guard of 100 °C. Both paired decode
gains must exceed the control spread for follow-up. Neither prefill
loss may exceed the prefill control spread.

| Run | PP (tok/s) | Aggregate TG (tok/s) | Peak CPU (°C) |
| --- | ---: | ---: | ---: |
| A1 | 1,184.46 | 70.570 | 91.38 |
| B1 | 1,186.60 | 71.141 | 92.25 |
| B2 | 1,188.04 | 71.388 | 89.88 |
| A2 | 1,166.30 | 69.033 | 90.38 |

Each run accepted 344 of 667 proposals in 94 calls. All 4,096 IDs
match the reference. Pooled PP went from 1,175.31 to 1,187.32
(+1.022%). Paired changes were +0.180% and +1.864% against a
1.557% control spread. Aggregate TG went from 69.793
to 71.264 (+2.108%). Paired changes were +0.808% and +3.412%
against a 2.227% control spread. This fails the
frozen follow-up test. Keep the switch off by default. These four runs
compare two fixed MTP routes. They cannot establish an advantage over
AR or close the C1 and general quality gates.

In the unified worktree the local build and negative controls are in
`evidence/g01-unified-q4-gate-integrate-20261212-r1/`. The original
weight run, sealed review, 38 artifact hashes and independent
release checks are in `evidence/g01-unified-q4-gate-integ-c8-20261212-r1/`.
Replay at `aa7a16b1c` with the linked local inputs and build trees.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_gate.py --integrated evidence/g01-unified-q4-gate-integ-c8-20261212-r1 | cmp - docs/development/validation/g01-halo-c8-q4-integrated-2026-12-12.json
```

#### Halo mixed C8 host phases and Q4 session arrivals

[Sealed phase totals and wide calls](g01-halo-c8-phase-split-2026-12-12.json)
come from a single diagnostic pass per arm at `b766f0962` on gfx1151.
The link probe and replay live in `tools/qualification/qwen-mtp-confidence/`
at `32350c287` on `feature/g01-unified-qualification`.
The original December 5 C8 frontend uses eight distinct physical 8,192
token prompts, capacity 16,384, native RoPE, chunk 2,048, greedy TG128
and ignored EOS. Cache reuse is off. Q4 uses the original encoded backing.
The Q4 single-pass gate and the cost-aware switch are off. The order was
Q4 AR, Q4 MTP, Q2 AR, Q2 MTP. The masked build checks verify the same
HIP image as the parent. The wrappers add host timers and counters,
with no additional device waits. Use the
[uninstrumented comparisons](#halo-c8-clean-build-after-the-predictor-repair)
for throughput. These diagnostics locate work. They cannot establish
a speedup, device traffic or a quality result beyond the tested streams.

The following times are milliseconds per complete 1,024-token output.
Catch-up covers batched predictor work before the draft rounds. Rounds
include proposal heads. Target covers the shared model forward. Completion
includes logit selection and row finalization in the batch. Residual time
includes individual calls outside those four intervals. Outer time is the part
of the core decode timer outside the observed calls. Sum the first six
timing columns once. Rejected rollback is a nested measurement across all paths.

| Arm | Catch-up | Rounds | Target | Completion | Residual | Outer | Decode | Rejected rollback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 0.00 | 0.03 | 11,183.80 | 59.79 | 161.05 | 1.14 | 11,405.81 | 0.00 |
| Q2 MTP | 315.59 | 320.61 | 11,144.87 | 711.72 | 510.35 | 2.57 | 13,005.72 | 449.12 |
| Q4 AR | 0.00 | 0.03 | 13,836.82 | 57.73 | 156.25 | 1.27 | 14,052.10 | 0.00 |
| Q4 MTP | 324.99 | 301.87 | 11,134.55 | 519.42 | 2,132.86 | 1.57 | 14,415.25 | 397.01 |

**Token ledger.** Q2 MTP completes 694 row steps with 330 accepted
proposals from 686 offers. Q4 completes 680 with 344 accepted from 667.
All 356 and 323 respective rejections reach rollback. Both runs record
zero eager correction replays. In every batched target the number of
positions equals selected users plus offers. Accepted proposals count
toward the output once. This is the greedy path. Other samplers can
require a replacement forward. Eliminating the entire measured rejected
rollback interval while holding everything else constant leaves Q2
1,150.79 ms behind AR. On Q4 it would put MTP 33.86 ms ahead. These are
counterfactuals. Existing waits may move to another consumer.

**Arrival cost.** Calls 2 through 8 admit two to eight sessions in
order. Q4 MTP alone completes all 35 user steps without a shared
`ForwardBatch`. The current
[Q4 seed guard](../../../adapters/gufo-state/qwen-mtp-guarded-batch-target-edits.json)
selects individual session calls while any arrival lacks a seed.
The [C17 length owner](../../../src/models/qwen_mtp_length.c) records
the seed. Q4 spends 2,022.23 ms on those seven calls for 46 emitted
tokens, versus 573.56 ms for 35 AR tokens. The token counts differ.
Subtracting the times would overstate the achievable saving.

| Arm | Calls with eight users and a batched target | Emitted tokens | Batched target positions | Host ms | Segment tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 121 | 968 | 968 | 10,575.36 | 91.53 |
| Q2 MTP | 77 | 908 | 1,231 | 11,097.55 | 81.82 |
| Q4 AR | 121 | 968 | 968 | 13,055.06 | 74.15 |
| Q4 MTP | 69 | 842 | 1,103 | 10,256.72 | 82.09 |

These subsets have different token positions and durations. Q4 merits
a test preserving per-session initialization while batching eligible
peers. Retain the current guard as control and verify ordered outcomes,
session state, replay, cancellation and output IDs before any promotion.
Q2 already batches arrivals. Its shared target saves only 38.93 ms
across the whole run, while catch-up and draft rounds add 636.17 ms.
Prioritize the wide Q2 verifier and predictor cost separately.

**Width-nine attribution.** Each of 80 wide Q4 targets has 48 gate/up
entries. The two additional width-nine entries occur during predictor
catch-up at calls 20 and 86, before targets of width 16 and 12. This
reproduces the sequence that caused the
[earlier review failure](#halo-q4-c8-wide-target-cost) and resolves the
caller in this run. The old review remains failed.

The frozen review, external retirement with two empty owned/KFD scans,
offline replay, 38 hashes and 4,096 output IDs pass. The highest recorded
CPU temperature is 94.625 °C. All four commands and the masked preflight
exit 0. No deployment, lease or follow-on reservation. From the unified
worktree with retained local evidence, reproduce the report with

```sh
python3 -B tools/qualification/qwen-mtp-confidence/phase_cost.py evidence/g01-unified-c8-phase-split-20261212-r1
```

#### Halo target batches by user count

The [width replay](g01-halo-c8-widths-2026-12-12.json) at `1cb256f3d`
uses the same [instrumented mixed run](#halo-mixed-c8-host-phases-and-q4-session-arrivals).
Group only calls that reached a vector target, by number of active users.
Exclude individual arrivals even when eight users are present. Divide
each interval by the number of **emitted tokens** in its group. The
eight-user groups have different lengths and end positions. The smaller
widths have only a few calls each. These comparisons locate costs within
one trace. They cannot establish sustained serving rates.

| Eight users | Calls | Target positions | Emitted | Target ms/token | Catch-up | Draft rounds | Completion | Other | Total ms/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q2 AR | 121 | 968 | 968 | 10.794 | 0.000 | 0.000 | 0.058 | 0.073 | 10.925 |
| Q2 MTP | 77 | 1,231 | 908 | 10.785 | 0.302 | 0.294 | 0.713 | 0.128 | 12.222 |
| Q4 AR | 121 | 968 | 968 | 13.366 | 0.000 | 0.000 | 0.055 | 0.066 | 13.487 |
| Q4 MTP | 69 | 1,103 | 842 | 10.992 | 0.324 | 0.291 | 0.528 | 0.046 | 12.181 |

Q2 verified 616 base positions and 615 proposals, kept 292 and rejected
323. The replay counter is zero. At eight users, 76 calls verified 16
positions each and one verified 15. The target saved just 0.010 ms per
emitted token against AR. The total deficit was 1.297 ms per token.
Subtracting the full extra catch-up and draft intervals would still
leave 0.701 ms. Subtracting the rejected-state restore delta as well
would leave 0.252 ms. These are arithmetic sensitivities holding all
other work fixed. Head time is nested in draft rounds and restore time
in completion. Counting those costs twice would overstate the opportunity.

Q4 saved 2.374 ms in the target per emitted token and 1.305 ms overall
within this subset. The earlier unbatched arrivals can reverse that
result over a whole cohort. For Q2 prioritize the cost of 15/16-position
verification against eight AR rows alongside rejected-state restoration.
Predictor-only work cannot cover the observed gap at fixed acceptance.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/phase_cost.py --by-width \
  evidence/g01-unified-c8-phase-split-20261212-r1
```

#### Halo Q4 C8 ready peers during session arrivals

The [phase observations](#halo-mixed-c8-host-phases-and-q4-session-arrivals)
identified seven early calls with 35 individual row steps. Keeping
per-session initialization matters. In the retained November 30
`halo-qwen-q4-mtp-serial-seed8k-20261130-r1` review, a position-only
check passed C8 but the second C2 stream diverged at index 10
(248046 versus 11). The corresponding `runtime-seed8k` review passed
both token checks. These are historical observations from the
`q4-deepseek41-integration` worktree.

At `3d80e7482`, the opt-in `LIE_DIAG_QWEN_Q4_SEED_PEERS=1` keeps
the runtime seed test. For a mixed cohort the C17 owner supplies
two stable index lists. Two or more ready peers share one vector
call. Initial rows still take individual steps. The outer batch
retains its result slots, sampler draws and cancellation epochs.
The automatic target, Q4, text, greedy and seed checks must all pass.
The split is off by default. C1, C2, sampled requests, Q2 and prefill
retain their original paths.

**Host checks.** All 510 seed masks for one through eight sessions
were tested. Ten CTests passed three times each in normal and
ASan/UBSan builds with leak detection. The fixture using the generated
adapter fragment verified 4,096 layouts and isolated synthetic row
failures per switch setting. These tests substitute the numerical
steps and cannot qualify GPU cancellation or state recovery. The
first two CPU-only reviewer rehearsals used an older fixture missing
the binary digest field and then three diagnostic controls. The
rehearsal with those fields restored rejects missing, duplicate,
wrong-size and incomplete subgroups. The frozen runs explicitly set
the filter, KV-only, plain-Q4, cost-aware and single-pass controls off.

The [six verified trials](g01-halo-q4-ready-peers-2026-12-12.json)
use the same qualification executable, original Antirez Q4 backing
and eight distinct 8,192-token inputs. Native RoPE, capacity 16,384,
chunk 2,048, live and RAM reuse off, greedy TG128, ignore EOS and zero
warmups match across arms. Only B enables splitting. A and B bracket
the change in reverse order between two AR controls. The qualification
observer adds one host record per split. All 47 device instruction
sections match the earlier integrated executable. Six descriptor
addresses in one code object moved with their targets. Replay at
`65f2f2ece` checks the symbols and the other descriptor bytes.

PP and TG are aggregate tokens per second over the corresponding core
timers. Each row covers 65,536 input and 1,024 generated tokens.

| Order | PP | TG | Decode calls | Accepted / offered | Split calls | CPU peak °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AR 1 | 1,149.27 | 72.585 | 135 | — | 0 | 91.125 |
| MTP A1 | 1,145.03 | 70.949 | 94 | 344 / 667 | 0 | 93.000 |
| MTP B1 | 1,185.68 | 75.881 | 94 | 344 / 667 | 6 | 89.250 |
| MTP B2 | 1,187.28 | 75.858 | 94 | 344 / 667 | 6 | 90.250 |
| MTP A2 | 1,186.96 | 71.071 | 94 | 344 / 667 | 0 | 88.125 |
| AR 2 | 1,185.21 | 72.986 | 135 | — | 0 | 90.375 |

Each trial reproduced every ordered output ID against the reference.
The two MTP arms retained the same per-user proposal counts. At each
arrival with two through seven ready peers, B batched those peers,
covering 27 ready row steps over six calls. Each initial row remained
individual. At two total rows only one is ready, so both remain
individual. The change saves time inside the same 94 decode calls.

Pooling equal token counts over total decode time gives 75.870 for B,
71.010 for A and 72.785 for AR. B gains 6.84% over A and 4.24% over AR.
Paired TG gains of 6.95% and 6.74% both exceed A's 0.17% spread.
PP changes of +3.55% and +0.03% clear the loss guard within A's
3.66% spread. There is no demonstrated prefill improvement. Only two
pairs and one input set support this follow-up. Host VM counters
include unrelated activity. The 93 °C CPU peak stayed within the
100 °C limit.

The remote reviewer passed, the supervisor released ownership and
the independent post-release check passed. The local submit wrapper
exited 1 with ENOSPC writing `submit.exit` after recording the remote
success. Its missing exit file remains missing. Collection, external
verification and finish each exited 0. The first local HIP extraction
also hit ENOSPC. Replaying with a separate temporary directory verified
50 files without a new GPU run. Logs are in the qualification worktree
under `evidence/g01-unified-q4-seed-peers-c8-20261212-r1/` and
`evidence/g01-unified-q4-seed-peers-20261212-r1/` (comparison2).

Keep the switch off by default. Check C8 to C1 transitions, cancellation,
short and repetitive inputs, and a second staggered cohort before
considering promotion. This trial leaves Q2, C1 and sampled generation
unqualified for this change. Replay from the unified qualification
worktree with the retained builds and a writable temporary directory.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_seeds.py \
  evidence/g01-unified-q4-seed-peers-c8-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

#### Halo Q4 C8 short and repetitive inputs

**Decision.** Leave the ready-peer split off by default. Both decode
comparisons passed. Each cohort failed the predeclared prefill guard
in its first pair. The data support a decode benefit and leave the
cause of prefill variation open.

The [transfer report](g01-halo-q4-ready-transfer-2026-12-12.json)
reuses the [mixed-run binary](#halo-q4-c8-ready-peers-during-session-arrivals)
from `3d80e7482`. The masked identity, Q4 backing and executable digest
match. Short takes eight disjoint 2,048-token windows starting at offset
65,536 in the retained mixed corpus. Repeat uses the eight 8,192-token
December 4 inputs. Each group uses a single AR control then MTP ABBA.
Only B enables `LIE_DIAG_QWEN_Q4_SEED_PEERS`. C8, greedy, TG128,
context 16,384, native RoPE, chunk 2,048, no cache, no warmup.
Rates are aggregate tokens per second over the core phase timers.
The PP numerator is 16,384 or 65,536 and TG always uses 1,024.

| C8 cohort | Arm | PP | TG | Dispatches | Accepted / offered | Ready batches |
|---|---|---:|---:|---:|---:|---:|
| short | AR | 1,368.68 | 72.912 | 135 | — | 0 |
| short | MTP A1 | 1,425.83 | 72.934 | 97 | 360 / 650 | 0 |
| short | MTP B1 | 1,360.14 | 77.546 | 97 | 360 / 650 | 6 |
| short | MTP B2 | 1,403.70 | 77.940 | 97 | 360 / 650 | 6 |
| short | MTP A2 | 1,405.41 | 72.365 | 97 | 360 / 650 | 0 |
| repeat | AR | 1,073.29 | 72.597 | 135 | — | 0 |
| repeat | MTP A1 | 1,211.90 | 84.016 | 81 | 469 / 543 | 0 |
| repeat | MTP B1 | 1,207.67 | 91.392 | 81 | 469 / 543 | 6 |
| repeat | MTP B2 | 1,209.13 | 90.991 | 81 | 469 / 543 | 6 |
| repeat | MTP A2 | 1,209.63 | 84.108 | 81 | 469 / 543 | 0 |

* Short pooled MTP TG rose from 72.649 to 77.742 (+7.01%).
  Both pairs (+6.32%, +7.71%) beat the 0.79% control spread.
  PP fell from 1,415.55 to 1,381.58 (−2.40%). The first pair
  lost 4.61% against a 1.45% spread. The second lost 0.12%.
* Repeat pooled MTP TG rose from 84.062 to 91.191 (+8.48%).
  Both pairs (+8.78%, +8.18%) beat the 0.11% control spread.
  PP moved from 1,210.76 to 1,208.40 (−0.20%). Losses of 0.35%
  and 0.04% straddle a 0.19% control spread.

All 8,192 generated MTP IDs matched the 2,048 corresponding ordered
AR IDs across the four repetitions per input. Repeat also reproduced
the historical AR output. Users 1 and 6 repeat a two-token cycle in
both modes. These prompts establish sensitivity to acceptance, with
no independent quality score. Each B run reached six ready-peer batches.
Both MTP arms preserved per-user counts. The AR controls have no
repeat estimate. Comparing a single AR PP against the following MTP
runs cannot establish a prefill benefit from speculation.

Whole-command CPU peak was 93 °C under a 100 °C limit. Clock samples
span loading and generation, so they cannot explain a prefill change.
The next check needs markers for prefill intervals, including work
between staggered admissions, paired with a same-binary control and
a separately timed run. Do not change the acceptance limits after
seeing the measurements.

The window `evidence/g01-unified-q4-seed-transfer-c8-20261212-r1/`
passed remote review, release at 19:31:46 UTC, both empty post-release
scans and local replay of 75 hashes. Review tools at `3cdc74c97`.
Host checks in `evidence/g01-unified-q4-seed-checks-20261212-r1/`
passed 30 Python tests and five CTests repeated three times on each of
the normal and sanitized builds. The first synthetic width fixture had
an invalid wide marker and was corrected. LeakSanitizer failed under
ptrace. Outside ptrace the isolated adapter fixture passed 4,096 cases
per switch position plus a permuted C8 to C1 drain. The drain resets
one predictor per step and alternates the retired row between initial
and ready. Real Q4 server disconnect, cancellation and graph reuse
with the split enabled remain open.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_transfer.py \
  evidence/g01-unified-q4-seed-transfer-c8-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

#### Halo Q4 C8 prefill order

The [ten traced runs](g01-halo-q4-prefill-policy-2026-12-12.json)
use the same 2K and 8K physical inputs as the preceding transfer check.
Each of eight users generates 128 tokens. PP and aggregate TG in tok/s
use summed executor times. Each PP call consumes 2,048 tokens. For short
and repeat, the historical frontend inherits FAIR. Cold uses the same
8K prompts as repeat under the server's exclusive policy in the direct
core. Only the short MTP ABBA comparison repeats both arms. Lowercase
a and d leave the ready-peer split off, b and c enable it. AR is greedy.

| C8 run | PP | TG | PP calls before width ≥3 | Mean early PP ms | Mean later PP ms | Reader active ms |
|---|---:|---:|---:|---:|---:|---:|
| short-a | 1,364.37 | 69.730 | 3 | 1,523.0 | 1,487.9 | 768.8 |
| short-b | 1,365.88 | 75.880 | 3 | 1,501.1 | 1,498.4 | 722.3 |
| short-c | 1,415.23 | 77.916 | 3 | 1,455.5 | 1,442.0 | 250.9 |
| short-d | 1,416.15 | 72.966 | 3 | 1,462.3 | 1,436.5 | 165.8 |
| repeat-ar | 1,185.44 | 72.929 | 27 | 1,700.5 | 1,874.4 | 2,349.5 |
| repeat-a | 1,205.18 | 83.341 | 27 | 1,684.0 | 1,782.4 | 910.8 |
| repeat-b | 1,209.90 | 91.435 | 27 | 1,672.2 | 1,803.3 | 527.7 |
| cold-ar | 1,200.82 | 73.010 | 12 | 1,714.7 | 1,700.0 | 1,120.9 |
| cold-b | 1,204.41 | 91.275 | 12 | 1,682.1 | 1,711.4 | 1,010.1 |
| cold-a | 1,203.79 | 84.805 | 12 | 1,687.6 | 1,709.5 | 1,000.9 |

The first three-row decode is the earliest possible split of a new row
from two ready peers. Before that dispatch the short controls already
differ by 60.8 ms per chunk. Across all chunks the first off/on pair
was within 0.12% in PP, and the second on/off pair within 0.07%.
The median of per-chunk median GPU clocks moved from approximately
2,720/2,726 MHz to 2,787/2,796 MHz. Reader activity also changed.
Its submit-to-ready intervals overlap computation. Neither correlation
isolates a cause. The earlier untraced PP failures stand.

In the 8K runs FAIR had completed 27 of 32 chunks by the first
three-row dispatch. Exclusive prefill completed 12. All three exclusive
runs advanced one prompt at a time in FIFO order. Each held the owner
for four chunks with zero intervening decode starts and no foreign cold
prefill. One decode batch ran between successive owners, growing from
one to seven rows. All runs reached eight rows without dropped trace
events. The 8K MTP arms accepted 469 of 543 offers and the enabled
arms reached six splits. Two repetitive users (indices 1 and 6) also
repeated in AR. All 10,240 IDs matched their same-input AR oracles.
This tests order and parity. It does not qualify task quality or HTTP
disconnects. Single traced observations cannot promote either switch.

The masked relink preserved the HIP image of `3d80e7482`. Maximum CPU
temperature was 94.625 °C against the 100 °C limit. Review, release at
19:53:34 UTC, two empty retirement scans, local review and 75 file
hashes passed. Replay tools at `27f96f36a`. The first offline parser
mistakenly keyed the sample by user. The corrected parser requires
one cohort sample and eight per-user rows. Replay from the unified tree.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/intervals.py \
  evidence/g01-unified-q4-prefill-policy-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

**Separate host finding.** A second cold prompt that could not run
still suppressed the current owner's optional next-chunk hint. In
`evidence/g01-unified-q4-prefill-forensics-20261212-r1/`, the old
fixture failed the missing hint assertion (CTest exit 8). At
`a2c114c58` the scheduler and preparation owner share peer eligibility.
The normal and sanitized tests passed three repetitions with promotion,
one-slot refusal, cancellation and pending I/O retirement. This change
postdates every GPU row above. Test it separately for the same 8K
exclusive workload before inferring any speed effect. A one-chunk
prompt has no next chunk to prepare.

```sh
for flavor in normal sanitizer; do
  dir=build/g01-unified-host-$flavor
  cmake --build "$dir" --parallel 2 --target test-core-preparation-owner test-core-scheduler
  ctest --test-dir "$dir" --no-tests=error --output-on-failure --repeat until-fail:3 \
    -R '^(core-preparation-owner-retirement|core-scheduler.*)$'
done
```

#### Halo Q4 C8 cold owner read promotion

The [eight-user AR experiment](g01-halo-q4-owner-reads-2026-12-12.json)
compares the old owner at `3d80e7482` and the corrected rule at
`a2c114c58`. The two masked builds share the historical C8 frontend,
HIP image, Q4 backing and original weights. Each run uses the eight
8K prompts from the preceding exclusive control, physical PP2048 chunks,
TG128, native RoPE, capacity 16K, greedy AR and cache off. A first
chunk needs its own read. The other three per prompt can use hints.
We observed actual demand submission against a detached hint for the
same sequence and physical frontier. See the [relink and replay
protocol](../../../tools/qualification/qwen-mtp-confidence/README.md#exclusive-owner-and-next-chunk-reads)
at `a966b97b8`.

| C8 AR | Hints | Promoted | Refused | PP | TG | Wall s | Reader active ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| a control | 3 | 3 | 0 | 1,212.37 | 72.965 | 68.458 | 876.6 |
| b candidate | 24 | 24 | 0 | 1,218.55 | 72.715 | 68.208 | 602.7 |
| c candidate | 24 | 24 | 0 | 1,203.74 | 72.434 | 68.929 | 2,222.2 |
| d control | 3 | 3 | 0 | 1,205.14 | 73.134 | 68.749 | 892.1 |

Both controls reused the three hints of the last prompt only. The other
seven each had a queued peer. Both corrected runs consumed three hints
per prompt, all 24 available. The peak staging allocation stayed at
42,205,928 bytes. Each run prepared and consumed 671,088,640 bytes with
zero discarded data, outstanding reads, tickets or I/O errors. This
fixes the eligibility mismatch. A promotion does not guarantee that the
reader finished ahead of demand.

Across all 4,096 generated tokens, the four runs preserved the per-user
AR IDs. Every run retired eight FIFO owners, each after four chunks
with no intervening decode. Batches grew from one through seven between
prompts. All reached eight and used 135 total dispatches. This preserves
the repetitive behavior of the original inputs, including two short
periods. It gives no independent task-quality score.

PP and TG are aggregate executor tok/s. The two PP changes were +0.509%
and −0.117% against a 0.600% control spread. Pooled PP rose 1,208.75 →
1,211.10 (+0.194%). Pooled wall rate changed +0.051% within 0.425%
spread. TG fell 73.049 → 72.574 (−0.650%). Both pairs lost more than
the 0.232% TG spread (−0.343%, −0.957%). Keep the performance gate open.
The 2,222 ms reader interval in c overlaps the forward. A separate
reverse-order measurement removes the read and schedule observers.

The keeper released at 20:08:36 UTC. CPU reached 93.875 °C, below the
100 °C limit. Review, external retirement with two empty KFD and owned
process scans, 44 hashes and local replay passed. Evidence resides in
`evidence/g01-unified-q4-owner-lookahead-20261212-r1/`. The matching
`g01-unified-q4-owner-lookahead-build-20261212-r1/` retains masked build
commands, the first failed source guard (Git paths relative to the build
directory), and the corrected root-relative check. The CPU rehearsal
rejected a missing hint consumption. All 39 Python tests and five CTests
passed, with three repetitions of the latter in both normal and sanitized
builds. To reproduce the CPU checks described above, include the targets
`test-row-reader`, `test-core-preparation` and `test-scheduler`, and extend
the filter to include `core-row-reader-reactive` and
`core-preparation-reactive`.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/reads.py \
  evidence/g01-unified-q4-owner-lookahead-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

#### Halo Q4 C8 owner timing

The [policy-only timing](g01-halo-q4-owner-timing-2026-12-12.json)
reverses the preceding traced comparison. It retains the Q4 repetitive
C8 cohort, AR, 8,192 physical tokens per user, 2,048-token chunks,
TG128, cache off and the native benchmark timers. Both arms enable
exclusive prefill before admission. Only the setup wrapper remains.
The relink checks the same HIP image and production objects as the
[separate promotion diagnostic](#halo-q4-c8-cold-owner-read-promotion).
The older control is `3d80e7482`, the corrected owner is `a2c114c58`.
The original prompt and greedy AR oracle come from the same retained
eight-user cohort in both windows. These are aggregate core rates in
tok/s. Wall time excludes initialization and teardown.

| C8 AR policy only | PP | TG | Wall s | Reader active ms | CPU peak °C |
|---|---:|---:|---:|---:|---:|
| b candidate | 1,218.19 | 73.029 | 68.170 | 774.5 | 92.125 |
| a control | 1,210.02 | 73.044 | 68.562 | 695.2 | 93.500 |
| d control | 1,210.53 | 73.019 | 68.530 | 483.3 | 94.375 |
| c candidate | 1,210.48 | 73.041 | 68.502 | 884.5 | 94.125 |

The frozen rule compares b/a and c/d against the current control
spread for each metric independently. A loss larger than the spread in
either pair fails that metric. Each pooled rate divides total work by
total time. Positive wall-rate deltas denote shorter elapsed time for
the same work. The sample contains 1,024 generated tokens.

| Metric | Control | Corrected | Pooled change | b/a | c/d | Control spread |
|---|---:|---:|---:|---:|---:|---:|
| PP | 1,210.276 | 1,214.327 | +0.335% | +0.675% | -0.004% | 0.042% |
| TG | 73.031 | 73.035 | +0.006% | -0.020% | +0.031% | 0.034% |
| Wall output rate | 14.939 | 14.985 | +0.307% | +0.575% | +0.041% | 0.047% |

All three reverse-order loss checks passed. Mean sample time changed
from 68.546 s to 68.336 s. The second PP pair was slightly slower.
TG moved in opposite directions and stayed within control variation.
The earlier −0.650% traced TG difference did not recur. Order and
observation changed together, so neither is established as the cause.
Keep the eligibility correction with its functional evidence. These
two pairs do not establish a repeatable speed gain.

The four runs matched all 4,096 output IDs. Each reached 1,022 batched
rows plus two single calls, 135 dispatches, zero offers, zero hits on
the prompt cache and 32 fully consumed preparation requests. The two
period-two users remain an input limitation. This is a direct core
comparison. HTTP cancellation, C8 to C1 re-entry, other weights, cache
reuse, MTP and task quality need their own evidence. A single 2K prompt
cannot benefit from a next-chunk hint.

The keeper released at 20:17:36 UTC. CPU reached 94.375 °C against the
100 °C limit. Both masked build checks, the four model runs, review,
44 collected hashes, two empty post-release scans and local replay
passed. Retained window and raw per-arm records are in
`evidence/g01-unified-q4-owner-timing-20261212-r1/remote/` in the
unified worktree. The sibling `g01-unified-q4-owner-timing-build-20261212-r1/`
contains the relink, identities and host checks. All 40 Python tests
passed. Against the previous records the host rehearsal rejected four
permuted inputs and four altered decode times. The policy-only review
also rejected an enabled read observer. Reproduce at `2b0622dc6` or later.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/owner_timing.py \
  evidence/g01-unified-q4-owner-timing-20261212-r1 \
  --check-table docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
```

#### Halo Q4 HTTP return after saturation

The [Q4 serving receipt](g01-halo-q4-return-2026-12-12.json) covers
one traced process per arm on original Q4 weights. The masked relink
reuses the corrected `a2c114c58` owner archive and the same HIP image
as the parent server. It uses context 4096, chunk 512, eight slots,
cold-exclusive scheduling, temperature zero, thinking off and no prefix
reuse. The split arm alone sets `LIE_DIAG_QWEN_Q4_SEED_PEERS=1`.

| Arm | Release after socket close (ms) | Peers resumed | Width-eight dispatches | Accepted / drafted | Peak CPU (°C) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 1247.982 | 6 | 47 | 0 / 0 | 86.375 |
| MTP | 1253.728 | 6 | 24 | 595 / 595 | 87.250 |
| MTP with split | 1260.895 | 6 | 24 | 597 / 597 | 89.875 |

After a C1 control and six live streams, the driver disconnected the
seventh client during its second cold chunk. It waited for two new
dispatches and one return. The prior Q2 delay of 650 ms would land
inside the first chunk on the retained Q4 traces. All three new traces
confirm ordering, cancellation, release and retirement. There were no
new decode starts under cold ownership and no competing cold chunk.
All six peers resumed and the follow-up succeeded.

After drain, six streams and two staggered 1,916-token prompts reached
eight slots. A ninth request received HTTP 429 `queue_full`. Decode
advanced between the two whole prompts. The split completed one group
of seven ready peers alongside one initial row at width eight. After
draining again, the same server generated the original 24 C1 tokens.
All 17 completed requests per arm matched on physical prompt and output
IDs across arms, including 1,224 generated tokens per arm. All three
traces were lossless. The repetitive prompt and successful host dispatch
do not establish general task quality, HIP graph identity or speedup.
Keep ready-peer splitting opt-in pending the independent PP investigation.

Window `evidence/g01-unified-q4-serving-20261212-r1/` in the unified
worktree retains the plan, driver, command lines, client streams, raw
traces, review and external release check. The sibling
`g01-unified-q4-serving-build-20261212-r1/` holds the relink, failed
initial path check, object identities and isolated host checks.
The reviewer rejected all eight altered historical traces. The separate
replay rejected a changed C1 prompt ID and a changed output ID. All 44
host tests passed. Reproduce from `eb8eb0ed3` or later.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/q4_serving.py \
  evidence/g01-unified-q4-serving-20261212-r1
```

#### Halo Q4 prefill and PLE consumer wait

The [six diagnostic cohorts](g01-halo-q4-ple-intervals-2026-12-12.json)
used the same eight 2,048-token prompts and Q4 backing as the earlier
short FAIR runs. The owner was built from `a2c114c58`. The masked relink
retained the original HIP image. Each run used MTP depth two, a 16K
context limit, no session-cache reuse and TG128 per user. The reader
serves 32,768 PLE rows per prompt. Its activity starts at submission.
The consumer can block later, inside stage finish. The probe counts
that wait separately and records the rest of stage finish, including
the 20 MiB host copy. No inference default changed.

The four runs below include host instrumentation only. PP and aggregate
TG in tok/s use summed executor time. The remaining columns are means
in ms over the first three prefills, before the first three-user decode
could split. The last column subtracts the wait call from the PP interval.
It still includes host and GPU work.

| Run | Split | PP | TG | Early PP | Reader active | Wait | Other stage finish | PP less wait |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| a | off | 1,366.13 | 72.740 | 1505.61 | 101.04 | 83.159 | 1.101 | 1422.45 |
| b | on | 1,383.04 | 75.531 | 1486.45 | 79.10 | 61.172 | 1.197 | 1425.28 |
| c | on | 1,427.53 | 77.922 | 1435.23 | 16.22 | 0.330 | 1.611 | 1434.90 |
| d | off | 1,421.28 | 72.918 | 1438.04 | 6.88 | 0.001 | 1.727 | 1438.04 |

From a to d with the split off, the average early PP interval shrank
by 67.57 ms. The measured wait fell by 83.16 ms, while the rest grew by
15.59 ms. From b to c with the split on, the same comparison gives
51.22 ms, 60.84 ms and 9.62 ms respectively. The variation therefore
predates any eligible split. The four runs read 74.06–74.07 MB each.
Neither a change in the storage medium nor an idle GPU follows from
these timings. The host can wait while earlier GPU work finishes.

Two further runs marked only the first three prompts each. All six
ranges contained 1,396 kernel dispatches apiece. The union of dispatch
intervals averaged 1,460.52 ms with the split off and 1,465.17 ms with
it on. The longest wait in these ranges was only 4.089 ms, of which
4.064–4.080 ms overlapped kernel execution given the marker bounds.
These traces missed the long waits seen in a and b. In the profiled
split-on process, approximately 119 ms of the 123 ms total wait fell
after the last marker. Capture those later prompts and read counters
together before changing the reader or attributing a GPU stall.
Keep the existing unprofiled loss checks in force.

All six runs accepted 360 of 650 offers each and matched all 6,144
output token IDs against the same-input AR control. The highest sampled
CPU temperature was 97.5 °C. These are execution and parity witnesses
on one workload. They do not establish task quality or a speed gain.

The unified worktree retains the original masked build attempt under
`evidence/g01-unified-q4-ple-intervals-build-20261212-r1/`. Strict C17
rejected direct function pointer casts. The r2 probe checks sizes and
copies the symbols. It verifies wrapper call sites, image and build ID.
The window below holds the commands, raw traces, release and review.
Reproduce offline from `b94510ad9` or later.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/ple_intervals.py \
  evidence/g01-unified-q4-ple-intervals-20261212-r1
```

#### Halo Q4 late consumer waits during prefill

The [eight-prompt replay](g01-halo-q4-ple-io-2026-12-12.json)
covers every prefill of the same original Q4 C8 short input under
FAIR. Each user submitted 2,048 physical IDs and requested 128 outputs
with native capacity 16,384, cache off and MTP depth two. The switch
separates newly admitted rows from ready decode peers. All four arms
were profiled. Times below are sums in ms over eight prompts. The last
column counts process storage reads in decimal MB between submission
and completion of the prepared stage. The lower bound excludes as much
of each wait as the recorded kernels could cover given marker slack.

| Arm | Split | Prefill | Wait | Wait outside kernels ≥ | Kernel union | Generic attention | Read MB |
|---|---|---:|---:|---:|---:|---:|---:|
| a | off | 11675.240 | 45.319 | 8.988 | 11619.192 | 2633.919 | 35.820 |
| b | on | 11712.058 | 1.413 | 0.013 | 11655.302 | 2645.841 | 6.308 |
| c | on | 11694.581 | 0.006 | 0.000 | 11649.863 | 2645.419 | 2.343 |
| d | off | 11960.513 | 290.836 | 246.541 | 11659.137 | 2648.547 | 176.353 |

The last control took 285.27 ms longer than the first. Its sixth
prompt alone waited 101.76 ms, at least 90.88 ms outside the recorded
kernel union. The fifth waited 49.59 ms with only 3.01 MB of reads.
This identifies substantial exposed host wait. The trace cannot
establish idle device time, a specific storage cause or an additive
speedup from eliminating the wait. The order and geometry of the
1,396 dispatches per prompt matched across all four arms at each of
the eight positions. Even with the reader ready, 12 generic attention
launches cost about 330 ms per prompt. Isolate that cost separately.

Each arm accepted 360 of 650 proposals. The 4,096 generated IDs matched
the same-input AR reference. Peak sampled CPU temperature was 98 °C.
The first offline replay failed an invalid equality between bracketed
process reads and lifetime reader counters. The former include other
reads and exclude time between brackets. The shared reader also serves
decode. Preserve the signed difference (−210,674 logical bytes per arm)
and verify the reader's own 320 bytes per call. The original reviewer
passed and remains unchanged. Replay 3 adds stage summaries.

Reproduce offline from `45ad88e3d` in the unified tree. Masked build
inputs are under `evidence/g01-unified-q4-ple-io-build-20261212-r1/`.
Keep these traces separate from unprofiled performance results.

```sh
python3 -B tools/qualification/qwen-mtp-confidence/ple_intervals.py --io \
  evidence/g01-unified-q4-ple-io-20261212-r1
```

#### Halo Q4 C8 dense attention selection

The [F32 trace](g01-halo-q4-c8-f32-2026-12-12.json) tests whether the
existing C1 automatic selector accounts for part of the multi-user
prefill cost. The composed executor normally enables it only for C1
text MTP. The private host overlay permits that selector on the same
Q4 short cohort as the preceding I/O diagnostic. The two arms use the
same executable, provider, HIP image, FAIR scheduler, eight distinct
2,048-token prompts, 16,384 positions, depth two, TG128 and cache off.
The experimental ready-peer split stays off. Each user has one dense
prefill. All per-chunk guards still apply.

Summed times per eight prompts are in ms. The last column gives
process reads in decimal MB. Selected attention counts the twelve
replaced launches per prompt. It excludes the separate fixed-shape
attention kernel present in both arms.

| Arm | F32 triple | Prefill | Wait | Wait outside kernels ≥ | Kernel union | Selected attention | Read MB |
|---|---|---:|---:|---:|---:|---:|---:|
| a | off | 11886.377 | 317.711 | 251.715 | 11576.479 | 2622.161 | 277.737 |
| b | on | 11505.081 | 796.673 | 710.024 | 10720.842 | 1720.091 | 221.561 |
| c | on | 10960.218 | 272.667 | 199.578 | 10703.616 | 1717.561 | 217.207 |
| d | off | 11784.012 | 150.108 | 101.468 | 11631.744 | 2644.523 | 125.501 |

Across 16 prompts per arm the selected attention time fell from 329.17
to 214.85 ms per prompt. The kernel union fell by 111.49 ms per prompt.
At each position, the other 1,384 kernel names and launch dimensions
matched in order. This comparison checks dispatch geometry, leaving
arguments, memory residency and execution time free to vary. Consumer
wait reached 796.67 ms in b. All 4,096 output IDs matched AR and each
cohort accepted 360 of 650 proposals. Peak sampled CPU was 97.875 °C.
Use the unprofiled comparison for the performance decision.

The first masked link placed a host object before the original archive
and failed the HIP image hash check. It never ran on the model.
`evidence/g01-unified-q4-c8-f32-build-20261212-r1/unused-build.json`
retains the discarded outputs' hashes. The r2 link replaces one member
inside a temporary archive, retaining the pinned device image
`0bff0944c70b0b4dbd207caeaf379ffe1a8dce5ae5b3ffa2a6313d4fc0c98aa2`.
The base build ID alone does not identify this diagnostic overlay.

#### Halo Q4 C8 unprofiled attention comparison

**Decision.** Keep the selector private. In the [two orders](g01-halo-q4-c8-f32-timing-2026-12-12.json)
the candidate raised prefill throughput, but aggregate generation fell
outside the loss allowance in each order. The screen required pooled
PP gain above the same order's generic PP spread and no TG loss beyond
the corresponding generic TG spread. Pool equal token counts over total
phase time. Spread is the higher of two control rates divided by the
lower, minus one. The gate uses exact ratios of integer nanoseconds.
Rates are tok/s for the eight users together.

| Order | Metric | Generic pooled | F32 pooled | Change | Control spread | Pass |
|---|---|---:|---:|---:|---:|---|
| ABBA | PP | 1411.94 | 1537.37 | +8.88% | 0.60% | yes |
| ABBA | TG | 73.006 | 72.819 | -0.26% | 0.19% | no |
| BAAB | PP | 1417.56 | 1531.13 | +8.01% | 0.01% | yes |
| BAAB | TG | 72.983 | 72.551 | -0.59% | 0.10% | no |

These eight runs reused the trace binary with no profiler or marker
library. The host wait clocks, process reads and event ledger remained
enabled in both arms. Every cohort matched the physical inputs and AR
outputs, for 8,192 checked output IDs. Each accepted 360 of 650 offers.
The per-user proposal counts, all 97 decode batch widths and placement
of the last prefill after seven decode calls matched. CPU peaked at
91.375 °C. Process and storage conditions can still vary.

Compared with the control, mean decode time before the last prompt
changed by −3.07 ms in ABBA and +55.67 ms in BAAB. The remaining 90
calls cost an extra 39.09 and 27.96 ms respectively. The second order
includes one slow early interval in h. Retain all runs. The timing
gate fails even though this sample cannot establish the cause of the
TG difference. Check matched steady decode controls and device clocks
before considering a production change. This single short cohort leaves
longer prompts, continuation state, logits and task quality open.

Replay from the unified qualification worktree. The released folders
contain commands, raw traces, review, archive and retirement receipts.
The first equality-boundary fixture failed on rounded rates and now
passes using integer ratios. The initial local CTest run exited 8 with
LeakSanitizer under ptrace. Outside ptrace all seven host cases and the
ASan/UBSan process-counter fixture passed. The r2 build folder retains
`check-host.sh`, both attempts and the 56 offline tests.

```sh
tool=tools/qualification/qwen-mtp-confidence/ple_intervals.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" --c8-f32 evidence/g01-unified-q4-c8-f32-20261212-r1 --check-table "$doc"
python3 -B "$tool" --c8-timing evidence/g01-unified-q4-c8-f32-timing-20261212-r1 --check-table "$doc"
```

#### Halo Q4 C8 decode waits

**Decision.** Keep the [original timing decision](#halo-q4-c8-unprofiled-attention-comparison).
The [owner diagnostic](g01-halo-q4-c8-waits-2026-12-12.json) did not
reproduce the large delays. Their cause remains open. All eight timing
runs and four probe runs remain in their respective groups.

Each run had seven decode calls before the final prefill and 90 after it.
At each zero-based ordinal take the mean candidate duration minus the
mean control duration within the original order. In ABBA, call 48
contributes 26.89 ms of the 39.09 ms extra late time. In BAAB, call 20
contributes 26.59 of 27.96 ms. The median late differences were +77.0
and +8.5 microseconds, with 63 and 47 positive differences out of 90.
The early difference in BAAB also includes three slow calls in arm h.

For diagnosis flag calls at least 10 ms over the same ordinal's median
across original controls a, d, f and g. This retrospective threshold
does not affect the throughput gate. Arm c at 48 and e at 20 exceed
that median by 53.93 and 52.94 ms. Each has one SCLK sample (2794 and
2790 MHz respectively). The late medians over sampled calls in those
arms are 2893 and 2896 MHz. Arm h at 3, 4 and 5 exceeds the reference
by 32.75, 31.02 and 40.64 ms. Sparse samples cannot establish clock
residency or the cause of a delay.

The four new runs used the same HIP image and private selector with
an additional synchronous owner probe. Times below cover all 97 decode
calls per run. Stream share divides time inside hipStreamSynchronize by
the sum of decode durations. It includes outstanding GPU work. Removing
a synchronization cannot be assumed to save that duration. The reader
column covers only outer lie_row_reader_wait calls on this thread.
Thread CPU overlaps the measured wall time. No probe arm crossed the
diagnostic threshold.

| Probe arm | Decode ms | Stream calls | Stream ms | Stream share | Reader calls | Reader ms | Longest read wait ms | Excess calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| a generic | 14034.59 | 1288 | 13252.32 | 94.43% | 125 | 6.39 | 0.348 | 0 |
| b automatic | 14027.41 | 1288 | 13249.73 | 94.46% | 125 | 9.20 | 0.882 | 0 |
| c automatic | 14025.79 | 1288 | 13214.53 | 94.22% | 125 | 33.68 | 1.107 | 0 |
| d generic | 14032.82 | 1288 | 13269.96 | 94.56% | 125 | 3.16 | 0.302 | 0 |

Across all twelve runs, 370 of 664 selected row positions had a
different DECODE_BEGIN reservation. Every difference was between six
and eight slots. The fixed depth was two (anchor and one draft) with
second-draft switches off. See `src/core_decode_dispatch.c` for credit
reporting and `src/models/qwen_session_control.c` for the prepare limit.
Usable credit, ordered job IDs, start and end positions, emitted counts
and outcomes matched. Each run emitted 360 pairs and 304 singletons.
All 12,288 output IDs matched the same AR oracle. A lower reservation
did not truncate a proposed burst in this sample. Quality outside the
fixture and performance without the probe require separate evidence.

Replay in the unified worktree. The adjacent `c8-waits-build` evidence
holds the masked link, the 97-record CPU fixture with nested calls,
error propagation and other-thread exclusion, and seven passing focused
ASan/UBSan host tests. The released window contains 38 verified files.
The first full replay exited 1 when the earlier seed comparison checked
the new working copy of the observer. Its archived source matches
`65f2f2ece`. Replay `d3a97a754` checks that fixed source digest and
the original sealed inputs, including the object. The evidence stayed
unchanged. All 61 host analysis tests and the chained replay passed.
The documentation worktree retains both logs in
`evidence/g01-c8-q4-decode-waits-review-20261212-r1/`.

```sh
tool=tools/qualification/qwen-mtp-confidence/decode_waits.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-waits-20261212-r1 --check-table "$doc"
```

#### Halo Q4 C8 generic controls

The [eight unchanged FAIR runs](g01-halo-q4-c8-generic-2026-12-12.json)
show that the earlier decode delays also occur with the selector off.
Aggregate PP ranged from 1362.96 to 1415.66 tok/s (median 1410.19).
Aggregate TG ranged from 70.18 to 73.06 tok/s (median 72.61).
The device, unprofiled binary, 8 × 2048 physical prompts, chunk 2048,
cache off, native 16K allocation, one draft, TG128 and peer split off
match the original comparison. CPU peaked at 91.25 °C. All eight runs
matched the AR oracle and every earlier dispatch position, completion
and usable credit. Across both windows, 463 of 664 raw credit
reservations varied within 6–8. Each row could emit at most two tokens.

The frozen plan uses times, so a negative original contrast means a
faster candidate. Each control pair sums two durations. Compare two
disjoint pairs with the absolute difference divided by their mean.
Enumerating the three partitions of every four-run subset gives 210
overlapping contrasts. Report nearest-rank p95 and unscaled median
absolute deviation (MAD). These eight sequential trials describe
variation on this host. They provide no independent confidence interval
or new acceptance margin. The last 90 calls include the 64 width-eight
calls followed by 26 calls draining the cohort.

| Phase | Median ms | MAD ms | Median gap | MAD of gaps | p95 gap | Original ABBA | Original BAAB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prefill | 11618.34 | 40.91 | 1.002% | 0.541% | 2.441% | -8.506% | -7.703% |
| All decode | 14102.09 | 73.90 | 0.986% | 0.548% | 2.604% | +0.256% | +0.594% |
| First 7 | 1594.66 | 14.19 | 3.023% | 1.526% | 7.265% | -0.194% | +3.460% |
| Last 90 | 12503.36 | 37.78 | 1.071% | 0.779% | 2.413% | +0.314% | +0.224% |
| Width 8 | 9744.08 | 37.28 | 1.052% | 0.695% | 2.460% | +0.390% | +0.292% |

Both original prefill differences exceed the generic p95 gap. Both
total decode differences are below the median generic gap. The FAIR
screen still failed its original TG criterion. Six controls had 33
calls at least 10 ms over the original per-ordinal median, including 23
after the last prefill. Arm f had 17 of those 23. Of the 33 calls, 26
have SCLK samples (2680–2852 MHz). Seven have none. This association
cannot identify a clock, temperature or software cause. Keep all calls.

The first local invocation pointed to the earlier owner-probe window
and correctly exited 1 on the plan identity check. The correct window
passed release verification, 62 hashes and independent reconstruction
of all five phases. Replay from the unified qualification worktree.

```sh
tool=tools/qualification/qwen-mtp-confidence/c8_variation.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-generic-20261212-r1 --check-table "$doc"
```

#### Halo Q4 C8 cold owner and attention

**Decision.** Leave the private selector off. With the server's cold
policy exercised directly through the core, both prefill comparisons
passed. The ABBA decode regression exceeded its predeclared allowance.
The [exclusive orders](g01-halo-q4-c8-exclusive-2026-12-12.json) use
the same original weights, binary, automatic selector, physical input,
output budgets, phase timers and pooled-rate rules as the
[FAIR comparison](#halo-q4-c8-unprofiled-attention-comparison).
Only the scheduling policy changed between the two experiments.
The comparison within each order changes the prefill selector only.
Rates are aggregate tok/s for eight users. Include every run.

| Order | Metric | Generic pooled | F32 pooled | Change | Control spread | Pass |
|---|---|---:|---:|---:|---:|---|
| ABBA | PP | 1428.45 | 1509.20 | +5.65% | 0.67% | yes |
| ABBA | TG | 73.024 | 72.805 | -0.30% | 0.22% | no |
| BAAB | PP | 1422.61 | 1545.86 | +8.66% | 0.15% | yes |
| BAAB | TG | 73.054 | 72.987 | -0.09% | 0.15% | yes |

Across 64 one-chunk prompts the lossless trace shows one FIFO owner at
a time, exclusive from acquisition through release. No other cold
prompt or decode advanced inside an interval. Each release was followed
by a decode batch before the next owner, reaching width eight. Median
ownership time was 1440.01 ms for generic and 1329.40 ms for automatic.
The longest interval was 1452.08 ms. This measures ownership inside the
core. It cannot establish client ITL, behavior between multiple chunks
or cache-hit behavior. The compact trace omits release reason fields.
Use the dedicated server fixtures for those contracts.

All 8,192 generated IDs match AR. Every cohort accepted 360 of 650
offers. All 97 dispatches and 664 row outcomes matched FAIR at usable
depth two. CPU peaked at 90.625 °C. In ABBA, mean decode duration rose
42.15 ms. At call 60 (zero based), arm b took 199.78 ms versus
147.37–148.23 ms in the other arms. This accounts for 26.09 ms of the
paired difference. The BAAB peak late difference was 5.47 ms at call
8. The earlier generic controls also showed occasional delays, but
cannot overturn either gate or establish causality for the cold policy.
Median cohort wall time across four observations per arm fell from
25.727 to 24.964 s. Quality beyond these inputs, logits and longer
continuations remain outside this comparison.

The first status lookup preceded admission. A second check confirmed
the original supervisor. The window ran once. Release, 62 hashes, the
independent trace and rate reconstruction and the replay passed.

```sh
tool=tools/qualification/qwen-mtp-confidence/c8_exclusive.py
doc=docs/development/validation/G01-RETAINED-BASELINES-2026-12-10.md
python3 -B "$tool" evidence/g01-unified-q4-c8-exclusive-20261212-r1 --check-table "$doc"
```

#### Halo Q2 C8 target recurrence

The [replayed GPU trace](g01-halo-c8-gdn-trace-2026-12-12.json)
matches every target kernel to the host submission that issued it.
Each of the 16 full cohorts per mode contains 36 repetitions of the
same three launches. The entries are mean sums in ms per cohort.

| Target stage | AR | MTP | Added ms |
| --- | ---: | ---: | ---: |
| GDN preparation | 0.076 | 0.089 | 0.012 |
| GDN recurrence | 5.031 | 9.234 | 4.202 |
| GDN epilogue | 0.168 | 0.413 | 0.245 |

The recurrence accounts for 94.2% of this family's extra kernel time.
Its grid stays at 6,144 × 4 × 8 work-items and groups of 128. The
`GdnKernel<true>` loop in `kernels/hip/qwen_flash/recurrent.hpp` reads
one state row, updates it for each position and stores the final state.
When a second position follows, it also stores a full first snapshot.
At 36 layers × 8 sequences × 48 heads × 128² F32 elements this extra
logical write is 864 MiB per full two-position cohort. State kept in
registers is reused. The subsequent [restores on rejection](#halo-q2-c8-rejected-state-cost)
occur in completion. This trace measures the combined second update and
snapshot cost. It cannot attribute the full increase to writes alone
or establish physical DRAM traffic. A useful next control would vary
the snapshot store on synthetic rows, keeping the two updates fixed.
Every real verifier still needs a correct rollback frontier.

Replay the three diagnostics from the roadmap checkout with the
original evidence trees available.

```sh
runs=../g01-unified-qualification/evidence
python3 tools/qualification/report-g01-c8-rollback.py --gdn "$runs/g01-unified-halo-c8-mtp-phase-20261212-r1"
python3 tools/qualification/report-g01-c8-down.py --short-iq2 "$runs"
python3 tools/qualification/report-g01-c8-inputs.py --budget "$runs/g01-unified-c8-mtp-corpora-20261212-r2"
```

#### Halo Q2 C8 rejected-state cost

The [offline count](g01-halo-c8-rollback-2026-12-12.json) reconciles the
raw restore dispatches and nanoseconds with the submitted kernels in
each completion phase. The trace covers 16 full cohorts per mode. Each
target dispatch visits 36 recurrent layers. On this two-position greedy
path a rejected proposal leaves the first position committed. For each
such sequence, completion submits 36 GDN restores, 36 convolution history
copies, one PLE copy and one extra stream synchronization. The only
kernels submitted during completion are restores and buffer copies.
There is no second target forward for accepted proposals in these samples.
The sampled eager-correction path has its own replay contract in
`src/models/qwen_session_control.c`.

| Restored sequences per call | Mode | Calls | Syncs per call | Mean target ms | Mean completion ms | Mean decode ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | AR | 16 | 8 | 88.441 | 0.68 | 89.856 |
| 3 | MTP | 2 | 11 | 130.555 | 6.81 | 145.551 |
| 4 | MTP | 3 | 12 | 128.464 | 7.35 | 143.415 |
| 5 | MTP | 8 | 13 | 128.772 | 8.91 | 145.443 |
| 6 | MTP | 3 | 14 | 129.090 | 9.83 | 146.444 |

Every MTP group above has the same 96 down launches for 16 target
positions, compared with 48 for eight AR positions. The target runs
before the verifier knows which proposals to reject. Mean completion
rises with the number of restores in this sample. The target means
show no corresponding trend. These small groups are observational.
The profile measures the cost of the full target even on the calls
with the fewest restores. Eliminating restore work alone would leave
the wider verification pass.

The 76 restored sequences across 128 sequence positions cost 2,736
restore launches. These 16 cohorts are a diagnostic sample. Use the
full-run counters below for acceptance. Each restore visits 48 × 128 ×
128 F32 elements. With one kept position, `RestoreGdnStateKernel` in
`kernels/hip/qwen_flash/recurrent.hpp` reads snapshot zero and writes
the persistent state. That gives 3 MiB in each direction per launch,
or 513 MiB read and 513 MiB written per MTP call on average. These are
logical payloads. Cache behavior and actual DRAM bandwidth remain
unknown. The 4.83 ms mean kernel sum is part of completion. It cannot
be added to completion wall time or extrapolated as guaranteed savings.

Replay from the roadmap checkout. Five negative controls in the local
`rollback-audit.log` reject changes to the restore count, duration,
sync count, completion kernel set and copy count.

```sh
python3 tools/qualification/report-g01-c8-rollback.py \
  ../g01-unified-qualification/evidence/g01-unified-halo-c8-mtp-phase-20261212-r1 \
  | cmp - docs/development/validation/g01-halo-c8-rollback-2026-12-12.json
```

#### Halo Q2 C8 rejection without recurrent copies

`feature/g01-unified-qualification@f4bd3e816` adds a default-off diagnostic
for the two-position greedy target. After the stream retires, a rejection
can exchange the live recurrent state and convolution history with their
first snapshot. Copying back to canonical addresses is still required for
single-session graph execution and before releasing the rollback bank.
The ordinary decode path, storage types, PLE and the target math stay fixed.

On the December 11 set the wrapped executable observes 354 exchanges of
36 layer pairs, including 175 exchanges back. It observes zero transitions
to single-session graph addresses. The witness verifies the selected path.
Only the four unwrapped MTP runs enter the two pairs. All six commands
produce the same 1,024 IDs per run, including the AR control. The original
8 × 8,192 inputs are disjoint slices, chunk 2,048, output 128 each,
native RoPE, capacity 16,384, greedy, no cache reuse. PP and aggregate TG
use total tokens over the respective core phase interval.

| Order | PP | TG | Decode ms per scheduler call | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| AR control | 1169.20 | 89.71 | 84.56 | — |
| MTP copy A1 | 1146.37 | 80.29 | 128.83 | 330 / 686 |
| MTP exchange B1 | 1114.89 | 80.38 | 128.69 | 330 / 686 |
| MTP exchange B2 | 1111.28 | 80.70 | 128.17 | 330 / 686 |
| MTP copy A2 | 1117.77 | 78.03 | 132.55 | 330 / 686 |

Paired TG changes are +0.11% and +3.42%. Mean per-run rates move
79.16 → 80.54 TG and 1132.07 → 1113.09 PP. Both decode intervals
shrink, with the smaller change inside the control spread. PP falls
2.75% and 0.58% even though the switch acts only after a rejected draft.
Keep this diagnostic disabled pending replication, graph re-entry, cache
export, cancellation and retirement checks. At 99 MTP calls the 135-call
AR control's 11.415 s budget allows 115.30 ms per call. Exchange averages
128.43 ms. Removing restores alone leaves a substantial deficit.

The five targeted host tests pass three times in each normal and sanitizer
build, including ASan, UBSan and leak checks. Host tests use synthetic
state. The [original-weight comparison](g01-halo-c8-views-2026-12-12.json)
replays all 55 hashes, the frozen reviewer and the two independent empty
post-release scans. Local evidence under
`worktrees/g01-unified-qualification/evidence/` uses the prefix
`g01-unified-rollback-view-` with `host`, `build`, `cohort` and `c8`
followed by `-20261212-r1/`. The frontend and the complete HIP device
bundle match between the ordinary and witness builds.

#### Halo Q2 C8 target HC projection

The phase replay correlates submissions with every reached kernel across
16 full cohorts per mode. In each target, 97 half-precision HC up
projections (10,240 by 320, F32 activations) use a 128-thread workgroup.
Their grid moves from 327,680 × 1 to 327,680 × 2. Mean kernel time
summed across the 97 calls rises from 6.878 to 12.247 ms. This accounts
for 5.369 ms of the 6.59 ms increase in small GEMM. Kernel sums are
diagnostic and can overlap other work. Rebuild the breakdown with
`python3 shapes.py | cmp - grids.json` in the local
`g01-unified-target-geometry-20261212-r1/` evidence directory.

The GPU operator probe links the same product object files and compares
the ordinary route with the existing packed rows helper. All 28 numeric
cases pass bitwise checks, including misalignment, tails and guarded
buffers. For timing, each graph cycles through 32 distinct synthetic
tables and runs five times per sample. Medians use eight alternating pairs
per width. The packed candidate wins all 32 pairs.

| Positions | Generic µs | Packed µs | Time change |
| ---: | ---: | ---: | ---: |
| 8 | 67.46 | 40.52 | −39.93% |
| 9 | 86.48 | 59.13 | −31.62% |
| 15 | 122.45 | 94.60 | −22.75% |
| 16 | 123.86 | 61.81 | −50.10% |

This probe uses synthetic operands. The 8-position result is a control.
Ordinary AR remains unchanged in the model comparison. See
`g01-unified-hc-up-c8-20261212-r1/`, including `build.sha256` and
`offline-matched-comparison.json`. All 24 hashes and the independent
release check pass. Plan
`b1db82b0af3c6b8fff612681348fe7c560fb632bab12c6f2c1a7064e95c6415f`,
release
`bf2dfa8f1101132f136a5f3f7e6178d8fa8b628fb31fd488396d242e93a2fda7`.

The [separate original-model run](g01-halo-c8-hc-2026-12-12.json)
isolates `LIE_DIAG_QWEN_BATCH_HC_UP` at 9–16 target positions using the
same December 11 inputs and protocol as the recurrent test. Recurrent
exchange stays off. The selector in `570c3ac5d` changes the guarded
gfx1151 Q2 target in the transitional provider. The diagnostic relinks
only `batch.cpp` into the `f4bd3e816` build and retains that original
build ID. Its source matches the CMake composition byte for byte.
The receipt binds the executable, recipe and source diff separately.
The full HIP device image matches the previous control. The local linker
warns that curl and the SDK may pull different libcrypto versions.
Both masked preflights pass. A clean integrated build remains a separate
qualification step.

A distinct host wrapper observes 8,342 eligible packed submissions across
86 target calls, 97 per call. Of these, 7,372 use two complete groups of
eight. The other 970 use one full group plus a generic tail. The raw
markers attest binding and successful host dispatch. They do not measure
kernel duration. Each of six model runs matches all 1,024 output IDs.
Each MTP run accepts 330 of 686 proposals in 99 scheduler calls versus
135 calls in AR. Exclude the wrapped run from all timing comparisons.

| Order | PP | Aggregate TG | Decode ms per scheduler call |
| --- | ---: | ---: | ---: |
| AR control | 1161.86 | 89.98 | 84.29 |
| MTP generic A1 | 1147.58 | 80.50 | 128.49 |
| MTP packed B1 | 1128.30 | 81.29 | 127.24 |
| MTP packed B2 | 1128.13 | 80.63 | 128.29 |
| MTP generic A2 | 1129.32 | 78.31 | 132.07 |

Paired TG changes are +0.98% and +2.95%.
Mean per-run TG moves 79.41 → 80.96.
PP moves 1138.45 → 1128.21, with paired changes
of -1.68% and -0.11%. The target branch
is unreachable during prefill. The two samples per arm do not isolate
the cause of PP variation. At 99 calls, matching the AR interval requires
114.95 ms per call. The candidate averages
127.76 ms. Keep both switches default-off.
A remaining question is the cost of the separate eight-row slices in
the Q8 projections and routed down path across the full decode, including
the underfilled tail.

Under the same evidence root, `g01-unified-target-hc-build-20261212-r1/`
contains the relink, source equality, tests and offline controls.
Five host tests pass three times in each normal and sanitizer build.
`g01-unified-target-hc-c8-20261212-r1/` contains the plan, reviewer,
55 verified hashes and two empty post-release scans. In both sets
the offline negative checks reject changes to the environment, switch,
draft total, output, phase time, missing marker and instrumentation of
a timed run. Replay the two tables from the roadmap checkout.

```sh
runs=../g01-unified-qualification/evidence
dest=docs/development/validation
python3 tools/qualification/report-g01-c8-inputs.py --abba FIRST_VIEW \
  "$runs/g01-unified-rollback-view-c8-20261212-r1" \
  | cmp - "$dest/g01-halo-c8-views-2026-12-12.json"
python3 tools/qualification/report-g01-c8-inputs.py --abba HC_UP \
  "$runs/g01-unified-target-hc-c8-20261212-r1" \
  | cmp - "$dest/g01-halo-c8-hc-2026-12-12.json"
```

#### Halo Q2 C8 target Q8 output

The [projection replay](g01-halo-c8-q8-trace-2026-12-12.json) resolves
two operators with the same 81,920-thread grid. Each target marker is
matched to HIP submissions on its own thread, then to GPU launches by
correlation ID. Sorted submissions tie each vector launch to its Q8_1
activation quantizer. The full sequence and all target kernel counts
and durations must match the sealed phase review in every cohort.

| Operator, M2560 | AR launches | MTP launches | AR ms | MTP ms | Added ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention or SSM output K6144 | 48 | 96 | 5.832 | 9.179 | 3.347 |
| Shared down K640, padded input stride 1024 | 48 | 96 | 0.781 | 1.043 | 0.262 |

These are mean kernel sums over 16 full cohorts per mode. The two
eight-position launches for K6144 address the same 16,711,680 logical
weight bytes per layer. The trace establishes the repeated dispatch.
How many bytes reached DRAM remains unknown. Even eliminating the
entire 3.347 ms difference would cover only part of the measured
[decode deficit](#halo-q2-c8-input-crossover).

On gfx1151, synthetic operands first exercised the existing kernels
with a test-only selector. The new entry at `6226944e0` then repeated
the check with the product object and no selector wrapper. For widths
9 through 16 each run tests four patterns, including signed zero and
subnormal scales, and compares output bits, guard values and input
integrity against two ordinary vector launches. The native entry also
refuses invalid widths, prefill and misaligned input. All 32 cases pass
in each run. Each trial times four replays of a graph over 16 distinct
weight tables after warmup. The table gives native-entry medians in
microseconds per operator over 12 order-balanced trials per width.

| Positions | Two slices | Grouped vector | One WMMA tile | Tile vs slices |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 102.809 | 89.440 | 89.579 | −12.87% |
| 12 | 107.043 | 89.585 | 90.582 | −15.38% |
| 15 | 115.590 | 93.517 | 91.268 | −21.04% |
| 16 | 119.197 | 94.192 | 91.069 | −23.60% |

Both alternatives beat the split reference in 48/48 trials. Width 16
accounts for 76 of the 86 eligible target calls on the December 11
inputs. The single tile therefore goes forward for a matched model
comparison. This arithmetic keeps the original Q8_0 and Q8_1 layout,
accumulation order and partial-tile mask. It has no prefill or AR entry.
An operator microbenchmark cannot determine aggregate throughput.

The unified worktree's `evidence/` contains the following records.

- `g01-unified-target-q8-attribution-20261212-r1/` contains the first
  split. The canonical replay matches all 64 per-cohort duration sums.
- `g01-unified-target-q8-output-20261212-r1/` retains the missing object
  and seed literal build failures. Build 2 passed. The selector experiment
  measured 118.857 → 91.346 µs at width 16. Release
  `8377cbea96a9dca806e098f32c93e59bf95f7b0e9ec2ec425338cb3c9ae5eb91`.
- `g01-unified-target-q8-entry-20261212-r1/` holds the native comparison.
  Release `ae6a8f92cbc8d89e14d41863949de7e54e46118f98c726f1e8a7a25d6065e698`.
  Both synthetic reviews replay byte for byte with 24 hashes each.
- `g01-unified-target-q8-host-20261212-r1/` records five policy, cache
  and rollback tests repeated three times in normal and sanitizer builds.
  The provider recipe check also passes. The masked build and historical
  cohort relink are in `g01-unified-target-q8-build-20261212-r1/` and
  `g01-unified-target-q8-cohort-20261212-r1/`. Both client links warn
  about libcrypto.so.4 and libcrypto.so.3. Only build identity was checked
  on the server. The normal bench, cohort bench and separate host witness
  have matching HIP images.

The [original Q2 comparison](g01-halo-c8-q8-2026-12-12.json) uses the eight
December 11 inputs, 8,192 physical tokens per user, chunk 2,048, native
RoPE, 16,384 positions, greedy TG128, and cache off. Only
`LIE_DIAG_QWEN_BATCH_Q8_OUTPUT` changes across timed MTP runs. Recurrent
views and HC up stay off. The separate host witness confirms 4,128
successful submissions, including 3,648 at width 16. Its times are excluded.
All six arms reproduce 1,024 IDs each. Every MTP arm uses 99 scheduler
calls and accepts 330 of 686 proposals. The AR control uses 135 calls.
Peak CPU temperature was 93.375 °C.

| Order | PP | Aggregate TG | Decode ms per scheduler call |
| --- | ---: | ---: | ---: |
| AR control | 1171.98 | 89.79 | 84.48 |
| MTP split A1 | 1148.54 | 80.47 | 128.54 |
| MTP tile B1 | 1137.19 | 79.06 | 130.83 |
| MTP tile B2 | 1134.00 | 79.32 | 130.40 |
| MTP split A2 | 1133.56 | 77.99 | 132.63 |

Mean per-run MTP TG 79.23 → 79.19, AR 89.79. Mean PP 1141.05 → 1135.59.
Paired TG changes from A1 to B1 and A2 to B2 are -1.76%, +1.70%.
Paired PP changes are -0.99%, +0.04%. The switch is read only in
target verification. Two observations per arm give limited evidence
on run-to-run variation. At 99 calls the AR reference allows
115.19 ms per call. The candidate still needs a reduction of
15.42 ms per call. The paired changes have opposite signs. Keep the
tile off by default. Scaling the synthetic width-16 difference by 48
layers gives just 1.35 ms per full cohort even if it transfers intact.
No calibrated bandwidth result or fresh task-quality score follows from
these timings.

The model receipt is in `g01-unified-target-q8-c8-20261212-r1/`.
Plan `cf3da185e175602e2bd934dd4d2aaa6f3e0eca47d77117ffdd05c0854f6be30c`.
Release `b7b040436a1e1c59707bcec7033e0b0143a84f5cd635597a49ffaef496d345f0`.
Independent replay, 55 artifact hashes and both retirement scans pass.
Replay from the roadmap checkout.

```sh
runs=../g01-unified-qualification/evidence
dest=docs/development/validation
python3 tools/qualification/report-g01-c8-rollback.py --q8-output \
  "$runs/g01-unified-halo-c8-mtp-phase-20261212-r1" \
  | cmp - "$dest/g01-halo-c8-q8-trace-2026-12-12.json"
python3 tools/qualification/report-g01-c8-inputs.py --abba Q8_OUTPUT \
  "$runs/g01-unified-target-q8-c8-20261212-r1" \
  | cmp - "$dest/g01-halo-c8-q8-2026-12-12.json"
```

#### Halo Q4 C8 release comparison

The original Q4 lossless row backing already exists. Its 102,400,491,520
bytes and sealed source and data identities agree with the historical
layout. The first metadata probe used the wrong receipt size. The
corrected 256-byte check passes. The Q4 follow-up checks its pinned
backing before model admission. All four Q4 commands, 37 stage hashes,
32 per-user output streams and the independent release verify.

| Q4 C8, 8K | Release PP / aggregate TG | Integrated PP / aggregate TG | PP change | TG change |
| --- | ---: | ---: | ---: | ---: |
| AR | 1,167.19 / 72.62 | 1,164.46 / 70.53 | −0.23% | −2.87% |
| MTP | 1,194.54 / 71.17 | 1,184.97 / 71.26 | −0.80% | +0.12% |

Q4 AR integrated TG is 68.31 and 72.91 tok/s in the two runs, against
72.23 and 73.01 for the release. Repeat a matched pair to determine
whether the low sample is reproducible. Both integrated MTP PP samples
fall below both historical values. Keep the small gap visible pending
a matched repeat. These direct-core runs retain their original
scheduler policy.
Plan `effb21f1aae7e1ddfb5a95acefd02e5b17e0c056bba91a560951f279411b9eaf`.
Release SHA256 `b7f1ee36ce60d9776625e5154f093b8820793401ff3d224e8f45bf04f10f0e1a`.

See `worktrees/g01-halo-serving/evidence/g01-halo-release-c8-receipt-discovery-20261211-r1/`
and the `g01-halo-q2-integrated-c8-8k-20261211-r1` and
`g01-halo-q4-integrated-c8-8k-20261211-r1` folders in the same evidence directory.

#### Halo Q2 C8 input crossover

Changing only the physical prompts moves aggregate Q2 MTP decode from
100.42 to 79.16 tok/s on one binary. The December 4 and December 11 labels
identify the **inputs**. All six measurements are from December 12.
Each cohort has eight distinct 8,192-token inputs, chunk2048, capacity
16,384, native RoPE, greedy TG128, ignored EOS and no KV reuse. Each AR
control runs once. MTP alternates ABBA. The rate divides total generated
tokens by summed shared-core decode time. It excludes prompt time.
Accepted, drafted and scheduler counts are per trial.

| Input | AR TG | MTP TG | Accepted/drafted | MTP calls | Two-ID streams |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dec 4 | 87.09 | 100.42 | 474/544 | 81 | 4 |
| Dec 11 | 89.33 | 79.16 | 330/686 | 99 | 0 |

Dec 4 MTP measures 101.56 and 99.30 tok/s (124.48 and 127.31 ms/call). AR takes 135 calls at 87.10 ms/call. At the observed acceptance the MTP break-even cost is 145.16 ms/call.

Dec 11 MTP measures 80.35 and 77.99 tok/s (128.72 and 132.62 ms/call). AR takes 135 calls at 84.91 ms/call. At the observed acceptance the MTP break-even cost is 115.79 ms/call.

On the first set MTP beats AR by 15.31%. On the second it trails AR
by 11.39%. At 99 calls it needs about 14.88 ms less per call to break
even. Mean MTP decode time increases from 10.197 to 12.936 s between
the two sets. Holding the first set's cost per call fixed, 18 additional
calls account for 2.266 s of that 2.739 s difference. This arithmetic
depends on the order of decomposition. It does not isolate a single
kernel or explain acceptance on other prompts. The previously measured
December 5 release on the second set was 79.99 tok/s. These samples do
not establish a material code slowdown against that release.

The [per-user counters](g01-halo-c8-inputs-2026-12-12.json) reconcile each
128-token stream independently. At this depth every per-user advance
commits one token plus any accepted draft. On Dec 11 the 99 scheduler
calls contain 687 batched rows and seven singleton rows. Adding the 330
accepted drafts gives 1,024 outputs. AR uses 1,022 batched and two singleton
rows. The same check on Dec 4 gives 544 batched rows, six singletons and
474 accepted drafts. The four streams with only two distinct output IDs
accept 255/256 drafts. The other four accept 219/288. The separate
[completion trace](#halo-q2-c8-rejected-state-cost) shows what the
verifier actually executes after acceptance or rejection.

The [per-user call budget](g01-halo-c8-cost-2026-12-12.json) separates
the scheduler from the cost of the verifier. On December 11 inputs
the eight users require 91, 87, 83, 87, 95, 88, 78 and 85 advances in
both MTP runs. With these draft decisions and at most one advance
per user per dispatch, the longest sequence needs 95 calls. Packing
the same work better could therefore remove at most four of 99 calls.
At the observed mean of 130.67 ms per call, matching the AR control
would require at most 87 calls. Repacking changes the cost of a call,
so a scheduler change would also have to reduce the mean or change
the work.

For a goal of 150 aggregate TG the 1,024 outputs have a 6.827 s
budget. The current 99 calls would have to average at most 68.96 ms.
Even a perfect one-draft run with eight active users throughout takes
at least 64 calls, allowing 106.67 ms per call at that goal. These
are conditional budgets. They establish neither a hardware bandwidth
limit nor a matched measurement against another engine.


All 6,144 generated IDs match their respective archived outputs. Four
December 4 streams each contain only two unique IDs. Three alternate
through all 128 output positions. The fourth alternates after six
positions. The physical inputs themselves remain distinct. The December
11 streams contain 38–94 unique IDs each. This input sensitivity explains
why the earlier high TG is a poor general target. Exact repetition of a
loop is output parity and carries no evidence of answer quality. Preserve
both the matched release comparison and these diagnostic controls.

R1's ordinary client rejected the historical cohort flags before inference
(exit 2). The failure release verifies 14 artifacts. R2 uses the same
historical cohort frontend for both physical input arrays flattened in
user order and relinked against core `795e47d80`. The masked HIP image
matches the unified build. Inspect [the receipts and per-run counters](g01-halo-c8-inputs-2026-12-12.json)
for the six raw decode and prefill intervals, ordered-input hashes and
execution order. The independent replay and 51 artifact hashes pass.
Run from the roadmap checkout with the unified worktree alongside it.

```sh
python3 tools/qualification/report-g01-c8-inputs.py \
  ../g01-unified-qualification/evidence/g01-unified-c8-mtp-corpora-20261212-r2 \
  | cmp - docs/development/validation/g01-halo-c8-inputs-2026-12-12.json
```

#### Halo Q2 routed down replay

A synchronized readback of selected expert IDs on `795e47d80` retains
the HIP image, all 1,024 output IDs and 330/686 accepted proposals.
The readback invalidates throughput. The 76 full 16-position calls
contain 3,648 layer dispatches, 583,680 selected slots and 256,092
distinct (dispatch, expert) pairs. No token repeats an expert.
For the existing gate grouping rule, two eight-position slices would
need 319,353 groups versus 265,102 across the full width. Group counts
alone cannot measure traffic or savings for the down operator.
See `g01-unified-halo-c8-mtp-routes-20261212-r1/remote/mtp-auto.stderr`
and `offline-matched-comparison.json` in the unified evidence directory.
The release and replay verify all 20 files.

A separate gfx1151 synthetic comparison replays 48 of the observed
16-position routes, one per layer spread over the 76 calls. Generated
weights and activations isolate the operator. R1's zero-tail alternative
fails at width one, index 2,877 (`c02d8b64` versus `c02d8b66`). No timing
follows. The failure release verifies 13 files. R2 retains the full
arithmetic. Each alternative passes 66 cases including guards, exceptional
scales and exact packed and result words. Six paired trials alternate
order and each times six graph launches after warmup. The figures sum
the per-sample medians for the 48 observed shapes.

| Change from two slices | Control ms | Candidate ms | Change | Faster samples |
| --- | ---: | ---: | ---: | ---: |
| Single wide quantize and down | 20.889 | 20.507 | −1.83% | 47/48 |
| Wide with stable expert ordering | 20.922 | 21.148 | +1.08% | 5/48 |

The direct wide operator saves about 0.38 ms on these samples. This
isolates the small cost of the slice boundary. The additional positions
still require their own dot products. The ordering experiment includes
the sort. Neither changes production dispatch. Check
`g01-unified-q2-down-order-20261212-r1/check-failure-release.py` and
`g01-unified-q2-down-order-20261212-r2/offline-matched-comparison.json`.
R2 verifies 24 hashes with release
`29949df048be475c11894a2e2fc208175cbc23d293ed4545116f951a0eca6af3`.

A further offline check on the same captured IDs counts potential
weight sharing in adjacent pairs of target positions. With ten expert
slots per position, requiring equal slot rank would save just 29,775
of the 583,680 logical weight uses (5.10%). Matching the same expert
anywhere in each adjacent pair could save 145,339 uses (24.90%).
The latter leaves 438,341 groups, compared with 378,870 under free
pairing across all 16 positions. These counts assume one weight read
per group. They leave the activations, scale factors and results
independent. They neither establish that the current kernel reads
from DRAM on every use nor that a grouped implementation would win.
Preserve slot and reduction order when checking this hypothesis.
Replay `python3 reuse.py | cmp - logical.json` in
`g01-unified-target-route-reuse-20261212-r1/` in the unified evidence
directory. The replay verifies the sealed route log and the original
counts before testing alternative pairings.

#### Halo Q2 C8 down specialization

The [target witness](g01-halo-c8-down-2026-12-12.json) counts what
the Q2 model actually verifies for the December 11 inputs. Read rows
and scheduler calls separately. The witness reads the same first
65,536 IDs from a larger token file and reproduces all 1,024 outputs.

| Mode | Shared calls | Single calls | User advances inside batches | Batched target positions | Total accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 133 | 2 | 1,022 | 1,022 | 0 / 0 |
| MTP | 92 | 7 | 687 | 1,369 | 330 / 686 |

MTP commits 687 + 7 + 330 = 1,024 tokens. Its shared forwards cover
682 additional positions beyond the 687 user advances. The other four
proposals fall outside those shared markers. The acceptance counts
cover both kinds of calls. Together the 356 rejected drafts and
the extra state restoration explain why fewer calls can still cost
more. The marker counts exclude target positions on single calls.
They measure neither bytes read nor absolute GPU time.

The workload is the original Q2 verifier at two positions per user.
The reference `Q2DownRowsKernel<Q2_K,4>` uses a 32 × 8 block, four
output rows per wave, physical K768, logical K640 and M2560. Each
eight-position slice has 80 expert slots. One hypothesis was that
sharing weights between positions of the same sequence would pay for
the extra work. A separate control specializes only the known geometry,
leaving both weight loads and the arithmetic independent.

The [operator replay](g01-halo-c8-down-2026-12-12.json) takes layer
`i` from full target batch `floor(75*i/47)`, indexed from zero.
The sample has 1,939 adjacent matches among 7,680 slots. A small
device map links equal experts across ranks while allowing the other
slots to compute independently. Keep each slot's own Q8_1 scales,
dot products and reduction order. Charge mapping, activation packing
and both slices. Only the routing is from real inference. The weights
and activations are synthetic.

The first run stops before timing. Switching to two rows per wave
changes output word 2,877 at width one on distinct routes from
`c02d8b64` to `c02d8b66`. There is no partner at that width. The
failure isolates a geometry change and does not implicate the pair map.
The rejected run has 13 sealed files and a verified failure release.
The repeat retains four rows per wave throughout. All 66 cases per arm
pass the original packed-byte, bitwise output, map and guard tests.
Each warmed graph timing covers six launches. Each layer has six
alternating pairs. Times sum medians over the 48 sampled layers.
The two order columns split the pairs by which arm ran first.

| Comparison | Control ms | Candidate ms | Change | Control first | Candidate first | Faster layers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Generic → fixed | 20.866 | 20.341 | −2.51% | −2.36% | −2.63% | 48/48 |
| Fixed → paired | 20.253 | 23.540 | +16.23% | +16.53% | +15.75% | 0/48 |
| Generic → paired | 20.761 | 23.493 | +13.16% | +12.98% | +12.99% | 0/48 |

The compiled paired variant uses 110 vector registers versus 77 for
fixed and 78 for generic, with zero scratch. Register counts and
logical weight reuse do not measure memory bandwidth. Reject pairing
under this mapping. The independent layout run retains four rows per
wave and compares how many of the eight waves in each block work on
the same slot. Every comparison uses its own generic control.

| Waves per slot | Control ms | Fixed ms | Change | Control first | Candidate first | Faster layers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.813 | 20.283 | −2.54% | −2.34% | −2.70% | 48/48 |
| 2 | 20.865 | 20.538 | −1.57% | −1.53% | −1.58% | 48/48 |
| 4 | 20.920 | 20.704 | −1.03% | −0.92% | −1.14% | 43/48 |
| 8 | 20.970 | 21.057 | +0.42% | +0.46% | +0.41% | 16/48 |

The best repeat saves 0.53 ms on the sampled operator. Both successful
runs verify 24 sealed files each. The independent replay checks the
source capture, all three releases, route selection, comparable case
counts, both execution orders and the original review. Seven altered
records are rejected in `evidence/g01-c8-down-replay-20261212-r1/`
in the roadmap worktree. The raw scopes under the unified evidence
directory are `g01-unified-q2-down-pairs-20261212-r1/`,
`g01-unified-q2-down-pairs-20261212-r2/` and
`g01-unified-q2-down-layout-20261212-r1/`. The diagnostic sources,
build flags, ISA audit and raw stdout are in each scope.

```sh
python3 tools/qualification/report-g01-c8-down.py ../g01-unified-qualification/evidence |
  cmp - docs/development/validation/g01-halo-c8-down-2026-12-12.json
```

##### Original Q2 at C8

The [full-model comparison](g01-halo-c8-fixed-2026-12-12.json)
relinks the historical C8 frontend of `6226944e0` with the exact
`probe.o` measured in the layout experiment. The reported build ID
belongs to the parent. The new executable and HIP image have distinct
hashes. This diagnostic lives outside production. It uses fixed indexing
only for complete 80-slot Q2 down slices with the expected layout.
The original dispatch handles other requests. AR runs without the
selector. MTP changes only `LIE_DIAG_QWEN_BATCH_FIXED_DOWN`, in order
off, on, on, off. The HC up, recurrent view and Q8 output experiments
remain disabled. All eight streams have 8,192 physical input tokens
per user from the December 11 set, with chunk2048, greedy TG128, native
RoPE, 16,384 positions and no cache reuse.

A separate instrumented executable has the same HIP image. It records
7,824 successful host submissions. The earlier, independently captured
target histogram predicts 76 windows of 16 positions and 11 windows of
8–15 positions, hence 163 full slices × 48 layers. The witness checks
selection without measuring bandwidth. Exclude its timing. PP and TG
below divide 65,536 and 1,024 tokens by the respective core phase times.

| Arm | PP tok/s | Aggregate TG tok/s | Decode ms per call |
| --- | ---: | ---: | ---: |
| AR control | 1,172.08 | 89.94 | 84.34 |
| MTP off 1 | 1,149.78 | 80.40 | 128.65 |
| MTP on 1 | 1,136.98 | 78.54 | 131.70 |
| MTP on 2 | 1,133.57 | 78.55 | 131.68 |
| MTP off 2 | 1,134.17 | 78.19 | 132.29 |

The change misses its predeclared requirement of lower decode time
in both orders. Paired TG changes are −2.31% and +0.46%. The mean
of the two per-run TG values is 79.29 off and 78.54 on. Corresponding
mean PP values are 1,141.98 and 1,135.28. This selector runs in decode.
The prefill spread is a control for run variation. The two controls
themselves differ by 2.21 tok/s. There is no reproducible model-level
gain. Leave the fixed geometry out of production.

The six original-model runs retain all 6,144 output IDs. Each MTP
run accepts 330 of 686 proposals in 99 scheduler calls, against 135
calls in AR. To match the measured AR time at this acceptance, the
mean MTP call would need to take 115.00 ms. It takes 130.47 ms with
the switch off and 131.69 ms with it on. The 15.46 ms baseline gap
exceeds the isolated 0.53 ms operator saving by an order of magnitude.
The release passes two independent empty scans, 55 sealed hashes and
offline replay. Peak CPU temperature is 92.875 °C. The first status
query arrived before admission and found no receipt. A later query
verified the live supervisor without resubmitting.

The diagnostic wrapper and relink recipe are under the unified
`evidence/g01-unified-q2-down-fixed-build-20261212-r1/`. The reviewer
rehearsal rejects a missing dispatch marker. Rebuild the public summary
from the sealed results without running inference.

```sh
python3 tools/qualification/report-g01-c8-inputs.py --abba FIXED_DOWN \
  ../g01-unified-qualification/evidence/g01-unified-q2-down-fixed-c8-20261212-r1 |
  cmp - docs/development/validation/g01-halo-c8-fixed-2026-12-12.json
```

##### Q2_K scale loads and integer correction

The [independent replay](g01-halo-c8-q2-dot-2026-12-12.json) retains
all 48 route samples from the original Q2 MTP target. Weights and
activations are synthetic. At sixteen positions this operation accounted
for 20.92 ms of summed kernel time across 48 layers in the earlier full
cohort diagnostic. The same operation took 10.90 ms at eight positions.
Each probe keeps four rows per wave, two slices, full K768 arithmetic,
Q8_1 packing and the original reduction. Each compares with an adjacent
generic control. The first fixed arm separates the effect of specialization
from changing how scales are loaded.

* R1 passed 66 cases each for fixed indexing and packed scales. Factoring
  the minimum correction into a reused four-byte activation sum and an
  integer multiply reduced static dot instructions from 32 to 20.
  At width 1, pattern 0, output index 4,947 differed by two ULP
  (`412035c4` versus `412035c6`). The integer identity does not ensure
  equal floating-point accumulation in the compiled kernels. The exact
  cause remains unisolated. Numeric exit 1 stopped the run before the
  combined arm and all timings. Independent retirement checks and all
  13 artifact hashes passed.
* R2 excluded the factored correction. Both remaining arms match all 66
  cases, including zero padding, special scales and output guards. The
  six alternating pairs per layer include six warmed graph launches per
  measurement. The 24 artifact hashes, reviewer, release and independent
  replay passed.

| Arm | Generic ms | Test ms | Change | Generic first | Test first | Faster layers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed indexing | 20.9495 | 20.4153 | −2.550% | −2.500% | −2.539% | 48/48 |
| Packed scales | 20.9008 | 20.9130 | +0.058% | +0.109% | +0.037% | 28/48 |

The 16 static byte loads became four 64-bit loads. Each lane now reads
additional scale bytes. This instruction count cannot establish traffic
on the memory bus. The sum of per-layer median times rose in both
orders and missed the improvement relative to fixed indexing. Reject
packed loads for this geometry. The fixed-only result is consistent with
the earlier operator screen. Preserve its separate negative model result.
No new model or production dispatch change follows from this experiment.

Replay from the unified checkout at `d84d12c97` or later. Inputs are
under `evidence/g01-unified-q2-down-dot-20261212-r{1,2}/`.

```sh
python3 -B tools/qualification/report-g01-c8-down.py evidence --q2-dot
```

#### Unified Halo server and embedded predictor admission

The graphics image of the trace server matches the ordinary server at
`795e47d80`. Both masked build checks and 14 original-model cases exit 0.
The combined remote reviewer exits 1 on an expected SSD directory outside
its witness allowlist. The on-host driver creates `<case>.ssd` beside
`<case>-witness`. Only the latter belongs in the receipt. The original
reviewer passes on the 550 sealed artifacts, including every individual
review script. Reproduce in
`worktrees/g01-unified-qualification/evidence/g01-unified-halo-serving-20261212-r1/`
with `python3 review.py remote "$(cat plan.sha256)" --stdout | cmp - offline-review.json`.
Recreating both empty SSD directories reproduces exit 1. The corrected
wrapper returns byte-identical results on those inputs and still rejects
an unexpected directory. No remote combined review file exists.
The local pre-admission port mismatch was also retained and fixed before
submission. Release SHA256
`706e6957c24797f74357478e40e288246087c493dd8c5eb444f65ab7a678aaea`.

| Fixture | Observed on the unified build |
| --- | --- |
| Q2 AR seven plus one and eight cold | FIFO ownership, eight retirements, maximum decode width eight and HTTP 429 on request nine. |
| Q4 AR and MTP six plus two | Six peers resume, eight retire, HTTP 429 on request nine. Both traces report zero loss. |
| Q2 AR and MTP RAM | Full hit restores 1,917 with no compute. Partial restores 1,853 and computes 77. Miss computes 1,917. |
| Q2 live | AR restores 1,933 and computes 23. The MTP negative control computes all 1,956 without claiming a hit. |
| Q2 disconnect | After two chunks, AR releases in 486 ms and MTP in 511 ms. Each resumes six, completes seven and cancels one. Single observations. |
| Q2 unread TCP client | Backpressure stops AR at 65 and MTP at 158 tokens. An independent peer finishes four prefill calls and the slot reopens after disconnect. |
| Q2 mixed SSD, AR and MTP | Full hit restores 1,918 with zero prefill. Partial restores 1,854 and computes 72. Miss computes 1,915. No lost events. |

The initial SSD fixture took 156.73 s AR and 317.77 s MTP including startup,
work and shutdown. During MTP admission, the owned process had already
read 293,667,859,176 logical bytes before the first traced request.
The provider binds the same 147,207,127,040-byte GGUF as both target and
predictor. In the previous identity stream each role caused a complete
hash. A wrapped `pread` test reproduces this independently of storage speed.

`bd4f04c56` hashes that shared payload once, with a new role-specific
identity and stability/readability checks on both bound files. Separate
files keep their ordered reads. Five tests pass three times in each of
ordinary and sanitized builds. The earlier red fixture and the initial
sandbox LeakSanitizer failure are in `g01-unified-ssd-identity-host-20261212-r1`.
The original HIP image is unchanged. For the repeat only the known private
`.ssd` directories are excluded by the wrapper. The frozen SSD reviewer
is byte-identical. Both runs pass it with the same four sets of input
and output IDs and counts per mode. Total times are 108.58 s AR and
94.32 s MTP, including 96.30 and 84.57 s to readiness, respectively.
The ready process counters are 192.48 and 193.99 GB logical reads, which
include other I/O. AR improved too, so differences in absolute wall time
cannot all be attributed to the change. These are individual starts
outside the inference timers.

From the same evidence parent, `cd g01-unified-ssd-mixed-20261212-r1`
and run `python3 compare.py` to recheck both inventories and case equality.
The repeat verifies 114 files and two independent empty retirement scans.
Release SHA256
`500d47a5132d08aa3350e312aa46dad466eaec3667578ff82ed3e18a4d659674`.

#### Same-window Q4 C8 confirmation

The pinned release executable and `fb3c37da5` run together on Halo with
the same frontend, inputs and flags. The AR order is release, integrated,
integrated, release. MTP reverses it. Both use the same lossless row backing.
The harmonic means summarize two samples per arm and mode.

| Mode | Release PP / aggregate TG | Integrated PP / aggregate TG | PP change | TG change |
| --- | ---: | ---: | ---: | ---: |
| AR | 1,192.75 / 73.02 | 1,189.23 / 72.99 | −0.30% | −0.03% |
| MTP | 1,190.67 / 71.21 | 1,190.31 / 71.16 | −0.03% | −0.07% |

The two matched AR TG changes are −0.11% and +0.05%. The two MTP PP
changes are +0.08% and −0.14%. The earlier lower results do not repeat
in this direct comparison. The host VM counters again indicate background
reclaim and cannot attribute the earlier low sample to a specific cause.
All eight requests, 64 archived output streams, 66 artifact hashes,
offline review and two independent release scans verify.
[Comparison data and receipt hashes](g01-halo-q4-c8-matched-2026-12-11.json).
Raw scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-c8-matched-abba-20261211-r1/`.

The historical C8 frontend has also been relinked against the current
`67bce4242` integrated bench. The parent and relink have byte-identical
HIP images (`e0dcba3701f94d0bfba68cf7d30bd99cef3135d60c4ffabd776c65e842b32804`)
and matching GPU-masked build identity. The separate Q2 and Q4 manifests
pass offline rehearsal on the exact archived inputs, geometry, flags and
arm order. The Q4 runner retains its original read-only backing identity
check. Both scopes need a fresh verified predecessor before admission.
Neither rehearsal supplies model output or timing. Current build and
reproducible preparation are in
`worktrees/g01-halo-serving/evidence/g01-halo-combined-c8-build-20261211-r1/`.

#### Current Halo Q4 C8 replay

The current `67bce4242` replays the historical Q4 C8 workload on the same
verified lossless row backing. It retains eight distinct 8,192-token
prompts, chunk2048, TG128, native RoPE, 16,384 allocated positions and
cache off. Each mode has two observations with harmonic aggregation.

| Mode | Released PP / aggregate TG | Current PP / aggregate TG | Current end-to-end aggregate TG |
| --- | ---: | ---: | ---: |
| AR | 1,167.19 / 72.62 | 1,128.81 / 72.86 | 14.14 |
| MTP | 1,194.54 / 71.17 | 1,187.82 / 71.13 | 14.65 |

All 32 streams match their released witnesses and agree across AR and
MTP. Current AR PP samples are 1,077.91 and 1,184.75 tok/s. The lower
sample drives the 3.29% harmonic mean deficit against the separate
release. Current AR TG samples are 72.65 and 73.06, against 72.23 and
73.01 for the release. The earlier Q4 C8 decode outlier is absent.
Current MTP is 2.37% below current AR in aggregate decode, similar to
the retained release rates. It offers 667 drafts and accepts 344 in
both arms. Whole-request throughput varies by +7.60% and −0.41%
between AR and MTP in opposing orders.

All four commands, local replay, 37 stage hashes and independent
release pass. Plan
`daecffb20baa81376b08b44e36ec91a07baa6b8905ace1860ff95e035085b252`.
Release `505b67286ff6ec4f26581061267eac7ef9d1fd1865f7a326887ce46bb5a31719`.
Scope `worktrees/g01-halo-serving/evidence/g01-halo-q4-combined-c8-8k-20261211-r1/`.

### Optional delegation during G01

The owner authorizes bounded read-only tasks on idle nodes served by LIE.
The December 11 loopback probes use HTTP GET through SSH. Port 8000
refuses on both reference Spark and Halo. The alternate listeners checked
return redirects, 404s or timeouts. Noninteractive sudo succeeds on the
reference Spark. Its frozen deployment needs a reachable existing LIE
endpoint before it can take a delegated task. The development Spark is
assigned to G01 builds and qualification. The probes are in
`worktrees/eco-p00-roadmap/evidence/g01-lie-worker-availability-20261211-r1/`
and `g01-lie-worker-availability-20261211-r2/` in the same evidence directory.
The later R3 reference-Spark probe confirms `sudo -n true` and finds no
loopback listener on ports 8000, 8080, 3000 or 19880. An eligible existing
LIE service must be reachable before assigning a delegated request there.
Evidence `worktrees/eco-p00-roadmap/evidence/g01-lie-worker-availability-20261211-r3/`.

After confirming Halo's latest release and empty KFD scans, an isolated
loopback LIE server executes one read-only Chat Completions task on original
Antirez Q2. It receives the fixed Spark timing summary with no tools or
workspace access. The answer reports PP changes of −6.61% at 131,072 and
−19.86% at 262,015 positions. Both agree with independently recomputed
values. It recommends profiling operator occupancy and memory behavior
before assigning cause. The answer is a second analysis of existing results.
The benchmark receipts remain the evidence for G01.

Masked preflight, the Q2 request, server shutdown, frozen review and local
replay all exit 0. All 24 collected hashes and two external retirement
scans verify. Plan
`428b8957901341b76428a0d6cccfed7fd3053b55f84e1cfb1697a0d1f9322a72`.
Release SHA256 `2b36ed91736b0265d76c71e83faba7207a0459681f1650c84ee4d7ce2db595fd`.
See `worktrees/g01-halo-serving/evidence/g01-halo-lie-worker-20261211-r1/`.
The temporary server retires within this scope. Check current readiness
and ownership before each later delegation.

After the scheduler window closes on Halo, a second bounded task asks the
same model to assess the incomplete eight-cold AR trace. The R2 input
mistakenly calls 302 events retained. The source counts 302 attempted, of
which 241 were retained and 61 dropped. R3 corrects the input to those
three numbers. The response gives 20.25% and says AR exclusivity is
unproven. It reaches the 256-token cap, leaves its JSON incomplete and
suggests matching AR event IDs against the independent MTP run. That
comparison cannot test a property of the missing AR events. The review
exits 1 and the answer provides no scheduling evidence. The owner-side
review uses the original traces with zero drops required.

Both temporary servers retire. R3 verifies all 24 collected hashes and
two external scans with no owned process or KFD client. Plan
`eda2aa34a36e2f52435fac8ac9fe389c274722b13771fde6c1521be28d1a231f`.
Release SHA256 `c273f0a2f95d853e4888bb5787e408bc3ad520b843143b52c059f084b59b0a52`.
See `worktrees/g01-halo-serving/evidence/g01-halo-lie-worker-20261211-r2/`
and `g01-halo-lie-worker-20261211-r3/`.

R4 uses the idle interval on Halo after the Q2 C8 release. The original
Q2 model reviews only the Spark QSA ABBA summary and returns the deep PP
gain (24.73%), no demonstrated benefit at 131,072 and insufficient
evidence for quality across other workloads. It uses no tools or files.
The answer stops after 37 completion tokens and the independent reviewer
verifies all three fields, all 24 stage hashes and two empty retirement
scans. The server is closed before the next Halo benchmark scope.
Plan `88b7d45f7c78c7474aacb44f8a349401c3dfdf5941a6e2bf266fb77302a17c9e`.
Release SHA256 `ee378d634bf33b102efed66d72f2ec18ad012fc45b5ea2c9f44028bdecf9cc73`.
See `worktrees/g01-halo-serving/evidence/g01-halo-lie-worker-20261211-r4/`.

At 02:12 UTC a fresh reference Spark check confirms noninteractive sudo
and the same TCP listeners as the earlier loopback check. There is still
no reachable existing LIE endpoint identified for that node. Evidence
`worktrees/eco-p00-roadmap/evidence/g01-lie-worker-availability-20261211-r4/`.

### Spark original-weight precision and the historical SP12 experiments

The original-weight intake `b4e6d6e84` changed the common execution policy.
The current public policy defaults to zero FP8 staging budget and returns
`LIE_UNSUPPORTED` for any nonzero budget for Q8-to-FP8 lossy weight staging.
The existing fixture verifies the default, three refused requests, the
preserved policy on refusal and native dense/joint selector behavior. It
passes three iterations in normal and sanitizer modes on the combined
branch. The first test invocation exits 127 because CMake is outside PATH.
The repeat uses the same cached CMake already pinned in the build tree.

The recorded FP8 staging results remain component evidence for the
historical configuration. Keep SP12 partial and retain the unresolved
quality scope in the Spark plan. A native FP8 format, if evaluated, needs its
own format identity and comparison. Use the original weights for the current
Q2/Q4 performance recovery.
See `worktrees/g01-spark-serving/evidence/g01-spark-sp12-precision-policy-host-20261211-r1/`.

Point's [historical gfx1150 baseline](../../benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
is PP 479.881 and TG 10.440, C1 PP2048/TG128, Unsloth UD-Q4_K_XL. The later
cross-platform branch retains a masked build for original Antirez Qwen on
gfx1150. Its model identity and evidence scope differ from the historical
run. An earlier Point check fails with `No route to host` (exit 255).
The December 11 recheck reaches the host and identifies `llama-router.service`
with live `llama-server` GPU client PID 2048. The matched gate awaits a
free GPU window. The user router continues serving.
See `worktrees/g01-halo-serving/evidence/g01-point-readiness-20261211-r8/`.

## Halo server scheduler qualification

The serving candidate `77c9273b248efc19d5b77d1a69e1aafa1d1e18bb`
combines the verified first-chunk change and a separately committed
shared-core scheduling policy. Its normal server was built with GPUs masked.
The original-model diagnostic relinks the same objects with a bounded consumer
of the core scheduling trace. A synthetic host smoke exercised that consumer
before use. Keep the traced workload separate from throughput runs.

R1 (`g01-halo-serving-staggered-20261210-r1`) starts six 47-token requests,
waits until all are actively streaming, then admits two distinct 1,916-token
cold prompts in order. Each cold prompt spans 512+512+512+380 physical
tokens. Both original Q2 AR/MTP server workloads return all 672 requested
output tokens across eight requests. Each ninth request is refused with
HTTP 429 and `queue_full`. Physical prompt and output IDs were captured by
the server with stable job IDs.

| Mode | Lossless owner events | Cold A / B exclusive span | New decode starts during either span | Peak decode batch | Peer decoders resumed |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 262 | 2.279 / 2.170 s | 0 | 8 | 6 |
| MTP | 168 | 2.177 / 2.178 s | 0 | 8 | 6 |

The MTP server exited 0 after writing the complete trace. The R1 supervisor
then rejected the server KFD entry during the exit race and terminated the
outer client with `-15`. That failure stays in the strong receipt. The
external verification found empty owned-process and KFD scans. The strong
receipt additionally records both loopback ports free in two scans.
All 95 collected artifacts matched their hashes. Replaying the independent
review on those artifacts exits 0 and confirms that no other cold prefill
advanced during either exclusive span. R2 records and validates the server
PID, process group and start ticks while it is a live member of the owned
group.

R1 plan `945d356850e18f38bb865a6a4d57965eecf8fde42fc2cd580f1dc922ad84f061`,
strong `39f03307353612517265f64d3c893b1f0de7a9d7e91774bde05c6e24fc5cf70d`,
release `8b9d8e5399bc6b33ea77c9252a23b117d7281190420029af753cebe617858bcf`,
offline review `effb2a84292930ef6ba5060aab19762b5742451d080e4a4be7dad021df1c83af`.
Collected paths are under
`worktrees/g01-halo-serving/evidence/g01-halo-serving-staggered-20261210-r1/`.
R2 (`g01-halo-serving-staggered-20261210-r2`) passed the masked build
check, all six original-weight client/server phases and the independent review.
Each pair uses the same eight physical prompts and matches all eight
output-ID sequences within AR and within MTP. The ninth request is refused
in each phase. All 279 artifact hashes verified. The closure has two empty
owned-process, KFD and listening-port scans. Peak CPU was 81.375 °C.

| Policy | AR / MTP owner events | New decode starts during a late prefill, AR / MTP | Peak decode rows | Discarded trace events |
| --- | ---: | ---: | ---: | ---: |
| Cold-exclusive | 262 / 168 | 0 / 0 | 8 | 0 |
| FAIR | 246 / 152 | 7 / 7 | 8 | 0 |
| SWEEP | 236 / 140 | 3 / 3 | 8 | 0 |

R2 plan `36a4b38ffd748d2ab94ebbf51e88867640440a26db5bb843b674c9362b6cb580`,
strong `7788d1205829942a37908282cdc5c7a7b56757ec5a32fbbebc4e40b7a8905834`,
release `f1a711dedb5cdd5dd706c72e255e116e2622e52fd94636c66778f0047ab7e05b`,
review `4ff4ad52aa866e025edf37559b9ddcb34395308c05cebbf12beeff27b0df4c21`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-staggered-20261210-r2/remote/`.
The live witness disables prefix caching. Trace counts establish device-owner
scheduling behavior in this scope. The following windows cover Q4, RAM
cache hits and the uninstrumented policy comparison.

The following window, `g01-halo-serving-cache-q4-20261210-r1`, closes the
sequential Q2 RAM and the Q4 six-plus-two trace cases in both AR and MTP.
Q2 full hits restore 1,917 physical tokens and make zero prefill calls.
Output IDs match the seed request. Partial hits restore 1,853 tokens and
compute 77 new tokens in two calls. Neither hit acquires cold exclusivity.
The separate miss restores zero tokens and takes exclusivity through its
five prefill calls. Both Q4 modes reach eight decode rows, refuse a ninth
request and resume all six peers, with no decode start or other prefill
during the late four-chunk exclusive spans. All four live arms and the
review exit 0. 159 hashes, model identity and release are verified.

Plan `c7a555a8900fcf32833a7dc7c79f5def10fd923ce3637e1efb96f7a241868f49`,
strong `2bfc93d0d30429e297522b41b39f5fe316565ca5bed7ff12db97c554f8f7b3c0`,
release `8cff4a9ff8e60aa59a438fa575995e1ba886eb675ccaf48975de00288a5ab0e0`,
review `fcd54e8aa34186df90cb4c4fb49d690f4b9872e481b17b38b6779a9fc4a4d377`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-cache-q4-20261210-r1/remote/`.
Cold scheduling with an actually rejected restore and seven prior decoders
was also replayed ten times in the normal and ASan/UBSan synthetic suites
at `f5c24ff40`. The restore fault retires with no decode, new prefill or
false reuse event. The following sections report live disconnect and mixed SSD
cases separately from the sequential RAM qualification.


### Uninstrumented Halo policy comparison

The original Q2/Q4 AR/MTP server ran FAIR, cold-exclusive and SWEEP for
the same staggered six-plus-two workload. Each cell has one warmup and
three measured cohorts of 672 output tokens, with 512-token chunking and
caching off. Numbers are medians. Slashes within a cell follow the order
FAIR / cold-exclusive / SWEEP.

| Model and mode | Prepared PP, tok/s | Aggregate executor TG, tok/s | Cohort goodput, tok/s | New prompt TTFT p50, ms | Existing peer SSE gap p99, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q2 AR | 768.42 / 764.64 / 767.36 | 95.46 / 95.36 / 98.53 | 53.88 / 53.72 / 54.81 | 4691 / 3481 / 4721 | 665 / 2311 / 1265 |
| Q2 MTP | 764.22 / 761.48 / 765.46 | 123.87 / 123.83 / 130.44 | 61.63 / 61.51 / 63.28 | 5019 / 3588 / 4928 | 699 / 2364 / 1298 |
| Q4 AR | 376.41 / 375.78 / 376.09 | 82.08 / 82.23 / 88.54 | 35.01 / 35.00 / 36.12 | 9847 / 7500 / 10095 | 1399 / 4977 / 2716 |
| Q4 MTP | 375.30 / 375.80 / 375.38 | 99.26 / 99.58 / 123.26 | 37.67 / 37.75 / 40.70 | 10424 / 7917 / 10497 | 1480 / 5292 / 2745 |

Cold-exclusive cuts median cold TTFT by 24–29% versus FAIR. Peer SSE gaps
grow across the full cold span. Cohort goodput stays close to FAIR and
SWEEP completes this workload faster, particularly Q4 MTP. SSE gaps measure
client-observed content events. An MTP event can carry several tokens, so
the samples do not establish per-token ITL. The raw review contains sample
counts, ranges, per-request goodput, queue/latency percentiles, fairness
and makespan. The server timing
scope differs from the direct PP2048 client.

All 12 arms and the review exit 0. All 135 artifact hashes and two empty
external retirement scans verify. Peak sampled CPU temperature is 89.25 C.
Plan `d7000e7b111db043429b914f0d3d70405d4518cc36b1428fae28e475258fa636`,
review `89db393590d594ce796cad4d8fcb87d14c8c39695b28c3b8d4d67d205bfcc11f`,
strong `4d698be8f43420c93484617c85fb35433b84ba94efd6afed4ea24b5e456e241b`,
release `ccbd185a8d4ab0776d4ce63e8c87685d5bfb2c8f2c75ea409fd6b3c51b8a77eb`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-metrics-20261210-r1/`.

The sealed owner traces also report time between tokens for the six active
peers after the first late prompt arrives. Each row is one cohort. The
timestamp marks executor return before output validation. Tokens returned
together by MTP share that timestamp. The separate analysis preserves both
zero gaps within a batch and gaps between nonempty decode results. Counts
reconcile with successful HTTP output for every job.

| Model and mode | Policy | Token intervals | p50, ms | p95, ms | p99, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Q2 AR | FAIR | 555 | 78.00 | 606.82 | 659.88 |
| Q2 AR | Cold-exclusive | 555 | 77.92 | 79.09 | 2251.88 |
| Q2 AR | SWEEP | 570 | 77.54 | 79.22 | 1245.75 |
| Q2 MTP | FAIR | 535 | 42.45 | 638.03 | 688.55 |
| Q2 MTP | Cold-exclusive | 535 | 42.36 | 118.98 | 2301.94 |
| Q2 MTP | SWEEP | 564 | 0.00 | 116.98 | 1280.35 |
| Q4 AR | Cold-exclusive | 555 | 88.54 | 92.24 | 5207.05 |
| Q4 MTP | Cold-exclusive | 540 | 83.53 | 118.64 | 5280.71 |

Q2 cold-exclusive concentrates the peer delay into fewer, longer intervals.
Use the repeated uninstrumented server cohorts for client-visible estimates.
The hash-checking reduction and per-peer results are in
`worktrees/g01-halo-serving/evidence/g01-halo-serving-itl-offline-20261210-r1/`.

### Original-model disconnect during cold prefill

In Q2 AR and MTP, six streaming peers stayed active while a new cold
prompt started. The client disconnected during the second 512-token chunk.
The executor retired that chunk safely, released ownership with cancellation
status and resumed all six peers. No decode began during ownership and the
cancelled request advanced no further. All six peers and the next distinct
request completed. The socket-close-to-retirement intervals were 472.68 ms
(AR) and 501.12 ms (MTP). These intervals include the in-flight chunk tail.
They are diagnostic single observations.

In R1 the trace consumer published the cold boundary too late for its trigger
and aborted before the planned disconnect. R2 demonstrated the actual
disconnects, but overflowed the bounded trace ring with 192-output peers.
R3 retained the same cold prompts and shortened peer budgets to 80 output
tokens. Both R3 runs and review exit 0, with 226/148 events and zero loss.
All 99 artifact hashes and independent retirement passed. Plan
`b89c489c35063e3f7f3c3a43e82dfab2a65649f96f083b4a14a42a277c4ed1c8`,
review `da773d2ef92bef8e4dc3402714b28f06f419764de45a384a87d30deb29916fcc`,
strong `98cb62de55762d885da2590471e02042984922218086a54b56bf5fd06f736653`,
release `aff1541780dbb448a2d47bbd5fabc8e0b324d7d63de2bf8320460c48491850f5`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-disconnect-20261210-r3/`.

### Unread TCP receive window with a cold peer

The normal combined server `f5750b7eb` serves an original Q2 streaming
request over a real TCP socket with a 1 KiB requested receive buffer.
The client sends its request and reads zero bytes. In AR the server stops
at 65 generated tokens. In MTP it stops at 158. Across six 75 ms checks
the stalled request stays active with no generated-token or decode-start
progress. A distinct prompt completes four cold prefill chunks and
returns the expected case code while the first request remains blocked.
The TCP disconnect produces one cancellation, zero failed requests and
an empty scheduler. A follow-up prompt completes in both modes.

Both server exits, the review, 34 file hashes and independent lock
verification pass. Plan
`b0ba979b994049eb270f0b016da5cc949f581ab9c812d337105d4dbde6f4860e`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-slow-client-20261210-r1/`.

### Fatal prefill lifecycle with six peers

`8a537fab7` extends the real C17 core fixture with a synthetic fatal failure
on the second chunk of the exclusive cold prefill. Six credit-blocked
peers return credit during that request and a second cold prompt waits.
The failure retires the owner and all seven peers with backend errors,
releases cold ownership once, takes no additional decode dispatch and
leaves zero active and queued jobs. The bounded contract and mixed-arrival
CTests pass ten repeats each in normal and ASan/UBSan builds. LSan was
excluded for the host ptrace restriction. The first run with the broader
regex lacked the separate bounded-test binary and remains in evidence.
See `worktrees/g01-cold-prefill/evidence/g01-cold-prefill-fatal-peers-host-20261210-r1/`.

### Nonmutating SSD read error falls back to exclusive prefill

`3cad3a5eb` injects EIO into an optional SSD read before device state is
applied. The original C17 store/core records a miss and no state upload.
The request takes cold ownership, recomputes all eight fixture tokens in
two chunks and only starts decode after release. The provider and storage
request are synthetic and the store uses a real isolated fixture path.
Both native-state and KVC tests pass five repeats under normal and
ASan/UBSan builds. See
`worktrees/g01-cold-prefill/evidence/g01-cold-prefill-ssd-miss-host-20261210-r1/`.

### Cancellation waits for a cold prefill region

`e8b5909c0` adds a synthetic async provider case. An acknowledged
cancellation leaves the cold owner and its outstanding region fence
in place while a peer regains decode credit and another cold prompt
waits. When the fence retires, the cancelled owner emits zero tokens,
the peer decodes, and the next FIFO cold request runs both chunks.
The core remains ready and all resources retire. The region lifetime
CTest passes ten repeats each in normal and ASan/UBSan builds.
The test is included in the combined Halo branch as `53bd7de65`.
The combined revision passes five scheduler, region and SSD CTests five
times each in normal and ASan/UBSan builds. The first local configure
failed to resolve libyaml. The repeat uses the same existing local
dependency as the scheduler baseline. See
`worktrees/g01-halo-serving/evidence/g01-combined-scheduler-host-20261210-r1/`.
See `worktrees/g01-cold-prefill/evidence/g01-cold-prefill-region-cancel-host-20261210-r1/`.

The current integrated source `a3838f4c3` repeats nine focused CTests five
times each in the normal and ASan/UBSan/LeakSanitizer builds, with all
90 invocations passing. The set covers owner policy, region cancellation,
real fixture SSD reads, preparation retirement and the Chat/Responses HTTP
generation paths with and without MTP. These are host contracts with GPU
masked and synthetic providers. See
`worktrees/g01-halo-serving/evidence/g01-combined-scheduler-current-host-20261211-r1/`.

### Real SSD hits alongside cold prefill

A private SSD store seeded a checkpoint from original Q2. The AR and MTP
fixtures each complete nine requests. Five peers remain active when a
distinct miss and two SSD hit requests arrive. Live and RAM reuse are
disabled. The full SSD hit restores 1,918 physical tokens, makes zero
prefill calls and matches the seed output IDs. The partial restores 1,854
and computes 72 new tokens in two prefill calls. Neither takes cold
ownership. The unrelated miss restores zero and computes all 1,915 tokens
in five calls while holding exclusivity. No new decode begins inside that
span. The two traces contain 224/164 events with zero drops.

R1 hit a 100-second readiness cutoff before inference while the runtime
computed its full SSD compatibility identity for the original model and
linked binaries. R2 explicitly scopes this calculation and allows up to
480 seconds before declaring readiness failure. Both GPU model commands
and the R2 review exit 0. All 111 artifact hashes and independent
retirement verify. The following section covers live reuse. Real slow clients and additional
recovery cases remain separate.

Plan `53f8b75f903a211e751b7ade2b823fb7604783a0722fb3fec0c4390a91941242`,
review `8d7b44884c3b88be5bb94b3db2a549ba97196d47229ff25c1fdcfba2453d2256`,
strong `1fff3080c80461ecd93644ca2e8e1dcab8a5af99245259d52d7f30addc0bf783`,
release `1a61179d41a4277dfed35d9dfc15a9edad8ed961d39a850c2180ec062123f5d3`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-mixed-ssd-20261210-r2/`.

### Real live KV continuation alongside cold work

Original Q2 AR continues a rendered chat after its exact generated
frontier. Physical prompt and output IDs from the seed form the prefix
of the next input. With five active peers and a cold miss, the continuation
reuses 1,933 live tokens and computes 23 new tokens in a single call
without acquiring exclusivity. RAM and SSD retention are disabled.
The matching MTP negative control presents the same physical prefix.
The adapter deliberately refuses live retention with active drafts. That
request reuses zero tokens and computes all 1,956 in four chunks under
cold ownership. Both scopes complete eight requests. There are 195/142
trace records, zero drops and no decode inside the actual cold spans.
The earlier SSD and RAM MTP results cover genuine validated restores.

The R1 review failed on a witness field that lives in HTTP timing and
then identified the unsupported MTP live case. Offline replay verifies
both paths. R2 freezes the corrected two-path expectation before replay.
Both model commands, review, 102 artifact hashes and external verification
pass. Plan `0516d337c99c0f531dc1ff872d1be4ee14e3f942b973bcc0364a5b166c48fc11`,
review `8db2829ae9847dc0a9413fce5fa3ffd4c4078186ec538ca22ede09e8b90b2e86`,
strong `bd1143c60b98844d5af12531095323f8fc30a094aa4221ebc5ca6c3a01ef8853`,
release `d440d523ef216c78f1346419a7157eb42f79c2e4b11c8ac3feb0f879de6f6b88`.
See `worktrees/g01-halo-serving/evidence/g01-halo-serving-mixed-live-20261210-r2/`.

### Paired original-model server quality

`77c9273b` and the combined `f5750b7eb` serve the same original Q2/Q4
weights through the normal server. Each build runs AR and embedded MTP
with C1, a 4,096-position allocation, chunk 2,048 and cache disabled. The
three matched requests check exact recall of an early fact, a structured
arithmetic answer, and a typed tool-call result with a known argument.
The tool call is returned as data. The fixture executes no tool. Every
request verifies physical prompt accounting with two prefill calls and
zero cached tokens. The independent review finds 24/24 expected answers
and no control-to-candidate quality failures in this bounded fixture.

The R1 Q2 AR control returns all three expected outputs and exits zero.
Its runner fails because the driver omits the child PID/start receipt.
R2 publishes the identity from inside the owned process group before
sending requests. All ten commands, the frozen reviewer, 99 artifact
hashes and the independent release check pass. See
`worktrees/g01-halo-serving/evidence/g01-halo-serving-quality-20261210-r2/`.
Plan `c4134c5c85440c4ee365a44f930e9ea1fde9bf507aa84d335c1b6c5aa02a4888`,
review `5dd32fd9490836b6acdf6af92f162942e6e61c1aeb0a1073445a52ca717b4dba`,
strong `18a8bf30701f2f47570d1b07f4dcc7eae86e13a8297429703979f71e89ad3f5f`,
release `7559226991033426044d943526ea1aec91da30a8a4386c97f43a599fda81b3cf`.

### Pages source and preview

Read-only remote ref evidence on December 10 binds public master to
`34b186381e27c945fa8db5e2522749593139c013`, develop to
`9e793a64d725394ee5763b03dd1f143a4a2d8a6c` and gh-pages to
`92ff15b8f7eb3f4b2990aac0dbe72783c0caede7`. The local preview
`docs/g01-pages-preview@0441342f5` retains historical release graphs and
adds an explicitly scoped table backed by the same JSON as the README.
The checker verifies links, row values and release data preservation.
Desktop and mobile Firefox renders and served page/data checks passed.
The table uses the existing narrow-screen card layout.
See `evidence/g01-public-ref-check-20261210/refs.tsv` and
`evidence/g01-pages-bench-preview-20261210-r3/result.json` and
`evidence/g01-pages-table-preview-20261210-r2/result.json`. Final release
tables depend on the remaining performance and correctness gates.
