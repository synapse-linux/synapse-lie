<!-- SPDX-License-Identifier: MIT -->
# Q8 hinted leaf: actual model route R864 and host symmetry repair R865

## Actual model evidence and decision

R864's two matched original-Q2 C1 8K profiles pass actual workload/review/driver,
collection,external retirement and identical saved-trace CPU replay. The hinted
GPU function really executes192times:144SSM input and48attention-QKV calls over
four decode forwards. Module residency alone is no longer the evidence.
The control executes192original selected-CU calls instead. Every other model
kernel count and geometry matches after renaming only this target family.
Original prefill work,physical token IDs,stored values and all other numerical
modules remain unchanged;both four-ID output streams match.

**No throughput benefit is claimed from these traces.** Profiling adds kernel
and HIP API collection;this is not the requested unprofiled PP2048/TG128 curve.
R861's small operator gains remain separate. Model quality is not assessed.

Before the canonical comparison,source review identifies a host-path
asymmetry in the original R863 screen:control returns through the original
C17 automatic owner,but candidate bypasses it and calls the hinted enqueue.
Although GPU arithmetic is matched,this also changes repeated owner/once/
binding work and cold metadata queries. A whole-model delta from that screen
would not isolate only the weight hints. No such throughput run has occurred.

R865 moves the private comparison one level lower,to the **numerical enqueue**.
Both arms now execute the exact selected C17 automatic owner,shape/phase gate,
original once state and binding construction. Only the numerical target differs
at its existing leaf. This repair has real normal/sanitizer CPU checks;it
still needs a fresh actual model link and runtime check. R864's successful
original evidence remains unchanged and is not attributed to the repaired code.
Production defaults,MTP and the live server remain unchanged.

## Frozen actual-model scope

| Setting | Actual R864 value |
| --- | --- |
| Model/input | Original read-only Qwen3.8 Q2;identical8192physical IDs |
| Client | R863same captured shared-core bench binary in both arms |
| Protocol | `--suite corpus-walk-core`,C1,chunk2048,one8Kpoint,TG4 |
| MTP / live cache / RAM cache | Off / off /0 |
| Context/position | Capacity262273,Yarn2 |
| Tracing | `rocprofv3 --kernel-trace --hip-trace --output-format csv` |
| Single differing diagnostic | `LIE_DIAG_Q8_WEIGHT_CACHE_HINT=0/1` |
| Host counts | Explicitly enabled for diagnostic evidence,not throughput |
| Numerical build | None;exact qualified object reused |

Masking both preflight runs verifies the actual core identity without a model
request. The same original storage reader confirms direct source reuse,no
new persistent encoded copy,and unchanged model/cache metadata. R864 does not
patch a task,harness,sampling policy,original model or host setting.

## Actual kernel,phase and graph/API witnesses

| Witness | Control | Candidate |
| --- | ---: | ---: |
| Original CU GPU calls |192|0|
| Hinted CU GPU calls |0|192|
| M16384 / M13312 GPU calls |144 /48|144 /48|
| Target Q8 calls in prefill/startup |0 /0|0 /0|
| Target GPU calls before first graph launch |48|48|
| Target GPU calls after first graph launch |144|144|
| HIP begin/end capture |2 /2|2 /2|
| HIP graph instantiate / graph launch |2 /6|2 /6|
| Recorded native / hinted host submissions |96 /0|0 /96|
| Failed host submissions |0|0|

Both target shapes retain64-thread wave32 geometry,2560LDS and zero recorded
scratch. The whole loaded native module matches retained selected CU image
`d7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c`;
the actual hinted module matches
`11f5bfe778970184722205bdc64369d2f4110db557618efeafdbc06f5dee9a04`.
The candidate GPU name is `mul_mat_vec_q8_k_weight_hint`,rather than merely a
new name in the static plan. Both modules are resident in both arms.

Actual physical Embed boundaries independently identify four2048-token
prefill chunks and four ordinary decode forwards. The complete normalized
startup,prefill and decode counts/grids match the retained selected8Ktrace,
not just the two Q8 totals. The earlier indexer mark/scorer/fallback reader is
reused unchanged for phase/invariant checks. Only the known Q8 function name
is normalized for cross-arm comparison;raw CSV data stays intact.

The GPU kernel trace and HIP API trace share retained timestamps. There are
48target calls before the first graph-launch start and144after it in each arm.
This witnesses actual eager execution and Q8 execution after actual capture/
replay APIs. It does **not** dump every whole-model graph node or prove exact
per-node argument membership. `exact_graph_node_membership_verified=false`
remains explicit. The complete operator's graph/argument checks already pass
in R861;those are a different scope.

96host submissions are not192GPUexecutions:recorded eager/capture bodies and
replayed device graphs are different counters. The report does not multiply
host counts into replay counts. All profiled per-kernel duration differences
and kernel/union/overlap/gap/span arithmetic close with zero residual;their
values remain diagnostic,not a speed or bottleneck-cause conclusion.

## Reader preparation and preserved local failures

A real saved selected8Ktrace is reconciled before admission. Explicit CPU-only
fixtures test renamed target names,API framing,loaded-image bytes and the
whole-case reader;they do not prove device execution. Missing/wrong target,
geometry,LDS,scratch,empty/duplicate trace,missing graph API,incorrect loaded
bytes,scope/frame/archive/identity and child-status controls are refused.
The actual model run subsequently supplies the real CSV/images/counters.

Three local preparation failures are retained:the preflight source identity
was unchanged rather than changed;copied old runner-source fingerprints were
incorrectly included in the draft's immutable scope map;and a toy loaded-image
receipt used sorted map order instead of parent/candidate order. These are
repaired before freeze with no remote stage/admission/model work. The final
scope has19exactly unchanged ownership helpers;the main flow differs only in
the plan-bound preflight selector name. Failure exit7 from a CPU dummy profiler
is preserved through the real worker. No successful inference is repeated to
repair a local toy or checker.

## Host-path asymmetry and actual R865 repair

The original outer wrapper looked like:

```
common existing caller -> private outer wrapper
  OFF -> real automatic owner -> native numerical enqueue
  ON  -> hinted numerical enqueue
```

Besides different init queries,the candidate omitted the automatic owner's
repeated C17 validation/once/binding work. This is source-backed execution
structure,not a measured explanation for any model gain or regression.

The repaired private composition is:

```
common existing caller -> unchanged real automatic owner
  -> native module once/binding -> private numerical-leaf wrapper
       OFF -> native numerical enqueue
       ON  -> hinted numerical enqueue
```

The shared source is byte-identical to the retained compiled R757 owner.
Unsupported/MTP/prefill paths retain their existing actual caller exclusions
and fallback;the leaf wrapper does not invent an AR flag from rows1.
It constructs no duplicate binding and performs no extra automatic-owner query.
Both arms prepare the native and hinted modules along the same owner path.
Numerical objects and arithmetic remain unchanged.

R865 compiles the **real** `src/models/qwen_q8_cu_submit.c` into both host tests;
it is no longer a replacement automatic-owner mock. GNU linker wrapping is at
`lie_hip_qwen_q8_cu_mode_enqueue`,the same seam required by the next model link.
Two actual C17 programs and30normal/ASan/UBSan/LeakSanitizer executions pass.
Each covers both shapes,256submissions/eight threads,13native unsupported
fallbacks,two invalid spans,one-time parent/hint preparation,sticky errors and
no error-triggered second launch. Only numerical/device leaves are mocked.
Both arms exercise the original parent initialization,including its errors.
No CMake/CTest,HIP build or model forward is claimed for this local repair.

The next actual build must include `src/models/qwen_q8_cu_submit.c` and its
existing private header in test-source export,use the new leaf wrap symbol,
and expect10C17+2host-onlyHIP units/31CTests. The old frozen R863recipe must not
be silently reused. Original numerical object SHA256 remains
`7214452cbef82fec231d9815e816ff773e792688431cab3fd0ee7190c8a367a8`.
Current frontend/HTTP fixes still need preservation before product promotion.

## Actual release and remaining gates

R864planSHA256`7b3735e25b8cb22feb01cb099e2004ce222a0f7382e50bc8c4c0918f616dc7d9`
admits11:05:11UTC,keeper1101976/start145066825,and releases11:05:49UTC.
Strong closureSHA256`6e9b15d44a9ade0d3ea182a8532e0447cd3e8fd0a701d1951ec07902290ac4d3`;
releaseSHA256`df43fa40228e366038262ccb1b14d60a0853d609af21273637857949768e8ef1`.
All55collected artifact hashes and two external owned PID/start/group/KFD
scans verify;model/cache metadata is unchanged and registrytail matches release.
Saved-trace CPU replay exits0 and is identical to frozen review,with no new
profile or model request. PeakGPU71C/CPU91.75C stays within the frozen bounds.
Owner-waived FD/port policy remains explicit;no future grant or current scope.

The existing R861/R863 checklist now records the original model GPU connection
as demonstrated. Its remaining work is still concrete:

- fresh actual model link of the symmetric R865leaf seam and its target tests;
- runtime witness of that repaired composition;
- canonical unprofiled original-Q2 PP2048/TG128/chunk2048,C1,cache-off,
  fixed-input warmup/ABBA context curve through256K,with all samples retained;
- automatic qualified phase/context delivery with current frontend fixes intact.

No throughput/default/quality gate is closed by the two diagnostic profiles.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r864-q8-weight-hint-model-route/`
and `r865-q8-weight-hint-symmetric-owner/`. Raw CSV/module/input payloads remain
outside Git;`route-result.json`,original review,55hash strong receipt and saved
CPU replay bind the actual result. New source/tests are first-party MIT;
unchanged numerical Gufo/MIT provenance remains preserved.

## R868 local preparation while the new Mini runs

The repaired composition is now exported as a fresh528-file capsule, with the
actual R790 metadata-corrected model as the matched parent. Its numerical
images are the same39 selected images. All105link-input pins include R866's
already-qualified HTTP response object: the next server keeps the committed
context-length classification fix without compiling another numerical unit.
Bench, server and captured clients retain the same model/numerical archives.

The exact `qwen_q8_cu_submit.c.o` member is extracted from the actual R790
model archive and matches the retained R757 member byte for byte. GNU symbol
inspection finds its undefined numerical-leaf reference. One local C17 test
program links that **actual object**, with only numerical leaves mocked;
15selector/error/concurrency executions pass. This supplements the earlier
30normal/sanitized source-owner executions. Local peakCPU51.375C. A first intake
assumes the owner belongs to the core archive and exits1; the retained error
is corrected by inspecting the actual model archive. It is not a model failure.

48method-refusal controls and exact preservation of18owned lifecycle helpers
pass. The capsule includes the real C17 owner and its private header, expects
10C17/2host-onlyHIP units and31actual CTests, and wraps only
`lie_hip_qwen_q8_cu_mode_enqueue`. Its prepared build/review drivers replace
the old asymmetric recipe. No actual CMake/CTest, HIP link, numerical launch,
model benchmark, default change or new .157 admission occurs in this step.
The current Mini R867 remains the sole active scope. R868 has no frozen
admission plan and must pin its actual release before any remote build.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r868-q8-weight-hint-symmetric-build/`.
The large raw R864review/reference census remain local and are SHA-bound by
the frozen scope/strong receipt; the tracked result projection is not a copy
of every per-kernel record. No throughput claim is inferred from host tests.

## R868 post-Mini freeze guard

The future freezer now requires the exact R867plan, collected inventory,
strong/release receipt hashes, two clean owned-group/KFD scans, absent owned
containers and unchanged model metadata before any network lookup. After that
lookup, the original Mini keeper must be absent and the live registry must
still end at its release. All141 installed/link inputs are freshly
verified by their frozen pins; original ownership helpers remain unchanged.
No plan, stage, reservation or admission is created while the Mini is active.

CPU-only validation rehashes all790saved R848artifacts, including the saved
server executable rather than model payload. The original12PASS/five reward0/
two context-exception outcome remains unchanged.32inconsistent-retirement
fixtures are refused; a synthetic terminal operational-failure record stays
failed and is distinguished from resource occupancy. The actual future freezer
rejects the currently uncollected R867before any SSHcall. Original numerical
qualification and future31CTest/model-performance gates remain separate.

Final local guard command exits0,peakCPU52.625C. This step changes no model,
Mini, Harbor, server, sampling or GPU path. The initial guard validation also
passes; it is repeated only after adding source-hash validation to the freezer.
The original raw command results and both thermal receipts are retained.

## R868 canonical curve method, prepared without another GPU scope

The same Q8 hypothesis now has a prepared unprofiled context comparison over
all128physical frontiers from2Kto256K. It retains the original successful
R843shared-core `synapse-lie-bench` protocol: PP2048/chunk2048/TG128,C1,
context capacity262273,Yarn2,RAM cache0/live cacheOFF,original snapshot/restore
behavior,two separate process warmups,then four measured ABBA walks. There are
256warmup/512measured frontiers,768total;no point is removed or interpolated.
Only the weight-hint selector differs between arms;hot dispatch counters are
explicitly OFF. Prefill remains the unchanged-path guard,ordinary AR the target.

The existing frontend/model source is not changed. Original output/checkpoint/
physical-input duration validation,ABBA rate arithmetic and CPU worker's main
control flow are byte/AST preserved. A saved complete128-frontier control walk
is replayed through the adapted reader locally. Fifteen wrong selector,counter,
chunk,suite,cache,context,image,token,duration/order conditions are rejected.
The correct token-over-summed-duration calculation excludes both warmups;an
arithmetic-mean speed artifact is rejected. A real failing CPU child retains
exit7. Local validation exits0,peakCPU80.25C. The loaded-image fixtures in this
check are explicitly CPU-created;they prove no new GPU residency or execution.

This is method preparation,not a frozen admission plan or a throughput result.
Actual R868link/31CTest,then repaired-route model witness,fresh predecessor/
live gates and the real six-process comparison remain unexecuted. Current Mini
R867 still owns .157;no stage,model request,build,waiter or reservation is added.
Evidence: `r868-q8-weight-hint-symmetric-build/canonical-method/`,including
`method-contract.json`,`method-checks.json`and actual thermal/child statuses.

## Post-Mini host-build controller

The prepared controller waits locally for R867's verified inventory, external
release checks and complete19-task summary. Task quality is reported separately:
the saved R848 outcome with12PASS is accepted as a retired predecessor. Ten
invalid readiness/source/authority conditions are refused by the CPU checks;
no remote calls or model requests are made in those checks. PeakCPU53.25C.
The final check validates552 source/capsule/helper pins without network access.

After collection, it invokes the existing freezer for fresh live predecessor,
boot/KFD/model/SDK/resource checks. Only then may it run the one GPU-masked
R868 host link and its collector, preserving actual nonzero exits and stopping
without retry. It cannot launch a numerical build, model profile or benchmark.
The pinned source, absolute observation deadline and exclusive start record
prevent a silent second controller or restart. While waiting it owns no GPU,
FD, lease or reservation. Actual link/31CTest, route witness and canonical
PP/TG measurement remain open. No new model-throughput gain is claimed.

Evidence: `after-mini-build.py`, `after-mini-controller-inputs.json`,
`after-mini-controller-checks.json` and `after-mini-check-thermal/` within R868.


## R868 route-method reuse intake

A local source/receipt audit binds nine original inputs and readers to the
actual R864strong receipt:case/review helpers,both trace readers,storage reader,
physical token file,full normalized census and native/hint numerical images.
Current bytes match the saved staged copies and original hashes. The same
native image belongs to R868's39-image parent set;the hint image is identical.
The original AR8K/TG4/shared-core/cache0/chunk2048 protocol remains applicable;
no algorithm or trace-reader change is needed for the repaired host seam.

This does not make the old R864admission plan current. Its freezer binds the
old8C17/870-artifact link. After R868actual31CTest/10C17/2host-only-HIP build,
metadata must bind the new captured executable/hash/preflight,actual inventory,
strong/release/external retirement and fresh registry/boot/KFD/model/resources.
The resulting runtime witness must still prove selected GPU kernels and full
loaded-image identity before the canonical unprofiled comparison. Exact
whole-model graph-node membership remains unclaimed.

The local intake exits0,peakCPU81.375C,zero network/stage/model/GPU calls.
Actual R868link and runtime remain absent;no run ID,reservation,admission plan,
new variant or performance/default claim is created. The original Mini R867
and its existing observer/controller remain unchanged.
Evidence: `r868-q8-weight-hint-symmetric-build/route-method/`,including
`reference-intake.json`,its source and complete local thermal result.

## R868 post-build binding prepared while Mini continues

`route-method/bind-build.py` now validates the actual future R868 collection
before producing a reusable route binding. It requires the sealed inventory,
matching strong/release receipts, successful driver and independent review,
two clean retirement scans, unchanged model metadata and the release registry
event. Inventory size is read from the actual receipt; the obsolete fixed870
count is not reused. All collected files must belong to that sealed inventory.

The build proof must contain 10C17/2host-only-HIP units, 31 actual unskipped
CTest cases, the numerical-leaf wrapper in every client, the qualified HTTP
object, all39 original images plus the exact hint, and successful masked
metadata commands. The output binds the newly produced captured-client hash
and identity. It does not create a run ID, perform remote access or grant GPU
admission; fresh live checks and actual model-route proof remain necessary.

CPU controls reject18 invalid cases, including the actual saved R863 outer-
owner receipt, missing hint image, outer wrapping, lost HTTP fix, failed
metadata command and skipped/duplicate CTests. The positive receipt is explicitly
modeled CPU data, not an actual R868 build. Current unbuilt R868 is rejected
before any network call or binding output. Final checks exit0, peakCPU50C.
The initial passing check and its exact source are preserved separately before
adding the full-inventory and strong-future-grant checks.
The existing controller's check-only mode revalidates all552 frozen input pins,
exits0 at peakCPU49.75C, and makes no remote call or new controller start.

Evidence:`route-method/{bind-build.py,check-build-binding.py,build-binding-method-checks.json}`
and both thermal records under R868. Actual R868 link, runtime route and model
performance remain unverified; Mini remains the sole live model scope.

## R868 actual symmetric link qualified after complete Mini retirement

The original Mini completes19/19 with12PASS/6verifierFAILs/1exception. Its
792artifact hashes, independent review and external retirement pass; quality
failures remain failures. Only then does the existing controller freeze and
execute the single GPU-masked host link. Actual driver/collection exits0;
the original unified session84325 exits0 and the controller terminates.

Actual10C17/2host-only-HIP units and31CTest cases pass. The real C17 ordinary-AR
owner is retained in both arms; only numerical leaf
`lie_hip_qwen_q8_cu_mode_enqueue` is wrapped. All39parent images plus the exact
qualified hint, unchanged executor/archives and the HTTP classification fix
are verified across bench/server/captured clients. All874 collected artifact
hashes and the independent external two-scan retirement checks pass. No model
forward or numerical GPU compilation occurs in this host-build scope.

| Artifact | SHA256 |
| --- | --- |
| Frozen build plan | `69137a580bd51085ee08d4b5c28c5e0effb48e59b513e409fc78ea89b0b69143` |
| Actual build proof | `fe401a5e259e7794b6a74269a528db275e8e1afd2c8d0d905eccb81afacd9b32` |
| Captured model client | `b7c5d1172bb1830eb9dc10f68ccebf022b4c07c73b834fcd542f52b4f0efb70a` |
| Strong closure | `9ef1222c53652db9824e62ce79137a467210af99ba6b4cf0e23a70df06f8959b` |
| Release,15:20:02UTC | `b9cf4f601298e7b18d503c99b5ba59c26b263cd5ea108a51bb44ad78dbdf9e06` |

The first local post-build binding exits1: it incorrectly requires a `label`
field absent from the actual host-builder release schema. Original source and
failure/thermal records are retained. The corrected reader validates the exact
declared release fields and binds identity through plan hash, strong label and
external registry label. Eleven actual-receipt mutation controls pass, including
reproduction of the original KeyError. The host-link proof function is byte-
unchanged; its previous18negative controls retain their original scope.

Corrected actual intake rehashes all874 artifacts, confirms all31unskipped
CTest cases and binds the new captured executable/preflight identity. Local
peaks81.125C for schema checks and79.625C for corrected intake, below98C. No
remote build, model or GPU retry is made to fix that local reader. Actual new
model-route proof and canonical PP2048/TG128 warmup/ABBA through256K remain
open. The obsolete R8648C17/870inventory freezer is not current admission.
No numerical default is promoted and no future window is granted.

Evidence under R868: `verification.json`, `after-mini-unified-session-exit.json`,
the complete collected scope, and `route-method/{actual-build-binding.json,
actual-binding-first/,actual-binding-thermal/,actual-release-schema-checks.json,
actual-release-schema-thermal/,actual-binding-corrected-thermal/}`.
