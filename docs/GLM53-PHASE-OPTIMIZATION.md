<!-- SPDX-License-Identifier: MIT -->
# GLM phase-specific optimization policy

## Incremental measurement policy

Keep the exact original-model input and source commit fixed within each pair.
Toggle one reachable optimization at a time, using a fresh control in the
same window. Attribute PP only to prefill dispatch and TG only to decode
dispatch. A movement in the unchanged phase is observed noise, not a reason
to reject a useful phase-specific change. If a shared selector affects both
phases in opposite directions, add independent phase routing and remeasure
that selector before composing it. Numerical differences are diagnostic;
runtime failures and incomplete requests invalidate timing evidence.

The first GLM `PV_HEAD64` 2K ABBA screen had an anomalously cold first
control. A fresh 16K candidate-first BAAB repeat measured 422.091 versus
387.062 PP tokens/s (+9.050%); TG differed by −0.039% with unchanged decode
dispatch. `PV_HEAD64` remains prefill-only and is retained on that basis.
[2K screen](../config/glm53-pv-head64-core2k-157-20261012-r1-results.json),
[16K replication](../config/glm53-pv-head64-core16k-157-20261012-r1-results.json).

The [16K KDA block inverse bracket](../config/glm53-kda-block-inverse-core16k-157-20261012-r1-results.json)
measured +3.514% PP with `KDA_FUSED_PREP=OFF` in both binaries and unchanged
decode dispatch. The fused preparation kernel bypasses the standalone inverse;
this candidate must be compared against fused preparation ON before it can
replace that prefill route. Numerical differences remain diagnostic.

## Batched prefill stage storage reuse (source candidate)

`LIE_GLM53_BATCH_STAGE_REUSE` reuses three retired buffer owners during DSA
attention: FF gate backs the low-rank query, FF up backs the attended values,
and FF mid backs the full DSA query. These three owners are written later by
the FFN; the buffers used together inside DSA remain distinct.
The model stream completes the attention submissions before the FFN writes.
The option defaults OFF and does not change decode dispatch or arithmetic. It
now applies only when the configured context capacity is at least 131072;
shorter contexts retain separate allocations. This is a capacity threshold,
not a change to the final prompt chunk.

At context 131072 with a 2048-token chunk, the C17 planner reports
2,884,424,452 bytes for the control and 2,481,771,268 bytes with stage reuse,
a 402,653,184-byte (384 MiB) reduction in planned batch allocations. This
does not measure actual GPU residency, eviction, prefill rate or quality. The
batch-layout and session-lifetime fixtures, including ASan/UBSan, pass with
stage reuse and the existing flat/HC2 alias enabled. The original-model
128K `lie-bench` result below limits promotion to a memory option; it does
not establish a throughput gain.

The plan readings, focused test logs and initial fixture/configuration failures
are retained in `evidence/glm53-batch-stage-reuse-20261012/`.

The first 128K model candidate shared the score buffer with HC1 as a fourth
alias. It failed during prefill with `Invalid batched GLM expert selection`;
its control completed at 388.36 PP / 11.684 TG tokens/s. The source audit
found that HC1 remains live across the fused apply, so the score/HC1 alias was
removed. The failed candidate has no PP/TG measurement. Its 31 collected
artifacts verify by hash; strong closure and the external two-scan check pass.
The corrected three-alias candidate was tested separately against the exact
saved control. It completed the same 128K physical prompt at 388.98 PP /
12.053 TG tokens/s, versus control 388.36 / 11.684. The +0.16% PP movement
does not establish a speed gain. Decode dispatch is identical in both
executables, so the +3.16% TG movement cannot be attributed to buffer reuse.
The one-shot result supports keeping the 384 MiB resource option available,
not promoting it as a throughput optimization. The 27 collected r2 artifacts
hash-verify, independent review passed without a quality gate, and the
external two-scan closure found no owned GPU client or held original lease.
[Failure and control](../config/glm53-stage-highctx-128k-157-20261012-r1-results.json),
[corrected result](../config/glm53-stage-highctx-128k-157-20261012-r2-results.json).

## KDA Q/K/V decode grouping (source candidate)

`LIE_GLM53_KDA_QKV_DECODE_GROUP` shares one Q8_1 activation preparation across
the original KDA Q, K and V projections. Their input width is 4096; Q and K
retain type 12 and V retains type 8. The three existing projection kernels
still run in Q/K/V order. The grouped wrapper also has one completion barrier
where the old Q/K pair plus V had two. The old path remains selected for prefill and when
the exact admitted geometry is absent. On GLM's 34 KDA layers, the grouped
decode graph removes one activation pack and one four-byte ID reset per layer,
or 68 submitted operations per generated token. This is a launch-count
estimate, not a measured TG gain. The option defaults OFF.

The CPU graph fixture records the exact Q/K/V tensor binding and passes with
the combined stage-reuse profile. Logs and the initial oracle-path failure are
retained in `evidence/glm53-qkv-decode-group-20261012/`.

Matched control and combined-candidate `synapse-lie-bench` executables now
compile locally with HIP while the GPU is masked. Their build IDs and SHA256
are recorded in `evidence/glm53-qkv-decode-group-20261012/gpu-build-manifest.json`.
The first matched original-weight 2K run on `.157` completed with both requests
and the independent review at exit 0:

| 2K C1 arm | PP tokens/s | TG tokens/s |
|---|---:|---:|
| Control | 454.77 | 12.757 |
| Stage reuse + grouped KDA Q/K/V | 354.88 | 12.776 |

The candidate's TG change is +0.15%, too small to call a useful win from one
sample. PP fell 22.0% in this one-shot control-then-candidate order. Stage
reuse changes allocation layout, not arithmetic, and this 2K result cannot
establish its high-context value. Both switches remain opt-in/OFF. The large PP
drop was subsequently checked in reverse order. Both arms held
the independent Q8 decode pipeline OFF to isolate the new switches; this is
not a full Kyojin composite measurement. The 36 collected
artifacts verify by hash; strong and external closure show no owned workload,
KFD client or held original lease. No quality gate was used. The original
outputs and exact results are retained in
`config/glm53-stage-qkv-core2k-157-20261012-r1-results.json` and
`evidence/glm53-stage-qkv-core2k-157-20261012-r1/`.

The same binaries and physical IDs were then run candidate first. Control
measured 431.05 PP / 12.742 TG tokens/s and candidate measured 358.63 PP /
12.390 TG tokens/s: −16.80% PP and −2.77% TG. The PP deficit appears in both
orders, while the apparent +0.15% TG gain from r1 did not repeat. The combined
stage-reuse/QKV profile remains OFF at short contexts, and QKV grouping has no
repeatable performance claim. This does not discard separately measured small
decode gains from other switches; those need a matched composite measurement.
All 36 r2 artifacts hash-verified, independent review passed, and the original
five leases were released after strong closure. No quality gate was used.
The exact result is in
`config/glm53-stage-qkv-core2k-157-20261012-r2-results.json`.

Prefill and autoregressive decode use different shapes and bottlenecks. A
candidate that wins one phase must be selectable without routing the other
phase through the same kernel. GLM already has separate batched-prefill and
single-token-decode graphs for several imports; Qwen projections and GPU
submission scopes were the remaining shared build switches.

`LIE_GLM53_QWEN_PROJECTIONS_PREFILL` and
`LIE_GLM53_QWEN_PROJECTIONS_DECODE` now independently select that projection
family. The old `LIE_GLM53_QWEN_PROJECTIONS` option remains as the default for
both new options, so existing build commands retain their behavior. To select
decode only, for example, configure with:

```sh
-DLIE_GLM53_QWEN_PROJECTIONS=OFF \
-DLIE_GLM53_QWEN_PROJECTIONS_PREFILL=OFF \
-DLIE_GLM53_QWEN_PROJECTIONS_DECODE=ON
```

GPU submission scopes also have independent
`LIE_GLM53_GPU_SCOPES_PREFILL` and `LIE_GLM53_GPU_SCOPES_DECODE` selectors.
The old `LIE_GLM53_GPU_SCOPES` option supplies both defaults. Batch prefill
requires the prefill scope because that scope brackets its asynchronous GPU
submission lifetime; decode scope can still be selected independently. The
session lifetime test covers the prefill selector, and the policy test checks
both configured selector pairs.

The session allocates shared Qwen packing scratch when either phase uses it.
`matrix` and `matrix_pair` check the explicit phase before selecting the
kernel. Prefill remains prefill even for the final one-token prompt suffix;
only `LIE_GLM53_DECODE` reaches the decode option. Build IDs distinguish
prefill-only and decode-only variants.

The first end-to-end matrix uncovered two more decode routes that were not
controlled by those selectors: fused attention-head and expert kernels require
an active submission scope. With Qwen decode or decode scope disabled, those
routes now fall back to the generic batched head matvec and selected-expert
matvec loop. This preserves the requested phase selection instead of failing
at the first generated token.

## Matched 2K C1 diagnostic

Five one-shot samples used the same 2,048 physical IDs, context capacity 4,096,
chunk 2,048, TG 128, one user, cache off and zero warmups. These are diagnostic
executor PP/TG measurements; no task-quality gate was applied.

| Profile | Qwen PP | Qwen TG | PP tokens/s | TG tokens/s |
|---|---:|---:|---:|---:|
| Qwen off, decode scope off | off | off | 465.00 | 3.54 |
| Prefill only | on | off | 437.69 | 3.63 |
| Decode only, scope off | off | on | 447.40 | 8.41 |
| Both, decode scope off | on | on | 466.54 | 8.44 |
| Both, decode scope on | on | on | 487.05 | 12.82 |

The decode projection route raised TG by about 138% against the Qwen-off
sample; enabling its required decode submission scope raised TG a further
51.8%. The prefill-only sample was 5.9% below the Qwen-off sample, so this
measurement does not justify enabling Qwen projections for prefill by default.
Turning on decode scope changed only decode dispatch, yet its measured PP was
4.4% higher than the preceding both/scope-off sample. That movement is
cross-phase noise in this single-shot sequence, not evidence that decode scope
accelerated prefill. Likewise, prefill varied by 6.6% between the prefill-only
and both profiles even though their prefill dispatch was identical. Repeat
matched/alternating samples before promoting a prefill route or treating these
PP deltas as causal.

The complete raw JSONL, independent review, exact binary identities and
closure/release receipts are in
`evidence/glm53-phase-route-core2k-157-20261011-r5/`. The independent review
passed route, token-input and timer checks; it deliberately did not assess
quality. The scope-on Qwen decode composition is the current performance
candidate. Prefill selection has since received a matched 16K/128K diagnostic,
recorded below; this is still a one-shot screen rather than a qualified gain.

Focused phase-policy, session-lifetime, batch-graph and executor-contract
CTest cases pass. The full suite in the optimized candidate configuration has
seven failures because several layout tests assume optional Qwen/MMQ/index
routes are disabled, while this profile enables them; one fixture also expects
the AR capability to be absent. The ASan/UBSan lifetime and batch-graph cases
pass with `ASAN_OPTIONS=detect_leaks=0`, since LeakSanitizer itself aborts in
this environment with its ptrace incompatibility. Exact commands and output
are preserved in `evidence/glm53-phase-route-core2k-157-20261011-r5/`.

## CPU-only phase selector matrix

The phase-policy, session-lifetime, executor-contract and batch-graph tests
were compiled with HIP disabled in four Qwen-projection profiles: prefill and
decode OFF/OFF, OFF/ON, ON/OFF and ON/ON. Each profile passed all four focused
CTest entries. The session fixture also now builds with batched prefill OFF:
the non-batched path guards batch-only fault state and checkpoint checks, and
its CPU fixture supplies unsupported copy/write stubs for predictor paths it
never executes. A separate ASan/UBSan decode-only build passed the same four
tests with `ASAN_OPTIONS=detect_leaks=0`.

These runs validate option wiring, C session lifetime and dispatch contracts.
They do not execute GLM weights or HIP kernels and provide no quality or
performance evidence. The initial no-batch fixture build failure and its
fixed rerun are retained in
`evidence/glm53-phase-cpu-matrix-20261011/`.

## Remaining switch audit

The source/CMake audit found no other currently shared prefill/decode
performance switch that needs a new phase split. `LIE_GLM53_Q8_DECODE_PIPELINE`
is guarded by the explicit `decode` argument in `qwen_quant_wrapper.hip.inc`;
GPU greedy reduction and DSA split-key decode are called only from decode, and
Kyojin chunk KDA decode grouping already has its own decode switch. The
Qwen-MMQ, BF16/router matrix, KDA chunk, routed IQ2 and index-WMMA families are
reachable through the batched-prefill graph or its prefill scheduler. Keep
these as phase-local candidates. The next GPU qualification should remeasure
each saved candidate that was rejected only on an unexplained opposite-phase
rate swing, then combine the best prefill and decode selections while holding
the other phase fixed. This is a test queue; it carries no GPU admission.

## Matched 16K/128K prefill-route diagnostic

The `glm53-phase-prefill-highctx-157-20261011-r2` window compared Qwen
projections OFF/ON for prefill while keeping Qwen decode projections and both
GPU submission scopes ON. Each arm used the exact same saved physical IDs for
its context, chunk 2048, TG 128, one user, cache off, zero warmups and one
sample. The 16K and 128K input files hash to
`86372469f5557622ac28e60b924a28611bdf40eddabae1b5a99b5a99de48a5cd` and
`c28c9f84ee5f7e501fe251964443439083d7459aad294d8d907ba3c5374e2f39`.
The decode-only arm ran first at 16K and last at 128K to balance order.

| Context | Qwen prefill OFF PP | Qwen prefill ON PP | PP delta | Qwen prefill OFF TG | Qwen prefill ON TG | TG delta |
|---:|---:|---:|---:|---:|---:|---:|
| 16K | 426.70 | 427.60 | +0.21% | 12.746 | 12.727 | −0.146% |
| 128K | 383.52 | 387.97 | +1.16% | 12.11237 | 12.11236 | −0.00008% |

The phase timers show no material cross-phase effect: decode was held to the
same route, and TG remained effectively constant. The 128K PP difference is a
small one-shot movement, so it does not establish a repeatable prefill gain.
Keep the route selectable for prefill, but do not make it the default from this
screen alone. The 16K first-token times (53.44 s OFF, 40.26 s ON) diverged much
more than PP phase time; at 128K they were 344.46 s OFF and 339.83 s ON. Treat
those whole-request figures as sensitive to per-process startup and order, not
as a clean projection-kernel delta.

All four model requests and the CPU review exited 0. The review was rerun
locally against the collected raw artifacts and reproduced the remote report.
All 47 collected artifact hashes verify. The run has strong-closure SHA256
`dcea1931f41ce802688233880b14c72fa4e45097fd67ca1b205a591d261c7ef4`, release
SHA256 `61ab6bf8a247a3e49aecc30c788d1a4d9768c92343c8af3439c935f2d8aa1a9d`,
collection SHA256 `2c273af49be83b3e5f4b458b4d693c82dd4bc3252c049d64adb69cf8dce77770`,
and external-closure SHA256
`27dcd1105b4732ae15a7f1219fb016cc65bb49537d837a971eab547a258c90ba`.
The external check found eight owned identities and groups absent, empty KFD,
free ports 8000/19880, unchanged model stat, and all five original leases
reacquirable and released. It grants no future window.

The first prepared attempt, r1, failed before admission because the runner
referenced predecessor data before loading its plan. It staged no files and
started no model command; its exit-1 evidence is retained separately. The
corrected r2 plan SHA256 is
`fad2cf8805cc706390a9529667b94db87ccd3b96d221d271c6d313ae50604266`. Full raw
evidence, both attempt receipts, review reproduction and closure checks are
under `evidence/glm53-phase-prefill-highctx-157-20261011-r2/`.

## Existing candidate disposition

The measurements below are retained as phase-local evidence. Cross-phase
changes from one-shot end-to-end runs are not attributed to a candidate when
that phase's dispatch was unchanged.

| Candidate | Actual dispatch | Evidence and current treatment |
|---|---|---|
| Qwen projections | Shared prefill/decode selector; now independently selectable | Decode is promising from the 2K screen. The 16K/128K prefill-only screen measured +0.21%/+1.16% PP with effectively unchanged TG in one shot; leave prefill selectable and unpromoted pending repeatability. |
| GPU submission scopes | Decode has a phase selector; batched prefill submits an unconditional scope. Fused decode heads/experts require both Qwen decode and the decode scope | `FUSED_DECODE` now selects the fused route independently while both prerequisites are ON. To measure scope alone, hold fusion OFF in both arms. Batched prefill OFF still needs a source-level fallback. |
| Fused decode heads and experts | Requires Qwen decode plus decode scope; now selected separately by `FUSED_DECODE` | Generic fallbacks let the fused route be measured independently from Qwen arithmetic and scope policy. The new selector has only source/host validation; no original-model rate is yet attributed. |
| Flash low-rank KDA B projection | Decode specialization calls Qwen Q8 matvec only when the decode projection selector is enabled; otherwise it falls through to the generic matrix path | The first phase-matrix run found this call bypassed the selector and dereferenced absent Qwen scratch in the OFF/OFF profile. The decode guard is now tied to `LIE_GLM53_QWEN_PROJECTIONS_DECODE`; the failed run remains in evidence. |
| Q8 decode load pipeline | Decode-only `decode` dispatch in `qwen_quant_wrapper.hip.inc` | A same-profile 2K ABBA screen measured +0.72% TG and a fresh-control 128K bracket measured +0.79% TG. Keep opt-in in the composed decode path. Prefill dispatch is unchanged; its observed movement is not a causal Q8 regression. |
| Grouped KDA Q8 projections | Decode-only guard in `session.c` | The matched 16K pair measured −1.16% TG, inside the preceding control variation. Preserve as an opt-in decode experiment; it is not a decode improvement to promote. |
| Q2 down BM256 / packed pipeline | Batched prefill path | The retained BM256 samples are mixed by context; decode uses its own graph. Keep prefill-only and opt-in pending a useful repeated comparison. |
| Dense Q8 BK4 | Shape-selected prefill projection | The four one-shot samples do not establish a repeatable prefill gain or a causal decode effect. Keep prefill-only and default off. |
| DSA direct top-k score tile | Batched prefill scorer | The 128K sample improved PP and total time; the output divergence is diagnostic and quality remains unqualified. Keep available to prefill only. |
| DSA eight-wave index scorer | Single-query decode scorer | A fresh `.157` 2K ABBA comparison measured +0.389% TG, with both ON samples above both OFF samples and unchanged PP dispatch. Keep in the decode candidate profile. The older 128K `.155` one-shot used a different composite; repeat 128K on `.157`. |
| DSA split-key attention | Single-query decode attention | The measured TG change was +0.31% and total time +0.81%; no practical gain is established. Keep optional in decode. |
| GPU greedy argmax | Decode token selection | The saved pair is heavily confounded by prefill/first-token timing. Keep selectable for decode, with no causal rate claim. |

These selectors address routeability, not performance qualification. The
recent 2K GLM composite sample measured 390.80 PP / 12.82 TG versus the saved
same-host r3 observation at 482.21 / 12.24. Because both candidates differ in
more than this new selector and each has one sample, those deltas do not show
which edit moved either phase. Any earlier optimization rejected solely
because its opposite phase moved in a mixed comparison should now be rechecked
with a phase-only build. Candidate routes already local to one phase remain
available as before. Run matched phase-specific pairs, then compose both phase
winners; do not count the confounded one-shot deltas as evidence of gain or loss.
