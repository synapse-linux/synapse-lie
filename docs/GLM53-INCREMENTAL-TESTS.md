<!-- SPDX-License-Identifier: MIT -->
# GLM-5.3 incremental performance campaign

This is the execution register for the original antirez GLM-5.3-Flash Q2
model. Benchmark GPU work runs on `.157` only after a fresh coordinated
five-FD admission. Build preparation and source analysis do not imply a GPU
reservation. Use `synapse-lie-bench`, physical token IDs, C1, AR, cache off,
chunk 2048 and TG128. Keep both binaries on the same source commit and change
one reachable switch per comparison. Use a same-window OFF/ON/ON/OFF pair for
small increments; the first cold/model-load anomaly is retained, never
silently discarded. Repeat an ambiguous pair with a fresh control. Report
prefill and decode timers separately, plus total time and any failed exit.

Promote a prefill optimization only on a repeatable PP contribution, and a
decode optimization only on a repeatable TG contribution. Movement in a phase
whose dispatch is unchanged is not attributed to that switch. If a shared
switch helps one phase and hurts the other, split its dispatch by phase, then
remeasure both. A numerical difference remains diagnostic rather than an
automatic performance veto; an invalid request or runtime failure cannot
provide a rate comparison. Compose retained increments after isolation, then
test the fixed 2K/8K/16K/32K/64K/128K curve.

## Prefill increments

| Increment | Isolated toggle or comparison | Next context | Current evidence |
| --- | --- | --- | --- |
| Qwen single-vector prefill projection | `QWEN_PROJECTIONS_PREFILL` | 16K, 128K | Batched layer matrices use Qwen MMQ independently; this switch reaches the final per-token output-head projection. The +0.21% / +1.16% PP one-shots need repeat |
| GPU submission scopes | `GPU_SCOPES_PREFILL` | After fallback source route | Batched prefill uses an unconditional scope in `prefill.inc`; CMake also requires this switch ON. An OFF build of the same graph fails configuration, so an isolated comparison first needs a safe source-level route |
| KDA block inverse | `KDA_BLOCK_INVERSE` with `KDA_FUSED_PREP=OFF` in both arms | 128K | Fresh `.157` 16K BAAB: 420.071 vs 405.810 PP t/s (+3.514%); TG unchanged/noncausal. Retain as the standalone alternative, not an additive gain to fused preparation |
| KDA preparation fusion | `KDA_FUSED_PREP` versus OFF plus block inverse ON | 2K, 128K | Fresh `.157` 16K BAAB: 419.620 vs 415.043 PP t/s (+1.103% observed). Candidate/control samples overlap; retain both routes and repeat before qualifying this small difference. Decode dispatch unchanged |
| DSA matrix scorer | `INDEX_WMMA`, then `INDEX_WMMA_M64N128` | 16K, 128K | Connected; attribution pending |
| DSA bound/refinement | `INDEX_WMMA_BOUND`, then `INDEX_REFINE_DPP`, then CTA cap 1024/512/256/128, with `INDEX_WMMA_DIRECT_TOPK=OFF` in both arms | 16K, 128K | Direct top-k bypasses exact refinement; toggling DPP in the current composite would be a no-op |
| DSA direct top-k | `INDEX_WMMA_DIRECT_TOPK` | 128K | +8.04% PP one-shot; repeat |
| DSA alternatives | `INDEX_ROW4`, `INDEX_KEYMAX_PARALLEL` | 128K, 256K | Alternative routes, not additive to every scorer |
| Sparse PV packed probabilities | `PV_PACKED_PROBS` with `PV_HEAD64=OFF` in both arms | 128K or a 16K repeat | Fresh `.157` 16K BAAB: ON 387.811 versus OFF 382.818 PP t/s (+1.304% observed). Candidate/control samples nearly touch; retain prefill candidate, repeat before stable attribution. Cannot add this to the HEAD64 result because HEAD64 is OFF in both arms |
| Sparse PV shared values | `PV_HEAD64` above packed probabilities | 128K | Fresh 16K BAAB: 422.091 vs 387.062 PP t/s (+9.050%), 12.790 vs 12.795 TG t/s (noncausal). Retain for prefill. The earlier 2K ABBA first control was cold; its late pair was +1.21% PP |
| Sparse PV normalization | `PV_SUM_IN_PV` versus packed-probability path | 16K, 128K | Mutually exclusive route; isolate |
| Sparse PV LDS staging | `PV_LDS_DOUBLE` | 16K, 128K | Source-connected; measure full request |
| IQ2 paired gate/up | `IQ2_PAIR_BM256` | 128K, or a 16K control repeat | Fresh `.157` 16K BAAB: ON 413.904 versus OFF 417.437 PP t/s (−0.846% observed, overlapping/drifting samples). No measured gain; retain both saved variants, do not count this as a positive increment or discard the adaptation after one window |
| IQ2 scale and prefetch | `IQ2_SCALE_REUSE` paired OFF/ON with `IQ2_COMPACT_PREFETCH=ON` in both arms | 128K if the small gain matters at long context | Fixed `.157` 16K ABBA on original Q2: 264.322→266.198 PP t/s (+0.710%). TG was 4.2460→4.2430 (−0.073%, 0.003 t/s; decode dispatch unchanged). All four 128-token requests and independent review passed without an output-ID/quality gate. Reuses one F16 scale across four BK=2 stages; now selected only by `KyojinCandidate` with explicit batched prefill. The generic profile remains unchanged. |
| IQ2 tiling | `IQ2_PAIR80`, then `IQ2_PAIR_ADAPTIVE` | 16K, 128K | Shape alternatives; isolate each |
| Q2 down tiles | `Q2_DOWN_BM256` | 16K, 128K | −3.19% / +1.06% PP one-shot; context dispatch may be useful |
| Q2 down load pipeline | `Q2_DOWN_PACKED_PIPELINE` | 128K | Fresh `.157` 16K BAAB: ON 417.035 versus OFF 407.417 PP t/s (+2.361%); both candidate samples above both controls. Retain prefill-only; decode dispatch unchanged |
| Q2 routed output | `Q2_HALF_OUTPUT` | 16K, 128K | Separate output representation |
| Routed expert activation/epilogue | `ROUTED_SKIP_PADDED_ACT`, then `ROUTED_FAST_SWIGLU` | 128K or after a source change | Skip-padded ON 417.029 versus OFF 416.648 PP t/s (+0.092%) in fresh 16K BAAB, with overlapping samples. No attributable increment to compose; retain the source option. Fast SwiGLU is separate and untested |
| Dense matrices | `BF16_MATRIX`, then `ROUTER_MATRIX` | Composition, then 2K/256K | BF16 ON/OFF: 412.369/370.974 PP t/s (+11.159%) at 16K and 388.179/345.377 (+12.393%) at 128K, each separate BAAB. Router ON/OFF: 421.184/379.744 (+10.913%) at 16K and 389.141/352.582 (+10.369%) at 128K. Both switches affect prefill only. Their isolated percentages cannot be summed |
| Wide/dense Q8 | `Q8_WIDE_F16` versus `Q8_WIDE_I8_BK4`; `Q8_DENSE_I8_BK4` separately | 16K, 128K | Alternatives and shape-selected route; one-shots inconclusive |
| mHC fusion | `HC_FUSED_PREFILL`, then `HC_APPLY_FUSED_PREFILL` | 2K, 16K | Connected; earlier composite did not complete |
| Buffer ownership | `BATCH_FLAT_HC2_ALIAS`, then `BATCH_STAGE_REUSE` | 128K | Stage reuse saves planned 384 MiB; no causal speed gain yet |

## Decode increments

| Increment | Isolated toggle or comparison | Next context | Current evidence |
| --- | --- | --- | --- |
| mHC RMS/projection fusion | `HC_FUSED_DECODE` on the same accumulated KyojinCandidate profile | Replicated at 2K, 16K, 128K; repeat for qualification | Original Q2 ABBA screens: TG +4.653%/+4.687%/+4.464%; PP −0.288%/−0.107%/−0.752% (PP is noncausal because dispatch is decode-only). Two samples/arm per context: retain the decode-only increment, but do not call it statistically qualified |
| Fused decode heads/experts | `FUSED_DECODE` with Qwen decode and GPU scope ON in both arms | 2K, 16K, 128K | New source selector keeps the two prerequisites fixed; device increment pending |
| Qwen projection | `QWEN_PROJECTIONS_DECODE` with `FUSED_DECODE=OFF` in both arms | 2K, 16K, 128K | Earlier Qwen-OFF build also disabled fusion; rebuild a truthful arithmetic pair |
| GPU submission scope | `GPU_SCOPES_DECODE` with `FUSED_DECODE=OFF` in both arms | 2K, 16K | Earlier scope-OFF build also disabled fusion; rebuild a truthful scope pair |
| DSA wave scorer | `DECODE_INDEX_WAVE` | 128K | Fresh `.157` 2K composite ABBA: 12.8769 vs 12.8270 TG t/s (+0.389%), both candidate samples above both controls. Retain decode-only. Older `.155` 128K +12.00% one-shot used a different composite; repeat at 128K |
| DSA split-key | `DSA_DECODE_SPLIT` above wave scorer | 2K, 128K | +0.31% TG one-shot; needs paired repeat |
| Q8 load pipeline | `Q8_DECODE_PIPELINE` | Already measured | +0.72% TG at 2K ABBA; +0.79% at 128K fresh control; retain |
| GPU greedy argmax | `GREEDY_DECODE` | 2K, 16K | Previous pair confounded by first-token/prefill timing |
| KDA grouped Q8 | `KYOJIN_KDA_DECODE_GROUP` | Low priority | −1.16% TG at 16K within control variation; remain OFF |
| KDA grouped Q/K/V | `KDA_QKV_DECODE_GROUP` | Low priority | 2K mixed/negative; remain OFF |
| MTP no-replay design | AR versus new MTP design | After source change | Current restore/replay MTP is slower; unchanged retest has no value |
| Kyojin short-row quantized projection adapted to GGUF | Opt-in original-Q8_0 shared-weight 2–3-row MTP GEMV versus W8A8 on reached I8-dense shapes; adapt Q2_K/IQ2_XXS readers versus MMQ for reached layer-45 roles | MTP original-model rate pending | Layer 45 contains nine Q8_0, one Q2_K and two IQ2_XXS tensors. The Q8 slice compiles locally with original GGUF blocks and gfx1151 integer dot, default OFF; no GPU rate exists. F16-selected Q8 shapes, head banks and routed experts remain on their current paths. Record role and phase timing, then compare each original format under the same MTP request. |

The bounded `INDEX_SCORE_TILE512` storage path is a separate 256K/1M memory
and throughput test. `PREFILL_CHUNK4096` previously lost PP at 128K and should
only be retested after a source-level change. Diagnostics such as
`INDEX_CANDIDATE_DIAG` and `Q8_PLACEMENT_FIXTURE` are not speed candidates.

The first new window, [PV HEAD64 2K](../config/glm53-pv-head64-core2k-157-20261012-r1-results.json),
is complete and unpromoted. Its [16K candidate-first replication](../config/glm53-pv-head64-core16k-157-20261012-r1-results.json)
found a repeatable +9.050% PP increment; the source switch already dispatches
only in prefill. The 16K window completed four original-model C1 requests,
independent review and 46/46 artifact hashes. Two post-release scans found no
owned process, GPU client or held original lease. Each later GPU window needs
its own frozen plan,
coordination, artifact hashes, strong closure and release; this register does
not confer admission.

The next [DSA wave 2K ABBA window](../config/glm53-dsa-wave-core2k-157-20261012-r1-results.json)
measured +0.389% TG with two stable samples per arm and unchanged prefill
dispatch. Its four requests and independent review passed, 46/46 artifact
hashes matched, and the same five-FD and two-scan closure completed.

The [KDA block inverse 16K BAAB window](../config/glm53-kda-block-inverse-core16k-157-20261012-r1-results.json)
measured +3.514% PP with fused preparation disabled in both arms, stable
controls and unchanged decode dispatch. It is a valid isolated increment but
cannot be added to the currently fused KDA path without a route comparison.
All four requests, independent review, 46/46 hashes and closure passed.

The [KDA route comparison at 16K](../config/glm53-kda-fused-prep-core16k-157-20261012-r1-results.json)
held the block-inverse switch ON and changed only fused preparation. The fused
route measured 419.620 versus 415.043 PP t/s (+1.103%) in four BAAB requests;
candidate samples were 422.993/416.300 and controls 416.365/413.729. The
slight overlap means this is an observed route preference, not a qualified
small gain. TG was 12.796 versus 12.795 with unchanged decode dispatch.
Independent review, 46/46 artifact hashes, strong closure, five-FD release
and both external scans passed. The earlier standalone inverse +3.514% is
already inside the control route and cannot be added to the fused route.

The [IQ2 paired BM256 16K comparison](../config/glm53-iq2-bm256-core16k-157-20261012-r1-results.json)
changed only that prefill switch. ON measured 413.904 versus OFF 417.437 PP
t/s (−0.846% observed), with candidate samples 418.985/408.944 and controls
419.753/415.146. Decode dispatch was unchanged (12.783 versus 12.779 TG
t/s). The source adaptation remains available, but this window supplies no
positive increment to compose. All four original-model requests, independent
review, 46/46 hashes, five-FD release and two external closure scans passed.

The [IQ2 compact-prefetch 16K comparison](../config/glm53-iq2-compact-prefetch-core16k-157-20261012-r1-results.json)
changed only that prefill switch. ON measured 415.139 versus OFF 403.727 PP
t/s (+2.827%), with candidate samples 416.444/413.842 above controls
408.849/398.732. The controls drifted, so retain the increment but repeat
before treating its size as stable. Decode dispatch was unchanged (12.785
versus 12.787 TG t/s). Four requests, independent review, 46/46 artifact
hashes, five-FD release and both external closure scans passed.

The [Q2 down packed-pipeline 16K comparison](../config/glm53-q2-down-packed-core16k-157-20261012-r1-results.json)
changed only the original-format routed Q2_K prefill switch. ON measured
417.035 versus OFF 407.417 PP t/s (+2.361%), with candidate samples
416.162/417.912 above controls 408.632/406.209. Decode dispatch was
unchanged (12.784 versus 12.781 TG t/s). Retain the prefill candidate;
the result is an isolated increment, not a percentage to add to the other
independent tests. Four requests, independent review, 46/46 artifact
hashes, five-FD release and both external closure scans passed.

The [PV packed-probability 16K comparison](../config/glm53-pv-packed-probs-core16k-157-20261012-r1-results.json)
held `PV_HEAD64` OFF in both arms and changed only `PV_PACKED_PROBS`.
ON measured 387.811 versus OFF 382.818 PP t/s (+1.304% observed).
Candidate samples were 384.536/391.143; controls were 381.105/384.547,
so the closest pair almost touches. Retain the prefill option for a repeat;
the unchanged decode dispatch makes its +0.045% TG movement noncausal.
Four original-model requests, independent review, 46/46 artifact hashes,
five-FD release and two external closure scans passed. This is an alternative
under HEAD64 OFF, not an additive gain over HEAD64 ON.

The [routed activation staging 16K comparison](../config/glm53-routed-skip-padded-core16k-157-20261012-r1-results.json)
changed only `ROUTED_SKIP_PADDED_ACT`. ON measured 417.029 versus OFF
416.648 PP t/s (+0.092% observed); candidate samples 417.350/416.710
overlap controls 416.500/416.796. This gives no reliable positive increment
to compose. Decode dispatch was unchanged (12.780 versus 12.787 TG t/s).
Four requests, independent review, 46/46 artifact hashes, five-FD release
and both external scans passed. The initial local invocation failed before
remote stage due to a stale coordination filename; the corrected frozen plan
ran once on `.157`.

The [BF16 matrix 16K comparison](../config/glm53-bf16-matrix-core16k-157-20261012-r1-results.json)
changed only the batched prefill matrix switch. Both ON samples
(415.846/408.950 PP t/s) exceeded both OFF samples
(372.746/369.218); aggregate ON 412.369 versus OFF 370.974 PP t/s
(+11.159%). The original frozen reviewer exited 1 because OFF generated
12 tokens and stopped, while ON generated all 128; keep that failure.
A separate CPU-only, read-only reviewer verified the same 16384 physical
IDs, eight prefill calls, zero cached tokens, successful request exits and
timers for all four arms. This supports a **prefill-only** rate comparison;
decode and total request times cannot be compared. All 46 artifact hashes,
five-FD release and two external closure scans passed. Numerical and stop
differences warrant a separate quality investigation but do not erase the
measured prefill work. Both repetitions within each arm generated identical
IDs, while the two arms differed at the first generated token (7941 versus
50160); the divergence is repeatable, not merely a mismatched output length.

The 16K independent reviewer has since been corrected for future windows:
a successful EOS stop before TG128 is a valid request. It now validates the
extra EOS decode call, records each arm's emitted length and reports a prefill
comparison while leaving the cross-arm decode delta unavailable if lengths or
finish reasons differ. A CPU-only replay of the retained BF16 records passes
with the same +11.159% prefill result and no decode delta; deliberately
corrupting an EOS call count fails. This does not change the frozen BF16
reviewer or its historical exit 1.

The [ROUTER_MATRIX 16K comparison](../config/glm53-router-matrix-core16k-157-20261012-r1-results.json)
held BF16 matrix and every other composite option fixed. The candidate's
two prefill samples were 422.334/420.041 tokens/s, both above the controls'
380.052/379.436. Aggregate ON 421.184 versus OFF 379.744 gives an observed
**+10.913%**. All four original-model requests and the revised independent
review passed; 46/46 artifacts hash-verified, followed by strong closure,
five-FD release and two external scans. Both arms emitted 128 tokens, but
their first generated IDs differed; this is a quality diagnostic, not a
performance veto. Decode dispatch is identical and its −0.021% measured
movement is noncausal. The first candidate's first-token and total times
include an unexplained cold interval, so those wall times are not a stable
latency improvement. The 16K prefill gain merits a 128K repeat after Q2's
next coordinated window; isolated percentages cannot be added directly.

The separate [geometry-aware reviewer](../tests/review_glm53_incremental_core.py)
is prepared for a 128K BAAB window: it checks 131072 physical IDs, 64 complete
2048-token prefill calls and capacity131200. A CPU-only replay of the saved
16K router window reproduces its reported delta, while a deliberately
mismatched 128K plan fails before comparison. This is reviewer validation,
not a 128K model result or GPU reservation.

The [ROUTER_MATRIX 128K comparison](../config/glm53-router-matrix-core128k-157-20261012-r1-results.json)
used the same saved binary pair and the canonical 131072 physical IDs in
64 complete 2048-token chunks. Its candidate samples were 392.195/386.134
prefill tokens/s, above controls 352.951/352.213; aggregate ON 389.141
versus OFF 352.582 is **+10.369%**. All four original-model requests and
independent review exited 0, 46/46 artifacts hash-verified, and strong
closure, five-FD release and two external scans passed. Both arms emitted
128 tokens; their first generated IDs differed, so quality remains
unassessed. Decode uses the same route and its +0.128% observed movement is
noncausal. This confirms the prefill direction from 16K at a realistic long
context, not the full curve or 256K behavior. Q2/root received the final
GPU handover for its next synthetic diagnostic.

The [BF16_MATRIX 128K comparison](../config/glm53-bf16-matrix-core128k-157-20261012-r1-results.json)
used the same 131072 physical IDs, 64 complete 2048-token prefill calls,
TG128 and cache off. Candidate prefill samples were 391.580/384.836
tokens/s, both above controls 345.054/345.700. Aggregate ON 388.179
versus OFF 345.377 is **+12.393%**. All four original-model requests
and independent review exited 0; 46/46 artifacts hash-verified, then
strong closure, five-FD release and two external scans passed. Both arms
emitted 128 tokens with repeatable IDs within each arm, but their first
generated IDs differed (46910 versus 279). This is a quality diagnostic,
not a performance veto. Decode dispatch is unchanged; its −0.096% timing
movement is noncausal. This confirms the 16K prefill direction at 128K,
while leaving composition with ROUTER_MATRIX and the full curve unmeasured.
The .157 was handed to Q2/root after the verified release; no further GLM
GPU window is active.

Source dispatch inspection confirms that the two dense-matrix switches are
already composable: `BF16_MATRIX` selects type-30 BF16 weights and
`ROUTER_MATRIX` selects the type-0 F32 router at `FFN_GATE_INP`. The saved
composite binary enables both. The current variant inventory has separate
BF16-OFF and router-OFF binaries but no binary with both switches OFF. A
combined-versus-both-OFF rate claim therefore needs that reference built
and a new same-window original-model comparison; the isolated percentages
cannot be added. Decode dispatch remains unchanged by these switches.

The [both-OFF build receipt](../config/glm53-bf16-router-both-off-build-20261012.json)
records a local single-job low-priority build from the saved composite option
inventory. Only `BF16_MATRIX=OFF` and `ROUTER_MATRIX=OFF` differ; all other
inventory flags match. The binary SHA256 is
`4fbc79333fcafb06eaa44d012ac4df94ff56580c562b2b1941928fbeda857c27`,
and GPU-masked `--build-info` exits 0. No GPU or original-model inference ran.
The [combined 128K comparison](../config/glm53-bf16-router-combined-core128k-157-20261012-r2-results.json)
now compares the saved both-ON candidate with that both-OFF reference in one
BAAB window. All four original antirez GLM Q2 requests used the same 131072
physical IDs, C1, chunk2048, TG128 and cache off. Candidate prefill samples
were 391.913/385.647 t/s; controls were 317.416/317.245. Aggregate
388.754 versus 317.331 gives **+22.508%** observed prefill throughput.
Both candidate samples exceeded both controls. All four requests emitted 128
tokens and the independent review passed. Decode dispatch is identical;
12.167694 versus 12.168155 TG t/s is no causal decode increment. Mean
first-token times were 348.714 versus 415.530 seconds, and mean total times
359.775 versus 426.576 seconds; those wall times also include work outside
the executor prefill. The generated IDs repeat within each arm but differ
between arms from the first token, so task quality remains unassessed and was
not a performance veto. All 46 artifact hashes, strong closure, five-FD
release and two external scans passed. This establishes the composition at
128K only; the 16K combined pair and full curve are still unmeasured.
