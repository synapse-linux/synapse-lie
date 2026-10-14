<!-- SPDX-License-Identifier: MIT -->

# Development progress

## SP11 corrected HC Q8 decode improves C1; quality remains open — October 14, 2026

R44 builds b6eb36de with decode-only HC Q8 and exercises the actual selected
Q8 API. Twelve GPU cases pass, including N4/K10240 for1/2/4/8 rows and both
BF16/F32 outputs, independent FP64 oracle and graph/sticky-fault checks.
The public model counters confirm decode N4/K10240 uses `q8_ds4_raw_split8`
while prefill inject remains F16; stable graph reuse is retained.

Complete same-window physical2048/chunk2048/KV8/TG256, warmup1/trials3:
retained original-HC control PP1124.258509/TG27.778615; corrected HC-Q8 decode
PP1124.927741/TG29.201113. PP+0.06% (unchanged), TG+5.12%. Every candidate
TG trial exceeds every control trial. All256 output IDs and prefill hashes
match across performance arms; both repeat deterministically. Allocated HC
Q8 arena679608324 bytes. The original GGUF remains unchanged. Native reporting
exports CSV/SVG/PNG from the raw JSONL.

Four exact2048-token/512-output candidate quality cases are compared with the
retained R38 selected baseline (historical quality evidence, no timing claim).
Prefill hashes match all four. First ID differences40/106/39/16; case3 differs
only after EOS10. Weather completes at422 versus444 tokens. SPSC and librarian
responses both truncate at512; memo rewrite is omitted by both. The candidate
librarian answer more directly describes cart/shelf merging. However, its SPSC
answer gives an incomplete/ambiguous fullness check (`next_write==read_index`
without the required wrap/occupancy convention) where the reference explicitly
uses occupancy. This does not establish general nonregression. Preserve the
measured winner; HC Q8 remains diagnostic OFF until quality acceptance resolves
that concern. Do not discard the speed gain because the prefill variant lost,
or repeat unchanged performance measurements to answer a semantic question.

Evidence: `evidence/qwen38-ds4-hc-inject-20261014-r44/analysis.json`,
`quality-analysis.json`, `quality-responses.txt`, `manual-quality-review.json`.
All executions and two-scan retirement pass; no .156/.157 modification.
SP16/SP17 remain open, no new checkbox,49 TG target not reached.


## SP11 HC Q8 CUDA acceptance and missing inject dispatch — October 14, 2026

R41 compiles the shared public CUDA client and passes the exact pinned DS4
quantizer oracle:131168 F16 values,139366 Q8 bytes identical, covering every
finite half pattern, shuffled scales, ties, signed zeros and subnormals. NaN
and infinity set the sticky device fault. The revised explicit-phase HC branch
fixture passes40 cases and grouped fixture42 cases. This is numerical operator
acceptance, not model-quality acceptance.

R42 then runs the complete public-core model at physical2048/chunk2048/KV8,
TG256, one warmup and three trials per arm. Medians PP/TG tok/s:
control1121.321/27.773; HC-Q8 decode-only1124.610/18.592; HC-Q8 prefill-only
947.191/27.791. All256 IDs match across arms and repeats; decode-only keeps
the prefill hash, prefill-only changes it. Derivative allocation679608324 bytes.
HC-Q8 loses33.06% TG in decode and15.53% PP in prefill. No default promotion.
Native report exports CSV/SVG/PNG; `evidence/qwen38-ds4-hc-q8-phase-20261014-r42`
retains inputs, source/binary identities, analysis and raw results.

R43 profiles the exact R42 decode binary without rebuilding. Over253 complete
steady intervals, wall54.797 ms/token, GPU-event union53.647, outside1.150.
The narrow Q8 scalar kernel alone costs20.229 ms/token. HC down costs1.813 and
mix2.370, versus historical R39 original-F16 down2.945/mix3.015; the latter
comparison is section diagnosis across traces, not a new controlled speed test.
Source inspection finds the omitted DS4 dispatch: `dense_mm` selects
`matvec_q8_split` also for HC inject N4/K10240, while LIE selected only the
previously exercised N320/K10240 and N2560/K6144 original-Q8 shapes.

The selector now carries that upstream N4/K10240 decode path for rows1..8;
prefill stays separate. Host Q8 contracts pass normally/ASan/UBSan (LSan off).
The CUDA fixed-operand suite adds all four1/2/4/8-row shapes with both output
types. This correction still needs CUDA and integrated performance validation;
R42's negative result must not be attributed to its corrected binary. The
all-phase conversion and intermediate source paths remain retained. Evidence:
`evidence/qwen38-ds4-hc-q8-profile-20261014-r43/analysis.json`.


## SP11/SP17 HC Q8 owner and phase consumers wired — October 14, 2026

The imported DS4 retype primitive now has an inference caller. Weight ABI12
plans a bounded arena for original F16 trunk HC down/up/inject and final HC
head down/up, including a sticky fault word. Planning admits these bytes before
payload load. Startup converts on the owned upload stream, drains partial
submissions, checks the device finite flag, and only then exposes typed views.
Original resident bytes and the GGUF stay unchanged. Retryable owner close
retires the arena; source and derived residency are both accounted.

`LIE_DS4_HC_Q8_PHASE_MASK` is an internal diagnostic (0 off/default,1 decode,
2 prefill,3 both). `weights_view` retains original type/bytes and an explicitly
labelled derivative. HC readout ABI7 resolves down/up/inject for the actual
phase before validation and enqueue, including the final mixer. Derivatives
cannot masquerade as original Q8 FP8 staging sources. Workspace planning
reserves the maximum original/derived projection scratch. The public and
kernel benches report phase mask/bytes; executor cache identity includes the
mask. No original-weight view is globally changed and no MTP weights are loaded.

Eight focused host executables pass normally and under ASan/UBSan (six via
CTest, graph-init and alternate workspace binding directly), plus strict C17
readout syntax. A fixture compiles the actual owner with private CUDA stubs and
checks success, allocation failure, partial staging failure, copy failure,
non-finite flag rejection and retryable retirement. Initial fixture failure
was a missing baseline FP8 catalogue in the synthetic owner; its logs are
retained alongside corrected results. These checks do not execute GPU math.
LSan is disabled under sandbox ptrace. Evidence:
`evidence/qwen38-ds4-hc-q8-owner-20261014/results.json`.

Source integration is present; CUDA build, byte comparison against the pinned
upstream quantizer, original-model quality and phase-separated fixed2048
performance remain unverified. No remote operation, model benchmark or default
promotion occurred. SP11's historical closure does not qualify this derivative;
SP16/SP17 remain open and the49 TG objective is unchanged.


## SP11 DS4 HC Q8 staging import — October 14, 2026

Imported the pinned `qwen4_graft_shared.py::quantize_q8_0` algorithm used by
`qwen4_retype_dense.py --hc-q8` into `kernels/cuda/ds4_retype_q8.cu`.
The CUDA primitive processes original F16 in 32-value blocks, preserves F32
scale/reciprocal/product operations, implements floor(abs(v)+0.5) with sign,
and rounds only the stored scale to F16. Zero blocks and subnormal F16 input
retain the source arithmetic. Non-finite input sets a sticky device fault;
output must not be published before completion and fault validation. The C17
contract rejects overflow, undersized/misaligned/overlapping loans and invalid
ABI. Original GGUF files and resident source views are unchanged.

This is a lossy derived representation, not lossless packing or completed
model integration. No runtime caller selects it yet. The dedicated CUDA build
target is registered; CUDA build/numerical checks, owner-budget/lifetime wiring,
explicit phase-local HC view selection and quality/performance acceptance remain
open within SP11/SP16/SP17. Focused host CTest passes normally and ASan/UBSan
(LSan disabled); it proves only the loan/shape contract. No remote operation or
model benchmark occurred. Evidence: `evidence/qwen38-ds4-hc-retype-20261014`.

Pinned upstream scripts and performance documentation are now retained under
`third_party/ds4-spark-top5/reference/`, with hashes in `SOURCES.json`.
The documented49 TG configuration additionally uses healed top5, GPTQ head and
MTP; this staging import alone does not reproduce that configuration or claim
its speed. MTP remains assigned to the other fork.


## SP11/SP17 explicit HC phase dispatch — October 14, 2026

Source review found that writeback variant1 selected rows1..8 in either phase.
It now selects DECODE rows1..8 only; short PREFILL tails retain the original
prefill kernel. Variant2 preserves the all-phase diagnostic and variant0 the
baseline. The shared C/CUDA selector receives the explicit phase rather than
inferring it from row count or expert-output precision. Branch ABI2 and grouped
ABI4 carry that phase through graph initialization, serial/cohort State binding,
workspace rebinding and both plain/fused CUDA entries. Existing arithmetic and
intermediate candidates are retained. Executor prefix identity is bumped to v3,
because short-tail prefill behavior differs from the previous selection.

Seven focused host executables pass normally and under ASan/UBSan, including
State/workspace binding and invalid phase rejection; five are also run through
focused CTest. LSan is disabled under sandbox ptrace. GPU fixtures now specify
phase and include a one-row prefill branch case, but have not been built/run for
this revision. No model benchmark or remote machine operation was performed.
No new speed claim or SP closure follows. Evidence:
`evidence/qwen38-hc-phase-dispatch-20261014/results.json`.


## SP07 paired K32 staging qualified but not promoted — October 14, 2026

R39's dominant selected Q8 projections motivated a paired-group staging
adaptation in `qwen4exp_q8_decode.cuh`. It retains the Spark/TensorFold K32
fragment arithmetic and source Q8 code/scale bytes, but loads two independent
groups per ring-buffer stage. Scale application/FMA order stays per original
K32 group; only wait/barrier frequency changes. Four paired stages use up to
eight committed async-copy groups. Decode BM16 with packed planes and an even
number of groups per split is eligible; odd/short unsupported splits, raw
weights and prefill retain the original single-group path. No model conversion.
The internal OFF-by-default build diagnostic is reported by both clients and
included in the executor cache identity.

R40 passes CUDA builds and both ON/OFF numeric suites:136 decode oracles,
27 packed cases,11 prefill cases and65536 signed-pair patterns, including newly
added packed K32/K64/K96 short/odd pipeline cases with strided activations and
both output types. Host Q8 contract passes normally and under ASan/UBSan (LSan
disabled). Full original-model physical2048/chunk2048/KV8/TG256 comparison,
one warmup/three trials per arm, keeps all output IDs plus both frontier hashes
identical. Candidate PP1125.082/TG27.731 versus control1120.160/27.820 tok/s:
PP+0.44% on the unchanged prefill, TG−0.32%; no appreciable benefit. Retain the
candidate OFF and the accepted GDN/HC decode defaults ON. No further unchanged
paired-stage benchmark is justified. Source and both variants are preserved.
Evidence: `evidence/qwen38-q8-paired-stage-20261014-r40/analysis.json`.

## SP07/SP11/SP16 selected-path section profile — October 14, 2026

R39 profiles the unchanged hash-verified R38 candidate once through the public
executor (physical2048/chunk2048/TG256). No rebuild or throughput comparison.
The257 lookup boundaries comprise one prefill and256 decode submissions;
253 complete steady intervals exclude initial capture windows and the last
incomplete interval. Wall36.649 ms/token, GPU-event union35.599, outside1.050.
Largest per-token families: GDN joined Q8 input6.798 ms, routed/shared gate/up
4.645 and down3.240, GDN/QSA Q8 output3.095+1.018, HC mix3.015, HC down2.945,
head Q82.857, QSA joint1.928. DS4 GDN scan itself is0.584 ms. Both graph halves
retain2 captures/253 replays with zero invalidations.

Prefill boundary interval1880.354 ms includes the cold FP8 staging in this
single trace, so it is not R36 steady PP. IQ2 gate/up998.435 ms and Q2 down
185.853 dominate; native F16 HC components100.215 ms follow. Preserve the
separate prefill policy. Broad Q8 DS4 replacement and lossless source-tile
variants already have negative retained evidence; do not repeat those unchanged
experiments. Next dense work should address the selected Spark Q8 K32 staging
and per-group synchronization, preserving each original Q8 scale and arithmetic
order, rather than selecting the previously slower broad matvec replacement.

Logical weight size divided by kernel time gives roughly235–237 GB/s for the
joined Q8/head sections and209–216 GB/s for HC F16. These are logical operand
rates, not measured DRAM traffic or a proof of the hardware limit. They explain
why encoding and weight feeding deserve attention; no CPU-thread speed claim.
The49 tok/s target remains open. Evidence and section tables:
`evidence/qwen38-ds4-selected-profile-20261014-r39/analysis.json`.

## SP16/SP17 DS4 decode selected after exact-input quality — October 14, 2026

R38 builds sourcee39a908f with the R36 numerical policies, then compares four
original2048-token prompts using `--prompt-ids`, chunk2048 and TG512. Every
physical ID matches the historical input. All512 generated IDs match within
each candidate/control pair, as do prefill hashes. Two responses truncate;
the weather answer completes at444 tokens; the memo copies the sentence then
stops at10 tokens without the rewrite. The librarian response partly misses
the requested single-cart merge. These limitations are identical in control;
there is no observed regression in this bounded comparison, not a complete
quality certificate. Runner/postflight exit0; all owned .158 resources released.

Together with R36's +6.33% decode / unchanged prefill and retained operator
qualification, this promotes GDN GGUF decode and HC writeback rows1..8 into
fresh-build defaults. cuBLAS/GDN prefill remain OFF; prior selected native/FP8
prefill stays active. Internal candidate overrides remain available, including
HC all-rows for later analysis. Existing explicit CMake cache values are not
silently overwritten; no live deployment or new GPU performance run occurred.
Three focused policy/GDN host tests pass normally and under ASan/UBSan (LSan
disabled under sandbox ptrace). HC small-row numerical qualification covers
short rows; no short-tail throughput claim is made. SP16 broad quality and
SP17 full production acceptance remain open. Next performance work targets
the retained dominant numerical sections;49 tok/s C1 is not yet achieved.
Evidence: `evidence/qwen38-ds4-exact-quality-20261014-r38/analysis.json`.

## SP16 exact quality-input correction — October 14, 2026

R37 reuses the two hashed R36 binaries for four retained paired text cases,
TG512. All eight executions and resource closure exit0, but local evidence
review exits1: raw tokenization expands special chat spellings, produces2066
source IDs instead of2048, and truncates the original assistant prefix.
Therefore R37 is rejected as quality acceptance; no default is promoted.
The tokenizer's raw contract is correct. The quality harness incorrectly
assumed its special-token policy matched the external tokenizer.

The public C17 bench now offers diagnostic `--prompt-ids FILE`, reading bounded
whitespace-separated original IDs with vocabulary/range checks and unchanged
file-identity checks. It preserves exact special IDs without altering raw-text
semantics or model execution. Corpus evidence labels `explicit-token-ids` and
retains source bytes/hash and physical-ID hash. The native report accepts this
explicit mode with the same physical-prefix/timing validation. Host tests prove
exact input/frontier preservation and reject negative, overflow, malformed,
empty and insufficient token input. Focused CTest and ASan/UBSan pass (LSan
disabled under sandbox ptrace). GPU quality rerun with this input is pending;
R36's fixed-corpus performance evidence remains valid and separate.
Evidence: `evidence/qwen38-ds4-decode-quality-20261014-r37/rejected-quality.json`.

## SP16 phase-separated decode gain — October 14, 2026

R36 source836a0806 retains selected FP8/native prefill in both arms and changes
only DS4 GDN decode plus HC writeback rows1..8. Fixed physical2048/chunk2048,
KV8/TG256, one warmup and three measured repetitions per arm through the public
shared-core bench. Candidate median PP1120.570/TG27.683 versus control
1119.549/26.036 tok/s: PP+0.09%, TG+6.33%. All256 generated IDs match within
and across arms; prefill logits hashes also match. This confirms the combined
decode benefit without R35's prefill loss, not individual-kernel attribution.
Native report validates raw evidence and exports CSV/SVG/PNG.

HC's diagnostic selector uses rows<=8, not an explicit phase. This fixed2048
case has no short prefill tail; arbitrary tails and broad quality remain to
qualify before general automatic default promotion. No existing algorithm or
intermediate candidate was discarded. Target49 tok/s C1 remains unachieved.
Evidence: `evidence/qwen38-ds4-phase-selected-20261014-r36/analysis.json`.

## SP16/SP17 combined public-core C1 comparison — October 14, 2026

R35 runs source41c33720 with fixed physical2048/chunk2048, KV8, TG256,
one warmup and three repetitions per arm. Median selected control PP1123.564 /
TG26.070; all-candidate PP727.339 / TG27.689 tok/s (−35.27% / +6.21%).
All256 IDs match across arms and repeats; prefill/final logits hashes differ.
Candidate enables DS4 GDN prefill/decode, cuBLAS prefill and HC writeback.
Control retains previous selected imports. Both use the common C17 policy.
This is combined end-to-end evidence; changed activations may change routes,
and no individual-kernel attribution or broad quality acceptance follows.

Runtime counters verify cuBLAS precedence (candidate FP8 stages/residency0),
control228 FP8 staged projections and2 captures/253 replays per graph half
in both arms. Preserve promising decode candidates and the faster selected
prefill; their phase-separated combination still requires qualification.
No numerical policy default changed and no SP item was newly checked.
R34 functional C2/C4/C8 status is now synchronized into the SP18 table.

The legacy Python report cannot parse corpus-prefix inputs. The native report
also rejected the newly emitted execution_profile event. Its parser now accepts
one optional correctly bound profile immediately after each completed sample, rejects duplicate,
wrong-repetition and wrong-schema profiles, and keeps timing/input validation.
Focused native corpus contract passes normally and under ASan/UBSan with
LSan disabled for sandbox ptrace. Native CSV/SVG/PNG reports are generated from
the untouched raw R35 JSONL. No GPU rerun or .156 change occurred.
Evidence: `evidence/qwen38-ds4-c1-combined-20261014-r35/analysis.json`.

## SP18 C2/C4/C8 original-model functional pass — October 14, 2026

R34 buildsfc57bb82 and completes public shared-core C2/C4/C8, each with2048
physical prompt tokens, chunk2048, KV8,32 generated tokens per session, no
warmup and one sample. Each width records32 batch calls with64/128/256 rows,
finite logits, equal peer token sequences and equal peer final-frontier hashes.
The complete32 IDs and final-frontier hash also match across all three widths.
Run exit0 and two-scan postflight exit0; owned resources and lease released.

Cold functional rates (not accepted steady throughput):

| Sessions | Aggregate PP tok/s | Aggregate TG tok/s | TG per session tok/s |
| --- | ---: | ---: | ---: |
| 2 | 667.233 | 33.113 | 16.557 |
| 4 | 700.191 | 58.622 | 14.656 |
| 8 | 699.039 | 82.006 | 10.251 |

Prefill remains serial across sessions. These aggregate rates do not meet or
replace the49 tok/s C1 objective. All-candidate cuBLAS takes prefill precedence:
FP8 stages/resident bytes are0. Cohort decode graph capture/replay remains0.
The historical r24 C1 prefill hash matches, but generated IDs diverge at index2;
this is not a same-binary numerical/quality comparison and must be assessed.
SP18 remains open for the complete quality/context/accounting scope; the
multisession functional integration blocker is resolved at this checkpoint.
Evidence: `evidence/qwen38-ds4-cohort-sampling-20261014-r34/analysis.json`.

## SP18 sample only retired cohort States — October 14, 2026

R33 builds1bb574d6 and reaches cohort sampling after forward and acceptance.
Sampling rejects `State is not the accepted physical slot`: it required State
READY, but commit retires each State to IDLE with rows=0 while the runtime
itself becomes READY. The guard now requires IDLE, zero pending rows, matching
ticket owner/generation and valid physical slot; pre-commit READY is rejected.

The existing cohort acceptance fixture passes normally and with ASan/UBSan
(LSan disabled as documented); it verifies the acceptance lifecycle but does
not execute this CUDA runtime sampling guard. CUDA/model confirmation of the
changed guard is pending. R33 runner exit1, postflight exit0; resources and
original lease released, C4/C8 not run. No speed or SP18 closure claim.
Evidence: `evidence/qwen38-ds4-cohort-phase-20261014-r33/analysis.json`.

## SP18 explicit PLE decode phase for cohorts — October 14, 2026

R32 builds9f141f16 and passes canonical QSA cache/pooling checks. C2 reaches
the decoder PLE consistency guard and fails. Although its error names shared
H, the guard also checks phase. Multi-row bootstrap initializes PLE to PREFILL;
cohort State binding omitted the explicit DECODE assignment already present
in serial binding. The transactional staged cohort descriptor now receives the
requested phase before validation/publication. No H-pointer mismatch has been
established and no alias restriction was relaxed.

A fixture starting with PREFILL reproduces the omitted assignment before the
fix and passes after, normally and with ASan/UBSan (LSan disabled as documented).
GPU confirmation remains pending. R32 runner exit1, postflight exit0; resources
absent and original lease released. C4/C8 did not run; SP18 remains open.
Evidence: `evidence/qwen38-ds4-cohort-qsa-20261014-r32/analysis.json`.

## SP18 QSA pooling status cohort capacity — October 14, 2026

Before another model run, source review found an additional cohort admission
gap: the serial QSA layout supplies one U32 pooling status, but collective
attention requires one per stream. Workspace planning and binding now reserve
one per row, the upper bound on stream count, before stream tables are attached.
This adds at most 4*(rows-1) bytes to the request; shared arena accounting and
alignment still apply. Serial kernels continue to use the first status.

The workspace regression checks the cohort-sized bound extent. Both normal
and DS4 variants pass normally and under ASan/UBSan (LSan disabled for the
sandbox limitation). No GPU run was started for this change. It joins the
canonical cache-loan correction for the next combined functional check.
SP18 remains open. Evidence:
`evidence/qwen38-ds4-qsa-pool-status-20261014/analysis.json`.

## SP18 canonical QSA cohort cache loans — October 14, 2026

R31 builds b5816df4 and passes the previous GDN layer-loan preflight. C2 then
fails `Invalid duplicate multi storage span`; C4/C8 do not run. Source review
finds the QSA cohort State binder checks every pointer table but never fills
canonical primitive cache loans from stream zero. Immutable bootstrap leaves
these empty. It now binds original K/V, scales, index keys and pooled cache
into every corresponding primitive descriptor after the transactional preflight.
Peer states still use their independent pointer-table entries and capacities.

The fixture now starts with empty canonical cache descriptors and fails before
the correction, then passes with address/extent assertions after it. Normal
and ASan/UBSan State-binding tests pass (LSan disabled as previously documented).
The source fix still needs GPU confirmation. R31 runner exit1/postflight exit0;
owned resources absent, lease released. No throughput or SP18 acceptance.
Evidence: `evidence/qwen38-ds4-cohort-cycle-20261014-r31/analysis.json`.

## SP18 separate GDN inspection from submission loan — October 14, 2026

R30's cycle-layer error is reproduced locally: whole-decoder validation asks
for every recurrent layer, but `lie_cuda_gdn_cycle_layer` intentionally accepts
only the next unsubmitted ordinal. The suffix repeats whole-decoder validation
including the submitted prefix. A new read-only `layer_inspect` API validates
active ticket, owner, bounds, weights and retained buffer geometry without
claiming execution order. Qwen preflight uses inspection; enqueue keeps the
original next-only loan and strict order checks. No state advance, allocation,
GPU submission or numerical change is added by inspection.

The regression fails before the change and passes afterward: future and past
layers can be inspected without counters changing, while future/repeated
enqueue remains rejected. Four cycle fixtures pass normally and under
ASan/UBSan (LSan disabled for the sandbox limitation). Original-model CUDA
confirmation remains pending; SP18 stays open. Evidence:
`evidence/qwen38-ds4-gdn-layer-inspect-20261014/analysis.json`.

## SP18 exact shared Q8 scratch exclusion — October 14, 2026

The enclosing layer listed the shared MoE Q8 scratch a second time even though
GDN already declares it as a base operand. The adapter now excludes that exact
address-and-extent duplicate, consistently for readout and MoE. Nonidentical
extents remain in the list and partial overlap is still rejected. The cohort
fixture reproduces failure before the fix and passes after it; it also checks
that a shorter overlapping MoE span remains rejected. Both recurrent-layer and
retained-cycle fixtures pass normally and with ASan/UBSan (LSan disabled for
the sandbox limitation). Alias errors now identify operand slots and sizes.

R30 builds the frozen patch and passes the enclosing-operand alias check, then
C2 fails `Invalid GDN cycle layer loan`. C4/C8 do not run. This exposes the next
cycle lifecycle/loan integration issue, not numerical/performance evidence.
Runner exit1, postflight exit0; owned resources and lease released. Evidence:
`evidence/qwen38-ds4-cohort-alias-20261014-r30/analysis.json`. SP18 stays open.

## SP18 retain workspace loans across cohort stages — October 14, 2026

Source review found two redundant workspace binds after cohort State/stage
binding. The workspace API requires empty scratch descriptors; those calls
would reject already populated head/layer loans. Runtime now binds once after
snapshot restoration, preserves those loans through State binding, and retains
both prefix submission and post-gather suffix submission. Two focused fixtures
verify repeated binding is rejected transactionally; normal and ASan/UBSan
checks pass (LSan disabled for the documented sandbox limitation).

R29 compiles the frozen patch and passes the prior PLE rejection. C2 now fails
`Native GDN cycle enclosing operands overlap`; C4/C8 do not run. The enclosing
operand list includes shared arena scratch and later FFN operands; next work
must reconcile its alias rules with actual workspace lifetimes, not bypass the
check. Runner exit1, postflight exit0; no speed or cohort acceptance. Evidence:
`evidence/qwen38-ds4-cohort-ple-20261014-r29/analysis.json`. SP18 remains open.

## SP18 cohort PLE workspace ownership correction — October 14, 2026

R28 built source b54051c1 and passed the previous tiled-QSA admission, then
C2 failed `Invalid Qwen4Exp PLE device span`. C4/C8 did not run. The runtime
copied PLE before workspace binding, then populated the serial descriptor
instead of the cohort copy consumed by State validation. The initial decoder
now points to cohort PLE and every cohort workspace bind updates that same
object, including later stage rebindings. Serial binding is unchanged.

Both workspace fixtures pass normally and with ASan/UBSan. LSan failed because
of sandbox ptrace; its log is preserved and the sanitizer rerun disables only
leak detection. GPU compilation/model confirmation of this fix is pending.
R28 runner exit1, postflight exit0; original lease/resources released. Evidence:
`evidence/qwen38-ds4-cohort-fixed-20261014-r28/analysis.json`. No SP closure or
performance acceptance follows from this functional run.

## SP18 dedicated cohort descriptor snapshot — October 14, 2026

R27 exposes the preserved backend error: `Qwen4Exp QSA layer lacks cohort
storage or scratch`. The cohort entry restored the serial descriptor snapshot,
including prompt tiled-QSA control, while the cohort state binder explicitly
requires untiled geometry. The runtime now prepares a separate immutable
cohort snapshot at initialization, sized to admitted request slots with one
head row per slot, no tile control, and the same bound decode policy/weights.
It restores this snapshot for cohorts instead of rebuilding weights per token.
The additional snapshot is included in existing sizeof(runtime) host admission.

The graph fixture constructs2/4/8-row cohort descriptors, verifies untiled QSA
and head rows, and restores the unchanged serial snapshot. It passes normally
and with ASan/UBSan. An initial CTest regex selected no test; the retained
exact-name run is the actual evidence. GPU compilation/model confirmation of
this correction remains pending. R27 run exit1, postflight exit0 and original
lease/resources released; no throughput result. Evidence is retained under
`evidence/qwen38-ds4-backend-diagnostic-20261014-r27/`.

## SP18 preserve the actual cohort backend error — October 14, 2026

R25's bench-level annotation could not recover the raw rejected row: the core
had already cleared it. R26 moved the diagnostic before clearing and exposed
row1 before2049/after0/emitted0/stop0/token0. Source inspection and a red host
regression establish that a failed backend batch call was followed by frontier
validation of untouched zero-filled output, masking the original error.

`lie_inference_run` now checks the executor return before validating rows.
A failed call retains the backend message, marks every selected result failed
and publishes no tokens. Successful calls still validate every frontier; their
error includes position/count context. The redundant late bench annotation
is removed. A transactional backend-failure fixture fails before the fix and
passes afterward, also under ASan/UBSan. The original C2 backend cause remains
to be observed after this correction; no numerical corruption claim is made.

R25/R26 both exit1 and their two-scan postflights exit0, with owned resources
absent and original lease released. Evidence remains in their exact directories
under `evidence/qwen38-ds4-{cohort,frontier}-diagnostic-20261014-r{25,26}/`.
No performance comparison or candidate promotion. SP18 remains open.

## SP11 C1 model integration passes; SP18 C2 frontier open — October 14, 2026

R24 uses sourced40cbfe3 and all r23 candidate flags. Only the changed linear
object and linked binaries rebuilt (five build steps). The retained build label
is not source identity: the new manifest and `binaries.sha256` identify r24.
C1 completes physical2048/chunk2048 plus32 output tokens through the public
core. Its dispatch report proves DS4 cuBLAS F16/Q8/F32 prefill is selected;
FP8 stage/resident counts are zero because the candidate takes precedence.
Both DS4 GDN phase flags and HC2 are linked. Prefix and suffix each report
2 captures,29 replays, no PLE-pointer/window invalidations.

The one cold functional sample records PP657.124 and TG28.045 tok/s. It is
not a warm/trial comparison, cannot promote defaults or establish a gain over
the retained1209.762/26.046 medians, and does not demonstrate49 TG. C2 reaches
decode but fails `invalid_decode_frontier`; C4/C8 are not run. Bench error
reporting now preserves the malformed raw row's before/after position, emitted
count, stop, token and budget to distinguish an executor state error from a
numeric failure without re-running a rejected step. CUDA-enabled bench C17
syntax checking passes; the new diagnostic has not run on the GPU yet.

Runner exit1, two-scan postflight exit0, original lease and owned resources
released. Evidence: `evidence/qwen38-ds4-model-fixed-20261014-r24/analysis.json`.
The no-loan validation correction is confirmed for C1; cohort closure and
combined quality/performance remain open under SP16–SP18.

## SP11 dense bridge validation correction — October 14, 2026

R23 plan `236df130c407570107bd11d33dfb748e5c3e50fc9c85614544b512d488fa93bb`
built source6ed10d6c and reproduced C1's failure with the precise diagnostic:
`m=2048 n=10240 k=2560 type=8 have=0 need=171856640`, scratch absent.
The generic no-loan validation API was selecting cuBLAS before workspace
binding. This differs from an undersized bound arena. Model run exit1 and
postflight exit0; original lease/resources released, no throughput accepted.

`cuda_qwen4exp_linear.c` now selects cuBLAS for bound validation or actual
enqueue. Generic no-loan validation retains operand checking. Enqueue without
scratch still fails rather than falling back. A focused host bridge regression
reproduced the original failure, then passed after this correction, including
absent/short scratch refusal and successful cuBLAS dispatch with a valid loan.
It also passes ASan/UBSan. The first fixture build's indentation warning is
retained with the corrected build; no GPU/model rerun has used this fix yet.
Evidence: `evidence/qwen38-ds4-loan-diagnostic-20261014-r23/`.

## SP11/SP18 combined model admission still fails — October 14, 2026

R22 ran the verified r21 public binary with all compiled candidates. Model
loading succeeds and metadata confirms cuBLAS, HC2 and both DS4 GDN phases,
but C1's first2048-token prefill exits1 with the same generic dense-loan error.
No C2/C4/C8 command ran and no throughput sample was accepted. Postflight
exits0 and confirms original lease release and owned-resource retirement.
Evidence: `evidence/qwen38-ds4-model-cohorts-20261014-r22/analysis.json`.

The joined-GDN sizing defect was real in the host regression, but its correction
is not sufficient and cannot be claimed as the complete model failure's cause.
Dense validation now names the failing operand and reports m/n/k/type, required
and supplied bytes and alignment remainder, without exposing device addresses.
The existing contract fixture verifies the detailed scratch failure and keeps
output sizes unchanged on failure; it passes normally and under ASan/UBSan.
No new model run has yet exercised this diagnostic. SP11 candidates and SP18
remain unaccepted; operator qualification is retained, not generalized.

## SP16 GDN CUDA qualification — October 14, 2026

Dedicated `.158` window `qwen38-ds4-gdn-integration-20261014-r21` compiled
source `1369b157` with both DS4 GDN candidates, cuBLAS prefill and HC writeback
variant2 enabled. The server, public benchmark, kernel diagnostic and GDN
fixture linked successfully. All28 synthetic GPU cases pass:24/48 value heads,
1/2/7/8/9/33/65 rows, each in prefill and decode, GGUF convention. The fixture
compares with its independent numerical reference and checks exact chunk and
graph replay, immutable inputs, fault preservation and decode state replay.
Maximum normalized error/bound ratio is0.001598 for state and0.255624 for
output (acceptance <=1); these are not relative-error percentages.

Runner and two-scan postflight both exit0. Owned process/container resources
are absent and the original lease is released. No original model payload was
mounted. Collected logs, binary hashes and analysis are retained in
`evidence/qwen38-ds4-gdn-integration-20261014-r21/analysis.json`.
This supersedes the pending CUDA-build/operator status below, not the pending
original-model integration, quality or fixed2048 PP/TG comparison. No measured
speedup or49 t/s claim follows and no SP acceptance checkbox is closed.

## SP16 residual GDN scan import — October 14, 2026

Imported the pinned DS4 `gdn_scan` warp/state mapping into
`kernels/cuda/ds4_spark_gdn_scan.cuh`, connected to the common core's
`lie_cuda_gdn_prefill` behind the OFF-by-default internal
`LIE_DS4_GDN_SCAN_CANDIDATE`. It uses existing admitted Q/K/V/gate/Y/state
loans, preserves out-of-place state and the guard, and allocates nothing.
The DS4 one/four-row-per-warp policy crosses at T=8; the existing GPU fixture
now includes both8 and9 rows. No GPU check has run for this import yet.

This preserves LIE's BF16 V/output boundaries and existing front/back stages;
it does not claim DS4 F32 pipeline parity. FMA contraction remains disabled.
The existing TensorFold source-fidelity regression passes, including its eight
mutation counterexamples, after keeping the new include outside the preserved
body. The initial source-check failure and corrected receipt are retained in
`evidence/qwen38-ds4-gdn-scan-20261014-r1/`. This is source validation only;
CUDA build/numerical/model/performance acceptance remain pending. The original fused decode chain remains available.
The follow-up connects the same scan to the shared decode entry behind a
separate OFF-by-default `LIE_DS4_GDN_DECODE_CANDIDATE`. The C17 contract admits
Q/Y for GGUF decode, so the existing workspace planner/binder owns both loans.
Front/scan/back run on the same stream; the serial ABI retains sticky finite
checking after all state/output writers and preserves an existing fault without
reading skipped outputs. The donor's scan mapping is reused, while BF16
boundaries and no-contraction arithmetic remain explicit LIE adaptations.

Two existing/new host contract fixtures pass with candidate OFF/ON, normally
and under ASan/UBSan. They cover buffer extents, guard aliases, rejected spans,
serial layout and submission failure ordering, not the CUDA kernel body.
Evidence is under the same directory (`decode-*-ctest.log`). GPU compilation
and arithmetic remain pending for both phases. The follow-up adds linked GDN prefill/decode queries from their numerical
translation units to both public and diagnostic benchmark metadata. Executor
cache identity now includes those variants, DS4 cuBLAS, HC writeback and shared
Q8 vector selection, alongside the existing runtime policy. A host fixture
changes each linked variant independently and verifies that the policy passed
to the identity hasher changes and returns to its original value when reset.
The executor fixture passes normally and under ASan/UBSan; this checks cache
policy separation, not SSD inference or GPU execution. Logs are retained as
`identity-*-ctest.log` in the same evidence directory.
No SP item closes, and no performance result is claimed for this candidate.

## SP11/SP18 joined projection integration correction — October 14, 2026

The r19 original-model functional window stopped on its first C1 prefill with
`DS4 dense prefill loan is misaligned or too small` (exit1). C2/C4/C8 did not
run. This is not accepted throughput evidence. The retained analysis is
`evidence/qwen38-sp18-model-cohorts-20261014-r19/analysis.json`.

The shared arena planner and binder now use the same GDN sizing helper. It
reserves the joint QKV/gate projection (16384 columns), the homogeneous Q8
rates variant (16480 columns), individual projections and the F32 rates pair,
independent of the initial fusion selector. This fixes the missing extent
rather than changing arithmetic or falling back to a different kernel.

A regression failed before the correction and passes afterward. A separate
QSA case verifies the 13952-column joint allocation without a larger GDN
allocation masking it. Two focused CTests pass normally and with ASan/UBSan;
logs remain in `evidence/qwen38-ds4-joined-workspace-20261014-r1/`.
These are host planner/binding checks, not a new model or performance result.
The prepared r20 capsule predates this follow-up fixture and must be refreshed
and rehashed before use; it has not qualified this source.

SP11's checked status applies to the previously selected HC implementation;
its later cuBLAS/writeback candidates still require full-model integration
acceptance. SP12, SP16, SP17 and SP18 remain open. The graph cache is currently
C1-only; cohort sampling is greedy-only and persistent per-slot checkpoints
remain unsupported. The shared runtime progresses asynchronously internally,
but the executor's completed-call ABI still waits on its worker. These limits
must not be represented as complete cohort or end-to-end reactive closure.

## SP17 public dispatch counters — October 14, 2026

The shared C17 executor now exposes an owner-thread snapshot of actual dense,
MoE, packed and FP8 dispatch counters, weight residency and live-runtime graph
counters. Both benchmark clients use the same JSON formatter. The public
benchmark takes the snapshot after the decode timer stops and before its
untimed final-logit forward, then emits an `execution_profile` event identified
by point, repetition and warmup. Dispatch counts are explicitly model-lifetime
cumulative; graph counts belong to the live runtime. They are not per-sample
GPU execution counts, and captured enqueues remain distinct from graph replay.

The host fixture verifies serial and shared-runtime counters, absent-runtime
behavior, unchanged output on failure, thread ownership and no forward or
logit consumption. Two focused host CTests and the executor ASan/UBSan fixture
pass; the CUDA-enabled public client passes warning-clean C17 syntax checking.
The initial syntax command omitted CMake's `LIE_BUILD_ID` definition; its exit1
is retained alongside the corrected exit0 command. Evidence:
`evidence/qwen38-sp17-dispatch-20261014-r1/`. The combined r17 CUDA build compiled the imports and linked the kernel
diagnostic, then exposed a public-bench link failure: ICU was disabled while
the sampling schema module requires its Unicode symbols. `make spark` and
the follow-up build now enable the existing ICU dependency. No numeric fixture
ran in r17; its exit1 and successful owned-resource closure are retained.
The r18 retry compiled and linked server, public bench/report, kernel diagnostic
and fixtures with exit0. All113 synthetic CUDA cases passed:24 dense component
GEMMs/FP64/guards,32 single-branch and42 grouped HC write/norm,6 MoE cases with
8 rows,6 HC cohort cases and3 HC prefill cases including2048 rows. Logs, binary
hashes and verified resource closure are retained under
`evidence/qwen38-ds4-integration-20261014-r18/analysis.json`. These establish
selected operator arithmetic, not original-model C2/C4/C8, model quality or
throughput. SP17 remains open and no default candidate promotion follows.

## DS4 dense prefill source import and cohort dispatch — October 14, 2026

The pinned DS4 `dense_f16_blas`, `dense_q8_blas` and `dense_blas` paths now
have a C ABI/CUDA implementation in `ds4_spark_dense_prefill.cu`. It preserves
the two F16 products, three Q8 products, source power-of-two component scales,
32-MiB component/64-MiB F32 weight tiles and pedantic-F32 fallback. Short F16
projections reuse the imported `dense_f16_components` body, now also able to
publish F32 before LIE's final BF16 boundary. Inputs retain their actual GGUF
types. No original model data is rewritten.

The C17 model weight owner prepares and retires the cuBLAS handle; the common
dense bridge selects the prefill implementation and the existing workspace
planner reserves its scratch, including a32-MiB explicit library workspace.
Guarded Q8 publishes only when the immutable device status is clear. The
internal source-bound `LIE_DS4_CUBLAS_PREFILL_CANDIDATE` build selects this
alternative to FP8 for eligible prompt projections; decode is independent.
Profile bins and both benchmark clients report the linked choice. It is not
promoted before CUDA numeric and final combined performance qualification.
cuBLAS handle/context overhead remains library-managed startup overhead;
the explicit projection scratch is accounted by the existing arena admission.

The DS4 MoE and HC adapters now accept1..8 decode rows using their existing
per-token donor grid dimensions, instead of reverting solely because there
is more than one request. Extended cohort fixtures are numerical only.
Three focused CPU contracts pass normally and under ASan/UBSan
(`detect_leaks=0`); candidate C17 dispatch/planning passes warning-clean syntax
compilation. These checks cover extents/aliasing and existing native workspace
contracts, not GPU arithmetic or model quality. The new CUDA fixture covers
independent FP64 dots, short/tail shapes, Q8 tile seams,2048 prompt rows and
guarded immutable output; it now passes on CUDA in the combined r18 window above. Initial host evidence:
`evidence/qwen38-ds4-dense-import-20261014-r1/`.
SP11/SP17/SP18 retain their qualification work; no new task IDs, throughput
claim or `.156` deployment is introduced.

## SP17/SP18 integration after source audit — October 14, 2026

The public executor and kernel diagnostic now call the same C17 execution
policy defaults/resolver. Joint GDN/QSA packing therefore follows the same
resolved admission rather than two independent client defaults. The public
benchmark reports that admission and the linked shared-Q8/writeback variants.
The measured DS4 shared-Q8 vector traversal is the normal compile choice;
`make spark` now selects the public server, benchmark and report, with a
separately named kernel diagnostic.

The retained C2 patch is restored and repaired: serial prefill selects the
last head row independently of the admitted cohort capacity; joined decode
restores the same immutable packed/fused descriptors as C1. Serial graph
reuse additionally checks the request slot. The shared executor owns up to
eight slots, preserves ready rows while other rows advance, treats cancellation
as a per-row outcome and recycles only the retired slot. C2 sampling is currently
greedy and multi-slot persistent checkpoints remain unsupported; these limits
are explicit rather than silent fallbacks.

Five focused host CTests pass normally and under ASan/UBSan, including reordered
cohort slots, unequal readiness, independent cancellation, duplicate refusal
without output mutation, shared-runtime retirement and slot reuse. These are
simulated lifecycle checks, not inference. LeakSanitizer remains disabled in
the ptrace environment. The initial fixture compile failed on misleading
indentation; its exit1 log is retained with the corrected exit0 build.
Evidence: `evidence/qwen38-sp17-sp18-integration-20261014-r16/`.

The DS4 HC writeback decomposition (`hc_combine` / `hc_norm_prefill`, pinned
MIT donor31a4f814) now has a CUDA adapter with the existing BF16/FMA/PSS
boundaries. It is retained as an unqualified phase-selectable build candidate;
the default is unchanged until the combined numerical/performance evidence.
CUDA compilation and the113 focused numerical cases now pass in r18; original-model qualification of this combined source is pending.
SP12, SP16, SP17 and SP18 remain open. No new checklist or numbering was added.
The later instruction to finish through SP18 supersedes the old implementation
peak prerequisite. `.156` remains frozen.

## SP18 C1 long-context progression (exploratory) — October 14, 2026

The public shared-core CUDA benchmark completed one raw-corpus walk with
actual physical frontiers at 8192, 16384, 32768, 65536, 131072 and 262015
tokens, fixed chunk2048, context capacity262144, 128 generated tokens per
frontier and no warmup. The last prompt leaves 129 positions for output plus
the post-decode frontier: it is 129 tokens short of the exact native 262144
limit, so the result is a near-256K prompt rather than an exact 256K prompt.
The first prefill measurement starts from empty State; each later numerator
counts only new physical input tokens. Prefix reconstruction is excluded from
the reported prefill interval and recorded separately. Snapshot restore is
used through32K; 64K and128K restored prefixes exceed the 1-GiB snapshot
budget and use explicit replay. This is one progressive run, not repeated
steady-state measurements or a cached-token throughput claim.

| Physical frontier | New tokens | PP tok/s | TG tok/s | Restore before point |
| ---: | ---: | ---: | ---: | --- |
| 8192 | 8192 | 1127.084 | 19.960 | none |
| 16384 | 8192 | 1133.462 | 20.454 | snapshot |
| 32768 | 16384 | 1107.520 | 20.275 | snapshot |
| 65536 | 32768 | 1067.135 | 19.836 | snapshot |
| 131072 | 65536 | 992.776 | 19.742 | replay |
| 262015 | 130943 | 860.346 | 19.128 | replay |

The [raw run](../evidence/qwen38-sp18-c1-longwalk-20261014-r14/window/long-walk.jsonl),
[CSV](../evidence/qwen38-sp18-c1-longwalk-20261014-r14/window/long.csv),
[SVG graph](../evidence/qwen38-sp18-c1-longwalk-20261014-r14/window/long-plots/benchmark.svg)
and [PNG graph](../evidence/qwen38-sp18-c1-longwalk-20261014-r14/window/long-plots/benchmark.png)
are retained with hashes. Run and graph export exit0; two-scan postflight
found no owned process, container or compute client, unchanged model metadata
and the original `.158` lease free. This run preceded the fixed2048 peak goal
required by `AGENTS.md`, so it is retained as exploratory evidence and does
not advance SP18 acceptance. A separate uncommitted C2 candidate compiled and
loaded the model, then exited 1 at its first prefill with `Qwen4Exp final head
row selection is invalid`: the shared head descriptor had two rows while the
serial prefill selected 2048. The [raw C2 failure](../evidence/qwen38-sp18-c2-cohort-20261014-r15/window/c2-walk.jsonl)
and [two-scan postflight](../evidence/qwen38-sp18-c2-cohort-20261014-r15/window/postflight.json)
are retained. No C2 forward or throughput was qualified; C4/C8 were not run.
`.156` was not modified.

## SP17 partial: automatic defaults and public core benchmark — October 14, 2026

The Spark direct diagnostic defaults and the shared C17 CUDA executor now use
the currently selected phase-specific kernel settings without optimization switches: KV8,
chunk2048, grouped expert decode, separate shared prefill plus fused shared
decode, GDN/QSA fusion, packed expert and dense routes, and a bounded 4096-MiB
FP8 prefill sidecar. SSD prefix persistence remains an independent option. The
direct original-model default run completed under the exclusive `.158` lease;
its cold stage held 228 eligible FP8 projections in 2.83 GB and reported no
budget failures. See `evidence/qwen38-sp17-defaults-20261014-r11/`.

The first public `synapse-lie-bench` 2048+32 corpus run exited1 because the
CUDA executor did not bind the shared logits ABI. Its cleanup also overwrote
the primary diagnostic with a transient worker-retirement message; the raw
failure is retained in `evidence/qwen38-sp17-core-bench-20261014-r12/`.
The executor now reads the native BF16 head row as exact F32 through the
existing non-consuming checkpoint reader. The accepted logits remain READY
for the next decode; after a completed decode budget, the request advances
one final token to expose its frontier. The benchmark preserves primary
errors across cleanup. The focused corpus-walk CTest passes normally and
under ASan/UBSan (`detect_leaks=0`; LeakSanitizer cannot run in this environment).

The corrected public benchmark completed one actual 2048-token raw-corpus
prefill and 32 reactive decode calls through the shared core, exit0, with
finite prefill/decode frontiers and the full output budget. Its single cold
sample recorded PP1059.910 and TG18.269 tok/s; these are functional timings,
not a steady-state comparison with SP16. The binary SHA256 was
`9af06bac4b6bdbf5c2c2bc275f0fd4983f3180297f39c260d2f41c1c5ee2eedd`.
The [r13 JSONL](../evidence/qwen38-sp17-core-bench-20261014-r13/window/core-walk.jsonl)
and [source/binary hashes](../evidence/qwen38-sp17-core-bench-20261014-r13/window/sha256sums.txt)
are retained. Two independent postflight scans found no owned process,
container or GPU compute client, unchanged original model metadata and the
original lease free. `.156` was not touched. SP18 still owns cohort
qualification and, after the fixed2K peak goal, long-context performance.

The October 14 roadmap audit reopened SP17: the direct diagnostic and CUDA
executor contain separate hard-coded policy defaults, while the promised
shared C17 selector and common resolved-choice metadata are absent. The direct
diagnostic derives `packed_joint_decode=1` when GDN/QSA decode is fused; the
executor leaves this admission field at zero. They therefore select different
decode paths despite the stated common defaults. This single cold functional
sample does not qualify the automatic production policy, and `.156` remains on
its earlier admitted binary. SP12's model-level
FP8 quality/coverage acceptance is also still open.

## SP09 shared-expert phase policy — October 14, 2026

The current CUDA core now selects the separate Q8 shared-expert path for
prefill and retains fused shared routing for decode. This changes only the
existing `shared_expert_fusion` admission policy from `both` to `decode`;
the selected kernels, weights, runtime and shared C17 core are unchanged.
Persistent CUDA prefix identity now includes shared, packed and FP8 prefill
choices so checkpoint states from different numerical policies cannot alias.
The `.156` service remains on its earlier binary and was not modified.

On the dedicated `.158`, the same diagnostic CUDA binary and original Q2
GGUF ran two complete all-feature arms with exactly2,048 physical prompt
tokens, chunk2048, KV8, context capacity262144, 256 outputs, one warmup and
three trials. Only shared-expert prefill fusion differed. Runtime counters
confirm prefill fused in `both`, separate in `decode`, and decode fused in
both arms. Median PP rose **1,135.316→1,209.762 tok/s (+6.56%)**; TG was
**26.099→26.046 tok/s (−0.20%)**, within the trial variation and with
different generated routes after token27. This is an end-to-end phase-policy
result, not an isolated decode-kernel speedup. The binary SHA256 is
`f43c0ed7bc5bc8d9c71a9186137f8bfb5fc7095cc2fa72d9e0b47ec537108da4`;
[full trial review](../evidence/qwen38-sp09-phase-20261014-r2/analysis.json)
retains all six rates, dispatch and input/output hashes. The initial
diagnostic attempt exited2 because it invoked the general bench client;
its log and exit are retained under `evidence/qwen38-sp09-phase-20261014-r1/`.

Four paired original-model text cases used the same binary and fixed2048
physical prompts/chunk with 512 outputs each. Both arms remain coherent in
the bounded SPSC and librarian cases but truncate before completion. The
weather answer reaches EOS in both arms (430 versus444 tokens); both quote
the requested key sentence but omit the memo rewrite. No unknown token IDs
occurred. This smoke check shows no obvious new regression, not broad
model-quality acceptance; SP16 remains open. [Decoded answers and hashes](../evidence/qwen38-sp09-quality-20261014-r3/decoded-review.json)
are retained. Both GPU windows exited0 and removed their containers; two
postflight scans found their process identities absent, no compute clients,
unchanged original model metadata and the original lease free. The highest
GPU reading was59°C in the throughput window. The new core default has not
been deployed to `.156`.

## Qwen CUDA active-bank checkpoint — October 14, 2026

The CUDA provider's aligned-v2 checkpoint saves only the accepted GDN
recurrent/convolution bank and PLE tail at a completed prefill frontier.
The other bank is the next window's output, so the restored state preserves
the recorded parity and leaves that bank available for overwrite. KV and
sparse-index sections still contain only committed token rows. The v2 SSD
identity is separate from v1; no old checkpoint is interpreted as v2.

On dedicated `.158`, the same original-Q2 2,048-token request with
context262144, chunk2048, RAM disabled and SSD quota80 GiB produced the same
one-token output as v1. Its second request reused all2,048 tokens from SSD,
with zero prefill calls and zero SSD errors. The checkpoint fell from
266,915,616 to151,268,576 bytes (−43.33%); one cold capture took
2,056.33→1,295.24 ms (−37.01%). Request wall time was4.295→3.427 s cold
and0.226→0.135 s hot. These are paired functional observations, not repeated
throughput estimates. Full 256K prefill, suffix continuation and long-output
equivalence remain separate checks. The GPU run exited0, removed its container,
observed185 thermal samples without violation and released the original lease.
Result SHA256 `a23e15cba0c03a38e46dcabb5c9868997b06dd7ea181dd3df00393efbb3b17d2`;
local evidence: `evidence/qwen38-kv-cache-20261014-r1/r14/`.

The `.156` service still runs the earlier v1 binary and is frozen by owner
instruction. No v2 binary, configuration or cache was deployed there.

## Qwen CUDA reusable prefix state — October 14, 2026

The shared C17 core now binds the Qwen4Exp CUDA provider to RAM and opt-in
SSD prefix checkpoints. The provider records a completed text-prefill frontier:
physical token IDs, exact final logits, GDN recurrent/convolution banks, PLE
tails, n-gram history, quantized attention K/V with scales, sparse keys and
pooled indices. A decode-pending frontier is skipped without failing the
request. The SSD model identity includes the original GGUF payload, runtime
policy and CUDA device. The storage policy remains in the shared core, not HTTP.

An exclusive original-Q2 test on `.158` configured context262144, chunk2048,
RAM cache disabled and SSD quota81920 MiB. Two identical 2,048-token requests
produced identical output. The first wrote a 266,915,616-byte checkpoint;
the second read it with `ssd_cached_tokens=2048`, `prefill_calls=0`, SSD hit1
and zero SSD errors. End-to-end request wall time was4.29 s then0.23 s;
the cold request included2.06 s checkpoint capture. These are one-prompt
functional timings, not a long-context throughput benchmark. The run exited0,
removed its container and released the original `.158` lease. Result SHA256
`1fd920676cf40f42435d2cd7068e4d1566b2033734c747665986df7df94fef64`;
local evidence: `evidence/qwen38-kv-cache-20261014-r1/r12/`.

Focused CTest and ASan/UBSan cache/core tests pass. LeakSanitizer was disabled
for the sanitizer run because this execution environment traces child
processes. A full 256K prefill, persistent restore after restart, Pi
multi-turn reuse and extended output equivalence still need qualification.

The same binary is serving on `.156` at `http://192.168.5.156:8000` under
`synapse-lie-qwen-156-kv80-r4.service` with 256K configured context, a 4 GiB
RAM cache and an 80 GiB SSD quota. `/v1/models` and the management API report
the ready original-Q2 model and both caches enabled. Its first direct 2,048-token
API request completed with one prefill call at 1,026.18 tok/s, one output token,
and 2.13 s spent capturing the checkpoint. A repeated request was cancelled
while queued behind a concurrent Pi request (`max-active=1`); the running Pi
request was left untouched. This service check does not establish a `.156` cache
hit. The live service retains its own thermal observer and lease; it is not a
completed/retired GPU window. Local plan and response are under
`evidence/qwen38-kv-cache-20261014-r1/service-156-r4/`.


## .156 ACPI guard100 and HTTP prefill — October 13, 2026

The owner raised the .156 service ACPI sensor guard from85 to100°C. The
firmware critical trip on all seven ACPI zones is104.8°C, leaving4.8°C between
the service guard and firmware critical. The service-only observer verifies the
trip on each observation and refuses startup if the margin drops below4°C.
It uses the GPU driver's thermal headroom with a5°C guard; NVMe keeps its
reported82.85/85°C limits. The .156 host has no active dgx-fan-control service
or executable, so this profile does not claim fan-step telemetry. The existing
Spark benchmark thermal profile is unchanged. Synthetic firmware/driver tests
pass; no host tuning or fan configuration changed.

Fresh .156 admission verified boot, model metadata, original own lease availability,
free ports, expected GPU UUID and zero compute clients. Frozen r3 plan
`0e7d25f2f23f88e584e801f599b0d1b2d8be1cb036248e8cd857455d077dbcb0`
starts a new transient service with Restart=no. Real telemetry reports ACPI
limits100°C, GPU driver headroom and unchanged NVMe limits; 43 initial samples
showed zero violations. The API lists the ready original Q2 model.

An API request using the retained natural-language case confirmed exactly2048
physical prompt tokens, chunk2048, one completed prefill call and zero cached
tokens. Thinking was off and output was limited to one token to isolate prefill.
After one warmup at1015.38 tok/s, three identical API trials measured1108.17,
1166.10 and1180.76 tok/s: median **1166.10 prefill tok/s** (1756.29ms).
This is executor prefill time returned in `lie_timings`, not end-to-end HTTP
latency or a decode result. Evidence:
`evidence/qwen38-serving-http-20261013-r1/acpi100-service-20261013-r1/` and
`evidence/qwen38-serving-http-20261013-r1/prefill-api-20261013-r1/`.

## .156 API prefill request interrupted — October 13, 2026

An API measurement against the already running .156 service used user text
extracted from the retained fixed2048 rendered case, with thinking off and
output cap1. The API did not confirm the final physical count. It received
no HTTP response: the supervisor retired the service when two ACPI sensors
reached its configured85.0°C threshold (GPU reading75°C). The run result says
exit125, owned children absent and own lease released. No restart was attempted.
At that time no API prefill rate at2048 physical tokens was available. Prior
successful API responses measured shorter prompts only:284 tokens at344.36
prefill tok/s and326 tokens at389.34 prefill tok/s. These are request timing
records, not a fixed2048 result. The Pi request with1696 input tokens did not
retain the raw API timing field. Evidence:
`evidence/qwen38-serving-http-20261013-r1/prefill-api-20261013-r1/`.

## Qwen HTTP and Pi functional qualification — October 13, 2026

Full CUDA server and general bench now compile against the shared executor.
The owner authorized dependencies in an isolated Docker image on .158; host
packages were not changed. Build attempts retained steering/GCC13 fortify and
vendor warning failures before the bounded counter and vendor flag fixes.
A first real HTTP request exposed rejection of the core's materialized neutral
penalties; the executor now accepts neutral values and still refuses active
unsupported penalties. Focused ASan/UBSan executor and steering tests pass.

Release r2 was live on .156:8000 as `qwen3.8-flash-next-lie`, under its own
lease and transient `synapse-lie-qwen-156.service` (Restart=no). Context limit
262144, chunk2048, one active sequence, output cap4096. KV8 is active within
requests; cross-request prefix snapshots remain unsupported. Non-expanded IQ2
remains selected. No new throughput or long-context qualification is claimed.

Real HTTP checks passed model listing, non-thinking chat, SSE, tool call/result
and reasoning separated into `reasoning_content`. Pi with thinking medium
passed a complete read-tool round trip and final answer, including thinking
blocks in both assistant turns. The verified `synapse-lie-spark2` provider was
added to local Pi configuration, preserving existing providers and a private
backup. Global Pi defaults now select it without CLI model/provider/thinking
flags; previous `dwarfstar4-157` defaults are backed up. The existing global
`max` thinking preference resolves to `high` for this model. A normal new Pi
request selected LIE on .156, returned a reasoning block and answer391. Existing
sessions may restore their saved model and require a new session or `/model`. Default HTTP thinking is off; requests enable it through
`chat_template_kwargs.enable_thinking`. A sandbox-only Pi connection failure
and an early deployment integrity refusal are retained alongside successes.
Evidence: `evidence/qwen38-serving-http-20261013-r1/`.

## Qwen binding to the existing core — October 13, 2026

The shared C17 admission module now owns the benchmark's complete memory plan
and runtime options. The physical-token benchmark consumes this plan without
its previous duplicate runtime initializer. No numerical kernel changes.

`cuda_qwen4exp_executor.c` binds the same resources/runtime to the existing
`lie_core` executor ABI. Full CUDA builds link the existing server and general
bench to this provider; the diagnostic physical-token client is named
`synapse-lie-kernel-bench` in that composition (headless naming is unchanged).
Weights/readers stay resident across requests. Request runtime/state/sampler
are retired between requests, like benchmark trials; cross-request CUDA graph
retention is not implemented by this binding. Qwen rendering and the original
GGUF tokenizer share the prompt policy, preserving ordinary BPE joins while
keeping control-token spellings in user content literal.

Implemented: bounded model admission, one active sequence, cumulative prefill,
GPU greedy/temperature/top-k/top-p/min-p sampling, EOS/ignore-EOS, forced
reasoning-close IDs, cancellation latch and checked parent retirement.
Not bound: multiple active sequences/cohort dispatch, prefix snapshots,
penalties/bias/logprobs, constrained grammar, MTP, vision and steering.
Unsupported requests refuse explicitly. KV8 inside each request remains active;
unsupported reusable prefix snapshots are a separate capability. The completed
executor ABI drives the existing nonblocking runtime on the core owner; this
is not a new asynchronous numerical scheduler claim. Intermediate core prefill
calls currently retain logits because this ABI does not signal the final chunk.

Three focused ASan/UBSan CPU fixtures pass (executor lifecycle, resource
lifecycle, tokenizer/prompt policy). These simulate completion and are not
GPU inference evidence. The build-only .158 window passes (exit0): both the updated physical-token
bench and CUDA executor archive compile. Independent closure confirms two
empty scans and the released original lease; no new throughput is claimed. Logs: `evidence/qwen38-serving-core-20261013-r1/`.
At this checkpoint HTTP dependencies and deployment were pending; the entry
above records their subsequent completion. The qualified non-expanded IQ2
path stays selected.

## Qwen GGUF tokenizer for .156 — October 13, 2026

Imported DS4's pinned Qwen35 split order/Unicode classes and byte-BPE algorithm
into the shared C17 tokenizer. Vocabulary/merge indices borrow original GGUF
metadata; new linear string-array access avoids quadratic startup rescanning.
Literal content and trusted framing have separate control-token recognition.
Output pieces preserve raw byte identity for the stream decoder. No Python
runtime, model payload read, GPU operation or inference change is involved.

Host ASan/UBSan tests pass byte-level round trips, ranked merges, single-digit
splitting, literal/control separation, embedded NUL, malformed UTF8 refusal,
capacity refusal without partial output and bounded vocabulary allocation.
A metadata-only fixture collected from the actual .156 model matches all2048
reference IDs in each of four retained rendered prompts (8192 IDs total).
Evidence: `evidence/qwen38-serving-tokenizer-20261013-r1/`.

This is tokenizer qualification, not proof of generated-text correctness or
HTTP readiness. The .156 service still requires executor/runtime binding and
the complete HTTP/Pi check. The faster original IQ2 path remains selected.

## Shared CUDA resources for the requested .156 service — October 13, 2026

Extracted the actual Q2 benchmark startup/retirement sequence into
`cuda_qwen4exp_resources.c`: one persistent weight owner, shared allocator,
direct Reader, SSD PLE table and existing I/O pool. `lie-bench` now calls it.
The component retains partial owners on load failure, refuses new borrowers
while closing, and waits for I/O retirement through the existing event FD.
Runtime consumers must retire before the resource group; model metadata must
outlive it. No numerical dispatch/default or weight representation changed.

A host ASan/UBSan lifecycle fixture passes all seven startup failure points,
six retryable retirement failures, worker-pending parent retention, wrong-thread
refusal and successful checked retirement. This is not CUDA build or serving
evidence. Logs: `evidence/qwen38-serving-resources-20261013-r1/`.

The .156 service is still not running. Next integration work is the executor
binding, GGUF vocabulary/tokenization and existing Qwen chat renderer, followed
by the HTTP/Pi end-to-end check. Existing DS4 providers remain untouched.

## Expanded IQ2 fixed2048 qualification — October 13, 2026

CUDA build and both expanded decode/prefill numerical fixtures exit0. All256
output IDs match the control in each of three trials; dispatch is unchanged
apart from the expected40,265,318,400 additional packed/resident bytes.
This establishes equivalence on the timing corpus, not broad text quality.

Median PP1134.873→1113.680 tok/s (−1.87%); TG26.109→24.136 tok/s
(−7.55%). The candidate is not promoted in either phase. Owner explicitly
requires retaining the faster original path for the requested .156/Pi trial.
The expanded code remains a disabled diagnostic; no production default changed.
Evidence: `evidence/qwen38-ds4-expanded-iq2-gpu2048-20261013-r1/`.

The .156 deployment inspection finds a second GB10, idle GPU, free8000 and
an existing Qwen3.8-Flash-Next-Q2.gguf. No service was started or Pi provider
changed. Remaining deployment work: connect the existing CUDA runtime to the
C17 HTTP executor (current server selects Gufo or unavailable), qualify chat
and tool protocol, then serve on8000 and add a separate local Pi provider.
Keep DS4 providers, files and services unchanged. This is not yet available.

## SP06 expanded IQ2 runtime integration — October 13, 2026

The expanded kind now propagates from the C17 weight owner through runtime
phase binding and MoE arguments to the DS4 decode launch. The owner separates
original bytes replaced from actual packed allocation bytes; admission and
bench planning account for the extra storage without retaining a duplicate
old packed plane. Gate/up ABI is8; MoE and weight-owner ABI are11.

Prefill retains its original4224-byte shared-memory staging and coefficient
arithmetic, while reading the prefix at the explicit12416-byte global tile
stride. The Spark fallback also consumes that stride. Only the expanded DS4
C1 decode instantiation uses the table-free signed-magnitude reader. This is
source integration, pending CUDA compilation and numeric qualification; the
qualified default remains unchanged.

The C packer builds invocation-local magnitude/sign tables to avoid scalar
coefficient reconstruction throughout the complete model load. Exhaustive
codec identity still passes. Four focused ASan/UBSan CPU tests pass, including
format/metadata mismatch rejection, expanded extent accounting, truncated
loans, overlap beyond the old allocation extent, and propagation into both
MoE phases. Evidence and actual command exits:
`evidence/qwen38-iq2-expanded-integration-20261013-r1/`.

GPU correctness fixtures now offer `--expanded-iq2` for DS4 decode and grouped
prefill/fallback parity, without collecting small-shape timing comparisons.
They have not run yet. Remaining: CUDA build, numeric fixtures, actual owner
memory admission and loading/retirement, then the complete fixed2048-prompt,
chunk2048 comparison. No new PP/TG result or49 tok/s claim is established.

## SP06 lossless expanded IQ2 operand representation — October 13, 2026

Added the distinct C17 pack kind `LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED`.
Each12416-byte tile preserves the exact4224-byte SP02 prefix and appends
8192 bytes of signed-magnitude nibbles. Selectors0/1/2 mean exactly8/25/43,
with the original sign in bit2. The spare bit3 of the first four nibbles
repeats the four group-scale bits, allowing the reader to skip the original
ID/auxiliary plane. Native F16 scale bits and original group-scale fields
are preserved. No tensor file conversion, requantization, CPU model forward
or default-format change is involved.

The intended runtime adaptation retains the pinned DS4 `moe_mv/value4`
four-value traversal and reduction, while moving IQ2 grid/sign expansion
to the owned packing step. `ds4_spark_moe_decode.cuh::expert_value4_expanded`
now constructs four signed magnitudes with register byte permutes and applies
the unchanged source scale arithmetic. It is implemented but not yet built
or selected. Other consumers must receive the explicit new pack kind; an
old4224-byte tile must never be inferred to have the expanded representation.

Host ASan/UBSan checks pass exact original-byte inversion and expanded
coefficient identity, including the Cartesian product of256 grid indices
and128 seven-bit sign patterns, parity signs, both matrices, all byte-field
values, row/block boundaries, invalid layouts and extent overflow. A null
layout is now rejected before the packer accesses its fields. These are
codec fixtures only, not inference or GPU performance evidence.

For512 experts and48 layers, replacing the old gate/up packed allocation
adds40,265,318,400 bytes (37.5 GiB). Preliminary accounting against the latest
full-path plan yields100,445,592,492 known device bytes and102,009,365,392
known unified/shared bytes, before any additional workspace. This is not
runtime admission: owner budget/loading/retirement must distinguish original
source bytes from larger packed-resident bytes. Reusing the original prefix
for prefill avoids retaining a second full old packed allocation.

At the codec checkpoint, remaining integration was explicit layout propagation
and span checks, owner allocation/accounting, prefill global tile stride
while retaining its compact shared stage, decode launch selection, and then
one combined GPU numeric/full fixed2048 comparison. No intermediate full-model
benchmark is warranted while those pieces are disconnected. Evidence:
`evidence/qwen38-iq2-expanded-codec-20261013-r1/`. Stable SP01–SP18 numbering
and the49 tok/s objective are unchanged.


## SP07 native BF16 pair adaptation qualified — October 13, 2026

The `qmm_frag.cuh::pair` exponent/subtract method from the pinned Spark
reference is now adapted to full signed Q8 bytes in `q8_bf16_pair.cuh`.
The original four-bit source subtracts128; the signed-byte adapter subtracts
128 or256 independently in each BF16 half, preserving exactly−128..127.
`qwen4exp_q8_decode.cuh` uses halfword shared loads and native `bf16x2`
instructions instead of scalar signed-byte-to-F32 conversions when the
internal qualification build is enabled. Scale application, MMA, reduction,
phase selection and the faster group-major code layout remain unchanged.

CUDA build and all65536 byte-pair combinations pass exact bit comparison,
plus130 decode oracle checks,21 packed/byte-inversion checks and11 prefill
checks. Complete fixed2048/chunk2048, C1, KV8, TG256, one warmup and three
trials gives median PP1138.488→1136.713 (−0.156%) and TG26.107→26.066
(−0.158%). All256 output IDs match in all three pairs, execution profiles
match and candidate metadata confirms native-pair selection. This is no
appreciable throughput improvement; the candidate remains available but OFF
by default. Neither native CUDA instructions nor source fidelity alone
establish a speed gain. The benchmark corpus is not broader text-quality
qualification.

Evidence: `evidence/qwen38-spark-q8-native-pair-gpu2048-20261013-r1/analysis.json`.
The source-tile and native-pair results close these two specific Q8
hypotheses. Repeating their full-model timings unchanged is not useful;
continue with the routed-expert execution/codec cost identified by the
retained current-binary profile. No roadmap numbering or completion claim
changes, and the49 tok/s target remains unmet.

The retained trace also supports an operand-footprint comparison without
another GPU run. Dividing a one-read weight payload by instrumented time
(not a DRAM hardware counter) gives about235–237 GB/s for joined Q8 GDN/QSA
and head,211–217 for HC F16, but124–126 for routed/shared expert kernels.
The expert sections take7.752 ms/token for about0.966 GB of complete encoded
weight blocks. Q2's estimate includes physical K768 padding, so even that
payload need not all reach DRAM. Cache, redundant reads, lookups, activation
traffic and instruction issue are excluded; these proxies identify a
comparison to investigate, not a proven bandwidth ceiling. Next focus:
`ds4_spark_moe_decode.cuh::expert_value4/moe_mv`, especially runtime IQ2
codebook/sign expansion versus the reference's direct Q4 nibble decoder.
Any alternative packed representation must retain exact decoded values,
source reduction and an explicit admitted memory budget. Evidence and
reproduction: `weight-footprint.py/json` in the same evidence directory.


## SP07 source-tile Q8 CUDA qualification — October 13, 2026

The Spark Ntile-major Q8 code layout is built, selected and measured. The
candidate GPU binary passes130 dense decode oracle checks,21 packed checks
with exact byte inversion,11 prefill checks and18 DS4 packed/raw numerical
and graph cases. The full matched comparison uses exactly2048 physical
prompt tokens, chunk2048, C1, KV8, TG256, one warmup and three trials, with
all compatible features enabled in both arms.

| Code layout | Median prefill tok/s | Median decode tok/s |
| --- | ---: | ---: |
| Existing group-major | 1135.314 | 26.039 |
| Spark source tile-major | 1138.322 | 25.842 |

Decode changes−0.759%; every candidate trial is below every control trial.
Prefill changes+0.265% but does not consume the changed code plane; this is
not evidence of a prefill algorithm improvement. All256 output tokens are
identical in each paired trial, and execution profiles match. The candidate
explicitly reports `source_tile_n64_k32`; both joint Q8 projection owners
reach the changed packed reader. This excludes an unused-import explanation.

The lossless layout adaptation remains available for further kernel work,
but is not the default. This measured result rejects promotion of this
layout alone, not the Spark/DS4 algorithms or Q8 adaptation in general.
No broad natural-language quality claim follows from the timing corpus.
Evidence: `evidence/qwen38-spark-q8-source-tile-gpu2048-20261013-r1/analysis.json`.
The existing current-binary profile still identifies joined Q8 GDN input,
routed expert gate/up and down, and HC operations as the major remaining
costs; an unchanged rerun or another layout-only benchmark is not the next
step. SP07 status and SP01–SP18 numbering remain unchanged.


## SP07 source-tile Q8 code layout implemented — October 13, 2026

Static comparison with `feature/dgx-spark@89eb38d9` /
`kernels/cuda/qmm_decode.cu::load` found a remaining layout difference:
Spark indexes code tiles as `Ntile * Kgroups + Kgroup`, whereas the Q8
adapter used `Kgroup * Npad + N`. The internal qualification build
`LIE_Q8_SOURCE_TILE_CANDIDATE` now packs exact signed Q8 codes as
`[ceil(N/64),K/32,64,32]`, with original F16 scales still `[K/32,Npad]`.
No bytes, persistent memory budget, scale values, MMA order, split/reduce or
prefill arithmetic change. This is not the previously measured broad DS4
packed-kernel selector; that selector remains OFF.

The GPU packer, Spark K32 stage reader and both DS4 packed dot readers use
the same code-plane mapping. The existing dense/joint C17 sidecar owners
reach this packer and the ordinary packed K32 dispatch reaches the reader;
no parallel model executor was added. The benchmark reports the linked
`q8_packed_code_layout`, and the public contract identifies transient planes
as build-local packer output. The GPU fixture independently inverts the
layout and checks original bytes, scales and padded columns.

Two focused CTest contracts pass under ASan/UBSan in both candidate ON and
OFF builds (four executions). The initial test-name filter matched zero
cases; that output is retained and is not counted as validation. Corrected
invocations use `--no-tests=error`. Evidence:
`evidence/qwen38-spark-q8-source-tile-20261013-r1/host-corrected-results.json`.
CUDA compilation, GPU numerical checks and the complete matched
2048-prompt/chunk2048 comparison remain pending. No new speed or quality
claim, default promotion or roadmap completion follows from host checks.


## SP09/SP16 corrected-model shared-Q8 comparison and section profile — October 13, 2026

Both comparison arms now contain the identical GGUF folded-A/tiled-head GDN
correction. At exactly2048 physical prompt tokens, chunk2048, C1, KV8, TG256,
all compatible features, one warmup and three trials:

| Path | Median prefill tok/s | Median decode tok/s |
| --- | ---: | ---: |
| Corrected scalar shared Q8 | 1136.872 | 25.718 |
| Corrected DS4 vector shared Q8 | 1136.429 | 26.089 |

Decode improves1.440%; prefill changes−0.039% (flat). All candidate decode
trials26.068–26.114 exceed controls25.650–25.779. Both arms are internally
token-deterministic with identical execution profiles, but differ from token27;
changed MoE routes mean this is an end-to-end gain, not an isolated kernel
speedup. The six shared-MoE numeric/fault cases pass. Shared-vector quality
acceptance remains partial and default promotion is still withheld; SP09/SP16
remain open. Evidence `evidence/qwen38-ds4-corrected-shared2048-20261013-r1/analysis.json`.

A single subsequent current-binary trace replaces the obsolete broken-GDN
profile for prioritization. It is instrumentation evidence, not a second
throughput result. Over252 complete steady decode intervals:38.938 ms/token
wall,37.802 ms GPU-event union,1.136 ms outside those events. Host API time
can overlap GPU; outside-event time is not assigned wholly to CPU or SSD.
Both graph halves have2 captures and253 replays, zero pointer/window
invalidations. Repeated graph capture is not the observed C1 bottleneck.

| Current GPU section | ms/token, instrumented |
| --- | ---: |
| Joined Q8 GDN input | 6.778 |
| IQ2 routed/shared gate-up | 4.627 |
| Q2 routed/shared down | 3.125 |
| Q8 GDN output | 3.045 |
| HC up/mix | 3.007 |
| HC F16 down | 2.932 |
| Vocabulary Q8 head | 2.866 |
| Joined Q8 attention input | 1.935 |
| GDN recurrent chain | 1.253 |

Prefill GPU-event union is1836.352 ms per2048 tokens: IQ2 gate/up1001.748 ms,
Q2 down194.893 ms, F16 HC up102.762 ms, F16 dense down48.804 ms. Accordingly,
prioritize SP07/SP08 dense decode and SP06/SP09 MoE rather than further host
thread/setup work. Preserve faster phase-specific selections. The retained
DS4 cuBLAS F16/Q8 prefill paths remain an import gap, but their dense-only
scope cannot remove the dominant expert-prefill cost. Direct DS4 GDN
`gdn_scan`/`gdn_front` is also not the current TensorFold recurrent chain;
its total measured chain budget is1.253 ms/token, not the whole decode gap.
No new roadmap IDs, percentage-completion claim or default promotion.

Profile evidence `evidence/qwen38-ds4-corrected-profile2048-20261013-r1/analysis.json`, trace SHA256
`7fd39f749944725fac441bcc31639be3293311878ac830f69afae533911bf38f`. Raw SQLite/nsys artifacts remain locally and remotely
with collected hashes; no need to duplicate those large binaries in Git.
Both windows exit0, independently close and release the original lease.
Comparison closure `423c4e66326e7cdc76e7ca39cf9e6c3f71f526688771a5068c3cf43b57f1d700`;
profile closure `0a56e43a21820f3e517ebddd88f6fde1566698e7aecd76008b116026c049e2d3`. The49 tok/s target remains unmet.


## SP16 GDN correction passes CUDA; text coherence restored — October 13, 2026

The folded-A/tiled-head GGUF correction builds successfully on dedicated .158.
The existing scalar GPU oracle passes20 cases in GGUF mode and20 in unchanged
TensorFold mode, spanning24/48 heads, prefill/decode, replay, chunk/graph
identity, immutable inputs and guarded faults. Maximum GGUF tolerance ratios
are0.00160 for recurrent state and0.25563 for outputs (acceptance limit1).
The standalone GDN fixture is now also built under LIE_QWEN4EXP_GPU_TESTS,
without enabling unrelated BUILD_TESTING targets.

Four original-GGUF natural-language cases at exactly2048 input/chunk and512
output tokens now produce coherent topical text. This is **partial task
acceptance**, not a broad quality pass: SPSC and library responses truncate
at512; the library answer also contains a sorting-reasoning error. The weather
answer completes at430 tokens. The key-location answer quotes the exact
sentence and ends at10 tokens but omits the requested memo rewrite. Both EOS
positions are assessed before the benchmark's forced continuation to512.
SP16 stays open and shared-Q8 vector default promotion remains withheld.

These quality runs have no warmup and only one trial per distinct prompt;
their timings are not a matched gain comparison. Next compare the baseline
and shared-Q8 candidate with the GDN correction applied to both, always at
fixed2048/chunk2048; never promote speed against the broken forward.
Cohort/tree CUDA builds, but this numerical run covers serial execution only;
cohort numerical qualification remains separate.

Evidence: `evidence/qwen38-ds4-gdn-convention-gpu2048-20261013-r1/` (`numeric-review.json`, `responses.txt`,
`semantic-review.json`, collected hashes and independent closure). Candidate
binary SHA256 `2e0bad3d20f13f69b14f0838548b4f5392d81733c7fd9b5f3a08bdbf3ae18986`.
Plan `1481d39baba67a77fb25fc897051e17f3b9d2e69c07de73691ebe20f2a7e1231`;
closure `acd7f1f061c0ad3b52f98f094710c873729d9f060be5641b6c85ec94b1957e41`. All commands exit0. Maximum54°C,
fan step5/12, zero violations, original model stat unchanged, lease released.
No remaining owned process/container/compute client, no future grant.


## SP16 GGUF GDN convention correction — October 13, 2026

Static comparison against pinned DS4 `gdn_prep`/`gdn_scan` identified two
concrete adapter errors: the original `ssm_a` bytes already contain
`-exp(A_log)`, and value head `h` selects key head `h % 16`. The TensorFold
core was instead interpreting those bytes as A_log and selecting `h / 3`.
Attention query/gate ordering was checked and agrees (interleaved per head).

The GGUF weight binder now automatically selects an explicit weight convention.
CUDA front/decode consumes the folded decay directly; decode, prefill, tree
and replay use tiled key-head selection. Decode's saved-key publication retains
exactly one writer per key head. Reactive cohort descriptors propagate the
same convention and reject mismatches; TensorFold-format callers keep their
original convention. No model file, weight precision or user option changes.
The appended descriptor field is checked with struct_bytes; dependent binaries
must be rebuilt. Source-fidelity checks enumerate the format adaptations and
retain the original pinned bodies and contraction/dispatch checks.

Host ASan/UBSan:16 focused tests pass, including binding, cycle ownership,
IO/tree contracts and source mutation rejection. Four cycle tests also pass
after adding mixed-convention propagation coverage. The prefill source check
accepts the adapted control and rejects8 mutations. Earlier failed attempts
are retained: a pre-existing host GDN fixture needed a private refusing CUDA
stub and its updated decode signature; source-check expectations also needed
the explicit adaptations. Evidence:
`evidence/qwen38-ds4-gdn-convention-20261013-r1/audit.json`.

**SP16 remains open.** CUDA compilation, synthetic GPU numerical qualification
(the GDN GPU fixture with `--gguf-tiled`), and same-model
fixed2048/chunk2048 text replay are pending. This correction does not yet prove
that it resolves every text-quality failure, nor establish new PP/TG rates.



## SP16 text-quality failure in both Spark Q2 paths — October 13, 2026

**The current Spark Q2 timing baseline is not qualified for usable text
inference.** Four paired natural-language checks fail in both the accepted
throughput baseline and shared-Q8 vector candidate. Neither answers the task;
responses are incoherent token fragments and repeated punctuation, with no
`im_end` within512 generated tokens. The exact-copy task fails in both arms.
The candidate is not promoted, and the common numerical path needs diagnosis
before further performance promotion. Earlier PP/TG results remain measured
execution rates, not proof of correct language-model behavior.

Inputs reuse the four pinned TensorFold recipe `NATURAL` questions, prefixed
by that recipe's seeded prose to produce exactly2048 physical prompt tokens,
chunk2048. The unchanged checkpoint chat template disables thinking. This is
a documented fixed2K adaptation, not the unmodified upstream suite. Offline
tokenizer verification matches all248077 available token IDs to the GGUF token
metadata (248320 padded vocabulary), reading4,851,673 metadata bytes and no
tensor payload. There are no unknown output IDs. The eight runs use existing
binaries, all compatible features, zero warmups and one512-token continuation;
they are quality checks, not new throughput comparisons.

The observed LIE failure appears in both paths from the beginning of generation, so it
cannot be attributed solely to the new shared-Q8 decode reduction. The identical
copy-quote case also fails after disabling only FP8 prefill:512 incoherent
outputs, no `im_end`, no requested sentence. The plan and resolved dispatch
confirm a zero FP8 budget and no FP8 kernel selection. FP8 is therefore not the
sole cause. Next diagnosis must locate the first divergence in the common
forward against the pinned reference on the same GGUF, rather than assuming
a tokenizer issue or attributing failure to the new decode candidate. A good
reference output on this exact checkpoint has not yet been established here.
Native diagnostic evidence:
`evidence/qwen38-ds4-native-prefill-quality2048-20261013-r1/analysis.json`;
plan `ede35b106a6b171c7b9ab586a0d734bc4cf11ea92ae67bb9b3ac97cfa2e63e44`;
independent closure `cc1257629c0459edb05524e42e01558f654f8922ffd7cc737ab365b6daa92896`.
Evidence: `evidence/qwen38-ds4-shared-quality2048-20261013-r1/` contains frozen
prompts, tokenizer mapping verification, decoded responses and semantic review.
Plan `428ff194c6b7f9eb3c075ac1da6bbb1960458c2dbad632f66ef3a23df8a2bf78`;
independent closure `0d5dd32eba92d21adafd32985e2b4bc78732bc456e792c902d74a1e38a3b939e`.
The command exits are0, but semantic acceptance is **FAIL for both arms**.
SP16 and default promotion remain open; component numeric checks are not
relabelled as original-model quality acceptance.

## SP07 per-projection packed Q8 attribution — October 13, 2026

The complete packed-Q8 candidate was profiled once at physical2048/chunk2048,
TG256 with the same trace settings as the retained accepted binary. Both
analyses use252 complete steady decode intervals, excluding capture windows.
These are instrumented section times, not additional throughput benchmarks;
generated activations/routes differ between binaries.

| Q8 projection | Accepted ms/token | Packed DS4 ms/token |
| --- | ---: | ---: |
| Joined GDN,36 calls/token | 6.785 | 9.896 |
| Joined QSA,12 calls/token | 1.920 | 2.868 |
| Vocabulary head,1 call/token | 2.873 | 4.323 |
| HC Q8 up,1 call/token | 0.119 | 0.180 |

No winner appears among these distinct shapes in this trace. GPU-event union
rises38.361→45.315 ms/token; time outside recorded GPU activity is only0.972 ms
for the candidate. No extra host thread or callback would address that gap.
The supported packed-source implementation remains available, but its broad
automatic selection stays off. Source dense Q8 is not rejected merely for its
encoding; it has now been adapted, executed and measured on this layout.
Evidence: `evidence/qwen38-ds4-packed-profile2048-20261013-r1/analysis.json` and
`projection-comparison.json`. Plan
`382e57052b2cc45b650428f8557a7a86a64995fc1069023886c3eb8f596645e1`;
independent closure `417ce21d002becb37f07db2c58e80e10d4f63966446bbb7a12f4e30ddb90e2e1`.

## SP09 shared Q8 vector traversal imported — October 13, 2026

`ds4_spark_moe_decode.cuh::shared_q8_part8` now reuses the pinned
`ds4_qwen4_cuda.cuh::matvec_q8` eight-quant dot, four half-aligned U16 code
loads, native scale after the dot, two-iteration unroll and source XOR sum
inside the existing fused shared MoE decode slot. Gate and up reuse the same
activation vectors; routed IQ2/Q2 work is unchanged. `activation4` preserves
bounds and supports half-aligned BF16 loans. The existing source scalar shared
traversal remains the control during qualification. This adds no allocation,
copy, thread or kernel launch and does not change prefill.

The actual caller remains `qwen4exp_q2_experts.cu` gate/up and down enqueue;
the internal build selection covers both. The existing fixed-route fixture
now supports `--correctness-only`, exercising the source-codec oracle,
raw/packed equality, planner-fault suppression and invalid signed IDs without
synthetic timing loops. CUDA build and all6 source-codec/raw-packed/fault cases
pass. The complete original-model fixed2048/chunk2048/TG256 comparison gives
control PP1113.592/TG25.675963 versus candidate PP1114.337/TG26.123148:
TG +1.74165%, PP +0.06687% (prefill effectively unchanged). All three candidate
TG values26.079–26.151 exceed all controls25.674–25.752. Both arms retain the
same dispatch profile and are internally deterministic, but only14/256 IDs
match between arms, diverging at index2. Thus the observed gain includes any
routing change; it is not isolated shared-kernel timing or language-quality
qualification. The faster source candidate is retained for quality assessment;
its internal build selection remains diagnostic until that gate passes.
SP09 remains open: fused/separate policy and quality acceptance are unfinished.

Evidence: `evidence/qwen38-ds4-shared-vector2048-20261013-r1/analysis.json`;
plan `049117323f77bb89097b59db9f8ba5c7110ff1fba67cf260b5368488cf86979c`;
candidate `a5600f4c5a11ddb1da80db574ca77b2a67d482faf4cee27977103c6a45548b54`;
independent closure `ea0fe28c9486d9dc673dc17863ea7875feae44eb3d2934cc677089c773af72a4`.
GPU59°C/fan step5/12/zero violations. No49 TG claim or longer-context run.

## SP07 packed DS4 complete fixed2K comparison — October 13, 2026

CUDA build,18 packed/raw numeric cases and complete paired original-model
fixed2048/chunk2048/TG256 runs all exit0. C1/KV8/io64/read-ahead, packed routed
and shared paths, joined GDN/QSA and FP8 prefill remain enabled. One warmup and
three trials per arm produce:

| Complete path | Median prefill tok/s | Median decode tok/s |
| --- | ---: | ---: |
| Accepted Spark/DS4 phase selection | 1112.997 | 25.707 |
| DS4 matvec on all eligible packed Q8 decode projections | 1112.444 | 21.811 |

Prefill changes −0.050%; decode changes −15.155%. Both arms are deterministic
within their three trials, but only17/256 output IDs match between arms, first
difference at zero-based index2. The FP64/raw-source fixture passes; DS4 dot
reduction differs from the accepted Spark MMA reduction. This is an end-to-end
regression with changed routing, not an isolated measurement of each Q8 kernel
or proof of a quality failure. The broad candidate is not promoted. Per-shape
attribution remains necessary before rejecting individual projections; the
import stays available for that evaluation, independently of prefill.

The candidate source manifest and dispatch counters confirm the DS4 path for
N16384/K2560 GDN, N13952/K2560 QSA and N248320/K2560 vocabulary head. The frozen
binary still labels those bins `q8_ds4_raw`, although its compile-time branch
consumes packed planes. That misleading label is now corrected to distinct
`q8_ds4_packed`/`q8_ds4_packed_split8` IDs without changing kernel selection.
Default CTest and candidate contract fixtures pass ASan/UBSan for this metadata
correction. No rerun is claimed for the label-only source change.

Evidence: `evidence/qwen38-ds4-packed-q8-model2048-20261013-r1/analysis.json`.
Plan `bad37b2c81d62e079fb85964b585c0cbbd40cd80d424bd885e442e8bbae51c72`;
candidate `009c0b0e9ad14ea325bf8aab09cffea57fa9f17e85bc7a06d86cce95cae9f4d4`;
independent closure `ae80747fbdd2a91f751ae6477cf9b624b8c28abf3e4aef439e69f503d3487a74`.
GPU58°C, fan step5/12, zero violations. The49 TG target remains unmet.

## SP07 follow-up: DS4 Q8 arithmetic over packed planes — October 13, 2026

The current profile prioritizes joined GDN Q8 (6.785 ms/token), then other
Q8 projections/head. `ds4_spark_q8_decode.cuh::matvec_q8` and
`matvec_q8_split` now have a compile-time packed-storage specialization.
It uses the existing exact code/F16-scale planes and retains the pinned
DS4 eight-quants-per-lane dot, two-iteration unroll, K traversal, XOR reduction
and ordered eight-warp split epilogue. No new weight copy, requantization,
activation arithmetic, workspace allocation or prefill path is introduced.

The explicit numerical entry in `q8_0_mm.cu` validates complete packed loans
before dispatch. `test-qwen4exp-ds4-q8-decode --packed-source` checks the
independent FP64 oracle, raw-source bit equality, unused scratch, capture/replay
and device guards, including column tails and the full joined/head shapes.
This mode disables synthetic timing loops: it is a correctness fixture, not a
replacement for the required complete fixed2048/chunk2048 model comparison.

CUDA build and all18 packed numerical cases now pass on `.158`: 3032 FP64
oracle samples, exact raw-source output equality, unused scratch, graph replay
and guarded output preservation. No synthetic timing loops ran. Evidence:
`evidence/qwen38-ds4-packed-q8-20261013-r2/remote/qwen38-ds4-packed-q8-20261013-r2/packed-numeric.jsonl`.
Plan `646ef0e864a9f4f24c11828d8f10234b276c598b2e9901661cdf73f70d13f994`;
independent closure `3e6d4fd2713bd4f958fe21d726ea3cbced062e3fb527b2db721cce2936df0851`.
The first plan stopped before admission on a CMake baseline hash mismatch;
inspection identified only the already-explicit HC default difference. Its
exit125 and independent closure remain retained, not overwritten.

The same kernel is now connected to the complete C17 dense bridge through an
internal diagnostic build definition. Selected-path metrics use the same shape
predicate as CUDA enqueue. Guarded and unguarded decode share the imported
path; prefill retains its prior selection. The accepted default is unchanged
after the complete fixed2048/chunk2048 regression documented above. Numeric success alone
is not a performance gain or text-quality qualification.

## SP15 fixed-2048 C1 submission attribution closed — October 13, 2026

The current accepted binary `a1df5a7a1c231964a3d21d7b9e525169472d74467a6cf62ec4f80344d72cddd3`
was profiled with the complete active path, exactly 2048 physical input tokens,
chunk 2048 and 256 outputs. The 252 complete steady decode intervals exclude
initial capture windows. Instrumented times are attribution, not throughput
benchmark results; the latest unprofiled medians remain PP1112.255/TG25.678.

| Current GPU timeline | Prefill, ms per 2048 tokens | Decode, ms per token |
| --- | ---: | ---: |
| Wall interval | 1918.777 | 39.522 |
| Union of GPU kernels/copies/memsets | 1877.966 | 38.361 |
| Outside recorded GPU activity | 40.811 | 1.161 |

The largest decode kernels are joined GDN Q8 (6.785 ms), routed gate/up with
fused shared Q8 (5.145 ms), routed down with fused shared Q8 (3.189 ms), and
GDN output Q8 (3.051 ms). HC mix/down cost 2.982/2.932 ms and the Q8 head
2.873 ms. These kernel times are not additive with overlapping host API time.
Prefill is dominated by grouped IQ2 gate/up (1032.138 ms) and Q2 down
(200.745 ms). Next implementation work therefore targets GPU kernels, not
additional small host setup changes. The 49 TG target remains unmet.

SP15 is closed for the current fixed-2048 C1 path: bounded persistent workers,
private descriptor/workspace setup reuse and residual submission/I/O gaps are
accounted for. This does not qualify longer contexts or concurrent cohorts.
The largest remaining decode gaps are reduce-to-next-lookup (0.470 ms/token),
route-plan-to-MoE (0.240 ms/token) and status-to-reduce (0.165 ms/token).
No speedup is inferred from callback or worker count, or from comparing this
2K profile with historical 8K traces.

Evidence: `evidence/qwen38-ds4-current-profile2048-20261013-r1/analysis.json`,
verified collected output hashes and independent two-scan closure
`3942ab60eaa5c334bac9144a9c0a15657af9b5674f402c1621810d24af7a5e1a`.
Plan `2a86a70c8bd6bc35b8c16d4d0b5614ab9b0353c5b304abd9538e18c7ca8d3054`.

## SP15 runtime-owned transactional binding staging — October 13, 2026

Single-window and cohort runtime workspace binding now use a private staging
array embedded in the C17 runtime owner. Its size is included automatically
in the existing `sizeof(lie_cuda_qwen4exp_runtime)` metadata admission.
`lie_qwen4exp_workspace_decoder_bind_staged` copies each live descriptor into
that bounded scratch and applies changes only after the entire transaction
succeeds. No staging pointer escapes. State/workspace binding still executes
per window; its temporary allocation no longer does.

The public compatibility binder retains its allocating wrapper for callers
without persistent staging. Both actual runtime call sites use the private
nonallocating entry, in `cohort_workspace_bind` and `begin`. This follows the
source engine's setup reuse while preserving LIE's typed transactional binding.
The focused decoder-workspace fixture passes ASan/UBSan, covering insufficient
staging, dirty staging reuse across prefill/decode, and the existing binding,
alias and failure checks. Evidence:
`evidence/qwen38-ds4-bind-staging-20261013-r1/host-ctest.log`.

The same-window decoder layout is now passed from the runtime planner into
the private binder, avoiding a second complete operator/layout plan without
caching across changing contexts. The compatibility wrapper still plans its
own caller-supplied descriptors. The runtime computes and consumes the private
prepared plan without intervening descriptor mutation; workspace capacity and
layout validation remain mandatory. Focused ASan/UBSan passes for both paths.

The combined original-model fixed2048/chunk2048/TG256 comparison now passes:
control PP1115.734/TG25.653, selected PP1112.255/TG25.678. TG +0.099% and
PP −0.312% are effectively unchanged, not an appreciable speedup. All256 IDs
and numerical profile fields match in each pair. These setup changes remain
automatic, with no numerical or device-memory change. The result shifts the
next diagnostic toward current GPU section times, not more tiny host changes.
Plan `2bf679c89c7a1f655b86a98a7531ed6533eba95e897cb6ef76a0c454bbf250dc`;
selected binary `a1df5a7a1c231964a3d21d7b9e525169472d74467a6cf62ec4f80344d72cddd3`.
Build/model exit0; collected hashes verified. Independent closure
`626bae25b95161df5018ef4ae8ad650969a23e218baeafbea77bbf8c253c4899`
confirms owned groups/containers absent, original model unchanged and original
lease released. GPU58°C/fan step5/12, zero violations. Full paired trials are
in `evidence/qwen38-ds4-bind-staging-20261013-r1/analysis.json`.
SP15 residual attribution is closed by the current profile above. DS4 cuBLAS prefill paths remain unintegrated;
they require an owned CUDA-library context and admitted scratch before launch,
not per-forward handle allocation or an untracked global handle. No numerical
kernel change, new CLI switch, model conversion or MTP/vision work occurred.

## SP15 private workspace lookup qualified — October 13, 2026

The shared C17 workspace owner now uses the layout copy validated at creation
for buffer lookup. Previously each of thousands of per-window borrows called
the public layout-view API, repeating its quadratic cross-entry validation.
Public caller-owned layouts still receive full validation on every call;
private lookups retain owner/pin/retirement, span extent, overflow, alignment
and ID checks. Original plans cannot mutate the owner's copied layout.
This extends DS4-style setup reuse in LIE's resource contract without changing
CUDA numerical work, model weights or reactive scheduling boundaries.

Both focused workspace/decoder-binding CPU fixtures pass ASan/UBSan, including
caller-plan corruption independence and invalid public-layout rejection.
Incremental CUDA build and complete fixed2048/chunk2048/TG256 original-Q2
comparison pass with all compatible features, C1/KV8, one warmup/three trials.

| Trial | Descriptor-only PP | Selected PP | Descriptor-only TG | Selected TG |
|---|---:|---:|---:|---:|
| 1 | 1106.745 | 1118.331 | 21.520 | 25.575 |
| 2 | 1109.034 | 1113.193 | 21.586 | 25.641 |
| 3 | 1111.467 | 1113.630 | 20.647 | 25.625 |
| Median tok/s | **1109.034** | **1113.630** | **21.520** | **25.625** |

Decode **+19.076%**; prefill +0.414% is small. All256 generated IDs and every
numerical execution-profile field match for every pair. The change is the
automatic shared-core behavior, with no new runtime switch or extra GPU memory.
The preceding descriptor change separately measured +6.969%; the two windows
have their own paired controls, so their percentages are not added together.
SP15 remains open for residual per-window planning/staging and submission
costs. The49 tok/s objective is not achieved; no new long-context test occurred.

Evidence: `evidence/qwen38-ds4-workspace-reuse-20261013-r1/analysis.json`.
Plan `94bfac3b0c3e04646c3e47944283406e18c80661798d5c924955f19b096c4f6d`;
candidate `4b6cd42f014b3f4edf4f16f8155db16dcfa7423d9f020882515a18cc8c343eeb`.
Build/model exit0; output hashes verified. Independent closure
`852850829d5d6b44bc8b12b4adea8f8a51f7a77c6640e306664d66014d329812`
confirms owned processes/containers absent in two scans, unchanged model
metadata and original lease free. GPU59°C/fan step8/12, zero violations.

## SP15 decode descriptor reuse implemented — October 13, 2026

Reanalysis of the retained native-prefill profile isolates10.345 ms/token
between `reduce_kernel` and the next `lookup`, versus about12.23 ms/token
outside kernel execution overall. This is historical8K instrumented evidence,
including the first captures; it is not a fresh performance test or proof that
all that time is descriptor work. Artifact:
`evidence/qwen38-ds4-descriptor-reuse-20261013-r1/historical-gaps.json`.

Source review finds `cuda_qwen4exp_runtime.c::begin` rebuilding the complete
48-layer static graph and staging immutable weight views for every token.
DS4's `qwen4_graph_forward_tokens` reuses its persistent graph resources.
LIE now snapshots its validated decode descriptors at runtime creation, before
any State/workspace binding, and restores that snapshot for single-window
decode. `qwen4exp_descriptor_snapshot.h` rewires layer and decoder pointers
back into the live runtime arrays. This is C17 core behavior shared by clients,
not a benchmark-only shortcut. The added metadata is included in the runtime's
existing `sizeof` admission. No per-token allocation, CUDA synchronization,
weight conversion, or new CLI option is introduced.

Prefill and cohort bootstrap remain unchanged. State tickets, cache growth,
workspace planning/binding, final-head alias refresh, graph invalidation and
PLE loan retirement still run on every admitted window. An immutable snapshot
cannot retain a previous window's State or workspace bindings. The focused
static-bootstrap fixture destroys/reconstructs the live descriptor arrays
twice and verifies payload and internal pointer independence under ASan/UBSan.
It passes; an initial test-local variable-name compiler failure is retained.
CUDA runtime build and complete fixed2048/chunk2048/TG256 comparison now pass.
Control medians PP1107.538/TG19.729; descriptor reuse PP1109.638/TG21.104:
TG **+6.969%**, PP +0.190% (effectively unchanged). All three candidate decode
trials (21.545,20.981,21.104) exceed the three controls (19.524,19.729,19.961).
Every pair has identical256-token output and identical numerical execution
profiles. The implementation remains automatic in the shared C17 runtime.
This timing corpus is not broader natural-language quality qualification.

Frozen plan `75f40d126d77dc88fe838c79fabbfa0caa9e5a01d3d958b8084f3ecfde76644c`;
candidate SHA256 `76829365488bdf6f8c81bd5db53aa329bdd8011540154b4e7e59ce9798b2a4f8`.
Build/model exit0, output hashes verified; independent closure
`15c0aa3a5621a64b97ce387d9c4f01ca3a43819f1b2664b4dae8692f9ce328e7`
confirms owned groups/containers absent, unchanged model and original lease
released. GPU58°C/fan step5/12, no violations. Full trial data live alongside
this step's `analysis.json`. SP15 remains open: workspace binding still
revalidates private immutable layouts repeatedly and stages layer bindings.

## DS4 original versus packed expert layout — October 13, 2026

The direct DS4 `moe_mv` implementation was already selected, but its prior
fixed-route timing compared Spark versus DS4 on packed operands, not DS4
raw versus packed. A same-binary complete fixed2048/chunk2048/TG256 comparison
now isolates that remaining difference. Both prefill packed paths, shared
experts, dense Q8, GDN/QSA and FP8 policy remain active. Only expert decode
reads original row-contiguous weights in the candidate; both memory plans
pass before either arm loads weights. No rebuild or repeated numeric fixture.

| Trial | Packed PP | Original PP | Packed TG | Original TG |
|---|---:|---:|---:|---:|
| 1 | 1110.219 | 1107.878 | 19.766 | 20.477 |
| 2 | 1108.051 | 1108.351 | 19.905 | 20.191 |
| 3 | 1107.555 | 1107.534 | 20.073 | 20.249 |
| Median tok/s | **1108.051** | **1107.878** | **19.905** | **20.249** |

Original layout TG +1.725%, PP −0.016%; all 256 generated IDs match in every
pair. Numerical dispatch is identical except the expected packed expert
counters and residency fields. However, preserving fast packed prefill while
retaining original decode weights adds **36,616,273,920 bytes (34.10 GiB)**:
known shared memory rises from61,744,046,992 to98,360,320,912 bytes, with
weight residency51,760,243,200→88,376,517,120 bytes. The raw implementation
is retained and functional, not excluded for quantization incompatibility.
It is not promoted as the universal default for this small gain and large
memory cost. Recovering the source's contiguous decode access without this
duplicate residency remains an SP06 layout issue. This measured difference
does not explain the gap to49 tok/s; prioritize larger remaining costs.

Evidence: `evidence/qwen38-ds4-moe-layout-fixed2048-20261013-r1/analysis.json`.
Same binary `8aa89722dc8092c3b4e75bfe2c1a8aca0845603f117a3d8b3b17656660c52d31`;
plan `18051a23043ce82ca381eb0813837bbf0a0cf844979fb00b6a017261f8aedad1`.
Model exit0, outputs hash-verified; independent closure
`fc56e4db741214f32a5958549ecb55fff7003470772bd0c952b04697b4eb64bb`
confirms owned process/container retirement, empty compute, unchanged model
metadata and free original lease. GPU58°C/fan step5/12, no violations.
The first launch preceded completed staging and exited2 before any controller
or GPU work; the subsequent launch used the verified plan hash. Initial local
review wrongly required residency counters to match; its failure is retained,
and the corrected review verifies exactly the four expected field changes.

## DS4 small n-gram request dispatch imported — October 13, 2026

SP15 remains open. `qwen4exp_ple_pipeline.c::read_rows` now follows the
Linux `qwen4_ngram_read` threshold from the pinned DS4 reference: requests
below 256 rows use the existing asynchronous reader without helper-pool
fanout; requests at or above 256 retain the persistent pool. Both future
and direct lanes use this callback. Checked BF16 reads, sorted unique rows,
inverse gather, cancellation, loans and prefix/GPU overlap are preserved.
The complete fixed2048 comparison below verifies identical generated tokens
and numerical dispatch. The automatic small-request policy is retained; its
median gain remains provisional because the three-trial ranges overlap.

The focused pipeline CPU fixture passes with ASan/UBSan (LSan disabled for
the host ptrace limitation), covering 64/255/256-row dispatch boundaries,
output ordering, future hits, errors and retirement. The first fixture run
failed because its mock submitted 256 jobs to a pool bounded at 64; the mock
now partitions rows over 64 jobs as the actual row reader does. Both logs
are retained in `evidence/qwen38-ds4-small-ngram-20261013-r1/`.
The complete paired GPU comparison uses the same 2048 prompt IDs,
chunk2048, TG256, C1, KV8, all compatible features, one warmup and three trials.
The configured 64-reader pool remains available for prefill; decode-sized
requests now stay on their existing asynchronous I/O worker.

| Trial | Control PP | Selected PP | Control TG | Selected TG |
|---|---:|---:|---:|---:|
| 1 | 1110.123 | 1106.004 | 20.000 | 20.408 |
| 2 | 1110.679 | 1112.990 | 19.739 | 21.282 |
| 3 | 1107.107 | 1108.807 | 19.438 | 19.228 |
| Median tok/s | **1110.123** | **1108.807** | **19.739** | **20.408** |

PP −0.119%, TG +3.391% by medians. One decode trial regresses; this is not
proof of a stable 3.4% gain. All 256 generated IDs and execution profiles match
in every pair. These synthetic timing prompts do not qualify general model
quality. No new numerical kernels or original-weight conversion are involved.
Candidate binary SHA256
`8aa89722dc8092c3b4e75bfe2c1a8aca0845603f117a3d8b3b17656660c52d31`;
frozen plan `d082990ddb751dcb7b0aeb094c79e22a62aae4338f3371e208fb8f79a9a5ceb1`.
Build/model exit0; output hashes and 15 collected files reviewed in
`evidence/qwen38-ds4-small-ngram-20261013-r1/analysis.json`.
Independent closure
`fafc9d2cf089c3f148f6c7967e816b19c200eee6658e232ce3f3198c6066392c`
confirms two empty scans, unchanged model metadata and released original lease.
GPU peak58°C, fan step8/12, zero thermal violations. SP15 remains open: this
small-request import does not explain all residual submission/I/O time or
achieve the 49 tok/s decode target.

## Measurement scope corrected to fixed2K — October 13, 2026

The owner clarified that2048 means the physical prompt length as well as the
chunk. Only fixed2048-token comparisons are now authorized for peak-speed
optimization. Longer-prefill/context performance and curve work are deferred
until the peak target is reached. The8K results below remain historical and
must not be presented as fixed2K gains. Current fixed2K HC comparison reuses
the same complete compiled binaries and identical IDs1..2048, chunk2048,
TG256, one warmup/three trials, all compatible features. No rebuild or repeated
kernel fixture. Frozen plan
`1dfa5ddfa1eb5546cdc6da176f3dfdb51c12f8b4d7ba1c9b28d7344187345d87`;
results under `evidence/qwen38-ds4-hc-fixed2048-20261013-r1/analysis.json`.

| Fixed2048 trial | Control PP | Selected PP | Control TG | Selected TG |
|---|---:|---:|---:|---:|
| 1 | 1008.479 | 1109.110 | 19.385 | 19.768 |
| 2 | 1010.369 | 1107.483 | 19.045 | 19.417 |
| 3 | 1006.481 | 1109.843 | 19.432 | 19.718 |
| Median tok/s | **1008.479** | **1109.110** | **19.385** | **19.718** |

The fixed2K result confirms **PP+9.978%**. TG+1.719% is not attributed to a
changed decode kernel: dispatch is unchanged, trial ranges overlap, and
free-generation routes may differ. The imported HC prefill remains automatic.
Every recorded trial has exactly2048 prompt tokens, chunk2048 and256 outputs;
PP=2048/prefill_s, TG=255/decode_s. Capacity262144 is the unchanged allocation
limit, not the prompt length or a long-context test. Each arm is deterministic;
cross-arm IDs differ from index0, with8/256 matching. Synthetic IDs are timing
evidence, not natural-language quality. No throughput extrapolation to longer
contexts is claimed or scheduled.

Both arms exit0 and collected hashes match. Selected binary is unchanged R2
`1dbb3d4aff6875f4a5407cac5b891f2ad72196f5869387896b1ec9bc72987ab2`;
control `107c5754f74ed54a880a1bcb1ac4fb5c535e0ce706e1dc10b7de08acdffbd7f5`.
Independent closure `366c8ace95ff2d1abf87cff426e7041b9e54ed09c0573ea99fb978ce79d5821e`:
owned process/container retired, original lease free, model metadata unchanged.
GPU maximum59°C, fan step5/12, no violations. SP11's selected implementation
now has the explicitly requested fixed2K gain comparison as well.

## SP11 closed: direct DS4 HC prefill selected — October 13, 2026

The complete selected path retains DS4 short-F16 HC component preparation,
projection and fused stream mixing, and restores faster Spark native prefill.
All existing decode and compatible packed/shared/GDN/QSA/FP8 features remain
active. The same28 native/graph and3 HC numerical cases are reused because
the numerical kernels are unchanged; four host contracts pass ASan/UBSan.

Original Q2 weights, physical8192 input IDs, capacity262144, chunk2048, C1,
TG256, KV8,64 I/O workers/read-ahead, FP8 prefill4096MiB, no MTP; one warmup,
three trials. PP=8192/prefill_s, TG=255/decode_s:

| Trial | Control PP | Selected PP | Control TG | Selected TG |
|---|---:|---:|---:|---:|
| 1 | 1021.864 | 1122.855 | 19.899 | 19.125 |
| 2 | 1022.670 | 1123.858 | 19.672 | 20.009 |
| 3 | 1020.552 | 1124.974 | 19.395 | 20.333 |
| Median tok/s | **1021.864** | **1123.858** | **19.672** | **20.009** |

PP **+9.981%**; TG+1.717% has overlapping ranges and is not an isolated decode
gain. HC becomes the automatic F16 prefill default; no runtime user option.
The explicit build override retains a diagnostic control. Native TF32 remains
unselected. The paired section profile below confirms the actual half kernel
and pack execute385 times, taking410.148 ms versus1176.685 ms for previous
HC up/mix over8K (−65.14%). Those are instrumented R1 section times, not R2
throughput or a new isolated operator benchmark.

The complete source path preserves the C17 reactive owner: scratch is
planned before execution, both kernels enqueue on the caller's stream, with
no model rewriting, new host wait or per-token allocation. Upstream dense
cuBLAS routes remain a concrete import gap; retaining the slower TF32 fallback
as reference is not completion of those routes.

Each arm is deterministic; cross-arm IDs diverge at index0 (6/256 matching),
so free-running expert routes can differ. Synthetic IDs establish timing only.
Natural-language quality and broader context remain SP16/SP18;49 TG is still
unachieved. SP11 closes current-checkpoint HC implementation/8K selection,
not the whole algorithmic or performance roadmap.

Evidence `evidence/qwen38-ds4-native-prefill-20261013-r2/analysis.json`,
frozen plan `1652f2c7409464023f6574af13495eb594406973fd343a836d62f3bd3ade04db`,
selected binary `1dbb3d4aff6875f4a5407cac5b891f2ad72196f5869387896b1ec9bc72987ab2`.
Build/model exit0; numerical evidence source R1. Independent closure
`7ede88de95e8242ecd7a282bd9665829c48c3beffaa1a3312b8c6a58c28844c6`:
owned groups/containers absent, original lease free and model metadata
unchanged. Maximum59°C/fan step8/12, no violations. Only CMake default selection,
provenance comments, host test stub and docs change after the frozen comparison;
its CUDA computation and phase selection are retained.

## DS4 native prefill candidate imported — October 13, 2026

SP11 follow-up imports the pinned DS4 short-F16 component pipeline for HC,
including power-of-two activation scaling, residual plane,64x64/eight-warp
MMA and source stream-order mixing with LIE BF16 boundaries. The common
native bridge also exposes the source `matrix_tc` fallback with separate
TF32 corrections and K256 accumulation limits. This does not implement the
source cuBLAS F16/Q8 routes or change decode dispatch.

C17 workspace planning accounts for the HC temporary half components before
submission; original weights remain read-only. Internal qualification build
selection wires both paths into the existing inference owner. Default build
selection awaits measurement. Three focused HC/workspace tests pass ASan and
UBSan with the candidate planner enabled. GPU checks cover double-dot native
outputs, tail/stride/alignment, graph replay, and HC compact/materialized
output at full2048 rows. Build,28 native numeric cases,3 HC cases and the complete model comparison
all exit0. HC's tested projections/mixes match the control exactly, including
compact output at2048 rows. Four host contracts pass ASan/UBSan.

Complete unprofiled original-Q2,8K/chunk2048/C1/TG256, all compatible features,
KV8,64 I/O workers/read-ahead, FP8 prefill4096MiB and no MTP; one warmup and
three trials per arm:

| Trial | Control PP | Candidate PP | Control TG | Candidate TG |
|---|---:|---:|---:|---:|
| 1 | 1020.578 | 360.826 | 20.118 | 19.581 |
| 2 | 1020.253 | 360.728 | 19.435 | 19.463 |
| 3 | 1019.954 | 360.776 | 19.347 | 19.443 |
| Median tok/s | **1020.253** | **360.776** | **19.435** | **19.463** |

PP regresses64.639%; TG+0.141% is not a demonstrated improvement. The
candidate is not promoted. The two imports must be attributed separately:
native `matrix_tc` is the upstream fallback, while upstream selects cuBLAS
for these full-prefill dense shapes. HC uses the source-selected short-F16
component path. No claim that both cause the regression; a separate paired
section profile diagnoses the unchanged complete binaries. SP11 stays open. Frozen plan `c3c1bcc56b77a30fed8c4e85d4eb3ba3b5066090518e709a228285bbc42423bb`,
local evidence `evidence/qwen38-ds4-native-prefill-20261013-r1/`.
Candidate binary SHA256 `6d69ba1ec4cf438eb5613d2809b4f468a9e201f43ea064b12573e297c6ba84d4`;
independent closure `29a90a9960d8e15fe630b6652d9696e259cf7b60eb399f92f88b55d6cfeffb83`.
GPU max58°C, fan step8/12, no violations. Model text quality remains unqualified.

Separate paired Nsight section profile (same complete binaries/features,
8K/chunk2048/TG16; not throughput) resolves the combined regression:

| Prefill GPU section, total per8K | Control ms | Candidate ms |
|---|---:|---:|
| HC up/mix | 1176.685 | 405.154 |
| HC activation component pack | — | 4.994 |
| Native TF32 fallback | — | 15811.614 |

Both HC kernels execute385 times (384 layer calls plus final head). HC thus
improves separately; it is not rejected with TF32. The fallback accounts for
the regression. Profile plan `464980c86c258b57204b34918549f667a10abc6ffedf2b6511c00db9b445726c`,
independent closure `72c69d737e8c9b9084df1261c07cf041dc8959a08053231627e66b644cdaf511`;
collected report/SQLite hashes match. A follow-up whole-path selection keeps
HC components and restores Spark native prefill, reusing identical-kernel
numeric evidence. Its complete model acceptance is pending; no extra
per-file numerical rerun is needed.


## Direct DS4 native projection import qualified — October 13, 2026

SP10 closes the current native decode projections with pinned DS4 `dot`,
`matvec_rows` and `matvec_f16_split`. The C17 common dense bridge selects the
original-weight F32/F16 kernels for decode M1..8/N>4; existing N1/N4 routes
remain separate. Prefill retains its previous dispatch. BF16 activation loans,
strides and BF16/F32 stores adapt the boundary; source lane traversal, vector
loads and reductions are retained. No allocations, host waits or weight casts.

All 16 independent double-dot, scratch-preservation and graph replay cases
pass; the focused native contract also passes ASan/UBSan. CUDA-event medians
of two 64-call batches on fixed operands are 0.768→0.197 ms for F32 N96/K2560,
1.497→0.288 ms for F32 N512/K2560 and 1.463→0.399 ms for F16 N320/K10240.
These warm-weight timings are not whole-model layer costs.

The complete original-Q2 comparison uses physical8192 IDs, capacity262144,
chunk2048, C1, TG256, KV8, 64 I/O workers/read-ahead, all compatible packed,
shared, GDN/QSA features and FP8 prefill4096 MiB; no MTP. One warmup and
three measured trials per arm, PP=8192/prefill_s and TG=255/decode_s:

| Trial | Control PP | Candidate PP | Control TG | Candidate TG |
|---|---:|---:|---:|---:|
| 1 | 1020.485 | 1020.511 | 18.631 | 19.286 |
| 2 | 1019.123 | 1020.391 | 18.837 | 19.095 |
| 3 | 1020.895 | 1019.675 | 19.037 | 19.311 |
| Median tok/s | **1020.485** | **1020.391** | **18.837** | **19.286** |

PP −0.009%, TG +2.386%. Runtime bins verify `f16_ds4_native` for HC-down
(194 direct/194 captured enqueues) and `f32_ds4_native` for GDN rates (72/72)
and router (96/96). Each arm is deterministic; cross-arm outputs diverge at
index1 with 3/256 IDs matching. Changed reductions and free-running expert
routes prevent an isolated-kernel causal claim. Synthetic input IDs establish
timing, not natural-language quality; that gate and long contexts stay open
under SP16/SP18. This does not achieve the 49 TG goal.

Evidence: `evidence/qwen38-ds4-native-projections-20261013-r1/analysis.json`,
collected raw logs/hashes and independent closure. Plan SHA256
`eab13be2fa22c603dbe73c5a2a56cef7a418229e928de058586a80eae65aaf32`;
candidate binary `107c5754f74ed54a880a1bcb1ac4fb5c535e0ce706e1dc10b7de08acdffbd7f5`.
Build, numeric and model commands exit0. GPU max59°C, fan step8/12,
no violations. Prior Q8 section timings below predate this native import.

## Direct DS4 dense Q8 import qualified — October 13, 2026

SP07/SP08 follow-up imports pinned `matvec_q8` and `matvec_q8_split` from
`matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e`. The original raw-Q8
loads, eight quants per lane, F16 scaling, XOR sum and ordered eight-warp
reduction are preserved. BF16 activation/output loans, input stride and the
immutable guard adapt the source to the shared C17 owner. No new allocation,
synchronization, model conversion or HTTP dependency is introduced.

All 28 independent double-dot/graph/guard cases pass. Fixed-operand times
below are medians of two CUDA-event batches, each 64 calls. They reuse the
same weights/activations and are **not cold full-model layer times**:

| Decode matrix N × K | Spark packed ms/64 calls | DS4 raw ms/64 calls | Automatic selection |
|---|---:|---:|---|
| 320 × 10240 | 0.484 | 0.334 | DS4 |
| 2560 × 6144 | 3.018 | 1.073 | DS4 |
| 10240 × 2560 | 4.901 | 6.079 | Spark |
| 16384 × 2560 | 10.451 | 12.740 | Spark |
| 13952 × 2560 | 8.025 | 11.217 | Spark |
| 248320 × 2560 | 180.682 | 202.777 | Spark |

The source supports M1..8; the measured automatic policy selects M1
N2560/K6144 and N320/K10240. The complete raw source remains available to
numeric tests, including the large matrices where Spark wins. This is a
measured shape decision, not rejection for Q2/Q8 incompatibility. Actual
model counters confirm `q8_ds4_raw` for GDN/QSA output (96 direct and 96
captured enqueues); joined GDN/QSA inputs and vocabulary head use
`q8_packed_k32`. The Q8 split8 shape is numerically qualified but is not
selected by this checkpoint's F16 HC-down weights. Prefill stays Spark.

The single unprofiled comparison uses original Q2 weights, physical input
8192, capacity262144, chunk2048, C1, output256, KV8, 64 I/O workers plus
read-ahead, all compatible packed/shared/GDN/QSA features, FP8 prefill budget
4096 MiB and no MTP. One warmup and three trials per arm:

| Trial | Control PP tok/s | Candidate PP tok/s | Control TG tok/s | Candidate TG tok/s |
|---|---:|---:|---:|---:|
| 1 | 1019.408 | 1019.532 | 18.706 | 18.899 |
| 2 | 1019.983 | 1019.349 | 19.060 | 18.715 |
| 3 | 1018.361 | 1019.639 | 18.844 | 18.679 |
| Median | **1019.408** | **1019.532** | **18.844** | **18.715** |

There is **no demonstrated full-model throughput gain**: PP +0.012%, TG
−0.688%, with overlapping trial ranges. Each arm is deterministic, but
sequences diverge at output index1 (6/256 IDs match). This changes expert
routes; token identity alone is neither numeric acceptance nor rejection.
The synthetic physical IDs 1..8192 establish timing, not text quality.

Because the overall gain was absent, one separate paired Nsight diagnosis
uses the same complete binaries/features/chunk, TG16 and 14 complete
lookup-to-lookup decode intervals. Instrumentation applies; these numbers
are **not another throughput benchmark**:

| Section | Control GPU ms/token | Candidate GPU ms/token |
|---|---:|---:|
| Joined GDN Q8 input | 6.899 | 6.870 |
| Joined QSA Q8 input | 1.954 | 1.955 |
| GDN/QSA Q8 output (changed) | 4.449 | 4.114 |
| Q8 vocabulary head | 2.880 | 2.875 |
| Routed IQ2 gate/up + shared Q8 | 5.342 | 5.309 |
| Routed Q2 down + shared Q8 | 3.385 | 3.368 |
| Native F16 Tensor Core | 3.647 | 3.606 |
| Native F32 Tensor Core | 2.277 | 2.273 |
| HC up/mix | 3.056 | 3.026 |
| HC N4 F16 | 0.312 | 0.297 |

The changed output projection drops 4.449→4.114 ms/token (−7.52%), much less
than its warm fixed-operand ratio. Total kernel union drops 41.559→41.090
ms/token; uncovered wall time rises 11.297→12.420 ms/token. That interval
includes CPU submission, I/O, transfers, waiting and profiler effects; it is
not a measurement of CPU model arithmetic. The trace confirms a kernel gain
but cannot causally assign the increased gap to SSD or reactive scheduling.
Both arms use one host submission thread, 64 I/O workers (65 maximum I/O
threads with coordinator), and the same C17 reactive/graph owner.

Retain DS4 on those measured kernel winners and Spark on the other shapes.
The next priorities within the existing roadmap are joined Q8 GDN/QSA input
cost (SP07/SP08), remaining native/HC work (SP10/SP11), and measurement of
uncovered scheduling/PLE time (SP15). No checklist IDs or parity percentage
changed. Source presence, selected GPU execution and overall speed remain
separate claims.

Validation includes ASan/UBSan host contracts, 130 retained-Spark decode
oracle checks, 11 prefill checks and four new automatic-selection/graph/guard
checks. R1 build exited1 on an obsolete CUDA fixture API signature; R2's new
28-case fixture passed but the old packed fallback fixture failed a stale
row-tile metadata expectation. Both failures are retained. R3 was staged but
never admitted/run; R4 validates the corrected fallback and selected shapes,
reusing the already-qualified arithmetic rather than repeating all 28 cases.

[Model review](../evidence/qwen38-ds4-q8-decode-20261013-r4/analysis.json),
[section profile](../evidence/qwen38-ds4-q8-profile-20261013-r1/analysis.json).
CUDA build, final numeric, original-model and paired-profile commands exit0.
Independent closures confirm owned groups/containers absent, unchanged
original model stat and the lease released. Full-model peak59°C, fan step8/12,
zero recorded policy violations. Quality and long-context acceptance remain
open; no `.157` use, model hash/conversion or future GPU grant.

Current Spark performance work is tracked by the fixed
[SP01–SP18 roadmap](DGX-SPARK.md#fixed-implementation-roadmap), with the
[source/trace diagnosis](DGX-SPARK.md#performance-gap-analysis-and-roadmap--2026-10-12).
SP01–SP08 implementation and their 8K/C1 GPU gates are recorded below.
The earlier separate measurements remain diagnostic; long-context and the
broader automatic policy remain later roadmap items.
The October12 offline audit changes priorities and records owner guidelines;
it does not claim new kernel implementation, GPU results or a conversion
percentage. Earlier source/qualification records below retain their dates.

## Complete DS4 MoE prefill comparison at chunk2048 — October 13, 2026

At the owner's request, the complete imported IQ2 gate/up, Q2 down and
shared-Q8 path was also tested for prefill, with chunk2048 throughout.
Candidate commit `5897c0b1` preserves the experiment. Its token-grid execution
retains DS4 `moe_mv` and rounds decoded weights at the existing BF16 prefill
boundary. Both arms enable every compatible feature: packed experts/dense,
shared/GDN/QSA in both phases, KV8, FP8 prefill budget4096 MiB and64 I/O
workers plus read-ahead. C1, actual prompt8192, output256, capacity262144,
one warmup and three trials; MTP is off. No smaller-chunk performance arms.

The full-chunk fixture checks all14,417,920 gate/up and57,671,680 down outputs
against Spark, plus sampled independent double-dot oracles and planner-fault
write suppression. All pass. Eighteen gate/up outputs require propagation
of the FP32 dot error bound through the BF16/SiLU boundary: the R1 fixture
initially rejected one with a fixed relative-output limit, although a
sub-micro-unit accumulation difference crossed a BF16 midpoint. R2 applies
`gamma(K)*sumabs` to the dot before the BF16/clipped epilogue; no CUDA
algorithm changed between R1 and R2. The failure and diagnosis are preserved.

With shared Q8 included, fixed-route GPU time per two full chunks is
40.936→285.138 ms for gate/up and7.755→256.307 ms for down. The complete
original-model comparison confirms the slowdown:

| Trial | Spark prefill tok/s | DS4 prefill tok/s | Control decode tok/s | Candidate decode tok/s |
|---|---:|---:|---:|---:|
| 1 | 1021.139 | 166.246 | 18.592 | 18.536 |
| 2 | 1020.772 | 166.052 | 18.928 | 18.748 |
| 3 | 1020.458 | 165.716 | 18.710 | 18.642 |
| Median | **1020.772** | **166.052** | **18.710** | **18.642** |

Prefill falls **83.73%**, or takes **6.15×** as long. The source loop applies
the matrix-vector traversal independently to every token, whereas Spark's
grouped prefill reuses decoded fragments across tokens assigned to an expert.
The tiny decode difference is not an isolated decode effect: prefill changes
the generated sequence and subsequent expert routes. Both arms are internally
deterministic; cross-arm first difference is token0, with9/256 IDs equal and
identical execution-profile counts. Input IDs1..8192 remain synthetic timing
data, not a natural-language quality corpus.

**Selection: keep DS4 for single-row decode and Spark for prefill.** The
production kernel/dispatch/test files are restored byte-for-byte to qualified
commit `e129f8fc`, which retains the40% decode gain. The prefill experiment
remains in Git and frozen local evidence; no new runtime switch is introduced.
`AGENTS.md` now records the owner's chunk2048/full-feature performance rule.
SP03/SP04/SP06 retain their existing identifiers and completion state.

The [review and raw results](../evidence/qwen38-ds4-moe-prefill2048-20261013-r2/analysis.json)
verify19 artifacts, all three command exits0 and independent two-scan closure.
Maximum observed GPU temperature is78°C and fan step12/12, with monitoring
active and no recorded thermal-policy violation. Model metadata is unchanged;
the original lease is free and no job or future GPU grant remains.

## Direct DS4 routed-expert decode import — October 13, 2026

The next costly path now imports `ds4_qwen4_cuda.cuh::moe_mv/value4` from
the same pinned MIT source. `ds4_spark_moe_decode.cuh` preserves its four
output warps per CTA, four consecutive routed values per lane, shared IQ2
code/sign tables, K stride128 and XOR reduction. The shared Q8 expert uses
the source scalar traversal in the same launch. The address adapter reads
either original GGUF blocks or the existing lossless SP02 tiles. Q2 down
retains physical K768 but consumes logical K640. BF16 loans and the existing
SwiGLU/clipping boundaries stay explicit; whole-DS4 F32 state is not claimed.

`expert_enqueue_impl` and `gate_up_enqueue_impl` select the imported kernel
automatically for single-row decode, including grouped/packed/shared paths.
The C17 model owner and CUDA graphs reach those callers without an additional
runtime switch. Prefill and multirow execution retain the Spark kernels.
This extends SP06 and the shared path of SP09; fixed roadmap IDs are unchanged.

The CUDA build and both numerical fixtures pass on dedicated `.158`.
Six new source-codec/double-dot cases cover original versus packed outputs,
all IQ2 codes/signs, Q2 padding, unaligned activations/weights, shared Q8,
planner-fault write suppression and signed invalid IDs. Raw and packed
outputs agree exactly. Existing expert prefill/decode and24 shared-Q8 phase
checks also pass. Four host packing/routing/status contracts pass ASan/UBSan
with only LeakSanitizer disabled for the environment's ptrace limitation.
R1 retained its build exit1 for an unused static oracle helper; marking that
header helper inline fixes R2 without changing the CUDA algorithms.

Fixed activations and selected experts, 64 calls per timing sample:

| Decode operator | Prior Spark ms, two samples | Imported DS4 ms, two samples |
|---|---:|---:|
| Q2 down, routed | 5.761728 / 5.762752 | 2.490016 / 2.496288 |
| Q2 down, shared Q8 included | 5.639968 / 5.637920 | 2.751168 / 2.751136 |
| IQ2 gate/up, routed | 23.403105 / 23.783297 | 3.932864 / 4.018688 |
| IQ2 gate/up, shared Q8 included | 22.698784 / 22.950369 | 4.242112 / 4.231872 |

The shared-inclusive operator speedups are **2.05× down** and **5.39× gate/up**.
These isolate the kernel effect; they are not model token rates. The matched
original-Q2 8K/C1/TG256 comparison against the retained N4/HC import, with
chunk2048, KV8, one warmup, three trials and every compatible feature enabled,
has the following results. MTP is off; context capacity is262144.

| Trial | Control PP tok/s | Imported PP tok/s | Control TG tok/s | Imported TG tok/s |
|---|---:|---:|---:|---:|
| 1 | 1019.784 | 1021.441 | 13.256 | 19.418 |
| 2 | 1019.071 | 1019.400 | 13.466 | 18.693 |
| 3 | 1019.305 | 1020.556 | 13.351 | 18.563 |
| Median | **1019.305** | **1020.556** | **13.351** | **18.693** |

Median decode improves **40.01%**, with prefill **+0.12%**. The imported
single-row decode remains selected automatically. Each arm is internally
deterministic; across arms the first differing token is index1 and10/256 IDs
match. All execution-profile counts match. These synthetic physical
IDs1..8192 establish timing, not natural-language quality; changed subsequent
MoE routes are included in the end-to-end result. Model quality and the
remaining shared-expert phase policy are still open.

The [collected review](../evidence/qwen38-ds4-moe-decode-20261013-r2/analysis.json)
checks canonical timings, hashes and19 artifacts. Build, numeric and model
commands exit0; independent closure verifies all three owned groups/containers
absent, empty GPU compute, unchanged model stat and original lease free.

## Direct DS4 native decode import — October 13, 2026

Imported the MIT source at `matrixfede/ds4@spark-top5-experts@31a4f814` into
persistent `third_party/ds4-spark-top5`, including the unchanged header, full
license and SHA256 inventory. The C17 owner now selects its adapted
`matvec_f16_split` for M1/N4/K10240 decode and `hc_mix` for M1 F16/Q8 HC
up/mix. Both use the original weight bytes. Prefill retains the Spark path.
The adaptations preserve the source vector loads, CTA geometry and reduction
structure, while reading LIE's BF16 loans. HC also preserves LIE's activation,
sigmoid, product and output precision boundaries. This is not a claim of
whole-DS4 F32-state parity. The untested HC N128 tile experiment was withdrawn.

The previous faster N4 split8 result is reopened for acceptance: changed
greedy IDs alone are not a reason to reject a numerically valid reduction.
`AGENTS.md` now records that rule and the direct MIT-source preference. The
fixed SP10/SP11 tasks remain open; no roadmap identifiers or counts changed.

The combined `.158` candidate compiles. Its 15 native numeric cases pass,
including exact agreement between N4's BF16 adapter and the upstream F32
activation instantiation on expanded BF16 values. Eighteen unchanged HC
Tensor Core cases and six DS4 F16/Q8 cases pass, including unaligned loans,
subnormals, exceptional values and the optional intermediate. The focused
host dispatch contract passes ASan/UBSan with LeakSanitizer disabled because
of the editing environment's ptrace limitation.

On fixed synthetic operands, per512-call N4 time is 4.183 ms for the selected
exact-order route and 1.050 ms for the imported vector/split8 route. Per256-call
HC up/mix is 13.780→1.580 ms for original F16 and 16.570→1.843 ms for original
Q8. These are GPU event timings, not full-model token rates.

The matched original-Q2 model comparison has one warmup and three measured
trials per arm, 8,192 prompt IDs, C1, TG256, KV8, chunk2048, capacity262144,
64 I/O workers plus PLE read-ahead, grouped/packed expert and dense decode,
shared/GDN/QSA fusion in both phases, and the existing 4096 MiB FP8 prefill
budget. MTP is disabled. Results:

| Trial | Control PP tok/s | Imported PP tok/s | Control TG tok/s | Imported TG tok/s |
|---|---:|---:|---:|---:|
| 1 | 1020.376 | 1022.106 | 12.479 | 13.350 |
| 2 | 1021.094 | 1020.935 | 12.570 | 13.312 |
| 3 | 1022.117 | 1019.535 | 12.574 | 13.425 |
| Median | **1021.094** | **1020.935** | **12.570** | **13.350** |

Median TG improves **6.20%**, with PP **−0.016%**. Both imported paths remain
selected in this feature branch; the former exact N4 route remains available
for its alignment fallback and numerical comparison. Each arm is internally
deterministic. Across arms, all three trials first diverge at zero-based token
index2 and share9/256 IDs. That is a recorded diagnostic, not an automatic
rejection. The fixed-operand timings above isolate the operator gains; this
free-running model comparison also includes changed MoE routes. Its retained
input is synthetic physical IDs1..8192, not a natural-language quality corpus.
Kernel numerical qualification passes; broader model quality remains open.

The [collected review](../evidence/qwen38-ds4-native-decode-20261013-r2/analysis.json)
verifies canonical PP/TG calculations, model/binary identities and20 collected
artifacts. Build, numeric and model commands all exit0. A separate two-scan
closure confirms three owned process/container groups absent, empty GPU
compute, unchanged GGUF metadata and original lease free. R1 exited125 before
admission because two baseline comments differed from committed HEAD; R2
verified the accepted capsule hashes. No `.157` use, model conversion/hash,
foreign termination or future grant. The temporary upstream clone was removed
only after verifying the persistent snapshot.

## DS4 shared-kernel comparison: Q2 decode gap — October 13, 2026

Read-only reference `matrixfede/ds4` branch `spark-top5-experts` at
`31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e` confirms that the Q2
reference already reports **22.6 tok/s** without MTP, using 128
teacher-forced decode tokens. Its **49 tok/s** result is for healed top-5 Q4
with MTP, `--hc-q8` and `--head-gptq`. LIE's pre-N4 **11.685 tok/s** uses
256 free-running Q2 tokens at 8K/C1. These are different workloads, so the
ratio is a direction and not a matched speedup claim. Dense Q8 and native
F16/F32 paths are material to both Q2 and Q4; optimizing Q2/Q4 expert
quantization alone cannot close the whole gap.

Adapted the reference's eight-consecutive-Q8-values-per-lane matvec to the
LIE lossless packed Q8 layout for a numeric/shape comparison. All 130 decode
oracles and 11 prefill checks pass, but the selected packed K32 path is faster
on all tested decode shapes: at N2560/K6144, 5.52 versus 5.74–6.39 ms per
128 calls; at N10240/K2560, 9.26–9.56 versus 11.71–11.75 ms; at the
N248320/K2560 head, 90.79–93.42 versus 148.74–151.33 ms per 32 calls.
The lane-eight candidate is therefore rejected for decode; prefill selection
is unaffected. The first fixture run exited 1 because its packed-M17
rows-per-CTA expectation was stale; the corrected numerical and shape windows
exited 0. Both outcomes are retained in local evidence.

The reference's eight-warp F16 HC down shape N320/K10240 passed the numerical
fixture and beat an isolated native path without borrowed scratch. The real
model already lends split-K scratch (`split_k=32`), so that isolated comparison
overstated its benefit. With every compatible feature active, replacing only
the HC decode kernel produced median prefill **1020.757→1020.305 tok/s** and
decode **11.685→11.681 tok/s**; generated IDs diverged at position 1 in each
of three paired trials. This candidate is rejected and the normal HC
selection remains as before. The N4/K10240 padded Tensor Core candidate was
also slower than scalar native in M1 and M2048 fixtures and is rejected in
both phases. Rejected experimental kernels and hooks were removed from the
source after the evidence was collected. SP09 shared-expert phase policy,
SP10's remaining native shapes and SP11 HC layout/fusion remain open.
[Raw comparison and independent closures](../evidence/qwen38-ds4-hc-split8-model-20261013-r1/analysis.json).

An updated all-feature Nsight diagnostic of the accepted 11.685 tok/s binary
attributes 14 complete 8K/C1 decode intervals, averaging 87.381 ms under
the profiler. Per interval, routed IQ2 gate/up uses 24.512 GPU ms, routed Q2
down 6.799 ms, dense Q8 16.257 ms, native F16 scalar 8.547 ms, HC upmix
5.952 ms and native F16 Tensor Core 3.671 ms. The uncovered
lookup-to-lookup interval is 12.280 ms and includes launch, CPU/I/O, transfer
and profiler gaps; it is not a CPU-only measurement. The Q8 portion includes
GDN joint N16384 at 6.877 ms, QSA joint N13952 at 1.967 ms and the N248320
vocabulary head at 2.872 ms. Routed low-bit experts account for 31.311 ms
of an 87.381 ms interval; shared Q8 and uncompressed work also merit priority.
[Profile and exact kernel groups](../evidence/qwen38-current-q2-decode-profile-20261013-r1/analysis.json).

The dominant native F16 scalar bin is 96 N4/K10240 calls per token. Adapting
DS4's per-output CTA scheduling with eight warps per output made the isolated
512-call test 25.18→2.10 ms, but on the full model changed token IDs from
position 47 in every trial, despite median decode 11.448→12.745 tok/s. At that
checkpoint the arithmetic-order variant was retained only in the CUDA numeric
fixture; the direct import above supersedes that restriction. An
exact-order four-CTA adaptation preserves each lane's original K traversal
and reduction. It passes a byte-for-byte scalar output comparison and reduces
the 512-call time 26.16→5.24 ms. The C17 phase dispatcher selects it only for
M1/N4/K10240 F16 with F32 output in decode; prefill retains the prior path.
The focused host contract passes normally and under ASan/UBSan.

In a fresh matched original-Q2 8K/C1/KV8/TG256 comparison with every
compatible feature active, one warmup and three trials per arm, the exact
variant changes median prefill **1021.450→1019.546 tok/s (−0.19%)** and
decode **11.482→12.428 tok/s (+8.24%)**. All three paired 256-token sequences
and all resolved execution-profile counters match exactly. No prefill kernel
was changed. This closes the N4 decode shape, not whole-SP10 or long-context
quality. [Matched values, binary identities and independent closure](../evidence/qwen38-ds4-n4-rowcta-model-20261013-r1/analysis.json).

## SP12 in progress: original Q8 to FP8 prefill staging — October 13, 2026

The unchanged TensorFold W8A8 prefill body already runs on original Q8
weights through a derived E4M3 sidecar. A new CUDA fixture reconstructs
every one of 32,768 staged FP8 fragment bytes from independently decoded
original Q8 blocks, including 16,128 padded bytes, and checks all 512 BF16
group scales. The next `.158` CUDA fixture also passes 2,176 activation
fragment bytes, 17 row scales, a zero row and an odd input stride. This closes
the staged weight/activation mapping question for the tested shapes. The
subsequent `.158` fixture runs the unchanged TensorFold W8A8 operator on
original-Q8-derived weights and quantized BF16 inputs: all 2,210 output cells
pass for F32 and BF16, with maximum F32 absolute difference 0.000320435 and
BF16 at 0 ULP from the independently rounded oracle. The maximum difference
from uncompressed Q8 arithmetic is 216.693 for this deliberately high-range
synthetic case; FP8 is lossy and this operator check is not model-quality
acceptance. The run and its exact source/binary hashes are in
`evidence/qwen38-sp12-operator-20261014-r6/window/`. Full-model text quality,
cold-stage/cache coverage and fallback acceptance remain open. The
[bounded review](../evidence/qwen38-sp10-sp12-numeric-20261013-r1/analysis.json)
records the actual fixture and model exits plus independent closure.

## SP12 partial: original Q8 to FP8 prefill acceptance — October 14, 2026

The strict operator fixture on `.158` checks 2,210 F32 and BF16 output cells
against an independent original-Q8→E4M3/activation-rounding oracle. Maximum
F32 absolute difference is 0.000320435; BF16 matches the oracle's rounded
bits exactly. Its synthetic input intentionally spans large values, so the
216.693 maximum difference from uncompressed Q8 arithmetic is a visible
quantization effect, not an operator error. The preserved first run and strict
repeat are under `evidence/qwen38-sp12-operator-20261014-r5/` and `-r6/`.

The same CUDA bench binary then ran four paired original-model text prompts,
each with exactly 2048 physical IDs, chunk2048, KV8 and 512 output IDs, with
all other model features held constant. The sole difference is native Q8
prefill versus a 4096 MiB FP8 sidecar budget. Every first output ID agrees;
subsequent first differences are at indices 104, 71, 66 and 19 (the last
after EOS). The text remains coherent in both arms, while two responses
truncate and the memo-editing task is incomplete in both. This is bounded
quality evidence; broad task acceptance remains SP16. The FP8 arm stages 228
projection views cold, occupies 2,826,362,880 bytes, has zero budget denials
or stage failures, and selects all 228 eligible prefill calls. Fourteen
guarded calls and the one head with insufficient scratch retain Q8, preserving
their existing status/loan contracts. A prior warm same-model trial reports
228 cache hits and no new stages. Decode uses Q8 independently. The exact
responses, dispatch records, source/binary hashes and two-scan released-lease
check are under `evidence/qwen38-sp12-quality-20261014-r7/`.
The October 14 audit leaves SP12 open: these operator and bounded-text checks
do not isolate the cause of later generated-token divergence or establish
broad task quality. The guarded-call and scratch-limited fallback policy still
needs explicit acceptance before promoting FP8 as a production default.

## SP13 closed: decode graph PLE reuse and KV growth — October 14, 2026

Four original-model 2048-token/512-output C1 text runs each record two
prefix and two suffix captures, 509 replays per half, and no PLE pointer or
window invalidations. The selected parity-keyed path therefore reuses the
same captured pinned PLE source through rotating read-ahead buffers; the
existing pointer-change check still retires a suffix before any stale host
loan could be replayed. A focused functional run with 8128 physical prompt
IDs, chunk2048, KV8 and 128 output IDs crosses the 8192-position physical
cache growth step. It records four prefix and four suffix captures, 123
replays per half, no graph disable/invalidation and no CUDA fault. Those
additional two captures per half correspond to retiring the old KV-address
graphs and capturing the new capacity/parity pair. This verifies the C1
boundary and loan lifetime without claiming a throughput gain. The fixed
source/binary/prompt hashes, raw profile and two-scan lease closure are in
`evidence/qwen38-sp13-growth-20261014-r8/`. Longer-context/cohort behavior
remains SP18.

## SP14 closed: KV8 and QSA attention binding — October 14, 2026

The selected `attn_prep`, QSA score/selection, KV math and attention guard
CUDA sources are byte-identical to `feature/dgx-spark@89eb38d9`. The C17
Qwen4Exp binding preserves the source sparse budget2048, ratio4, position,
physical capacity, context bucket, KV bit width, status and stage loans.
On `.158`, the independent source CUDA selector fixture passes 10 small and
three 256K sparse-index/geometry cases against its reference, including
chunked rows, graph replay, fault statuses and immutable inputs. A same-binary
original-Q2 model pair uses the same 2048 physical IDs, chunk2048, 256K
admission, 128 outputs and all other selected features with BF16 KV or KV8.
Both runs finish with two captures and 125 replays per graph half and zero
PLE/window invalidations. Their first 33 generated IDs agree; later IDs
diverge as quantized KV can alter a free-running continuation. This is
functional binding evidence, not a claim of bitwise BF16/KV8 equality or
long-context quality. The SP13 run separately crosses the physical 8192
cache boundary. SP14 source, binary hashes, raw fixture/model outputs and
two-scan lease closure are in `evidence/qwen38-sp14-kv-attn-20261014-r9/`.

## SP16 partial: combined C1 qualification — October 14, 2026

The existing same-binary SP09 comparison is the full fixed2048/chunk2048,
KV8, C1, TG256, all-compatible-feature performance gate: one warmup and
three measured trials for each equally corrected shared-fusion policy.
Separate prefill plus fused decode reaches median 1209.762 prefill and
26.046 decode tokens/s; fusion in both phases reaches 1135.316 and 26.099.
The +6.56% prefill improvement is selected, while the decode difference is
flat within the observed trial ranges. The first generated ID difference is
at index27 for the performance prompt, so the comparison does not claim
bitwise output identity. GPU-event attribution at the corrected checkpoint
accounts for approximately 37.8 of 38.9 ms/decode token; the remaining
1.1 ms is outside GPU events. The selected rate is 46.5% of the owner's
2600 PP target and 49.1% of its 53 TG target; the latter target was stated
with MTP, which this run does not use. The retained Spark reference is a
different checkpoint/weight encoding and is not a causal same-model baseline.

Four paired 2048-token/512-output text cases compare the two shared-fusion
policies under the same CUDA binary. Both produce coherent text, but both
truncate two cases, miss one reasoning objective, and copy the requested
quote without completing its rewrite. The additional native-Q8/FP8 paired
cases preserve the first generated ID and show no bounded FP8 text regression.
This records the C1 comparison and its failure accounting. SP16 remains open
for integrated quality and common-client acceptance; cohort correctness is SP18. Raw trials and decoded text are in
`evidence/qwen38-sp09-phase-20261014-r2/`,
`evidence/qwen38-sp09-quality-20261014-r3/` and
`evidence/qwen38-sp12-quality-20261014-r7/`.

## SP10 in progress: narrow native F32/F16 projections — October 13, 2026

The original N1/K2560 F32 decode projection uses one active warp of a
four-warp CUDA block. A shape-limited CUDA candidate now stripes the original
F32/F16 dot product over four warps, keeps F32 accumulation and the caller's
BF16/F32 output boundary, and leaves prefill and other native shapes on their
existing paths. Its 11-case numerical fixture passes independent source-FMA
oracles and matches the prior narrow output within the stated tolerance.
On the dedicated `.158`, paired CUDA events over 512 identical F32/N1/K2560
launches measured 7.340/7.339 ms for the old kernel and 2.099/2.098 ms for
the candidate, about **3.50×** isolated speedup. The candidate is selected
only for M1/N1/K≥1024 in current source. A second source/binary with the
candidate selected, otherwise matching the retained SP08 joint control,
runs the original model with the same physical 8K prompt, C1/chunk2048,
capacity256K/KV8/TG256 and one warmup plus three trials. Median PP is
**1020.709→1020.757 tok/s (+0.005%)**; median TG is
**11.441→11.685 tok/s (+2.13%)**. All 256 generated IDs agree in all three
trials, and resolved dispatch and graph counts agree. The additional 13-case
fixture covers F16/F32 and extreme F32 values. This qualifies the one-row
path; the N4 F16 decode route is now qualified above. Remaining HC/native
shapes and whole-SP10 selection still need their independent phase comparison.
[Operator and model review](../evidence/qwen38-sp10-sp12-numeric-20261013-r1/analysis.json).

## SP08 closed: packed joint GDN/QSA decode — October 13, 2026

The existing adjacent raw Q8 projection bundles now have a separate,
admission-budgeted packed decode view when GDN or QSA decode fusion is selected.
The C17 weight owner packs each complete Q8 prefix on its ordered CUDA queue:
N16384 qkv/z plus original F32 rates for the actual mixed GDN, or N13952 for
the five-Q8 QSA projection. Original child spans and native prefill are kept.
The two joined C compositions select the bundle's packed K32 view only in
decode. The direct bench derives its default joint mask from selected decode
fusion and packed dense admission; `--packed-joint-decode off` keeps the raw
diagnostic path. The additional bytes are reported separately.

Focused host contracts and ASan/UBSan cover prefix geometry, view propagation,
budgeted allocation and retryable retirement. A fresh `.158` window built the
candidate and passed the joined Q8 GPU numeric fixture: N16384 and N13952
produce **identical BF16 output at every column** against raw K32, with 14
independent boundary oracles. The existing typed GDN fixture passes all eight
mixed/homogeneous phase cases. The [numeric window and independent closure](../evidence/qwen38-sp08-joint-packed-20261013-r1/remote/qwen38-sp08-joint-packed-20261013-r1/postflight.json)
record three successful commands, absent owned processes/containers, unchanged
model metadata and a released `.158` lease.

A second frozen same-binary original-model window compares raw joined decode
with packed joined decode at C1/8K physical IDs, chunk2048, capacity256K,
KV8 and TG256, with all other compatible features unchanged. One warmup and
three trials per arm keep **all 256 generated IDs identical** in every trial.
Actual N16384 GDN and N13952 QSA decode bins change from `q8_mma_k32` to
`q8_packed_k32`; their direct/captured counts are respectively 72/72 and
24/24 per trial. Prefill FP8 dispatch, F32 rate types, MoE and graph counts
are identical. Median PP is **1021.035→1020.709 tok/s (−0.03%)**; median
TG is **10.309→11.441 tok/s (+10.98%)**. The exact added sidecar is
2,059,714,560 bytes (1.92 GiB). This is the accepted 8K/C1 decode selection;
64K/128K and cross-engine quality remain later roadmap gates. The
[phase review](../evidence/qwen38-sp08-sp10-phase-20261013-r1/analysis.json)
and [independent closure](../evidence/qwen38-sp08-sp10-phase-20261013-r1/remote/postflight.json)
verify four exit-0 commands, absent owned groups/containers in two scans,
unchanged model metadata and a released `.158` lease.

## SP07 closed: lossless packed dense Q8 decode — October 13, 2026

The C17 Qwen4Exp weight owner now admits and prepares aligned Q8 code/F16
scale planes before graph capture, retaining original GGUF bytes for prefill
and joined-projection fallback. Its GPU pack preserves each native K32 scale;
the four-stage TensorFold/DGX-derived K32 decoder consumes the planes with
aligned vector loads and existing split/reduce semantics. Prefill selection
is unchanged. The complete CUDA fixture passes 21 packed cases, source-byte
inversion and 130 decode oracles. On `.158`, isolated K32 packed beats both
K32 raw and the adapted K64 candidate on six model shapes, including the
exact N248320 vocabulary head (2.865 versus 5.986/5.613 ms).

The same binary ran raw/packed with all compatible features, C1/8K physical
IDs, chunk2048, capacity256K, KV8 and TG256: one warmup and three trials per
arm. All 256 generated IDs agree across all trials. Median decode rises
**9.299→10.259 tok/s (+10.33%)** while prefill is **1021.042→1020.298
tok/s (−0.07%)**. The selected decode sidecar adds 3.56 GiB and becomes the
direct benchmark's default; the raw switch remains diagnostic. Fused GDN/QSA
projections still use raw Q8 and are tracked by SP08. Actual 64K/128K and
whole-engine acceptance remain later gates. The
[SP07 result](DGX-SPARK.md#sp07-completed-packed-dense-q8-decode--october-13-2026),
[integrated review](../evidence/qwen38-sp07-integrated-20261013-r1/analysis.json)
and three independent postflight receipts preserve the evidence. All GPU
windows ended with owned groups/containers absent, model metadata unchanged
and the original `.158` lease released; `.157` was not used.

## SP01–SP06 corrections verified — October 13, 2026

The existing [roadmap items](DGX-SPARK.md#sp01sp06-correction-review--october-13-2026)
now include packed-only expert residency, vector Q2 prefill fragments, actual
packed-kernel capacities, useful-K640 decode and IQ2 lookup reuse. Registered
GDN/QSA Q8 bundles now use the existing opt-in FP8 cache, preserving F32 rates
and native Q8 decode. No roadmap identifier is added or closed by renumbering.

Seven focused ASan/UBSan host tests and the complete CUDA expert fixture pass,
including packed-only storage, direct/grouped oracles and24 shared-Q8 checks.
R1 retains its C initializer build failure and verified closure; R2 corrects
it and all five build/numeric/resource/model commands exit0. On `.158`, the
SHA-verified retained SP06 control and corrected executable use identical
8K/C1/chunk2048/KV8/capacity256K/TG256 settings with every compatible feature,
one warmup and three measured trials. Median PP **887.753→1018.771 tok/s
(+14.76%)**, TG **9.107→9.319 (+2.33%)**; TTFT **9.228→8.041s**. Outputs
are repeatable within each arm but differ from the first token across arms
because prefill FP8 coverage expands. These are end-to-end rates; quality
acceptance and isolated decode attribution remain separate.

GDN/QSA FP8 now dispatches144+48 additional prefill calls; cache hits rise
144→336 with zero budget denials/failures. Native F32 rates and decode dense
paths remain selected as before. Packed-only residency eliminates34.10 GiB
of duplicate raw expert storage. With the added FP8 storage, the observed
CUDA process peak is **76.70→44.43 GiB**. Graph halves retain2 captures and
253 replays, zero invalidations. Max GPU59°C, fan step8/12. The
[review](../evidence/qwen38-sp01-sp06-corrections-20261013-r2/analysis.json)
verifies28 collected artifacts and timing/counter assertions. Independent
postflight finds all five owned containers/groups absent, unchanged model
metadata, empty compute clients and the original lease released. SP07–SP18
remain the existing concrete work; these corrections do not close the
approximately2600 PP/53 TG objective or the FP8 quality/long-context gates.

## SP06 closed: packed expert decode and combined SP01–SP06 gate — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) now marks SP06
complete. The source N32/four-warp/two-register-stage decode consumes the
lossless SP02 IQ2 gate/up and Q2 down tiles with original group arithmetic.
The C17 owner independently selects packed prefill and packed gate/up/down
decode. The complete CUDA fixture passes direct and grouped parity; a
fixed-route Nsight trace pairs identical launches and shows grouped Q2 down
median **1.348→0.616 ms** and IQ2 gate/up **51.125→47.040 ms**.

On dedicated `.158`, the requested combined SP01–SP06 test uses one binary,
all compatible features, C1/8K physical IDs, capacity256K, chunk2048, KV8,
TG256, one warmup and three trials. The only arm difference is packed decode
`off` versus `both`. All three paired output sequences agree exactly. Median
PP is **887.701→888.194 tok/s** (+0.06%) and TG is **8.114→9.120 tok/s**
(+12.40%). Both packed prefill paths select 192 times per trial; candidate
packed IQ2 and Q2 decode each record 96 direct and 96 capture enqueues,
versus zero in control. Build, CUDA fixture, both model arms and fixed-route
profile exit 0. Independent two-scan closure confirms no owned work, no GPU
clients, unchanged original model metadata and released lease. The
[SP06 record](DGX-SPARK.md#sp06-completed-packed-iq2q2-expert-decode--october-13-2026)
links the [integrated analysis](../evidence/qwen38-sp01-sp06-integrated-20261013-r1/analysis.json).
This is an 8K/C1 result; SP12/16/17 still own quality, long-context and
automatic production policy.

The +0.06% PP comparison isolates **SP06 on top of the already enabled
SP01–SP05 path**; it is not the cumulative gain. Historical 8K/C1 medians
before SP01 were 505.804 PP / 8.865 TG tok/s at the
[wider128 checkpoint](../evidence/qwen38-antirez-dgxspark/qwen38-wide-prefill-perf8k-20261012-r1/comparison.json),
then 653.511 / 7.773 with native Q8 or 688.616 / 7.687 with FP8 prefill in
the [r3 campaign](../evidence/q2-q8-fp8-prefill-perf-20261012-r3/analysis.json).
The current 888.194 PP / 9.120 TG is respectively +75.60% PP from wider128,
+35.91% from r3 native Q8, or +28.98% from r3 FP8 prefill. These are
historical progress comparisons, not controlled SP01–SP06 effect estimates:
KV format, fusion/dispatch policy, I/O settings and potentially prompt IDs
changed. SP01 itself added diagnostics, not a numerical speed path.

## SP05 closed: Spark expert launch policy — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) now marks SP05
complete. Source expert-order route items remain unchanged. The C/CUDA launch
policy sizes separate activation and packed-IQ2/Q2 weight rings from their
actual bytes and reserves enough dynamic shared memory for the fused Q8
branch. This corrects the packed-plus-shared underallocation found by the
all-feature baseline. The deeper 4/3-stage wide candidate lost 1.18% prefill
in a matched 8K run, so the final wide model path retains 3/2. An explicit
16-route packed tile uses 4/3; numerical fixtures cover both route tiles.

On dedicated `.158`, one warmup and three all-compatible-feature trials per
arm use C1, 8K physical IDs, capacity256K, chunk2048, KV8 and TG32. Packed
gate/up and down, grouped decode, shared/GDN/QSA fusion in both phases, FP8
prefill, PLE read-ahead and io64 are enabled together. All 32 output IDs and
dispatch counts agree. The SP04 control includes only the same shared-buffer
fix. Median PP is **887.49 → 886.69 tok/s** (−0.09%); median TG is
**8.055 → 8.045 tok/s** (−0.12%). This closes the launch-policy and safety
item without claiming a throughput gain or a long-context test. The
[SP05 record](DGX-SPARK.md#sp05-completed-source-expert-launch-policy--october-13-2026)
links the [analysis](../evidence/qwen38-sp05-expert-launch-20261013-r5/analysis.json)
and five independently closed windows. SP06 completion is recorded above.

## SP04 closed: packed Q2_K down prefill — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) now marks SP04
complete. The C17 weight owner stages a lossless down-only tile; CUDA grouped
prefill reads group16 codes, F16 scale/minimum and retains the original BF16
weight boundary. Logical K640 uses ten K64 iterations while physical K768
and its padding remain in the source. Decode continues on original Q2_K.
An original layer-0/expert-0 GGUF slice and varied synthetic operands pass
bitwise raw/packed BF16 comparison and an independent numerical oracle.

On `.158`, the same 8K/C1 binary submits the packed path 192 times and
produces the same eight output IDs. One unprofiled raw/packed pair measures
654.49 → 671.76 prefill tok/s (+2.64%). Matched CUDA traces reduce the
192 down launches from 1,792.80 to 1,309.17 GPU ms (−26.98%), with profiled
prefill 653.14 → 680.55 tok/s. The down-only sidecar costs 15.85 GB across
48 layers; SP16/17 still own broad default-policy acceptance, so the selector
remains opt-in. The first CUDA fixture crashed from a host temporary-array
bound error; a later real-slice test failed because its GGUF header offset
was omitted. Both exits are preserved, and the corrected final build and all
three CUDA fixtures pass. [SP04 evidence](../evidence/qwen38-sp04-packed-down-20261013-r5/analysis.json)
includes 13 verified output hashes and the two-scan independent closure.
SP05 closes the subsequent launch policy and shared-buffer issue above.

## SP03 closed: packed IQ2 gate/up prefill — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) now marks SP03
complete. The C17 weight owner stages only the lossless IQ2 gate/up tile pair;
the CUDA prefill kernel loads its aligned code/sign/scale groups into register
MMA fragments and retains fused SwiGLU/scatter. Decode keeps original IQ2.
On `.158`, fixed-route outputs agree bit-for-bit and gate/up falls from 1.684
to 0.973 ms/call. The actual 8K model dispatches this path 192 times, matches
eight raw-control output IDs, and matched CUDA traces show 6,375.82 to
3,532.10 ms of gate/up GPU work (−44.6%). Profiled PP rises from 652.17 to
838.93 tok/s. One earlier unprofiled packed result is only 426.55 tok/s
versus the raw 654.45 tok/s; its cause remains unproven. The 20.76 GB
sidecar and that outlier keep automatic-default acceptance in SP16/17 open.
The [SP03 result](DGX-SPARK.md#sp03-completed-packed-iq2-gateup-prefill--october-13-2026)
links the failed initial CMake attempt, successful CUDA/CPU checks, traces and
independent .158 closure. SP04 Q2 down prefill is next.

## SP02 closed: lossless Spark expert packing — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) marks SP02
complete. C17 packing follows the source 32-row lane layout while preserving
the exact IQ2_XXS and Q2_K GGUF fields, including the down matrix's physical
768/logical 640 distinction. The CUDA weight owner now exposes lazy per-layer
packed views with a pre-read resident-budget check, bounded host staging,
original raw views and retryable release. Two ASan/UBSan CPU fixtures pass;
50,304 bytes of original gate/up/down payload from `.158` also round-trip
exactly. The [SP02 record](DGX-SPARK.md#sp02-completed--lossless-packed-expert-operands-october-13-2026)
contains size, provenance and test details. At that SP02 checkpoint no
inference path selected the new view; SP03 now consumes the IQ2 pair. SP04
still adapts Q2 down prefill, followed by SP06 decode.

## SP01 closed: resolved Spark execution profile — October 13, 2026

The [fixed roadmap](DGX-SPARK.md#fixed-implementation-roadmap) now marks SP01
complete; SP02–SP18 keep their identifiers and remain open. Shared C17 counters
and `synapse-lie-bench` JSON distinguish actual dense paths, FP8 staging/cache
and fallback reasons, MoE selections, graph capture versus replay, and PP-only
versus PP-through-first-sample. Four ASan/UBSan fixtures and the `.158` CUDA
build pass. One successful 8K/TG32 trace reconciles 14 checks against the exact
executable; the unsuccessful hardware-tracing attempt is retained and only
the profiler was retried, with no rebuild or throughput campaign.

Routed IQ2/Q2 experts consume 68.81% of PP kernel time; TG costs 44.68 ms/step
in routed experts and 44.05 ms/step in native Q8 dense. Prefix/suffix each
capture 2/replay 29 with zero PLE/window invalidations, so repeated PLE recapture
is not the observed C1 bottleneck. FP8 remains prefill-only. Source, raw trace,
full metrics, limits and closure are linked in the
[SP01 result](DGX-SPARK.md#sp01-completed--resolved-execution-profile-2026-10-13).
Next is SP02: lossless packed IQ2/Q2 operands following the reference layout.
No SP02 implementation or new speedup is claimed in this checkpoint.

## DGX Q8 decode algorithms adapted to original Q8_0 alignment — October 12, 2026

The optional Q8 K64 Tensor Core path now preserves the DGX QMMF tile geometry,
grouped row-band scheduling, split policy, register reuse and four-stage
lookahead while reading Antirez's original 34-byte Q8_0 blocks. The adaptation
stages each native K32 block into a padded36-byte shared row so async copies
remain four-byte aligned across alternating source rows; the F16 scale and
payload stay in their original Q8_0 representation. The K64 GPU oracle passes
48 checks over BM16/32/64, local and loaned split-K, aligned async staging,
odd-stride fallback, BF16/F32 outputs and two-byte-aligned source weights.
The retained K32 decode and prefill fixtures also pass: 109 decode oracle
checks,59 matching-slice comparisons and11 prefill checks. The full headless
CUDA runtime and Q8 fixture target compile with `LIE_Q8_K64_DECODE=ON`; this
qualifies build integration, not model-level numerical behavior, quality or
speed ([integrated build review](../evidence/qwen38-antirez-dgxspark/q8-k64-integrated-build-20261012-r2/collection-review.json)). K32 remains the default until separate model and phase-performance
evidence supports enabling K64. A CMake build with `LIE_Q8_K64_DECODE=ON` now compiles
the headless CUDA runtime and the Q8 GPU-fixture target; compile-command checks
confirm the option reaches both dense dispatch and compute compilation. The
fixture target was built but not run in this build-only window. The first
numeric attempt exited125 because the harness pointed the observer at the
wrong lock root; no child was launched. R2 corrected the supervisor, built the
CUDA unit and fixture, and exited0. The frozen plan, collection hashes and
strong closure are recorded in
[`q8-k64-aligned-stage-gpu-20261012-r2`](../evidence/qwen38-antirez-dgxspark/q8-k64-aligned-stage-gpu-20261012-r2/collection-review.json).

## DGX Spark Antirez Qwen3.8 path — October 12, 2026

### Direct benchmark now exercises collective decode and GPU cohort sampling

Added `--sessions 1..16` and explicit `--temperature`, `--top-k`, `--top-p`,
`--min-p` and `--seed` options to the direct Antirez Q2 benchmark. For multiple
sessions it creates independent runtime States, prefills each physical-token
prompt, samples each initial committed BF16 row using that State's physical
slot, then submits one decode cohort per token step and uses the existing GPU
sampler to return slot/token pairs. Non-greedy single-session runs use that same
GPU sampler; temperature zero retains the direct GPU argmax path. Serial
prefill now uses slot-selected `begin_slot_prefetched`, so each State forecasts
its own next PLE chunk through the same bounded pipeline. Output is
session-major and records the sampler profile, total and per-session prompt
counts, aggregate output tokens and decode throughput.
The admission plan accounts for per-State cache bytes, joined graph/PLE rows,
session output storage and a dedicated bounded sampler budget. The original
single-session prefetched path is unchanged. Strict GCC/Clang C17 syntax and
`git diff --check` pass. This host has no `nvcc`, so CUDA compilation, GPU
execution, numerical parity and concurrent performance remain unverified; the
benchmark feature does not establish production HTTP batching. The host-only
CLI/profile fixture passes (exit 0), including locale-neutral decimal parsing
and invalid-range rejection. ASan/UBSan also pass with leak scanning disabled;
the initial harness error and environment-level LeakSanitizer failure are
retained alongside the result in
[`sampling-cli-options-host-r1`](../evidence/qwen38-antirez-dgxspark/sampling-cli-options-host-r1/).

The direct client closes one concrete source-integration gap in the cohort
sampling path. Request history/penalties, grammar, HTTP dispatch, mixed
prefill/decode and device acceptance remain open in
[`DGX-SPARK.md`](DGX-SPARK.md#q2-adaptation-inventory--october-12-2026).

### Historical kernel-time triage from 8K Nsight captures

I aggregated CUDA kernel durations from the already-collected 8K/context-256K,
TG16 traces for `qwen38-iq2-readonly-model8k-20261012-r1` and
`qwen38-wide-prefill-model-20261012-r1`. These are instrumented dispatch
profiles, not accepted throughput measurements. A later hash audit finds that
the wide-prefill profile's executable/source snapshot predates the current
dispatch: 22 of its recorded numerical/runtime source hashes differ from this
checkout. In particular, it recorded `q8_0_mm.cu` at
`b87e19eb717bc289f370ce670444bd1cb910185f664fd54b1a72d1f6a0f0cb4b`, while
the current source is `7201752e329ff4d47240f0f55ca82515a2e10d1ded0f479b4ad7b578de1cf3dd`;
the current path selects the original-Q8 K32 decoder when its source-policy
workspace loan is present. Therefore the figures below describe those older
binary snapshots only. They must not be used to rank current kernels or claim
current-path timing. Durations are summed device kernel time, not wall time;
CUDA event/capture work outside kernels is not represented.

| Kernel family | IQ2 read-only profile | Wide-prefill profile | Historical observation only |
| --- | ---: | ---: | --- |
| IQ2 MoE gate/up | 7,656.9 ms (46.5%) | 5,599.3 ms (49.6%) | Largest family in these snapshots. The grouped prefill kernel was 7,153.2 ms/192 calls vs 4,436.4 ms/96 calls; source hashes and dispatch differ. |
| Q8 dense projections | 2,921.4 ms (17.7%) | 2,099.3 ms (18.6%) | Second-largest in these snapshots. The wide path's dense-register prefill accounts for 948.9 ms/432 calls. |
| Q2 MoE down | 2,397.6 ms (14.6%) | 1,335.2 ms (11.8%) | Third-largest in these snapshots. Grouped prefill was 2,291.8 ms/192 calls vs 1,147.7 ms/96 calls. |
| HC readout | 1,813.2 ms (11.0%) | 1,100.6 ms (9.8%) | Material cost in these snapshots. |
| Attention/KV | 661.9 ms (4.0%) | 227.8 ms (2.0%) | Smaller in these 8K captures; not evidence for other context lengths. |
| PLE | 300.1 ms (1.8%) | 188.3 ms (1.7%) | Historical device-kernel time; excludes SSD work. |
| GDN projections/state kernels | 8.8 ms (0.1%) | 8.1 ms (0.1%) | Small in these older snapshots only. |
| All kernels | 16,477.0 ms | 11,282.9 ms | Historical profiled sums; not an end-to-end throughput comparison. |

The practical next profile must be built from the current hash-bound client and
split direct prefill from graph-replay decode; only then can kernel priorities
be assigned to this checkout. The old traces remain useful for confirming
which earlier dispatch families dominated, but not as a current-source speed
comparison. A direct original TensorFold-vs-LIE full-model kernel-time
comparison is still absent; the reference-source comparison above remains the
source-level basis. Raw SQLite profiles and run receipts are under the two
evidence directories named above.

### MultiDecoder decode now overlaps its CUDA prefix with SSD PLE gather

The joined decode runtime now follows the serial path's split-forward ordering:
it joins and uploads token IDs, binds the cohort and enqueues embedding plus all
pre-PLE CUDA layers before submitting the SSD PLE gather. Once the gather
retires, it binds the gathered table rows, enqueues the PLE-dependent suffix and
seals the existing shared GDN/State completion frontier without enqueueing the
model a second time. Prefix token staging has its own pinned HOST loan because
the gather helper rewrites its separate joined-ID buffer. Both allocations are
included in pinned-host admission and retained through stream completion. The
focused cohort-seal fixture, strict GCC/Clang syntax and existing host contracts
pass. CUDA compilation, actual overlap on Spark, numerical parity and any
throughput benefit remain unverified; this change only removes an avoidable
ordering bubble when the prefix and SSD read overlap successfully.

### MultiDecoder now submits one GPU sampling stream per accepted State

The joined runtime can now sample its contiguous BF16 vocabulary rows through
the existing `lie_cuda_sampling_streams` owner. It constructs one singleton row
range per member, selects each immutable profile by physical State slot, and
uses the accepted State's absolute position for deterministic RNG. Nonblocking
advance returns paired physical slot/token arrays in cohort order, validating
capacity and aliasing before it consumes the accepted cohort. This reuses the
established CUDA sampler and its bounded completion bridge; it adds no sampler
kernel or CPU numerical fallback. Strict C17 syntax passes. GPU execution,
sampling distribution/quality, per-request penalty/history wiring and grammar
integration with cohort output remain open.

The historical wide-prefill trace also exposes CUDA Graph node events, which
separate that binary's decode replay kernels from its direct prefill kernels.
Across26 graph replays, the captured kernel sum is2,693.3 ms (103.6 ms/replay).
For that older binary, the largest named decode
costs are IQ2 gate/up1,006.2 ms total (38.7 ms/replay;37.4% of captured kernel
time), Q8 dense GEMM variants733.8 ms (28.2 ms/replay;27.3%), Q2 down162.2 ms
(6.2 ms/replay;6.0%), and explicit HC readout/writeback kernels233.3 ms
(9.0 ms/replay;8.7%). QSA selection/attention kernels total67.9 ms
(2.6 ms/replay;2.5%); the GDN recurrent chain is32.3 ms (1.2 ms/replay;1.2%),
plus its status checks. Q8 projection launches are shared generic kernels, so
this trace cannot attribute their 28.2 ms/replay among GDN, QSA, HC and FFN.
The capture is instrumented and records graph execution only; it excludes
host-side PLE SSD latency and says nothing about direct TensorFold-vs-LIE
speed. Its Q8 profile predates the current K32 decode path, so the decode
timings in this table are archival only. The current K32 kernel has numerical
component qualification; a current-hash complete-model trace is still needed
before assigning its per-section cost.

Multi-slot runtime admission now includes the storage needed for joined decode
table preparation: packed AttnStep HOST/device integer and pointer planes,
pinned per-slot cache capacities, metadata arrays, joined decode graph rows,
per-slot head rows, joined PLE IDs and pinned/device joined token IDs. These
allocations are charged against the existing host/device/graph budgets and
have checked retirement after stream drain, including partial-create cleanup.
A new H2D primitive checks token bounds and pinned HOST/device pointer types
before queueing the contiguous embedding IDs; its mock-CUDA contract checks
copy geometry, alias/bounds refusal and CUDA submission failure. The runtime
now calls these cohort pieces for one-row decode: QSA prepare/upload, joined
PLE staging, shared GDN begin/bind, token-ID H2D, workspace binding, collective
submit/poll/accept and ordered per-slot logits publication. The current source
path passes strict C17 syntax and existing dispatch/cohort CPU contracts. The
runtime itself has not had a CUDA build or original-model run; PLE gather still
precedes model compute, and capture, mixed prefill/decode, cohort sampling and
client-level transactional error recovery remain open.

The shared sampling owner is no longer provisioned as a one-slot resource when
the runtime owns multiple request States. It allocates the bounded per-slot
profiles and decode row capacity from `state_slots`; a new ABI-checked runtime
entry accepts one immutable sampling profile per physical slot, while the
existing API broadcasts its single profile. The serial sample entry tags its
input with `active_slot` instead of always using slot zero. Strict C17 syntax
passes; the existing sampling-stream host contract passes normally and under
ASan/UBSan. This does not yet submit a MultiDecoder sampling cohort or publish
per-slot sampled tokens; those remain open.

The QSA cohort setup is now exposed as one transactional preparation call:
it constructs the packed tables, preflights and attaches the 12 attention
descriptors, then queues the three H2D table copies on the State stream. The
layout is published only after success and prior layer pointers are restored
if state borrowing or upload submission fails. Its CPU contract injects an
upload failure and verifies rollback. The CUDA uploader remains mocked in
this contract; the newly connected runtime invokes it, but CUDA consumption
and partial-upload recovery still require device qualification.

The TensorFold request/KV memory policy is now restored as a separate C17
`lie_qwen_request_policy` contract, distinct from LIE's text-prefix/protocol
`lie_cache_policy`. Spark collective admission, slot accounting, growth,
termination and output-limit bindings use the request-policy ABI. The original
TensorFold `Constraint._window` controller is likewise restored as the
namespaced `lie_grammar_constraint` module, separate from the newer byte-level
grammar runtime. Collective, serial and ModelOpt controller call sites use the
separate ABI. Both modules build with strict C17 warnings; the request-policy
owner and grammar-request CPU tests pass. XGrammar-enabled C++ integration and
the CUDA build/model run remain unverified; no GPU run was started.

The native AttnStep adapter is now reachable from the Q2 attention-layer
composition: an optional multi-storage binding dispatches the full decode
cohort through QSA between the existing HC readout and HC/FFN stages. A focused
CPU contract checks the dispatch route, surrounding stage order and rejection
of prefill on this decode-only binding. This connects one kernel family to the
Q2 layer graph; it does not yet make the 48-layer forward multi-slot. Q2 still
needs joint GDN and per-slot state binding, scheduler admission/cohort assembly,
and accepted state/logit commits before the MultiDecoder conversion is complete.

PLE next-piece futures are now bound to the original BF16 GGUF table and the
Q2 runtime/bench (runtime ABI6). The existing Spark depth-two read-ahead and
shared gather controller retain four physical output/scratch slots, exact
physical U32 keys, separate future/direct dispatch and raw-tail/EOS forecast
before current gather. Result loans last through GPU/state completion; rotated
pinned H2D sources invalidate only the affected suffix capture. Bench defaults
read-ahead on with explicit off fallback, admits both dispatchers/helpers and
all staging, waits on I/O notification FDs and exposes cache/thread metrics.
Two focused C fixtures pass normally and with ASan/UBSan; strict runtime/client
C17 syntax passes. GPU execution/performance acceptance is pending.

The native QSA multi-request adapter now connects the five original Q8
projections to Spark's full-cohort AttnStep tables, gate and output stage. Its
preflight checks the explicit decode phase and split-K workspace used by
enqueue, all physical-slot capacities and the outer-buffer alias set. The GDN
adapter connects native Q8/F32 projections and output to the unchanged Spark
front/tree/back retained-cycle owner. Its host fixture exercises two layers,
pending-row completion, accepted-prefix convolution and full-cycle alias
refusal. These source paths pass focused host CTests and ASan/UBSan; their CUDA
build and original-model GPU acceptance remain pending. The MultiDecoder
caller, request prefix/memory policy and complete sampling remain open.

The Qwen4Exp recurrent layer now has an optional retained-cycle binding. It
routes decode through original Q8/F32 projection and Spark's GDN front/tree/back
cycle, then preserves the Q2 HC write-back and FFN order. The layer sends its
H/PSS, readout and FFN scratch, and model weights through the cycle's retained
state/scratch alias preflight. A CPU composition contract verifies dispatch,
outer-span coverage, serial-path exclusion and decode-only refusal. The 48-layer
cohort scheduler, joint per-slot state binding and accepted state/logit commit
remain open; no GPU/model run is implied by this host contract.

QSA packed input is now adapted in source. The original five Q8 matrices
q/k/v/index-q/index-k occupy one37,949,440-byte owning raw allocation per
attention layer, with exact original tensor views and no conversion or extra
resident copy. `--qsa-projection separate|prefill|decode|both` rebinds after
every graph bootstrap independently of GDN/shared-expert choices, including
one-row prefill. Selected QSA submits one N13952/K2560 projection directly
into QSA input, replacing five projections and their pack. The separated path
remains available. Both workspace plan/bind reserve the joint split policy's
maximum even when bootstrap starts separate; existing separate intermediates
remain allocated. The raw-bundle owner now handles both GDN and QSA, including
partial upload and failed-retire retry. The recurrent-layer ABI advances to10
for its optional retained-cycle binding. QSA/attention-layer/decoder/compute/
graph-init/runtime ABIs are4/9/7/10/3/5. Eight focused host composition,
owned-buffer, workspace/state, bootstrap and schedule checks pass normally and with
ASan/UBSan; these are not GPU execution or performance evidence. GPU build,
original-model execution, quality and phase-specific speed for this new QSA
path remain open. Existing hardware-mechanism checklist scope stays unchanged.

Source review also confirms dynamic KV allocation is ALREADY bound:
`cuda_qwen4exp_state.c` delegates to the shared dynamic reserved constructor,
and runtime begin calls cache_ensure after invalidating captures that reference
retired cache allocations. Remaining cache work is source request-level
prefix retention/restore and multi-slot policy binding, not dynamic allocation.

The four-arm GDN projection comparison is collected and strongly closed.
Actual prompt8192, capacity262144, chunk2048, BF16 KV, TG256 (255 timed
calls), grouped routed decode/shared fusion decode-only, C1/io4, one warmup
and three resident-weight measurements per arm use the same sealed binary.

| GDN projection | Prefill token/s (range) | PP change | Decode token/s (range) | TG change |
| --- | ---: | ---: | ---: | ---: |
| Separate | 635.802 (635.647–636.104) | — | 7.968 (7.808–8.101) | — |
| Prefill only | 639.859 (639.160–640.184) | +0.638% | 8.082 (7.708–8.093) | +1.436% |
| Decode only | 636.237 (635.847–636.295) | +0.068% | 8.154 (8.124–8.322) | +2.343% |
| Both | 640.007 (639.837–640.174) | +0.661% | 8.290 (8.209–8.379) | +4.044% |

Retain prefill and decode fusion as independent candidates: each phase's
own arm improves its median and has a disjoint three-observation range here.
Defaults stay separate pending original-reference quality. Every arm repeats
its full256 output exactly; changed cross-arm tokens/routed work prevent
isolated kernel attribution. Sequential arm order and three samples establish
no confidence interval. [Complete values](benchmarks/2026-10-12/spark-gdn-projection-phases/comparison.json),
[CSV](benchmarks/2026-10-12/spark-gdn-projection-phases/comparison.csv) and
[graph](benchmarks/2026-10-12/spark-gdn-projection-phases/comparison.svg)
retain durations, TTFT, identities and all12 samples. All eight commands exit0;
36 collected hashes and the exact frozen plan verify. Original lease released
06:27:22.906377 UTC; fresh two scans find owned identities/groups absent,
compute empty, model metadata unchanged and the original lease free.
No future grant remains. This closes the 8K phase comparison only.

GDN input projection now has independently selected typed paths:
`--gdn-projection separate|prefill|decode|both` (default separate).
The retained original-model catalogue has Q8 qkv/z and **F32 beta/alpha**.
These raw tensors load directly into exact adjacent slices of one45,547,520-byte
owning allocation, without conversion or another resident copy. Selection uses
one N16384/K2560 Q8 projection and one N96/K2560 F32 projection, then a two-plane
pack, replacing four projections plus pack. Homogeneous Q8 checkpoints use
one N16480 projection directly into packed input. Separate projection keeps
the same original child views. Runtime phase masks rebind after every graph
bootstrap, including one-row prefill. Existing projected scratch remains
reserved, and the F32 pair's partial capacity is planned before allocation.

Ten focused host contracts and the actual CLI parser pass normally and with
ASan/UBSan, including mixed bundle ownership, errors/retry, adjacency, enqueue
composition, independent phases and ABI refusal. R1's all-Q8 assumption passed
four synthetic GPU shapes but failed the fused actual-model gate before forward;
its separate arm preserved28699/378/2058/1996. This failure is retained, collected
and strongly closed (release05:57:05.021138 UTC), with23 artifact hashes checked.
R2's corrected mixed path passes all eight synthetic GPU shapes (1,280 sampled
BF16 oracle checks, full finite outputs and exact prefill fixture comparisons),
and both original-model functional arms exit0. Separate retains the previous
four IDs; both changes them to95992/15328/72098/220. This is execution evidence,
not reference quality or a performance measurement. Review verifies24 collected
hashes,1,026 source hashes and119 retained link inputs. R2 rebuilds17 C/one CUDA
unit plus one fixture, reusing unchanged R1 artifacts. Binary SHA256 is
`9953142525c454d30d9c079c825e3762673cb934da17389145266f00a9e8eee3`.
Original lease released06:11:04.298342 UTC; fresh two scans find owned groups
absent, compute empty, unchanged model metadata and original lease free.
An initial R2 SSH timeout was before staging, confirmed by a read-only check.
No future grant remains. Independent PP/TG and reference-quality acceptance
remain open. Concatenation changes Q8 split choice and enables
the native F32 Tensor Core path; neither exact model tokens nor a speed gain
is assumed. A gain in either phase remains a candidate for that phase alone.
Typed input projection remains separate from the new native GDN retained-cycle
and QSA multi-request adapters. The full MultiDecoder/controller, request
prefix/memory policy, complete sampling and HTTP binding remain open. Existing
checklist numbering and scope are preserved.

The Q2 physical-token client now connects the original native64 SSD PLE pool
through the existing shared C17 I/O queue, replacing its hard-coded participant
limit with `--io-workers 1..64`;16 retains the source fallback
participant count. One FIFO I/O worker plus helpers are created once before
all trials; the numerical owner remains one thread. Plan/trial v1 records the
participant count and requested stack bytes, already charged to the host/shared
budget, and the plan also exposes queue bytes. The original BF16 SSD table,
weights and all numerical/core implementations remain unchanged.
The actual CLI parser passes default/explicit1/4/16/64 and invalid/overflow
controls normally and with ASan/UBSan. Three focused CTests for bounded I/O,
single-plane SSD row reading and asynchronous Q2 gather pass in both builds.
Dedicated `.158` recompiles only one C client, preserving119 checked parent
link inputs and no CUDA rebuild. The same-binary8K/TG256 comparison at4/64
is collected and strongly closed. All six full256 outputs match the qualified
parent exactly, preserving routed work across the I/O comparison.

| SSD read participants | Prefill token/s (range) | Decode token/s (range) |
| --- | ---: | ---: |
| 4 | 635.241 (634.652–635.541) | 7.942 (7.883–8.051) |
| 64 | 635.705 (634.958–636.512) | 7.863 (7.859–7.926) |

Observed PP changes+0.073% and TG−0.988%, with overlapping ranges: neither
phase has a qualified64-participant gain here. Keep4 as the default, while64
remains available for workloads with more distinct SSD reads. No generic
regression/gain or optimum is inferred from this repeated synthetic prompt.
The source-native64 candidate was measured with explicit4/64 arguments; after
selection, only the default/help text changes back to4, with focused host
parser validation and no numerical change. Stacks are32MiB at64 versus2MiB at4;
the extra30MiB exactly matches host/shared-accounting growth, with identical
device and queue bytes. Full-model quality and long-context performance remain
open. [Complete samples](benchmarks/2026-10-12/spark-native-ple-pool/comparison.json),
[CSV](benchmarks/2026-10-12/spark-native-ple-pool/comparison.csv) and
[graph](benchmarks/2026-10-12/spark-native-ple-pool/comparison.svg) retain the data.
Review verifies22 collected artifact hashes and1,025 source hashes. Sampled
process thread counts peak at7/67 for4/64 I/O participants respectively;
these include support threads and do not change the single numerical owner.
Original lease released05:20:31.939512 UTC; fresh two scans verify owned groups
absent, compute empty, original lease free and model metadata unchanged.
No future grant remains. Existing numerical checklists retain their numbering
and scope. The next concrete numerical difference is GDN input projection:
the source projects packed qkv/z/b/a in one operation, while the GGUF path
at that checkpoint submitted four separate typed projections and a pack. The concatenated
implementation above retains original matrices and independent phase selection;
its numerical, performance and quality acceptance remain separate gates.

The four-arm shared-Q8 phase comparison is now collected and strongly closed.
All arms use the same sealed `c9eac6f0` client, original Q2/Q8 GGUF, grouped
routed decode, actual8192-token prompt, capacity262144, chunk2048, BF16 KV,
TG256 and one warmup plus three resident-weight measurements. Median rates
and observed ranges are independent for the two phases:

| Shared expert path | Prefill token/s (range) | PP change | Decode token/s (range) | TG change |
| --- | ---: | ---: | ---: | ---: |
| Separate baseline | 635.365 (635.040–635.566) | — | 7.621 (7.471–7.789) | — |
| Prefill fusion only | 633.060 (632.307–633.413) | −0.36% | 7.737 (7.676–7.815) | +1.51% |
| Decode fusion only | 635.659 (635.229–635.857) | +0.05% | 7.965 (7.869–8.140) | +4.51% |
| Both fusion phases | 632.311 (631.898–632.710) | −0.48% | 8.077 (7.847–8.137) | +5.99% |

For this workload, retain the separate prefill path and the decode-only fusion
candidate (`--shared-experts decode`). Prefill fusion has no observed PP gain;
its TG variation does not qualify a decode optimization because decode is
unchanged in that arm. Decode-only fusion has a positive observed TG result
without a material PP change. This is a phase-specific candidate selection,
not a default or original-reference quality acceptance. Arm order is sequential,
not randomized; ranges are three observations, not confidence intervals.
Each arm's three full256 outputs repeat exactly. Prefill-only preserves the
baseline's full sequence, while decode fusion changes subsequent greedy IDs
and therefore the routed workload; the TG difference is not an isolated kernel
speedup. Long-context/reference-quality acceptance remains open. The earlier
544.360/9.066 checkpoint uses different arithmetic and is not this baseline.

[Complete values](benchmarks/2026-10-12/spark-shared-q8-phases/comparison.json),
[all12 measurements](benchmarks/2026-10-12/spark-shared-q8-phases/comparison.csv)
and [phase graph](benchmarks/2026-10-12/spark-shared-q8-phases/comparison.svg)
retain durations, TTFT, samples, ranges and plan/binary/prompt identities.
The local analyzer verifies36 collected hashes, the exact frozen plan and
fresh two-scan closure. All eight plan/inference commands exit0. Original lease
released05:03:07.617463 UTC; no owned process/group, GPU compute process or
future grant remains, and model metadata is unchanged. The existing numerical
checklists retain their numbering and scope; this closes the shared-Q8 8K
phase comparison only.

The original Q8 shared expert now has heterogeneous gate/up and down routes
alongside IQ2/Q2. The C runtime and physical-token client expose independent
`--shared-experts separate|prefill|decode|both` selection, default separate.
When selected, those two expert launches replace the five separate shared
gate/up/SwiGLU/down/pack calls. Decode has native-scale K32 dot/FMA and two
register stages; grouped prefill has swizzled register MMA, two encoded K64
stages and bounded aligned copies from original Q8 bytes. No resident weights
are converted. Seven CPU composition/span/state/workspace/bootstrap checks
pass normally and with ASan/UBSan. All24 new GPU phase comparisons pass
independent Q8 oracles, and non-shared routed outputs remain bitwise equal to
the retained specializations. The18-case routed suite, five gate/up cases,
stride/invalid-ID and route/sticky-fault checks pass too. The original-model
2048+1/TG4 run exits0 with both fusion phases and grouped decode selected,
producing IDs `[28699,378,2058,1996]`. Its changed decode arithmetic uses an
unsplit Q8 shared projection, so this is functional evidence, not reference
quality or a throughput comparison.

[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-shared-q8-build-numeric-20261012-r3/collection-review.json)
verifies18 artifact hashes/1027 source hashes and119 checked link inputs.
Client SHA256: `ed955d25776f11b43979adb58d9c01ddb021ba075a52dd223c1816d296a88550`.
R2 compiled three CUDA/23 C units; R3 reused unchanged artifacts, rebuilding
only one CUDA unit and the corrected fixture. R1's template-deduction failure
and R2's insufficient fixture route-item allocation remain preserved; neither
attempt reached the model. R3 loads only each lane's consumed8 Q8 bytes and
separates routed/shared register-stage lifetimes. The12 heterogeneous prefill
entries report47..140 registers and zero stack. Heterogeneous grouped decode
reports gate/up255 registers/24 stack bytes and down166/0; direct gate/up250/0
and down127/16. Reported LOCAL bytes are zero, static shared1024 on decode;
these resource figures do not establish zero machine spills or a speed gain.
Release04:38:53.195261 UTC and fresh two-scan closure find owned groups absent,
compute empty, original lease free and model metadata unchanged. A preceding
R3 SSH connection timeout occurred before staging and is preserved separately.
No future grant remains. PP/TG speed and original-reference quality stay open;
the default shared path stays separate. Stable checklist scope/numbering is unchanged.

Q8 workspace decode now uses source BM16/32/64 and the source split policy:
target 160 column CTAs independent of M, at least eight K32 groups per slice,
at most32 slices and the N2560/K6144 override of8. All three row tiles support
ordered cluster reduction with buffered fallback. Runtime workspace supplies
a four-byte marker for unsplit wide Q8 projections, selecting this path
through the actual dense bridge. Prefill keeps its preceding independent
geometry and unsplit arithmetic. The no-loan convenience API retains its
local compatibility policy; it is not the runtime's source path.

Q8 semantic ABI6 retains layout. Four focused CPU tests pass normally and with
ASan/UBSan, including 648 shape comparisons against the retained original C
planner. The final workspace marker's contract passes in both builds too.
Dedicated `.158` rebuilds one CUDA/three C units and two fixtures, preserving
119 actual parent inputs and unchanged archive members. All61 independent
decode oracles pass, including odd nine-group slices; all59 representable
matching-slice comparisons to the retained K64 kernel are bitwise exact
(35 K32,24 compatibility cases). Eleven Q8 prefill checks and104 cluster/
buffered cases pass, with88 cluster/16 buffered cases and six graph replays.
Unchanged192 prefill-shape and42 HC cases retain their qualified receipts.
The original-model2048+1/TG4 run exits0, preserving the unchanged prefill's
first ID28699; the new split order changes the last ID from13 to4973.
This is component/functional evidence, not original-reference quality or speed.

[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-q8-policy-build-numeric-20261012-r1/collection-review.json)
verifies20 artifact hashes/1026 source hashes. Client SHA256:
`5bb92b3758398fef4b82bdf2b05d05d1a7e4d64f0804127749a1aeea65be8962`.
All56 K32 entries contain MMA/ldmatrix/cp.async and have zero reported LOCAL
bytes. Source BM16/32/64 entries report zero stack; retained BM128 reports
8/16 stack bytes. Static shared remains1024 bytes plus dynamic scratch.
Release04:04:17.990076 UTC and fresh two-scan closure verify owned groups
absent, compute empty, original lease free and model metadata unchanged.
No future grant remains. Q8 source row/split and prefill HC arithmetic gaps
are now closed for runtime execution. Heterogeneous shared-expert fusion was
still open at that checkpoint and is subsequently qualified above.
Original-reference quality and independent PP/TG acceptance remain open;
existing hardware checklist numbering and scope are unchanged.

Prefill HC now follows the source CUDA eleven-slot weighted combination:
BF16 down outputs enter ordered F32 FMAs, including the router-provided shared
weight, followed by one BF16 branch round and one BF16 residual FMA. Decode
keeps its F32 down storage and the same arithmetic. HC grouped semantic ABI3
retains the layout and borrowed lifetimes; write-back no longer recomputes a
shared sigmoid or inserts the preceding separate BF16 roundings.

Five focused CPU tests pass normally and with ASan/UBSan. Dedicated `.158`
rebuilds one CUDA and 19 affected C units plus one fixture, preserving 119
actual parent inputs and unchanged archive members. All 42 cases compare
both plain and fused entries against the unchanged generic Spark CUDA kernel:
26 BF16 prefill and 16 F32 decode cases, four norm formats, M1/17/129/2048,
in-place/out-of-place, precision witness and sticky faults. The original-model
2048+1/TG4 case exits0. Its IDs change from `[11,11,68,0]` to
`[28699,417,644,13]` after the deliberate prefill rounding correction; this
establishes execution, not original-reference token parity or quality.
[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-prefill-hc-build-numeric-20261012-r1/collection-review.json)
verifies 18 artifact hashes and 1,025 source hashes. Client SHA256:
`2603fa8cfb81fb0436831cc7f20a8899c36a323246f6ccad2f12bf47cc91db08`.
All four PTX entries contain F32 and BF16 FMAs without a recomputed sigmoid.
Plain entries report zero stack; fused entries report 128 stack bytes, and
all report zero LOCAL bytes. No zero-stack claim applies to the fused path.
Release03:50:05.948979 UTC and fresh two-scan closure find owned groups absent,
compute empty, original lease free and model metadata unchanged. The first
closure SSH timeout and successful read-only retry are preserved. No future
grant remains. At that checkpoint Q8 row/split policy,
original-reference quality and independent phase-specific PP/TG gates remain.
Existing hardware checklist numbering and scope are unchanged.

Eligible dense Q8 decode now uses four K32 stages, swizzled activations,
register MMA and direct paired epilogues adapted from the Spark source.
Original34-byte Q8 groups remain resident unchanged: a transient36-byte
shared row permits an aligned asynchronous32-byte bulk copy for every group,
plus one bounded native-F16 header/tail load. Ordered cluster/partial sums,
guard behavior, caller loans and explicit phase selection are preserved.
Prefill is unchanged. The existing16/128-row and split policies, including
the no-partial local K64 fallback, still differ from source16/32/64 decode
policy; this increment does not claim complete algorithmic parity.

The existing Q8 CPU contract passes normally and with ASan/UBSan. Dedicated
`.158` rebuilds one CUDA object and two fixtures, preserving119 actual parent
inputs and unchanged archive members. All45 decode comparisons are bitwise
equal to the preceding kernel:21 execute K32 and24 exercise the retained local
fallback. Eleven independent Q8 prefill checks and104 cluster/buffered cases
with six graph replays pass. The unchanged192 prefill-shape checks retain
their preceding R1 receipt. Original-model2048+1/TG4 preserves `[11,11,68,0]`.
These checks establish component/functional behavior, not quality or PP/TG
speed. A gain in only one phase remains eligible for that phase alone.

[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-q8-k32-build-numeric-20261012-r2/collection-review.json)
verifies20 artifact hashes,1026 source hashes and119 original link inputs.
Client SHA256: `26120086fc5a14e1eb41e4535470909b0bdae61d1be743c7c0315d87e3145e34`.
All24 compiled K32 variants contain MMA/ldmatrix/cp.async and paired BF16
stores where applicable. BM16 reports40/47/48 registers and zero stack;
BM128 reports96 registers and8/16 stack bytes. LOCAL reports zero; PTX has
no local-memory instructions. This does not establish absence of machine
spills. Static shared allocation is1024 bytes plus dynamic stage/reduction
scratch. The first R2 review's inherited zero-stack assumption failed;
actual resources are retained and the corrected review passes without rerun.
Release03:35:16.356283 UTC and fresh two-scan closure verify owned groups
absent, compute empty, original lease free and model metadata unchanged.
No future grant remains. At that checkpoint the next gaps were Q8 row/split
policy and prefill HC combination; original-reference quality and PP/TG gates
remain open. Existing hardware checklist numbering and scope are unchanged.

Source grouped expert decode and prepared launch capacity are now implemented
through the actual C17 model runtime. The opt-in `--expert-decode grouped`
path maps up to16 routes per item to warp quads `gq`/`gq+8`, reuses original
IQ2/Q2 weights across those rows and uses the source flattened warp-unit
stride. Occupancy bounds are prepared once for the three exact kernels before
capture and rebound after graph bootstrap; decode scratch accounts for its
16-route plan, including single-row windows. Gate/up and down reuse one plan.
Route faults suppress all grouped writes and OR status, preserving earlier
gate faults in sticky down enqueue. Default `direct` decode remains available;
the choice does not alter explicit prefill or its four numerical bodies.

Six focused CPU tests pass normally and with ASan/UBSan; strict C17 checks pass
for the three changed contract/composition units. Dedicated `.158` compiles
three CUDA/23 C linked units and one fixture while preserving119 actual parent
inputs and unchanged archive members. All18 varied projection cases pass
54 independent direct/prefill/grouped-decode oracle checks. Their18 grouped
decode results and five fused IQ2 gate/up results match direct decode bitwise,
covering native F16 scales, all codes, nonzero minima, both route halves,
partial/multiple16-route items, F32/BF16 output, odd strides/tails and two-byte
Q2 weight bases. Low one-/two-CTA capacities force stride reuse; invalid grouped
IDs and sticky down status suppress every poisoned output byte. Retained
constant and65535-row direct-grid fixtures also pass. The original-model
2048+1/TG4 functional run selects grouped decode and preserves `[11,11,68,0]`.
This is execution/checkpoint evidence, not quality or a throughput comparison.

[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-expert-grouped-build-numeric-20261012-r1/collection-review.json)
verifies18 collected hashes,1025 source hashes and119 original link inputs.
The client SHA256 is `175d4b345f867932c7468f8407211b139084e08f3c259d0c12c4df45a59b9467`.
Grouped IQ2/Q2/fused kernels report128/142/179 registers,8/0/0 stack bytes,
zero local bytes and1024 static shared bytes; PTX has no shared staging or
local-memory instructions. The first local review failed because its symbol
predicate confused the new grouped template flag with the gate flag; the
recorded correction passes without any GPU rerun. Release03:07:23.889000 UTC
and fresh two-scan closure verify owned groups absent, compute empty, model
metadata unchanged and the original lease free. No future grant remains.
At that checkpoint Q8 decode K32 staging, prefill HC combination, original-reference quality and
independent phase-specific PP/TG acceptance remain open. The existing stable
hardware checklists retain their numbering and scope.

Expert decode now adapts the Spark N32 warp unit, four independent warps per
CTA, two register stages and direct paired output epilogue to IQ2_XXS/Q2_K.
Activations enter registers directly; original encoded payloads use vector
nonallocating loads with four-/two-byte alignment fallbacks. IQ2 retains K32
signed-integer dots/scales, Q2 retains K16 integer dots/group minimum FMAs,
and fused gate/up retains the BF16 SwiGLU boundaries. Down retains the F32
precision contract below. The previous padded16x64 decode activation/raw-block
and output staging is removed. The four retained prefill numerical bodies
remain byte-identical; phase selection, stream and caller loans are unchanged.

Three focused CPU tests pass normally and with ASan/UBSan; the strict C17
contract syntax check passes. Dedicated `.158` compiles three CUDA/23 C affected
linked units and one fixture, preserving119 original inputs/unchanged archive
members. All18 varied projection cases/36 independent phase checks, two
constant Q2 cases and five fused IQ2 cases pass. They cover all IQ2 codes,
nonzero Q2 minima, native F16 scales, F32/BF16 outputs, odd strides, two-byte
Q2 weight bases, logical639/640 versus physical768 and N137 output tails.
A65535-row synthetic case passes beyond the bounded grid's first stride,
including shared/signed-invalid IDs, logical250/physical256 and odd N129.
The original-model2048+1/TG4 functional run exits0 and preserves the preceding
four IDs `[11,11,68,0]`; this is short checkpoint evidence, not model quality.
[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-expert-warp-build-numeric-20261012-r1/collection-review.json)
verifies18 artifact hashes/1025 source hashes. The client SHA256 is
`036dc945292e3e0ab5abafb82921d4f7f2d835e792b7b193d68cd89e3a23ede5`.
PTX confirms MMA, vector nonallocating payload loads, paired stores and no
shared staging/access/barrier instructions in all three new kernels. Compiled
resources report96 registers for projections and136 for fused gate/up, with
zero stack/local bytes; each entry still reports1024 static shared bytes.
Do not describe that resource allocation as zero shared bytes. Release02:39:23
UTC and fresh two-scan closure verify owned groups absent, compute empty,
model metadata unchanged and the original lease free. No future grant remains.
At this preceding checkpoint, decode route grouping/launch capacity were still
open; the qualification above closes their implementation and functional gates.
Q8 decode K32 staging, prefill HC combination, original-reference quality and
independent PP/TG performance remain open. Hardware checklists retain their scope.

Decode down/HC now follows the source CUDA precision boundary: routed Q2 and
shared Q8 down outputs remain F32, the eleven route weights enter ordered F32
FMAs, the combined branch rounds once to BF16, and residual blending uses one
BF16 FMA. The runtime binds this path only for explicit DECODE. PREFILL retains
its preceding BF16 down outputs and separate routed/shared combination. State
binding, workspace planning and FFN composition agree on the precision flag,
including one-row prefill; the larger decode scratch is accounted before use.
No resident weight encoding, thread, stream or synchronization is added.

Nine focused CPU tests pass normally and with ASan/UBSan, and seven strict C17
units pass syntax checks. On dedicated `.158`, two CUDA/21 C affected linked
units and one fixture compile while119 original link inputs and unchanged
archive members remain verified. All42 GPU HC cases pass:26 retained BF16
cases and16 F32 cases compared to the qualified generic Spark CUDA kernel.
Residual, ordered PSS and normalization match bit-for-bit across four norm
encodings and in-place/out-of-place operation; sticky faults suppress writes.
The F32 fixtures include a witness that premature BF16 slot rounding changes
the result. The original-model functional2048+1/TG4 case also exits0.
Its first output, produced by unchanged prefill, remains token11. Subsequent
decode IDs change: the preceding `[11,68,11,13]` becomes `[11,11,68,0]`.
The functional gate verifies execution/phase transition, not token parity or
quality for this deliberate precision change.
[Collection review](../evidence/qwen38-antirez-dgxspark/qwen38-decode-f32-build-numeric-20261012-r1/collection-review.json)
verifies16 collected hashes and1023 source hashes. The new client SHA256 is
`606ec0de151daa2200b5a623cc85db30c9517e623c997913f84893d43917eb75`.
Release02:17:30 UTC and fresh two-scan closure find owned groups absent,
compute empty, model metadata unchanged and the original lease free. No future
grant remains. This closes the decode precision/weighted-combine source gap;
prefill's separate combination still differs from the source CUDA eleven-slot
sum/FMA sequence. The subsequent warp/register increment above closes expert
work assignment/stores/staging; routing, launch capacity, Q8 staging,
original-reference quality and separate PP/TG performance remain open. The
existing ten/four hardware checklists retain their scope and numbering.

Explicit execution phase now crosses the C17 runtime, all48 layers, PLE,
HC/router/shared projections, expert dispatch and final head. The model client
uses `runtime_begin_window(..., mode, logits, ...)`; it marks every prompt
chunk PREFILL and every generated-token window DECODE. A final one-row head
inherits its window's phase. Single-row prefill bypasses the decode graph cache
even when logits are requested. Phase mismatches and invalid modes are rejected
before submission; staged state binding remains transactional. Legacy convenience
entries retain their documented shape conventions, while the actual model path
uses the explicit entries. No global phase or extra worker thread is introduced.

Q8 ABI5 selects math and policy by that phase: prefill rounds one BF16 weight
operand and accumulates along unsplit K, including short chunks; decode retains
integer K32 group dots/scales and its local/cross-CTA/cluster split-K policy.
Prefill ignores an optional decode partial loan without writing it. Native
F16/F32/BF16 arithmetic and policies are unchanged. MoE prefill groups routes
even for one token; decode retains direct IDs. The existing ten/four hardware
checklists retain their scope and numbering.

Nine focused CTests pass normally and with ASan/UBSan;19 strict C17 translation
units pass syntax checks. The one-row expert contract regression also passes
normally and under ASan/UBSan. CUDA qualification rebuilds all44 affected linked
units (10 CUDA/34 C) and three fixture units, preserving119 parent artifacts
and unchanged archive members. Q8 independent-phase checks, all192 prefill-shape
comparisons and104 cluster/buffered comparisons with six replays pass. R1's
functional2048+1/TG4 probe preserves an exit3: the older expert contract rejected
one-row grouped prefill. The corrected C contract accepts that supported plan;
only it and the client link repeat in R2, reusing all verified CUDA artifacts.
R2 exits0 and completes both prompt windows and all four outputs. Its
[collection review](../evidence/qwen38-antirez-dgxspark/qwen38-explicit-phase-build-numeric-20261012-r2/collection-review.json)
verifies14 collected hashes/339 source hashes and119 unchanged link inputs.
The client SHA256 is
`034ef055a9eff99c853254dc8e8ed8a8b0171a8827b5979b46991b8ac0c9e326`.
Release01:56:52 UTC and fresh two-scan closure find owned groups absent,
compute empty, model metadata unchanged and original lease free. The first
R2 SSH timeout occurred before staging; its log and authoritative absence
witness are retained. No future grant remains. This is functional transition
evidence, without reference-token/quality or performance acceptance. Separate
PP/TG acceptance and Q8 source decode staging remain open; the subsequent
increments above close the recorded expert warp/staging and precision gaps.

The IQ2_XXS/Q2_K numerical algorithms are now adapted and pass separate
prefill/decode GPU oracles. Direct decode uses exact signed IQ2 magnitudes in
K32 dots, or unsigned Q2 integers in K16 dots, followed by original native-F16
scale and (Q2) minimum/bias FMAs in group order. Q2 bias uses each activation
row's group sum; physical padding is zero and does not contribute to it.
Grouped prefill independently reconstructs `q*scale+bias`, rounds it once to
BF16 and retains one FP32 MMA chain over K. Compressed resident bytes, raw-block
prefetch/reuse, route scatter and the existing BF16 SwiGLU epilogue remain.
The unaligned fused IQ2 decode fallback now uses warp-local ordered group dots.
No source format is excluded because it differs from the affine source format.

The GPU fixture passes 16 varied projection cases (32 independent phase-oracle
checks), two constant Q2 cases and five fused IQ2 gate/up cases. It covers all
IQ2 codebook entries/signs, native F16 scales, every Q2 code and nonzero minima,
logical640/639 versus physical768, odd input strides, N137 tails, F32/BF16,
route tiles16/64 and the fused unaligned fallback. Raw BF16 results are exact;
F32 tolerance is `1e-5 + 2e-6*abs(reference)`. Fused SwiGLU allows one BF16 ULP
for CUDA `expf` and explicitly retains gate/up/SiLU rounding. Varied fixtures
require a witness that the two arithmetic references differ; they do not
incorrectly require the two phases to produce identical output. Distinct-weight
repeated decode results remain bitwise stable.

One CUDA unit/one C fixture compile and the current full headless client relinks
with the qualified Q8 archive. R1 retains an exit1 fixture-oracle failure:
its first fused oracle omitted existing BF16 gate/up/SiLU boundaries. R2 fixes
only that reference, compiles only the C fixture and reuses the CUDA object,
archive and complete client byte-for-byte. [Collection/source review](../evidence/qwen38-antirez-dgxspark/qwen38-iq2-q2-algorithms-build-numeric-20261012-r2/collection-review.json)
verifies 10 collected hashes/133 source hashes, 121 unchanged original link
artifacts and six unchanged qualified fixture inputs. The client SHA256 is
`f902c274e97dabdca983279fbea67ea157f36cb6ddac7f4e70ca2e9decd3b990`. Release 01:23:17 UTC and fresh two-scan
closure find owned groups absent, compute empty, model metadata unchanged and
the original lease free. No future grant remains. No original-model quality
or performance run has used this arithmetic yet.

Performance selection is per phase. A confirmed PP-only gain selects its new
prefill path and keeps the qualified decode baseline; a confirmed TG-only gain
selects its new decode path and keeps the qualified prefill baseline. Unchanged
or regressed performance in one phase does not reject the other phase's gain.
An inconclusive measurement remains pending rather than proving no gain.
Numerical component correctness is separate from either performance decision.
Prefill HC combination boundaries, decode route/launch-capacity policy and
original-reference qualification remain open; the existing ten/four
hardware-mechanism checklists are unchanged. Decode down/HC precision and
expert warp/stores/register staging now pass the comparisons recorded above.

The subsequent Q8 numerical adaptation now compiles and passes its component
GPU gates. Decode multiplies exact signed Q8 operands, resets the dot for each
K32 group and applies the original F16 scale in group order; Q8_0 has zero
bias. Prefill separately rounds `q*d` to one BF16 operand and retains one FP32
K chain. Both retain the original 34-byte blocks, prefetch, register reuse,
swizzled activations, L2 bands and ordered split-K. The one-component fragment
helper also supplies the single-operand mechanism used by the subsequent
IQ2/Q2 adaptation above. Native float decomposition
is unchanged. These are algorithm adaptations to source encodings, not removal
of the reference path because its original quantization differs.

The Q8 fixture passes 42 cases including all signed Q8 values, independently
varying native F16 scales, K16 bands, K32 tails, local/cross-CTA split-K and
aligned/odd-stride inputs. Its CPU numerical oracle distinguishes group scaling
from rounded prefill operands; BF16 results compare exactly and F32 uses the
declared tolerance. All 192 prefill-shape comparisons pass across 12 variants,
and 104 cluster/buffered comparisons pass with six graph replays. One CUDA
unit/one C fixture compile and the current complete headless client relinks;
121 original link artifacts and five qualified fixture inputs stay unchanged.
R1/R2 preserve two fixture-link recipe failures with no GPU execution. R3 reuses
the four successful R1 artifacts byte-for-byte, without recompilation; all three
GPU fixtures exit 0. [Collection/source review](../evidence/qwen38-antirez-dgxspark/qwen38-q8-algorithms-build-numeric-20261012-r3/collection-review.json)
verifies 14 collected hashes and 131 source hashes. Release 01:03:09 UTC and fresh
two-scan closure find owned groups absent, compute empty, model metadata
unchanged and the original lease free. No future grant remains.

The preceding Q8 arithmetic checkpoint retained ABI4 and selected the two
specializations by row shape (`M<=128`/`M>128`). The subsequent ABI5 change above
supersedes that classification with explicit caller mode, including short
prefill windows, and removes Q8 prefill split-K. Subsequent source changes add
the original K32 decode staging and source cross-CTA split policy, and their
component fixtures pass; the K64 path remains only for the no-partial local
compatibility fallback. Q8 prefill uses one unsplit K chain. The historical
`aa738517` model measurement below predates these current source paths; a
current-hash full-model dispatch profile is still outstanding. Native
F16/F32/BF16 source arithmetic and shape/split policies remain unchanged.
Prefill and decode acceptance are independent: retain a proven PP-only or
TG-only improvement in its own dispatcher, and evaluate regressions only for
the affected path. Do not reject both paths or average PP/TG into one decision.
The existing ten/four hardware-mechanism checklists retain their scope.

The IQ2 cache adaptation replaces lane-varying constant-cache reads with
immutable global read-only loads. Every original 2,048-byte codebook value and
the dequantization/K16/component/SwiGLU/rounding order remain unchanged. One
CUDA unit and one enhanced fixture unit compile, and the complete headless
client relinks against unchanged qualified objects/archives. Embedded PTX
confirms byte-identical constant/global tables and read-only u64 loads.
The baseline and candidate pass all 256-code, distinct gate/up sign/scale,
16/64-route grouped/direct and poisoned-repeat comparisons: 1,830,400 BF16
outputs match exactly. Varied cases contain 571 distinct finite outputs, with
both signs. All 121 original link artifacts and unchanged archive members are
preserved. [Numeric review](../evidence/qwen38-antirez-dgxspark/qwen38-iq2-readonly-build-numeric-20261012-r2/numeric-review.json)
and 17 collected hashes verify; release 00:25:27 UTC and fresh closure find own
trees/groups absent, compute empty, model metadata unchanged and original
lease free. Failed R1's include-response working-directory error is preserved.
The matched 8K/TG256 comparison now exits 0: one resident warmup and three
unprofiled measured trials per client, with identical original weights,
physical IDs, capacity 262144/chunk 2048/BF16 KV/no MTP/SSD KV, one host and four
PLE I/O workers. All six full256 outputs preserve the preceding checkpoint.

| IQ2 table path | Median prefill tok/s | Median decode tok/s | Prefill seconds | Decode seconds (255 steps) |
| --- | ---: | ---: | ---: | ---: |
| Constant (`51d35e61` controller) | 506.549 | 8.606 | 16.172178 | 29.631936 |
| Immutable read-only | 544.360 | 9.066 | 15.048874 | 28.125908 |

Prefill improves 7.464% in these sequential trials. Decode median improves 5.355%,
but its ranges overlap (8.552..8.989 versus 8.932..9.389 tok/s); a decode gain is
not statistically established. The subsequent 8K/TG16 trace preserves its exact
prefix and verifies all 22 imported-path checks against 52 source hashes:
16 vocabulary projections/three omitted intermediate heads, 1,840 F16 upmix,
1,880 dense wide, 192 IQ2/192 Q2 grouped calls, 912 within-layer/874 inter-layer
norm fusions and 26 graph replays. See the [full comparison](../evidence/qwen38-antirez-dgxspark/qwen38-iq2-readonly-model8k-20261012-r1/comparison.json)
and [dispatch review](../evidence/qwen38-antirez-dgxspark/qwen38-iq2-readonly-model8k-20261012-r1/dispatch-review.json).
Collection verifies 30 artifact hashes, release 00:33:46 UTC; fresh two-scan
closure finds owned groups absent, compute empty, model metadata unchanged and
the original lease free. No future grant remains. Original-reference quality,
physical 256K acceptance and HTTP integration remain open. The existing
ten-item/four-item numerical-mechanism checklists are unchanged.

### Actual weight formats and remaining algorithm differences

The requested [read-only GGUF header/source audit](../evidence/qwen38-antirez-dgxspark/qwen38-weight-type-audit-20261012-r3/review.json)
records all 1,256 tensor descriptors from the original `.158` file. The directory
ends at 11,025,350 bytes; no tensor payload is read/hashed/converted and CUDA is
not initialized. Model identity/size/mtime are unchanged. Stored types are:

| Stored format | AR/global tensors used by the profile | Additional unbound MTP block |
| --- | ---: | ---: |
| IQ2_XXS | 96 routed gate/up | 0 |
| Q2_K | 48 routed down | 0 |
| Q8_0 | 327 dense/output/shared projections | 10 |
| F16 | 290 HC projections/injections | 8 |
| F32 | 461 router/norm/GDN/PLE auxiliaries | 11 |
| BF16 | 2 embedding tables | 0 |
| Q4_K | 0 | 2 |
| MXFP4 | 0 | 1 |

The two native BF16 tensors are `token_embd.weight` (1,271,398,400 bytes) and
the file-backed `per_layer_token_embd.weight` PLE table (102,400,491,520 bytes).
The loader preserves every original resident descriptor/type/byte extent.
It separately prepares 73 BF16 runtime views from F32 GDN conv/norm and PLE
convolution tensors, totalling 3,040,256 device bytes; their original F32
sources remain resident. These explicit casts round auxiliary values. They
are not BF16 source weights or full dense/expert matrix conversions. All48
routed gate/up/down and shared dense source formats are verified individually.
The additional `blk.48` MTP block is not bound by this AR client; its Q4_K/MXFP4
formats must not be inferred to describe the 48-layer Q2 trunk. The first two
metadata-audit attempts retain their actual exit 1 because the reporting script
omitted these auxiliary type IDs; the corrected inventory exits 0.

Source review is against `feature/dgx-spark@89eb38d9`: the current CUDA tree
adds23 paths and changes no original numerical CUDA file. Retaining those files
does not mean the Q2 client dispatches the original affine quantized matmul.
Different stored encodings require adapting the algorithm to Q8/IQ2/Q2; they
do not justify leaving the following implementation differences unresolved.

| Path | Spark reference implementation | Current original-GGUF implementation / remaining difference |
| --- | --- | --- |
| Quantized decode GEMM | Integer-valued quantized dot followed by ordered group scale/bias FMAs (`qmm_decode.cu`, `experts.cu`). | Q8 K32 integer-dot/F16 scale and IQ2 K32/Q2 K16 integer-dot/group scale/bias adaptations pass component oracles. Workspace Q8 now uses four K32 stages, source16/32/64 row/split policy and ordered clusters/buffers. No-loan local compatibility remains a separate API path. |
| Quantized prefill GEMM | Round dequantized weight to one BF16 operand, one FP32 MMA chain over K (`qmm_prefill.cu`). | Explicit Q8 prefill uses one unsplit K chain at any M and passes all12 shape variants. Grouped IQ2/Q2 single-BF16 operands pass independent prefill oracles with one unsplit K chain. |
| Expert decode scheduling/stores | Warp units cover32 output columns, two register stages, direct paired epilogues and vectorized nonallocating loads. Grouped route items and prepared occupancy capacity bound the grid. | N32/four-warp units, two register stages, bounded original payload loads and paired F32/BF16 epilogues execute. Optional grouped16 route-item mapping and exact-symbol occupancy capacities are implemented and pass23 direct/grouped bitwise comparisons; decode speed acceptance remains open. |
| Routing | Build the shared expert route plan for decode and prefill. | Explicit prefill groups routes, including one token. Opt-in grouped decode now shares the plan; direct IDs remain the default pending independent TG acceptance. |
| Down/weighted-combine precision | Decode down retains F32 contributions; HC combines all11 slots with ordered F32 FMAs, one BF16 branch rounding and one BF16 residual FMA. Prefill down uses BF16. | Both precision paths now match the source CUDA sequence in42 independent GPU cases:26 BF16 prefill and16 F32 decode, plain/fused, including model functional transition. Original-reference quality and phase-specific speed remain unqualified. |
| Shared numerical mechanisms | GDN/QSA/PLE, graph capture, split-K and HC reductions/fusions. Shared experts join routed gate/up/down dispatch. | Imported kernels and adapted paths execute in traces. Optional heterogeneous IQ2/Q2 plus Q8 shared fusion replaces five separate shared calls with shared routes in gate/up and down. Its24 phase oracles and bitwise routed baselines pass; both phases execute in the original-model functional check. Independent PP/TG selectors remain opt-in pending speed/quality acceptance. Checkpoint preservation is not complete original-reference parity. |
| Request/controller integration | Serial request/prefix retention, full sampling and optional startup policies. | C17 asynchronous PLE/compute/state and decode graphs execute; this headless client uses physical IDs/greedy argmax. Full request/cache/sampler and HTTP binding remain separate integration work. |

The extra component passes and expert scheduling differences are source-visible
work differences. Their contribution to the throughput gap is not quantified
by source inspection alone. The priority is adapting those numerical paths,
with explicit rounding contracts; the completed hardware-mechanism checklist
must not be presented as full algorithmic parity.

The numerical/dispatch qualification below is checkpointed at `07497b8b`.
A matched N64/wider128 8K comparison passes against its sealed clients:
TG256, one warmup and three measured trials each, without Nsight. All six
256-token outputs match exactly. It uses the same original Q2 weights and
synthetic physical IDs, capacity262144/chunk2048/BF16 KV/no MTP/SSD KV.

| Qualified checkpoint | Median prefill tok/s | Median decode tok/s | Prefill seconds | Decode seconds (255 steps) |
| --- | ---: | ---: | ---: | ---: |
| Preceding N64 | 453.803 | 8.797 | 18.051895 | 28.986482 |
| Wider128 (`07497b8b`) | 505.804 | 8.865 | 16.195992 | 28.764032 |

Prefill improves11.459%; decode trial ranges overlap (N64:8.753..8.964,
wider128:8.773..8.984 tok/s), so this does not establish a decode gain. See
the [all-trial comparison](../evidence/qwen38-antirez-dgxspark/qwen38-wide-prefill-perf8k-20261012-r1/comparison.json).
Collection verifies20 hashes, release23:52:59 UTC; fresh two-scan closure finds
owned trees/groups absent, compute empty, original lease free and model
metadata unchanged. No future grant remains. Prose/reference quality and the
requested2600/53 tok/s target remain open. The trials are sequential and are
not randomized-order statistics.

The subsequent controller adaptation now passes original-model qualification.
It follows the reference controller's
`src/cuda_qwen_serial_prefill.c` choice `logits=end==limit`: intermediate chunks
submit PLE, the complete decoder and aggregate status without final HC/head.
The shared C17 runtime exposes `begin_no_logits`; ordinary `begin` keeps its
existing output behavior. Headless windows stay outside the decode graph cache,
including one-row chunks, and cannot expose or sample stale logits. The bench
uses this mode before its final prompt chunk and reports requested head/no-head
window counts. The focused composition fixture passes normally and with
ASan/UBSan (LSan disabled), including decoder/status failure propagation and
an intentionally failing head. The complete CUDA client relinks from three
compiled C units while all 121 original link/response artifacts remain unchanged;
the target Spark CPU fixture also passes. An8K/TG16 Nsight trial confirms16
vocabulary projections rather than19, and1,840 F16 HC upmix calls rather
than1,843: all three intermediate heads are omitted. All1,880 dense wide calls,
192 IQ2/192 Q2 grouped calls,912 within-layer/874 inter-layer norm fusions and
26 successful graph replays remain active. Two additional8K/TG256 trials
preserve the preceding checkpoint's full256 outputs exactly. See the
[controller dispatch review](../evidence/qwen38-antirez-dgxspark/qwen38-intermediate-head-model-20261012-r1/dispatch-review.json).
Model collection verifies22 hashes and release00:08:53 UTC; fresh two-scan
closure finds owned groups absent, compute empty, original lease free and
model metadata unchanged. No future grant remains. R1's response-file link
failure and R2's pre-connect SSH timeout are retained; R2 reuses the existing
C objects after authoritative RUN-absence observation, without recompiling
numerical CUDA. The completed comparative measurement above precedes this
controller adaptation; no matched throughput gain is claimed for head omission.
The existing ten-item and four-item numerical checklists retain their scope.

The remaining wider-tile prefill adaptation now executes in the complete
model. Dense Q8/F16/F32 select the source-default 128x128/eight-warp tile;
grouped IQ2/Q2 select 64x128/eight-warps with 64-route items and register-only
result stores. Native original-source K32 stages retain asynchronous prefetch
within the per-CTA budget. The N64-based split-K policy, native per-N64
exceptional source-FMA fallback boundary, K16/component/SwiGLU order and final
rounding remain unchanged. All four 2K/8K TG16 outputs preserve the checkpoint.
The stable ten-item short-row/dispatch checklist below remains unchanged.
All four previously recorded prefill items are now implemented and executed:

- [x] Direct lane weights and activation swizzle for BM128/grouped expert prefill.
- [x] Register weight reuse across M tiles: four dense and two grouped M16 tiles
  per warp in the source-default wider geometry.
- [x] Wider tiles/source shape policy: all 12 dense variants are GPU-qualified;
  normal inference selects source-default 128x128 and grouped64x128. Optional
  N256 variants are fixture-tested, not selected by the default model path.
- [x] Banded L2 mapping: 12 MiB row bands, with 64-bit flattened-grid arithmetic.

### Imported-path dispatch snapshot verified

The installed-Nsight trace binds the complete client
`ee8863a8df54206fa76137b0ff89fa44b59f10ae11ff7105e27b4da67e86528a`
to the hash-bound wide-expert-N build. It runs two original-model trials with 2K
physical IDs, context262144 capacity, chunk2048 and TG16, with zero warmups.
Two additional 8K trials are unprofiled. All four outputs preserve the retained
checkpoint exactly. Physical prefill is 2K/8K, not 256K; this qualifies dispatch
and output preservation for that source snapshot, not the current checkout,
original-reference parity or comparative speed. Comparing its recorded list of
43 dispatch-source hashes with this checkout finds 22 changed files, including
`q8_0_mm.cu`, `qwen4exp_q2_experts.cu` and `spark_prefill.cuh`. Its kernel
durations and call counts must therefore not rank current kernels.
The executed client is the CUDA `synapse-lie-bench` using the complete C17
model runtime. CMake requires this CUDA composition to use `LIE_CORE_ONLY=ON`;
the Spark executor is not yet connected to the HTTP backend.
The C17 shape/stage accessors `lie_spark_prefill_tile` and
`lie_spark_prefill_stages` have no external callers. The twelve-shape dispatcher
and stage-budget calculation execute in `spark_prefill.cuh`; the C17
eligibility and grouped-width predicates are called. The unused accessors are
not counted as executed mechanisms.
Resident weights retain their original encoding. One host submission thread
and four PLE I/O workers remain.

| Imported path | Full-model execution evidence |
| --- | --- |
| Q8 Tensor Core dense | 10,464 calls:9,812 BM16 and652 wider128x128 register-MMA; prefetch active. |
| Native F16/F32 Tensor Core dense | 4,640 calls:4,352 BM16 and288 wider128x128 calls; native wide prefill uses K32 raw source/three stages. |
| Direct lane weight decode and XOR activation swizzle | 17,044 short-row calls plus1,132 BM128/grouped prefill calls. Shared component weight planes are removed from all these kernels. |
| Ordered cluster split-K | **8,310 Q8 and1,440 native F32 calls**. Observed Q8 gridZ2/4/8; final output is reduced in distributed shared memory. |
| Native F16 cluster split-K | **Zero actual-model calls**: its BM16 uses32 K slices, above the supported2..8 cluster predicate. Synthetic F16 cluster comparisons pass. |
| Buffered split-K fallback | 96 Q8 and3,200 native reducer calls remain for BM128/32-slice geometry. |
| Q8 warp-local split-K | Zero calls; supplied cross-CTA partial loans take precedence. |
| Grouped IQ2_XXS gate/up and Q2_K down | 96 calls each in 64x128/eight-warp prefill, with raw-byte prefetch, register stores and64-route items. GridX5/20, gridY865. |
| IQ2_XXS/Q2_K short routes | 1,440 direct-lane register-MMA calls each. |
| Within-layer HC write/FFN norm | 1,536 fused calls. |
| Inter-layer grouped-MoE write/next norm | 1,472 fused calls,46 per forward;64 plain writes and96 standalone HC norms remain at boundaries. |
| Native F16 HC fused upmix | 3,104 calls, including192 wide prefill tiles; zero separate HC mix launches. |
| Q8 HC fused upmix | Zero calls: this model stores HC up weights in F16; the F16 adaptation above executes. |
| CUDA Graph prefix/suffix | Eight captures/instantiations and52 replays, all successful;42,900 executed graph-node kernels. |
| Shared GDN | 72 prefill-chain and1,080 decode-chain calls. |
| QSA | 552 score,552 selection and552 attention-chunk calls;384 pooling calls. |
| PLE | 32 embedding,32 convolution and32 gate calls; host SSD row gathering is outside the CUDA trace. |
| GPU original ArgMax | 32 reduction calls. |
| Dense BF16 and original affine/NVFP4 matmul | Zero original-format matrix calls for this checkpoint. Applicable mechanisms are adapted to its GGUF formats as listed above; the full original affine prefill path is not used. Source comparison maps `nvfp4_qmmf`'s K64/N64/four-warp lane pipeline to the Q8 K64 Tensor Core candidate (`TC_BK=64`, native scales at each K32 boundary), with BM16/32/64 row buckets, the source 12 MiB grouped row-band tile order (including BM16), and the source 192-CTA/up-to-eight split policy. Each 34-byte Q8 block now stages in a padded36-byte row, keeping async payload copies aligned on alternating rows and bounding halfword header/tail reads. Non-split and loaned split-K use four async lookahead stages; ordered clusters cover each row bucket and retain buffered fallback. Public guarded/unguarded Q8 and GGUF dense bridges expose K64 decode; `LIE_Q8_K64_DECODE=ON` routes Q8 dense linear decode through this bridge and sizes shared workspace for the maximum K32/K64 loan extent, including PLE's wide projection. Fused expert kernels remain separately dispatched. The K64 split count is retained while its public scratch sizing covers the existing K32 validator too. A CPU contract compares the adapted split planner to the retained DGX QMMF planner on 175 row/N/K shapes; default/profile workspace binding and dense dispatch contracts pass. The CUDA Q8 fixture compiles and passes 48 direct K64 checks (all row buckets, local and loaned split-K, odd-stride fallback, aligned async staging, and a two-byte weight base). ASan/UBSan pass with leak detection disabled because LSan fails under the environment's ptrace. The focused CUDA fixture and integrated runtime build are qualified; full client execution, model-level numerical validation, quality and performance remain open. See the [K64 collection review](../evidence/qwen38-antirez-dgxspark/q8-k64-aligned-stage-gpu-20261012-r2/collection-review.json), plus the [dispatch](../evidence/qwen38-antirez-dgxspark/q8-k64-dense-bridge-local-20261012-r1/summary.json), [shape policy](../evidence/qwen38-antirez-dgxspark/q8-k64-policy-local-20261012-r1/summary.json) and [workspace profile](../evidence/qwen38-antirez-dgxspark/q8-k64-workspace-profile-local-20261012-r1/summary.json) receipts. |
| Narrow native projections | 6,912 scalar **GPU** kernels remain where the Tensor Core shape predicate is false. |

The [execution audit for that snapshot](../evidence/qwen38-antirez-dgxspark/qwen38-wide-prefill-model-20261012-r1/dispatch-audit.json)
records 22 path checks and 43 build-time source hashes, exact tokens and selected/
excluded variants. All 940 dense wide calls use source-default 128x128, and all
192 grouped calls use 64x128. Their total CUDA blocks fall from 4,760,512 to
2,383,328 (49.94%) relative to the preceding N64 checkpoint, while kernel count
remains 54,464, graph-node calls
42,900 and graph replays 52. All new selected variants have zero reported
local-memory spill. F16 N320 tails fall from five N64 to three N128 tiles,
reducing F16 blocks by 40%; the other four wide paths halve their blocks.
Current dynamic/static shared bytes and registers are:

| Active wide path | Dynamic shared bytes/CTA | Static shared bytes/CTA | Registers/thread |
| --- | ---: | ---: | ---: |
| Q8 dense128x128 | 75,264 | 0 | 131 |
| F16 dense128x128 | 49,152 | 128 | 127 |
| F32 dense128x128 | 73,728 | 128 | 129 |
| IQ2 grouped64x128 | 69,632 | 512 | 128 |
| Q2 grouped64x128 | 47,104 | 512 | 96 |

The wider geometry trades shared/register resources for fewer blocks; this
is not a qualified throughput gain. The archived timings below describe this
verified build snapshot only; a new exact-current-source Nsight capture, split
between direct prefill and graph-replay decode, is still needed to rank kernels
in the present checkout. 192 GPU comparisons against the preceding
N64 implementation pass bitwise across all 12 dense shape variants, original
Q8/F16/F32 sources, BF16/F32 output, M129/N333 tails, odd stride/unaligned loans,
split scratch, native exceptional N64 isolation and Q8 guard/tail preservation.
The retained register/WMMA helper fixture passes. The grouped fixture passes
16/64-route direct/grouped equality, 65 gate rows and 137 down columns across
N128/tail, shared sentinel and distinct gate/up poisoned repeats. Both filtered
racechecks report zero errors/warnings. Five focused CTests pass normally and
with ASan/UBSan across dense/expert changes (LSan disabled).
[Dense collection](../evidence/qwen38-antirez-dgxspark/qwen38-wide-n-build-numeric-20261012-r2/collection-review.json)
verifies 17 artifacts;
[expert collection](../evidence/qwen38-antirez-dgxspark/qwen38-wide-expert-n-build-numeric-20261012-r1/collection-review.json)
verifies 15, and
[model collection](../evidence/qwen38-antirez-dgxspark/qwen38-wide-prefill-model-20261012-r1/collection-review.json)
verifies 22. Model release is 23:27:40 UTC. Fresh two-scan closure covers failed
initial dense build, successful dense/expert windows and model: owned trees/
groups absent, compute empty, original lease free, model metadata unchanged.
No future grant remains. The original nvcc ternary parsing failure is retained;
only whitespace around two conditional expressions changes before r2 passes.
Initial model collection/closure SSH connections time out before connecting;
read-only retries collect/close the already completed run, with no GPU replay.

The preceding
[register-prefill checkpoint](../evidence/qwen38-antirez-dgxspark/qwen38-prefill-register-model-20261012-r1/dispatch-audit.json)
qualified BM128x64 and grouped64x64 register weights/swizzle/reuse/L2 bands,
with eight/four M16 fragments per warp. The wider source geometry above now
supersedes that tile choice. Original-reference quality, matched comparative
throughput and physical long-context acceptance remain open; completion of
the four prefill mechanisms does not establish those broader gates.

### Preceding cluster checkpoint

The [preceding cluster dispatch audit](../evidence/qwen38-antirez-dgxspark/qwen38-cluster-model-20261012-r1/dispatch-audit.json)
records22 path checks and36 source hashes. Cluster reduction removes9,750
separate reducer launches: total kernel calls fall from64,214 to54,464 for the
same two2K/TG16 trials. Graph replays, mathematical tiles and fusion counts
are unchanged. Its active cluster variants also remove4 KiB of static shared
staging/CTA, with unchanged register count and zero reported local-memory spill.

The cluster fixture passes104 GPU comparisons bitwise, including86 cluster
cases,18 buffered fallbacks, asymmetric exceptional native K slices, odd
strides, BF16/F32 output, guards and six graph replays. Filtered racecheck
reports zero errors/warnings; retained Q8/native fixtures also pass.
[Build/numeric collection](../evidence/qwen38-antirez-dgxspark/qwen38-cluster-build-numeric-20261012-r2/collection-review.json)
verifies19 hashes and release22:12:40 UTC;
[model collection](../evidence/qwen38-antirez-dgxspark/qwen38-cluster-model-20261012-r1/collection-review.json)
verifies22 hashes and release22:21:53 UTC. Fresh closure scans cover both build
attempts and the model window: owned processes/groups are absent, compute is
empty, the original lease is free and model metadata is unchanged. Failed r1
build evidence remains: CUDA/client links, but a fixture cleanup warning stops
that build before any GPU execution. No future GPU grant is retained.

At that preceding checkpoint, BM128/grouped prefill still used WMMA/shared
weight planes. Register weight reuse, swizzled staging,64-route grouping and
L2 bands are subsequently implemented and verified above. Wider N tile shapes
and source shape policy are subsequently qualified above. Original-reference quality,
comparative throughput and physical long-context acceptance remain open. The completed
short-row mechanisms below do not establish completion of all Spark optimizations.

### Preceding direct-lane checkpoint

The [current direct-lane execution audit](../evidence/qwen38-antirez-dgxspark/qwen38-direct-lane-model-20261011-r1/dispatch-audit.json)
binds the complete client
`d3855c279a58829b55a760bf28febfacb15c591376f3e79d1a1eb19f6d8b7a6d`
and its numerical source hashes. Q8/native BM16, Q8 warp-local split-K and
IQ2/Q2 short-route kernels now decode each lane's original weights directly
into BF16 component pairs in MMA registers. The previous component arithmetic
and each output's K16/high/low/tail order are preserved; native exceptional/
unrepresentable values retain the original source-FMA recomputation. Activation
chunks use the source-derived XOR swizzle with matching ldmatrix addresses.
Shared raw-byte prefetch stays; shared dequantized weight planes are removed
from these short-row kernels. BM128/grouped prefill retains its preceding
arithmetic and shared planes. No resident-weight conversion, arena change,
public ABI layout/version change, host thread or GPU launch is added.

The actual-model trace confirms all17,044 short-row calls use this implementation.
Seven observed variants show the predicted reduction in dynamic shared memory:

| Active short-row path | Previous dynamic shared KiB/CTA | Current KiB/CTA |
| --- | ---: | ---: |
| Q8 BM16 | 42.75 | 18.75 |
| Native F16 BM16 | 46 | 30 |
| Native F32 BM16 | 78 | 54 |
| IQ2 fused gate/up | 52 | 28 |
| Q2 down | 41 | 17 |

Ten direct-weight and ten swizzled direct-weight GPU comparisons match the
preceding WMMA tile bitwise, alongside the ten existing register comparisons.
Q8/native/IQ2/Q2 component fixtures pass, including tails, exceptional native
values and distinct gate/up poisoned repeats. Filtered short-expert racecheck
reports zero errors/warnings. All four2K/8K TG16 model trials preserve the
retained exact tokens; fusion counts,64,214 kernel calls and52 graph replays
stay unchanged. The register/shared-memory tradeoff is measured in the trace;
this is not a qualified throughput gain or original-reference parity.
Build/numeric r1 preserves its actual exit 1: all build/numeric steps exit0,
but the final sanitizer executable was outside PATH and did not start. The
separate absolute-path racecheck passes without repeating build/numeric work.
[Build collection](../evidence/qwen38-antirez-dgxspark/qwen38-direct-lane-build-numeric-20261011-r1/collection-review.json)
verifies19 hashes and release21:46:48 UTC;
[racecheck collection](../evidence/qwen38-antirez-dgxspark/qwen38-direct-lane-racecheck-20261011-r1/collection-review.json)
verifies6 hashes and release21:50:32 UTC;
[model collection](../evidence/qwen38-antirez-dgxspark/qwen38-direct-lane-model-20261011-r1/collection-review.json)
verifies22 hashes and release21:53:41 UTC. Two fresh closure scans find all
three owned trees/groups absent, compute empty, original lease free and model
metadata unchanged. Cluster split-K and broader reference/performance/context
acceptance remain open. Historical register-only evidence follows.

The [preceding register-path execution audit](../evidence/qwen38-antirez-dgxspark/qwen38-register-decode-model-20261011-r1/dispatch-audit.json)
binds source hashes and the complete client
`2d52e9a84fc140ea8e8afcabe2e15e8704f28d3a046447417d7eaaa2da9652db`.
The shared `spark_decode_tile.cuh` uses the pinned Spark LaneTile geometry,
ldmatrix helpers and explicit BF16 register MMA. It executes17,044 times through
Q8/native BM16 and IQ2/Q2 short-route kernels. Ten GPU comparisons match the
preceding WMMA output bitwise; existing Q8/native/IQ2/Q2 component fixtures also
pass. BM128 and grouped prefill arithmetic are unchanged. All four2K/8K TG16
trials preserve the retained PSS-corrected checkpoint's exact tokens. Graph
and fusion counts stay unchanged, with no added GPU launch or host thread.
At that register-only checkpoint, transient shared BF16 component planes
remain. Direct lane decoding and swizzled activation staging are subsequently
implemented and qualified above; cluster split-K remains open.
Neither original-model numerical parity nor a performance gain is established.
The [model collection](../evidence/qwen38-antirez-dgxspark/qwen38-register-decode-model-20261011-r1/collection-review.json)
verifies22 hashes, exit0 and lease release at21:36:22 UTC; the separate
[build/numeric collection](../evidence/qwen38-antirez-dgxspark/qwen38-register-decode-build-numeric-20261011-r1/collection-review.json)
verifies17 hashes and lease release at21:28:27 UTC. Fresh independent scans find
both owned trees/groups absent, the original lease free and compute empty;
model metadata is unchanged. These windows are closed, with no future grant.

The preceding unchanged-client trace found that the imported Q8 upmix never
ran: all100 stored HC up tensors are F16, including predictor/auxiliary
entries, and the active trunk/head has97 HC readouts per forward. The source
now adapts the same fused projection/mix to original F16 bytes with two
prefetch stages, two transient BF16 component planes and no persistent weight
conversion. HC readout ABI5 permits the optional projection intermediate for
F16 as well as Q8. The new actual-model trace confirms this dispatch gap is
closed. The old scalar Q8 HC fusion remains fixture-only; it does not bypass
the accelerated runtime dispatcher.

- [x] Adapt HC upmix eligibility and optional intermediate to native F16.
- [x] Compile/relink the model client and all HC readout ABI5 consumers on Spark.
- [x] Pass18 exact GPU Q8/F16 projection/mix cases: row counts1/4/16/17/33/129
  plus F16 M2048, unaligned loans, subnormal/nonfinite values and omitted output.
- [x] Verify3,104 F16 upmix calls and zero separate mixes in complete inference.
- [x] Preserve repeatable full-model output for the diagnosed cases: after
  restoring initial/post-PLE HC PSS producers, both2K and8K physical-ID inputs
  produce identical16-token outputs across two fresh-runtime trials each,
  with256K context capacity. This is repeatability, not reference-model parity.
- [x] Adapt the F32 BM128 staging policy so its prefetch variant is selected:
  two staging slots fit GB10; nine native GPU cases pass, and96 actual-model
  F32 BM128 calls use PIPELINED=true with unchanged arithmetic/component order.
- [x] Fuse grouped-MoE writeback with the following layer's normalization:
  26 exact GPU cases pass; actual inference executes1,472 fused calls, and all
  four2K/8K TG16 outputs match the pre-fusion PSS-corrected checkpoint exactly.
- [x] Decode original Q8/native/IQ2/Q2 short-row weights directly in lane
  registers: component fixtures and exact2K/8K checkpoint outputs pass; model
  trace verifies17,044 calls and removal of the shared weight planes.
- [x] Apply source-derived XOR activation swizzle with matching ldmatrix
  addressing: ten exact GPU comparisons pass and all active short-row paths use it.
- [x] Adapt ordered cluster split-K for eligible short-row K slices:104 exact
  GPU cases and9,750 actual-model cluster calls pass; larger splits/BM128 retain
  the ordered global-partials path. All four2K/8K outputs preserve the checkpoint.

The inter-layer fusion is now wired in source through decoder → recurrent/QSA
layer → FFN → grouped CUDA writeback. It produces46 next-layer normalizations
per48-layer forward; PLE and the prefix/suffix capture boundaries stay separate.
The C17 decoder preflights every edge before any submission. A common attention
normalization arena loan (family13, lifetime0..4) stays disjoint from all live
MoE operands across REC/QSA transitions. Three focused CTests pass normally
and with ASan/UBSan (LSan disabled), plus strict C17 syntax. All26 GPU comparisons
pass bitwise H/PSS/norm equality across four norm encodings, M1/17/129/2048,
in/out-of-place H and sticky-fault suppression. The complete client builds
with CUDA13/SM121; source hashes bind the executed path to the built snapshot.
The [current execution audit](../evidence/qwen38-antirez-dgxspark/qwen38-grouped-norm-model-20261011-r1/dispatch-audit.json)
confirms1,472 fused calls,64 plain grouped writes and96 standalone HC norms;
eight captures/instantiations and52 graph replays succeed. All four2K/8K TG16
trials preserve the exact pre-fusion outputs. Physical256K, original-reference
parity, text quality and comparative throughput remain unqualified. The
[collection](../evidence/qwen38-antirez-dgxspark/qwen38-grouped-norm-model-20261011-r1/collection-review.json)
verifies22 hashes and lease release at21:16:27 UTC; the separate build/numeric
window verifies11 hashes and releases at21:12:30 UTC, both with empty owned
groups/compute and unchanged model metadata.

Four focused normal CTests and four ASan/UBSan CTests pass. The first sanitizer
attempt fails because LeakSanitizer cannot run under the host's ptrace
environment; the preserved rerun disables leak detection only. It does not
establish leak qualification. The GPU fixture proves exactness for its
synthetic cases, not full-model parity. The preceding2K inference child exits0
but the window exits1 at its repeatability gate; instrumented timings are not
performance claims. Source review also corrects a missing cooperative
up-weight producer/WMMA consumer barrier in short-row IQ2 gate/up. The expanded
distinct-weight fixture passes with the corrected library and fails with the
preceding library (exit1); three poisoned-output repeats and filtered
corrected-kernel racecheck pass. This component defect is fixed but does not
explain that prefill divergence. See the [numeric collection](../evidence/qwen38-antirez-dgxspark/qwen38-native-prefetch-iq2-numeric-20261011-r1/collection-review.json).
The [pre-PSS-repair dispatch audit](../evidence/qwen38-antirez-dgxspark/qwen38-native-prefetch-iq2-model-20261011-r1/dispatch-audit.json)
records source hashes, selected/excluded paths and both exact token sequences.
The [collection review](../evidence/qwen38-antirez-dgxspark/qwen38-native-prefetch-iq2-model-20261011-r1/collection-review.json)
verifies14 artifact hashes, unchanged model metadata, two empty owned-tree/group
scans, empty compute list and original lease release at20:26:42 UTC.

The targeted [intermediate readback](../evidence/qwen38-antirez-dgxspark/qwen38-stage-diagnosis-20261011-r1/stage-comparison.json)
compares773 paired stage hashes: the embedding's last row matches, but layer0
HC normalization is already different. Source inspection finds that embedding
never produces HC partial sums of squares (PSS), and PLE modifies H without
refreshing them. The decoder now queues the existing shared CUDA mode0 HC
reduction before layer0 and after PLE. It preserves H, reduction order, stream
ordering and the existing H/PSS loans; no CPU forward, allocation or device
wait is added. CMake explicitly links the shared HC target. Two focused CTests
and two ASan/UBSan checks pass (LSan disabled); the old decoder fails the new
stale-PSS regression with SIGABRT, as expected.

The corrected client SHA256
`0da51e481a4787b7565d1c10f38dad2ba008a728fc06a92103bed01a7a4cfdfb`
passes all four original-model trials:2K/8K physical IDs, chunk2048, context256K,
TG16, zero warmups, two repetitions per input, greedy GPU ArgMax, no MTP/SSD KV.
Both complete token sequences match within their pair. [Repeatability review](../evidence/qwen38-antirez-dgxspark/qwen38-pss-refresh-model-20261011-r4/repeatability-review.json)
and [collection review](../evidence/qwen38-antirez-dgxspark/qwen38-pss-refresh-model-20261011-r4/collection-review.json)
retain exact outputs, source/binary identities and29 verified artifact hashes.
The unchanged shared HC target compiles with CUDA13/SM121; three preceding
preparation failures and a transport timeout are retained, with no inference
started in those attempts. The successful window closes all owned groups,
leaves the compute list empty and model metadata unchanged, and releases the
original lease at20:54:27 UTC. This closes the observed2K/8K repeatability
failure, not full numerical parity, text quality or performance acceptance.
The original affine weight kernels remain unselected. The later register
adaptation above now executes; equivalent decode efficiency remains unproven. The later grouped-MoE
fusion above is now qualified for component equality and checkpoint token
preservation; complete original-reference/performance qualification remains open.

Trace r1 stops because group-only ownership does not account for Nsight's
child session. R2 uses the existing ancestry/pidfd observer and completes with
exit0. Both attempts retain their actual exits and verified collection hashes;
two scans find no remaining owned identities/groups, the GPU is empty, model
metadata is unchanged and the original lease releases. Evidence:
[`dispatch audit`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-path-trace-20261011-r2/dispatch-audit.json),
[`raw dispatch summary`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-path-trace-20261011-r2/dispatch-summary.json)
and [`collection review`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-path-trace-20261011-r2/collection-review.json).

### GPU validation of the Spark port

- [x] Q8 dense numeric fixture: local/cross-CTA split-K, K16 bands and tails.
- [x] Native F16/F32 dense numeric fixture, including exceptional values.
- [x] Q2_K down and IQ2_XXS gate/up grouped/direct comparison: exact fixture results.
- [x] HC Q8 Tensor Core upmix vs separate projection/mix, including omitted intermediate.
- [x] HC write/norm vs separate kernels: 24 exact residual/PSS/norm cases across
  F32/F16/BF16/Q8 norm weights, M1/17/129, in-place/separate outputs and sticky faults.
- [x] Complete full-model 2K control and record its output/timing.
- [x] Execute 8K/TG256 with one warmup and three measured repetitions;
  acceptance fails because greedy output differs between repetitions.
- [ ] Complete 64K/TG256 with 256K cache capacity; deliberately interrupted
  after the 8K repeatability failure, with no complete timing result.

All five numerical executables pass on `.158`. They use synthetic device
inputs and do not establish original-model quality. Numeric r1 and HC-norm r1
receipts retain exact exits/hashes and retired owned groups. Full-model r1
exposes a client integration error before forward execution: a simple allocator
was supplied to the queued graph context. The bench now plans and creates the
same queued profile with 128 event tokens; the unchanged CUDA libraries are
relinked into a private corrected client for model r3. The failed r1 is retained,
with no timing claim and unchanged model metadata. Later arms stop on failure.

The corrected private client runs in model r3 after r2's response-file
preparation error. Its 2K/context4K/TG32 control completes: prefill10.450956s
(195.96 token/s), TTFT10.463356s, decode5.530095 token/s. This single short,
un-warmed sample improves prefill over historical r18 (59.83 token/s), while
decode is lower than r18 (10.43 token/s). Capture/startup costs are not yet
separated. Generated greedy IDs differ from r18; these
synthetic tests do not establish full-model numerical parity or text quality.

The three 8K/context256K/TG256 measured repetitions complete with exit0.
Prefill is 213.8000/215.3069/215.3254 token/s (median215.3069); decode is
5.710211/5.777851/5.759250 token/s (median5.759250). These are diagnostic
timings, not accepted performance or parity results: their first greedy token
is respectively391/18/81 on the same prompt and resident weights, with fresh
runtime state per trial. The difference therefore occurs before one-row decode
graph replay. Its cause is not yet established; neither a race nor near-tied
logits have been demonstrated. Historical 8K r19 uses different output/warmup
counts and is not a matched decode comparison.

The owned 64K arm is stopped with SIGTERM after detecting that repeatability
failure (child exit-15; window exit1); it produces no complete trial. Two final
scans find no owned child/group, no compute process remains, model metadata is
unchanged and the original exclusive lease releases. Four PLE I/O workers and
one host submission thread are used; this is not CPU model inference. Raw
trials, exact exits, observations and collection hashes are retained in
[`model r3`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-port-model-20261011-r3/collected/receipt.json).
This preceding correctness discrepancy is resolved for the2K/8K TG16 pairs
by the PSS repair above; reference parity/quality and the incomplete64K arm
remain unqualified. The inter-layer grouped-MoE fusion is now qualified above.
The Spark adaptation is still incomplete: register MMA, direct lane weight
decoding and swizzled staging are now active for short rows, while cluster
split-K, original-reference correctness and performance acceptance remain open.

### Updated Spark port compiles and links on the dedicated DGX

Build-only r2 succeeds on `.158` with GNU13.3/CUDA13.0.88 and SM121. The
updated `synapse-lie-bench`, HC Q8 upmix, Q8 dense, native F16/F32 dense and
grouped Q2 expert fixture executables all compile and link (build exit0).
This includes the new Tensor Core/prefetch/split-K bodies, Q8 HC upmix,
within-layer write/norm fusion and CUDA graph runtime composition. Eleven
warnings remain: seven unused private helpers/constants and four pinned
reducer occupancy hints ignored by ptxas for this target. No build error occurs;
these hints are not evidence of achieved occupancy or performance.
No fixture executable or model is run and no performance result is added.

Archive SHA-256 is
`086e90ffb516854639589f6e45f794acfe4ce4b5ba6888899c7e2cddb01aaa70`;
plan SHA-256 is
`e941115afdde4eed0f47bd86172db44af8c09f5de269f60238d429de05f56168`.
All collected manifest hashes verify. The original lease is released at
20:41:02 +02:00; two subsequent scans find the owned supervisor/group
identities retired, no compute process and the original lease free. Source
and build reside in persistent dedicated LIE directories. Evidence:
[`collection-review.json`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-port-cuda-build-20261011-r2/collection-review.json),
[`closure-result.json`](../evidence/qwen38-antirez-dgxspark/qwen38-spark-port-cuda-build-20261011-r2/closure-result.json).
CUDA compilation is now established; numerical parity and throughput for
these increments remain open. Earlier uncompiled statements below describe
their preceding local checkpoints.

### Within-layer HC writeback and normalization fusion

Attention/GDN residual writeback now produces the following FFN's normalized
HC input in the same CUDA launch, adapting Spark's write/norm scheduling.
The Antirez BF16 product/add rounding and ordered partial-sum reduction are
preserved. A private continuation skips only the already-produced norm stage;
public standalone readout/FFN entry points retain their complete operation.
Matching residual/partial-sum loans, stream and output disjointness are
validated before the parent layer submits any work. The later inter-layer
grouped-MoE continuation is now executed and qualified in the current audit
above; it was separate at this earlier within-layer checkpoint.

The four focused branch/readout/head/workspace CPU fixtures pass normally and
under ASan/UBSan; strict C17 syntax and `git diff --check` pass. These checks
do not execute CUDA. Results are in
[`hc-branch-norm-local`](../evidence/qwen38-antirez-dgxspark/hc-branch-norm-local-20261011-r1/results.json).
The owner's fresh exclusive-use confirmation admits a new build-only `.158`
window, recorded in `docs/COORDINATION.md`. Updated sources will be compiled
with SM121 and GPU visibility disabled; model runs and benchmarks are excluded.

### Spark HC Tensor Core upmix adapted to Q8_0

The model HC dispatcher now fuses Q8_0 up projection, BF16 projection rounding,
sigmoid, BF16 stream products and ordered FP32 stream reduction in one CUDA
kernel. The source adapts Spark's streamed HC upmix and 32x128/eight-warp
prefill policy to original 34-byte Antirez Q8_0 blocks; short row windows use a
16x64/four-warp tile. Three-stage cp.async staging covers activations and
compressed weights. Three transient BF16 planes preserve the decoded Q8
weight value before Tensor Core accumulation. Unaligned source loans use
synchronous staging, and a rejected large shared-memory opt-in selects the
small Tensor Core tile without changing the epilogue or requiring a host wait.

HC readout ABI 4 makes `up_output` optional for Q8_0 up weights: the normal
layer planner/binder can omit that intermediate, while a supplied disjoint
span records it for numerical comparison. Other source formats retain the
separate dense projection and mix and require their original workspace. The
generic head binder still conservatively reserves its optional intermediate.
Down projections, stream ownership, reactive completion and source checkpoint
bytes retain their existing contracts. Provenance/license notices are in
`kernels/cuda/qwen4exp_hc_q8_upmix.cu`.

The focused readout/head/workspace CTests pass 3/3 normally and under
ASan/UBSan; strict C17 syntax and `git diff --check` pass. The new GPU fixture
compares fused and separate projection/mix on the same device inputs at
M=1/4/16/17/33/129, with a non-power-of-two FP16 scale, a two-byte-offset source
loan and both recorded/omitted intermediates. It is uncompiled/unrun because
CUDA admission remains open; no GPU run, benchmark, performance claim or remote
build retry was made. Local results are retained in
[`hc-q8-upmix-local`](../evidence/qwen38-antirez-dgxspark/hc-q8-upmix-local-20261011-r1/results.json).

### Q8 local split-K completeness and WMMA alignment correction

Source review found an error in the newly adapted Q8 warp-local split-K
kernel: each source/activation stage covered K64, but only its first K16 MMA
operand was accumulated. Both two- and four-slice variants now consume all
four K16 operands before advancing the stage. The separate cross-CTA kernel
already iterated over all four operands. This corrects the uncompiled port;
it does not reinterpret the earlier r18/r19 measurements.

Q8 and IQ2_XXS/Q2_K WMMA operand arenas and FP32 store tiles now explicitly
declare 32-byte alignment, including the Q8 local-split weight planes. This
meets NVIDIA's documented 256-bit WMMA pointer alignment; no checkpoint bytes
or persistent weight representation change. The existing Q8 CUDA fixture now
isolates each K16 band and covers two/four local slices, caller-owned cross-CTA
partials, aligned prefetch, odd-stride synchronous fallback and a final K32
tail. It rejects nonfinite F32 output and explicitly links its math library.
The fixture remains uncompiled/unrun without an admitted CUDA build window.
Local CMake configuration, the existing Q8 host-planner contract (1/1) and
`git diff --check` pass; the host contract does not execute the changed kernel.
Local command results are retained in
[`q8-splitk-completeness-local`](../evidence/qwen38-antirez-dgxspark/q8-splitk-completeness-local-20261011-r1/results.json).
NVIDIA reference: [WMMA load/store alignment](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).

### Spark-derived CUDA build prepared; remote admission still open

An earlier `feature/qwen38-antirez-dgxspark` source snapshot was packaged in
the persistent worktree and pinned by archive SHA-256. A fresh read-only
`.158` preflight on October 11 found the expected host/boot/GPU and original
lease identity, no compute process, GPU at 39 C/0%, and fan status 0/12. The
planned build hides the GPU and compiles `synapse-lie-bench` only; model load,
inference, tests and benchmarks are excluded. Automatic review rejected the
remote build request because the local record did not establish a formally
admitted current `.158` window. No lease was acquired, source was not sent, and
no remote build command ran. CUDA compilation therefore remains unverified.
The native-dense increment below supersedes that unexecuted source snapshot;
the next admitted build must package the updated source.
The exact plan, supervisor, archive, preflight and review result are in the
[build evidence](../evidence/qwen38-antirez-dgxspark/qwen38-spark-port-cuda-build-20261011-r1/preflight-and-review.txt).

### Latest full-forward checkpoint — r19

The r18 run completes a full Qwen3.8 Antirez Q2 forward on `.158`: 2,048
physical input IDs at a 4,096-token context capacity, chunk size 2,048, and 32
greedy output tokens. It records 34.228 s prefill (59.83 token/s), 34.239 s
TTFT, and 10.43 token/s decode for one un-warmed smoke repetition. This is the
first recorded model trial, not a comparative or stable performance result.
The forward reached the GDN core after r13 exposed the 96-vs-98 completion-word
limit, r15 exposed a missing typed-reducer guard, and r16/r17 narrowed a GDN
descriptor failure to `core.rows`. The state binder now propagates the active
window row count into the nested GDN core. The r18 CUDA rebuild, plan,
inference, JSON validation, model-stat comparison, process retirement, and
lease closure all pass. Supervisor peak GPU temperature was 62 C with no sensor
violations; the model file remained unchanged. The focused C17 state-binding
fixture passes normally and under ASan/UBSan (LeakSanitizer is disabled because
it terminates under this host's ptrace environment). See the
[r18 receipt](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r18/summary.txt)
and [local test log](../evidence/qwen38-antirez-dgxspark/qwen38-state-bind-local-20261011-r18/results.txt).

The retained r18 binary also passes an 8K physical prefill with 256K cache
capacity (r19), chunk 2K and 32 output tokens. Its plan admits 54.73 GB of
integrated memory and leaves 39.64 GB workspace headroom. The one trial records
58.49 prefill token/s and 10.60 decode token/s; fan status returns to 10/12 and
the supervisor observes 65 C peak GPU temperature with no violations. This
tests 256K capacity, not a 256K-long prompt; tokenizer-quality validation,
full-length 256K prefill, repeated comparisons and numerical comparison with
the reference engine remain open. Receipts are at
[r19](../evidence/qwen38-antirez-dgxspark/qwen38-context-256k-prefill8k-20261011-r19/summary.txt)
and [the build cleanup](../evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r1.log),
which removes 39 obsolete remote build directories (2,067,724,801 bytes) while
retaining the validated r18 executable.

### Native F16/F32 Tensor Core and BF16 split-K dispatch

Wide K64-aligned F16/F32 projections now adapt Spark's 16x64/128x64 WMMA
tiles, three-stage activation/source-weight prefetch and ordered cross-CTA
split-K reduction (up to 32 slices). The operator expands source F16 into two
transient BF16 components and F32 into three; it recomputes a tile from original
weights when those components cannot represent the source value. Narrow and
irregular shapes retain the scalar path. The legacy native-matmul ABI is now 2.
The C17 dense bridge passes the caller-owned partial loan to native projections
and enables the existing Spark BF16 split-K planner instead of forcing one K
slice. The decoder arena budgets all three native source types alongside Q8_0
without adding an allocation, synchronization, host forward or inference thread.
The native dispatch/loan and decoder-workspace CTests pass 2/2 normally and
under ASan/UBSan; strict C17 syntax passes. A synthetic CUDA fixture covers
partial row/column tiles, split/unsplit, unaligned input strides, source F32
subnormals and large finite values, but is not compiled or run. CUDA validation
remains open and no benchmark ran. Exact local commands and exits:
[`native-dense-port-local`](../evidence/qwen38-antirez-dgxspark/native-dense-port-local-20261011-r1/results.txt).

### Spark-derived decode CUDA Graph path for the Antirez Qwen target

`feature/dgx-spark` at `89eb38d9f552a1b7e8eb0379c7a152baf8e702d4` is the
performance reference; this branch adapts its CUDA graph scheduling to the
Antirez Qwen4Exp runtime. Antirez is the model/weight-format target, not the
performance baseline. The runtime now records one-row decode prefix and suffix
graphs separately around the SSD PLE gather. Captures run on the existing compute stream, keep
the gather outside capture, and key each reusable pair by state parity, physical
KV capacity and a context bucket. The first window executes once through the
direct path while recording the graph; it does not launch a second copy of the
forward. Cache growth and workspace replacement retire captured executables
before their borrowed spans can be released. Prefill remains on the direct
path. A capture-only failure disables the graph cache and lets the direct
forward continue. The focused host key-policy, Q8_0 shape and workspace-binding
CTests pass (3/3), normally and under ASan/UBSan. This host has no `nvcc`, so
the CUDA translation unit and graph lifecycle have not been compiled or
GPU-qualified. No benchmark was run and there is no performance claim for this
change. Evidence is in
[`decode-graph-local`](../evidence/qwen38-antirez-dgxspark/decode-graph-local-20261011-r1/results.txt).

### Direct Q8_0 Tensor Core projection path

The Antirez dense Q8_0 operator adapts the tile and prefetch policy from
Spark's `kernels/cuda/qwen_bf16_mm.cu`:
wide outputs (N>=64) use 16-row tiles, with 16- or 32-column tiles and two or
four warp-local K slices for selected small-M shapes, a 16x64 tile for other
small-M shapes, and a 128x64 tile above M=128; narrow outputs retain the
scalar four/sixteen-row kernel. The local split-K selection mirrors Spark's
occupancy and divisibility conditions but is capped at four slices because
this adaptation reduces the slices inside one CTA. The separate cross-CTA
path uses caller-owned F32 partials and can select up to 32 slices. It reads the original
34-byte Q8_0 blocks and expands each scaled int8 value into
three transient BF16 components in shared memory before WMMA accumulation;
weights remain encoded in the checkpoint. Aligned activations use a
three-stage cp.async K64 prefetch in the 16x64 and 128x64 kernels; aligned
Q8_0 rows are copied in 68-byte K64 chunks to shared memory and decoded there.
The split-K decode path keeps two/four K partitions and their FP32 partials
inside one CTA. When activations and Q8 rows are aligned, a two-stage cp.async
buffer now stages both the K64 activation tile and the compressed 68-byte
weight rows, then prefetches the next tile while Tensor Cores consume the
current one. The unaligned fallback still reads source weights directly. The
host planner reports the row/column tile geometry
through ABI 3, and its CPU contract passes normally and under ASan/UBSan with
LeakSanitizer disabled for this host's ptrace limitation. The CUDA numeric
fixture now uses N=67/K=256 to cover the split-K and 128x64 paths, partial
row/column tiles, multi-stage prefetch on the large-M path and a non-power-of-
two FP16 scale, but has not been run; this host has no `nvcc`, and the kernel still needs a CUDA compile
and a coordinated GPU correctness run. No performance benchmark was run for
this code change. Command output and exit codes are
archived in [`q8-tensorcore-port-local`](../evidence/qwen38-antirez-dgxspark/q8-tensorcore-port-local-20261011-r1/results.txt).

Grouped Antirez MoE prefill adapts the route and output tile shape from Spark's
`kernels/cuda/experts_prefill.cu` as well:
one route-map item supplies 16 activation rows, and each CTA computes 64
output rows with BF16 Tensor Cores. IQ2_XXS and Q2_K weights are decoded from
their source blocks into three transient BF16 components; aligned activations
use a three-stage cp.async K64 prefetch, and gate/up remains fused through the
FP32 SwiGLU epilogue before the BF16 output cast. Source-format expert weights
in the grouped expert projection are prefetched as two compressed-block stages
and reused across four K64 slices; each slice decodes into its transient BF16
tile. The fused IQ2 gate/up path stages its gate and up blocks separately and
reuses each across four K64 slices. Unaligned input/weight loans retain the
direct decode fallback. The ungrouped Q2 down projection now uses the same
16x64 WMMA tile for one route at a time: its single BF16 activation row is
zero-padded to 16 rows, and each 256-value source block is reused across four
K64 products. Aligned routes stage activations and compressed source blocks;
the fused IQ2 gate/up decode now also uses a 16x64 WMMA tile, computes gate
and up together, and keeps the SwiGLU epilogue fused. It stages both original
IQ2_XXS streams in two compressed slots and reuses each block for four K64
products. Its 52 KiB dynamic-shared pipeline is opted in at launch; unaligned
loans or a rejected attribute retain the scalar fallback.
The planner now emits one group per full 16-route item and 64-output tiles;
the expert planner uses 64-output tiles for both grouped prefill and
single-route decode (expert ABI 5, gate/up ABI 3). The expert geometry,
sticky-status composition and workspace-binding contracts had passed earlier
normal and ASan/UBSan runs; the changed output-tile geometry now passes its
focused host contract (1/1). The GPU parity fixture exercises both single-route
and grouped Q2_K/IQ2_XXS paths, but has not been built or run. No CUDA kernel
has been compiled locally because `nvcc` is unavailable. No benchmark was run.
Results are archived in
[`q2-expert-tensorcore-port-local`](../evidence/qwen38-antirez-dgxspark/q2-expert-tensorcore-port-local-20261011-r1/results.txt).

### Small-row HC Q8_0 dispatch

Q8_0 HC down/up projections now use the Spark-derived Tensor Core matmul
dispatcher for decode and short row windows as well as prefill. Their
`up_output` span and shared Q8 F32 partial loan are bound through the decoder
workspace. The previous scalar fused HC kernel remains available to its
isolated CUDA numeric fixture, but is no longer selected by the model runtime.
The HC readout, head and workspace contracts pass 3/3 normally and under
ASan/UBSan; strict C17 syntax checks and `git diff --check` pass. `nvcc` is
unavailable, so the runtime CUDA path and numeric fixture remain uncompiled;
no GPU run or benchmark was performed. Results:
[`hc-q8-tensorcore-dispatch-local`](../evidence/qwen38-antirez-dgxspark/hc-q8-tensorcore-dispatch-local-20261011-r1/results.txt).

The follow-up brings both aligned-input paths to three cp.async activation
stages, matching the Spark matmul prefetch depth while keeping each Antirez
compressed weight block in its original layout. Updated CPU contract and
ASan/UBSan checks pass 4/4; CUDA compilation and numeric execution remain
unavailable locally, and no benchmark was run. The exact local commands and
exit codes are recorded in
[`q8-q2-three-stage-prefetch-local`](../evidence/qwen38-antirez-dgxspark/q8-q2-three-stage-prefetch-local-20261011-r1/results.txt).

This is an implementation increment, not completion of the Spark optimization
port. At this intermediate checkpoint, Q8 split-K still used two/four
warp-local slices and the Spark-style cross-CTA reduction had not yet been
ported; the later 2026-10-11 entry below records that follow-up and its
caller-owned workspace scratch. Scalar fallbacks still read compressed Q8_0
weights directly from global memory. The numerical CUDA fixtures and
single-route Q2 kernels have not been compiled or run; `nvcc` is unavailable
locally.

### Earlier profile and forward-integration checkpoints

The original Q2 GGUF reports 320,001,536 physical PLE rows while its n-gram
head ranges cover 320,001,446 logical rows. The catalogue now preserves both
extents and uses the physical size for the padded table tensor and SSD plan;
the 256K header/memory plan passes with 53.27 GB known device memory and 54.73
GB combined integrated-memory accounting. No tensor payload is read by that
plan-only gate. The change and its generic-parser zero-value contract pass the
focused CTests normally and under ASan/UBSan; the full build and admission
receipt is at [qwen38-q2-profile-plan](../evidence/qwen38-antirez-dgxspark/qwen38-q2-profile-plan-20261011-r1/summary.txt).

The first 2K-input/32-output model run then passed its 4K-context plan but
exited before a trial with `Invalid Qwen4Exp single-branch HC span`. The HC
write-back needs the sticky fault word from the active QSA gate or recurrent
GDN branch; the interval-workspace binder had omitted both aliases. The binder
now wires those status spans, and the workspace-binding, metadata and PLE
contracts pass 3/3 normally and under ASan/UBSan. The failing Spark run is
retained with its real exit code, unchanged model stat, retired process group
and released lease in the [receipt](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r1/summary.txt).
A fresh CUDA rebuild passed and the retry advanced to the FFN, where the
grouped HC write-back exposed the same missing status-loan pattern for the MoE
fault word. The binder now maps `moe.status` into grouped write-back, covered by
the workspace-binding CTest in normal and ASan/UBSan builds. The second Spark
attempt also exited before a trial and is retained in the [receipt](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r2/summary.txt).
The third fresh CUDA rebuild applied the MoE alias fix and again passed the
4K-context plan, but the forward still exits before a trial with the same
generic grouped-HC span error. Its full remote receipt is retained at
[`qwen38-forward-smoke-20261011-r3`](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r3/remote-run.tar.gz).
The grouped contract now reports the failing span name, address, capacity,
required bytes and alignment; its CPU CTest verifies valid geometry and named
short-span rejection. Code inspection identified the exact r3 fault: the MoE
planner allocated `rows * 12` floats for `logits`, while the router packer and
grouped HC consumer require `rows * 513` (512 routed logits plus the shared
logit). The plan now allocates all 513 values, with a regression assertion.
The workspace binder also re-sources grouped H/HOUT/PSS, rows and stream from
the FFN readout, and its fixture verifies recovery from deliberately stale
aliases. All three focused CTests pass; the changed MoE and workspace tests
also pass under ASan/UBSan. The diagnostic runner r4 timed out connecting to
`.158` (SSH exit 255) before remote execution; no lease, build, model read or
inference started. Its transport receipt is at
[`qwen38-forward-span-diagnostic-20261011-r4`](../evidence/qwen38-antirez-dgxspark/qwen38-forward-span-diagnostic-20261011-r4/summary.txt).
A fresh Spark full-forward retry remains necessary; no complete forward or
PP/TG result is established.

The new C17 runtime owner now connects the imported graph to LIE's shared
dynamic hybrid state, shared CUDA allocator, interval-colored workspace, and
bounded SSD PLE queue. It admits KV capacity before a window, retries only
explicit PLE queue backpressure, submits the complete forward, drives accepted
state/cache commit nonblockingly, and exposes committed final logits to a
caller. Workspace capacity misses now report `BUFFER_SMALL`, allowing safe
replacement between completed windows. The async gather API distinguishes a
full queue from terminal resource errors, and failed SSD reads retain their
callback diagnostic. Four focused CTests pass; the same four pass under
ASan/UBSan with LeakSanitizer disabled because this host's LSan exits fatally
under ptrace. Strict C17 syntax against a temporary CUDA declaration stub and
`git diff --check` pass. The stub is not CUDA compilation: `nvcc` is unavailable
here. The new `synapse-lie-bench --backend antirez-q2` client is wired to this
runtime. It loads the original Q2 GGUF, keeps dense Q8_0 tensors intact, uses
the bounded direct Reader and SSD-backed PLE path, and reports physical-ID
prefill, TTFT and fixed-budget greedy decode as JSONL. It preplans the known
weight/state/graph and host-staging footprint and leaves the bounded shared
allocator to enforce the remaining scratch/workspace headroom. Intermediate
prefill logits are discarded without a host copy. The runtime selects greedy
tokens with the original BF16 GPU argmax and copies back only its I64 index; the
benchmark includes that reduction and per-token synchronization. The client,
runtime and Reader barrier pass strict C17 syntax against a temporary CUDA
declaration stub. The Spark engine and benchmark binary now build, and the Q2
checkpoint passes the header-only profile and 256K memory-plan gates. A first
exclusive-model trial on `.158` (2K prefill, 32 output tokens, context 4096)
validated 46.78 GB of known integrated memory and left 47.59 GB of planned
workspace, then failed during resident weight startup: GGUF's borrowed,
length-delimited tensor name was passed to a NUL-terminated lookup. I fixed the
lookup to recognize its own borrowed catalogue pointer; the new focused CTest
passes locally in normal and ASan/UBSan builds. The original run exited 3 after
2.27 seconds and produced no trial record. Its supervisor retired the process
group and released the lease; GPU postflight was 39 C, 0% utilization, no compute
clients, fans at step 0/12. Spark rebuild and the repeated model run remain
pending. See the [run receipt](../evidence/qwen38-antirez-dgxspark/qwen38-model-perf-smoke-20261011-r1/summary.txt).

The repaired run `qwen38-model-perf-smoke-20261011-r2` passed the GGUF
catalogue and memory plan, then stopped before any trial at the GDN weight
binder: it assumed the checkpoint stored the recurrent convolution and norm
already as BF16. TensorFold's loader casts recurrent convolution, recurrent
norm and PLE convolution tensors to BF16 at load time, so GGUF source storage
must be kept distinct from the runtime view. The weight owner now plans and
accounts a derived BF16 arena, decodes original F32/F16/BF16/Q8_0 bytes with
round-to-nearest-even, and binds that runtime view while retaining the original
GGUF spans. Focused CPU contracts cover the casts and mixed source formats in
transactional binding. This addresses the observed startup failure; it does
not establish CUDA compilation, full-model correctness or performance. The r2
run exited 3 after 7.62 seconds, with no trial record; its owned group and lease
were retired and GPU postflight was idle. See the [run receipt](../evidence/qwen38-antirez-dgxspark/qwen38-model-perf-smoke-20261011-r2/summary.txt).

The next exclusive-model smoke completed the memory plan and exposed a dense
binding mismatch. The instrumented rerun identified
`blk.0.ssm_beta.weight` as GGUF type 0 (F32). The GDN plan and dense dispatcher
already support the original F32 projection format; the binder had incorrectly
required Q8_0. Beta and alpha now bind their native GGUF views, while the
Q8_0 matrices remain Q8_0. The CPU fixture covers F32 beta/alpha, and the
focused strict-C17 test passes normally and under ASan/UBSan. The smoke rebuilt
and linked the CUDA client, but exited 3 at this gate before any inference
trial; its before/after model stats match. The supervisor retired 219 recorded
process identities, reports no remaining owned process or reference client,
and closed the lease. Peak observation was 44 C and 16% GPU utilization during
startup. There is still no PP/TG result. See the [smoke receipt](../evidence/qwen38-antirez-dgxspark/qwen38-dense-source-type-smoke-20261011-r1/summary.txt)
and [binding test](../evidence/qwen38-antirez-dgxspark/qwen38-gdn-native-dense-bind-20261011-r1/summary.txt).

After retaining F32 GDN projections, the first forward reached the MoE
contract and found a second inconsistency: the standalone router contract
already accepts source Q8_0/F32/F16/BF16, while the enclosing MoE planner
incorrectly required Q8_0 for every dense router/shared view. The MoE binding
and planner now preserve all four native formats and account their encoded
byte sizes and alignment. Routed experts remain original IQ2_XXS/Q2_K; no
requantization was added. Focused binder and MoE planner tests pass in strict
C17 normal and ASan/UBSan builds, including F32 routers and F16 shared weights.
The Spark smoke still needs to be rebuilt and rerun against this correction;
no complete forward or performance result is established yet.

The next startup reached forward workspace binding and exposed an ownership
bug: the PLE workspace planner treated `NK/NQ/NC/CW`, already-bound model
weights, as scratch slots and replaced their spans with arena storage. The
planner and binder now skip those four weight slots; a focused fixture asserts
all four spans survive arena binding. Strict C17, ASan/UBSan and the focused
CTest pass (1/1). Commit `4489edf5` records this fix. The subsequent Spark build
completed, passed the original-Q2 memory plan and reached the forward runtime,
where it exposed the decoder profile mismatch described next.

The Spark `qwen38-ple-workspace-smoke-20261011-r2` rebuilt the CUDA benchmark
for SM 12.1 and admitted the 43.295 GB weights with 47.583 GB planned workspace
headroom. It stopped before a trial because the model catalogue and graph
planner correctly validate a 48-layer trunk plus one predictor
(`stored_layers=49`), while decoder validation incorrectly required 48 stored
layers. The JSONL contains only the plan event; model stats are unchanged and
the supervisor retired all 203 owned process identities. Commit `4c4ef50f`
aligns decoder validation to the accepted 48+1 profile; the CPU schedule
fixture covers that profile and rejects malformed layer counts. Focused CTest
passes normally and under ASan/UBSan (1/1 each). The next Spark run passed the
profile gate and exposed the missing GDN scratch bindings below.

The Spark `qwen38-decoder-profile-smoke-20261011-r1` rebuilt successfully and
accepted the corrected profile, then failed forward validation with
`Invalid DeltaNet buffer capacity or alignment`. The workspace planner/binder
had omitted the base GDN temporary spans: K/V/G/BETA/SUMS and prefill-only Q/Y.
They now use byte extents from `lie_cuda_gdn_layout`; the focused workspace
fixture checks every prefill span and verifies decode omits Q/Y. Normal and
ASan/UBSan CTest both pass (1/1). The JSONL still has only a plan event, the
checkpoint stats match, and all 226 owned process identities retired. The next
Spark smoke must verify the kernel buffers; there is no model inference or
PP/TG result yet.

The small-row HC fusion from the reference engine is now adapted to Antirez's
original dense encodings. For rows<=16 with Q8_0 down/up and optional F16
injection, norm/down writes the same BF16 normalized row and F32 logits, then
up/mix consumes the activations without materializing `up_output`; unsupported
formats/shapes retain the existing five-stage path. On DGX Spark (NVCC 13.0.88,
SM 12.1), an isolated CUDA build and CTest pass (1/1); both injected and
no-injection cases match every observable intermediate/output of the separate
Q8_0/F16 path exactly. This establishes synthetic operator parity only, not
full-model numerical qualification or performance. No Antirez Q2 prefill/decode
performance benchmark has run yet.

The existing dense Q8_0 kernel selects a four-row CTA for small-M decode and a
sixteen-row CTA for prefill, reusing each decoded Q8 weight across the row tile.
Added a dedicated CUDA oracle test for M=1/4/15/16/17/33, odd output width, and
both F32 and BF16 results. The local C17 syntax check and Q8 tile-plan contract
pass; the isolated CUDA test also passes on `.158` (1/1) against an integer
oracle. This closes operator correctness coverage only: no model inference or
PP/TG performance benchmark has run.

The grouped MoE prefill candidates now have an explicit Spark GPU qualification
test: it builds the grouped route maps, compares every BF16 IQ2_XXS gate/up and
Q2_K down output to the direct operators, and checks independent expected
outputs including shared-route zeros. Its strict C17 host syntax check passes.
The CPU MoE composer now also checks C1 direct decode against multi-row prefill
dispatch, including one shared route map passed to both projections. The
focused CPU contracts pass 5/5 in Debug and ASan/UBSan. On `.158`, the
dedicated grouped-vs-direct CUDA test now passes 1/1: synthetic IQ2_XXS gate/up
and Q2_K down outputs match the direct operators bit-for-bit, including the
shared-route expected outputs. This is isolated-kernel correctness, not a full
model forward or throughput result.

A C17 interval-colored workspace layout and checked CUDA owner now bind the
decoder's planned GDN, QSA, MoE and PLE temporaries into one contiguous arena.
Same-stream serial layer families share their slots; KV/index caches, recurrent
state/candidates, H/PSS, pinned PLE host staging and sticky statuses remain
caller-owned. The device PLE WORDS plane now has a dedicated extended-lifetime
arena slot spanning its initial H2D upload through the scheduled PLE layer, so
it cannot alias temporaries from earlier layers. Binding stages all 48 mutable
layer descriptors before committing them, checks that owner request capacities
cover each active operator plan, reconnects the
QSA/FFN aliases, and requires every nested operation plus the decoder and PLE
to share the same ordered CUDA queue. QSA tile position/status storage remains
caller-owned and must be supplied before planning. Host contract coverage checks
placement, alignment, alias rules, short arenas, retryable retirement/unpin
failures, transactional binding, stream mismatch refusal, and tile-control
ownership. The focused workspace suites pass normally and under ASan/UBSan;
strict host syntax checks pass. State-bound submit combines active-state
binding, full-forward enqueue and state completion sealing. Its nonblocking
completion poll rejects and discards cancelled or numerically failed windows,
and waits through asynchronous state commit before reporting publication ready.
CUDA compilation, full decoder validation
against a real model, inference, and performance remain unverified.

The active-window state adapter now connects each of the 36 GDN layers to the
current/candidate recurrent and convolution banks, and each of the 12 QSA layers
to the state owner's physical KV, scale, index-key and pooled-cache planes. It
sets each sparse-attention context to the admitted window end, selects DECODE
for one row and PREFILL for multiple rows, and binds the PLE tail ping-pong
banks. The complete-forward binder also connects the active state IDs and row
count to embedding and decoder, then chooses either all H/PSS rows or the final
prefill row for the vocabulary head. It validates the active state ticket,
model/state geometry, shared H/PSS aliases and cache extents before committing
staged descriptors. Host fixtures cover quantized-cache binding, prefill and
decode mode selection, tail-bank parity, both head-row selections, stale tickets
and all-or-nothing refusal; this is contract coverage, not model math. The
active-state PLE stage now derives exact physical table IDs from the current
token/history window and the model's explicit GGUF n-gram vocabularies, offsets
and hash multipliers, then submits the gather in the same call. The caller
controls when to start the stage and owns its row-ID, pinned-output and scratch
buffers. SSD gathering runs nonblocking on an existing bounded LIE I/O queue.
Its callback uses the queue's admitted row-read helper batch by default, with a
ticket retaining the table owner until the result and any H2D loan are
released. After a successful `take_ticket`, the stage result binder verifies the
I/O request, model row geometry and active state generation before attaching
the pinned output to the forward descriptor. The forward composer
validates the gathered BF16 host span and queues a pinned-host-to-device copy
into the PLE WORDS plane on the shared compute stream before token embedding.
Logits remain caller-owned. Five focused host contracts pass normally and under
ASan/UBSan, covering exact planned IDs, active-generation pairing, queue
pressure, pre-submit buffer/alias refusal, ticket/owner retirement and upload
ordering. These checks do not execute model math; the CUDA upload path has not
been compiled or run on Spark.

The multi-row MoE candidate now builds one expert-sorted route map per prefill
batch and reuses it for original IQ2_XXS gate/up and Q2_K down. Grouped CTAs
reuse a decoded weight across four routes and scatter results to original route
positions; single-row decode retains the direct kernel. C17 contracts expose
and validate route-map scratch, with host tests for grouped geometry and scratch
sizing. Strict host compilation and focused fixtures pass. CUDA compilation,
numerical comparison and GPU benchmarks have not run, so no performance gain
is claimed.

The direct dense Q8_0 kernel now uses a sixteen-row tile for M>=16, reusing each
decoded source weight across a larger prefill row group; M<16 keeps the existing
four-row decode/small-batch tile. Its C17 geometry contract and focused CTest
pass. This remains an uncompiled CUDA candidate with no numerical or throughput
measurement.

TensorFold `cscale` is now connected to Qwen4Exp model startup and binding. The
loader decodes original F32/F16/BF16/Q8_0 norm bytes, classifies storage from
the pinned 48-layer mean/median thresholds, and prepares one planned F32 gamma
arena, adding `1.0f` only for centered weights. The raw GGUF tensors remain
unchanged. HC, final-head, four QSA scales per attention layer and all three PLE
scales bind through derived gamma views; arena bytes are included in resident
admission and retired with the weight owner. Focused CTest passes 4/4 and strict
host syntax checks pass. CUDA compilation, numerical comparison and GPU
benchmarks have not run, so end-to-end parity and performance remain open.

On `feature/qwen38-antirez-dgxspark`, the C17 GGUF/Q2 catalogue and raw CUDA
weight owner preserve source encodings, keep PLE file-backed and exclude MTP.
The latest increment completes a C17 forward submission chain: direct lookup
from original Q8_0/F16/BF16/F32 embedding rows into four BF16 streams, the
metadata-ordered 48-layer GDN/QSA scheduler with PLE inserted at its declared
layer, then the final no-injection HC readout and typed vocabulary projection.
The forward composer binds embedding/head weights from the model catalogue and
loaded owner, enforces shared H/PSS and stream loans, and supports either all
rows or the final prefill row. It now queues a device-side OR of embedding, PLE,
all 48 MoE statuses and the 12 separate QSA gate statuses into
`completion_status`, which the session owner can pass to state seal after the
forward. The QSA gate status stays separate because the following MoE kernel
resets its sticky word; otherwise an attention fault could be lost before
commit. Within each MoE, gate/up clears its sticky word once and routed Q2 down
now accumulates faults into that same word without clearing it, so neither
kernel can erase the other's fault before the final OR. The host composition
fixture checks that continuation order. This profile aggregates 98 sources. The composer now clears each of the
36 recurrent GDN status words in stream order before submitting any model work;
the GDN wrapper then scans candidate recurrent/convolution state and the final
output row for nonfinite values. A focused C17 contract verifies the exact 98
status sources and reset-before-upload order. The operation/workspace
descriptors remain caller-prepared; the active PLE stage plans and submits the
SSD gather into caller-owned pinned buffers. State/cache commit, sampling and
publication remain open. These CPU tests do not run model math. Changed C17
sources pass strict syntax; CUDA compilation and Spark execution remain pending.

The newest increment adds a transactional binder for all 48 preallocated
recurrent/QSA operation descriptors. It maps resident GGUF views into both HC
readouts, GDN or QSA projections, the routed/shared MoE and PLE Q8_0 key/value
projections. It checks the metadata schedule and each tensor's original
type/shape/extent before changing any descriptor. Ordinary dense projections
and all five active QSA projections remain Q8_0; recurrent vectors remain in
their F32 source encoding, while GDN convolution/norm and PLE convolution use
TensorFold-compatible derived BF16 runtime views. HC
mixers and float router/scale controls keep their source formats. Only routed
gate/up IQ2_XXS and down Q2_K use Q2. The loader now owns TensorFold cscale
classification and gamma binding; operator workspaces remain caller setup. The six binder/composition CTests pass normally and with
ASan/UBSan. The additional Q2 tile-geometry CTest passes normally and its
standalone fixture passes ASan/UBSan;
LeakSanitizer is disabled for the sandbox rerun because its ptrace restriction
caused the initial invocation to fail before tests started. These are CPU
contracts, not CUDA or model-inference evidence.

The routed IQ2_XXS gate/up and Q2_K down kernels now compute four adjacent
output rows per CTA. Each tile reuses the loaded activation across its output
rows and reduces the launch grid by four for the current 640/2560-wide layers.
The C17 plan reports tiled grid dimensions and CPU tests cover model geometry
plus a partial final tile. The grouped-prefill candidate reuses each decoded
weight across four routes. Neither optimization has been compiled or measured
on Spark, and no throughput gain is claimed.

This increment adds a direct Q8_0 CUDA matmul, a typed Q8_0/BF16 projection
bridge, and a mapper from the validated 48-layer schedule to the shared Qwen
state/cache contract, with profile-specific dynamic-state plan/create wrappers.
The projection bridge also dispatches BF16 matrices to the shared tensor-core
operator and F16/F32 auxiliaries to direct source-format CUDA loads. Dense
Q8_0 bytes are never repacked to Q2 or affine4.

This increment adds a typed direct CUDA projection over the original IQ2_XXS
and Q2_K expert blocks, with a separate C17 buffer/geometry contract and
device status for invalid routed expert IDs. The IQ2 codebook is extracted only
from the hash-verified upstream GGML file recorded by the source manifest.
The operator has a per-route input mode for Q2_K down. A fused IQ2_XXS gate/up
operator now consumes the ten selected experts and emits BF16 SwiGLU
activations, writing zero for the separate shared-expert slot. The router
projects the 512 routed logits and separate shared logit, packs them, and
calls LIE's deterministic top-10 plus shared-sigmoid selector through its own
CUDA target. A C17 MoE enqueue path now composes that routing with the fused
routed gate/up, Q8_0 shared gate/up/down and Q2_K routed down. It preserves all
11 BF16 per-route down outputs plus route weights and logits for the following
grouped hyper-connection write-back, matching the Qwen4Exp source flow rather
than reducing routes early. It requires caller-owned disjoint workspaces on
one stream and leaves outputs unpublished when device status is nonzero. The
FFN C17 subgraph now adds typed HC norm/down/inject/up/mix readout before MoE,
then applies grouped HC write-back with TensorFold's BF16 rounding boundaries
and ordered PSS groups. It consumes Q8_0 and original floating auxiliary
formats without Q2 repacking. The caller zeros device status and retains all
loans through completion. This closes the standalone FFN subgraph; attention/
QSA, recurrent GDN, attention-side HC, PLE, embeddings/head, full model graph
and serving remain open. Grouped/prefill tiling is now wired into the multi-row
MoE candidate; CUDA build, numerical parity and model-scale throughput remain
unverified. The new CUDA sources have not been built or run on Spark. GPU
qualification remains gated by the host lease protocol.

The recurrent GDN branch is now represented by a C17 composition over four
source-typed dense projections, a BF16 projection-row pack, the shared CUDA
GDN chain and the typed output projection. It preserves Q8_0 inputs in place
and delegates convolution/recurrent state ownership to the caller. The branch
supports the existing GDN prefill and decode modes; state commit/replay remains
with the state owner. A single-branch HC write-back now applies the same BF16
injection/residual boundaries and ordered PSS sums used by the routed MoE
write-back. A C17 recurrent-layer entry point now composes attention HC
readout, GDN, single-branch write-back and the full FFN subgraph. QSA attention,
PLE, embeddings/head, layer scheduling/state commit and the full model executor
remain to be connected.

The QSA attention branch is now composed for the 12 attention layers. Five
separate Q8_0 projections (Q/gate, K, V, index query and index key) write
caller-owned BF16 workspaces, then a CUDA pack kernel restores TensorFold's
13,952-column row layout. The C17 path preflights all projections and the
existing QSA preparation, pooling/scoring, selection, attention and gate
contracts before enqueueing; it applies the Q8_0 output projection last and
leaves candidate publication to the caller's completion/status check. The
long-prompt path pools once, then scores/selects/attends in bounded windows of
up to 256 rows using compact attention partials and a sticky tile status. A
preceding sticky status guards all five projections, packing and preparation;
the final gate status guards the output projection. The caller supplies
preprocessed F32 normalization scales, RoPE/cache loans and all scratch. The
QSA arm is now composed as a full attention decoder layer: HC readout, QSA
attention, single-branch HC write-back and the existing FFN/MoE subgraph. Its
C17 wrapper verifies shared rows, stream, H/PSS, injection and branch loans,
keeps live HC state clear of QSA scratch, and carries the attention gate fault
as sticky status through both HC write-backs and FFN MoE. The 48-layer decoder
scheduler now invokes this arm in metadata order, and the forward composer
submits it with the recurrent arm and the scheduled PLE stage. Dense weights
stay in their source encodings; the Antirez dense
quantized matrices remain Q8_0, while Q2 formats remain confined to routed
expert tensors. A strict C17 syntax check (`-Wall -Wextra -Werror`) passes for
the Qwen4Exp catalog, CUDA-facing C contracts, state/weight owners and GGUF
reader. It found and removed one provably redundant overflow comparison in the
GDN extent plan. CUDA kernel compilation and Spark execution are still pending;
this host check establishes neither CUDA compilation nor numerical parity.

The validated Qwen4Exp PLE metadata now translates into LIE's shared physical
n-gram planner, preserving the source order, multipliers, head vocabularies and
offsets, plus EOS. A PLE table owner now keeps the single 320,001,536-row BF16
GGUF tensor on SSD and gathers selected rows through the shared Spark SSD row
reader: unique rows, adjacent runs up to 1 MiB, bounded parallel dispatch and
inverse restoration to TensorFold's original selection order. Its plans
admit per-window output/scratch before opening a random descriptor; it creates
no worker and does not map or preload the table. The reader and one-plane
extension build as C17, and the host row-read fixture passes normally and under
ASan/UBSan. The CUDA PLE composition now accepts the gathered BF16 rows,
applies the original Q8_0 key and value projections through the guarded dense
path, reuses LIE's PLE gate and dilated convolution, and writes its output tail
to a separate candidate loan. Its C17 contract rejects non-Q8 dense projection
weights and requires the legacy packed-QMM descriptors to be empty. The PLE
table remains SSD-backed; this composition neither reads the full table into
host memory nor changes dense model-weight encoding. The asynchronous
two-slot/future pipeline, pinned BF16 device staging, tail state commit and
insertion before the scheduled layer remain open. CUDA compilation and Spark
execution are still pending.

The import had replaced the shared MLX n-gram object API with the Antirez
explicit-vocabulary planner. Both now coexist in `lie_qwen_ngram`; Antirez's
64-head constants are separate from the shared 448-head bound. The existing
Qwen n-gram golden test now also checks explicit Antirez row IDs, EOS history
and no-write-on-refusal. It passes normally and under ASan/UBSan. Decoder
encoding enum names are now namespaced so they do not collide with
Safetensors' `lie_weight_dtype` values. The targeted Qwen metadata/PLE table
libraries build, and changed C17 sources pass strict syntax checks. The full
portable all-target build still exits 1 in the legacy CUDA serial contract:
its public headers lack the `lie_sampling`, cache-policy and grammar runtime
types consumed there. The command and compiler output are retained under
`evidence/qwen38-antirez-dgxspark/host-core-build-2026-10-11.*`. This host is
x86_64 and has no `nvcc`, so it cannot compile the Spark CUDA target here.

## EOS and headless-terminal investigation — October 10, 2026

The owner prioritizes premature EOS and the C1 terminal failure; C2/C4 and
prefetch GPU qualification are deferred. A local paired transport replay
reproduces the large-heredoc deadlock with official asciinema 2.2.0. The same
bytes arrive intact with 2.4.0 or without recording. An explicit original-Harbor
profile disables optional recording while preserving model/task/verifier
configuration. Its end-to-end task gate remains open; no new task score is
claimed. See the [transport receipt](development/validation/headless-recorder-local-2026-10-10.json).

The completed `.157` [EOS factorial diagnostic](development/validation/q2-eos-frontier-gpu-2026-10-10.json)
shows that identical saved physical IDs choose immediate EOS after a 9475-token
prefill boundary and choose text without that split. Full matched-frontier
cache/restore logits and tokens are exact. State diagnostics now retain first-frontier top logits and
actual terminal IDs; focused ASan/UBSan/LeakSanitizer controls pass. No EOS mask,
benchmark source modification, merge or push is part of this checkpoint.
The subsequent [activation diagnostic](development/validation/q2-eos-activations-gpu-2026-10-10.json)
reproduces both full-logit hashes and locates the first difference at layer 3
attention; layers 0–2 are exact. Its original-weight window is also strongly
closed. Query-isolated WMMA removes the split difference but still chooses EOS,
so that candidate is rejected. The subsequent
[F32 attention control](development/validation/q2-eos-f32-attention-gpu-2026-10-10.json)
has exact full/split activations and logits for both physical tokenizations and
starts nonempty output. All nine fresh/restore/capture-only arms emit the same
16 tokens. This is a reproduced numerical repair, not a full task quality result.

The source recipe now selects F32 prefill attention by default through
`LIE_QWEN_F32_PREFILL_ATTENTION`; OFF preserves the former comparison path.
Build provenance and SSD identity bind this precision choice. KV storage,
scalar decode and EOS policy are unchanged. Canonical executable qualification,
the matched PP/TG cost and original headless task gate remain open.

## Bounded next-chunk lookahead — October 10, 2026

The core now hints the next known prompt chunk before consuming the current
prepared chunk. C17 derives its n-gram history from the parent's copied tail,
retains a future revision and promotes only the exact next demand. Live history,
the pinned numerical buffer and the single inference owner are preserved.
The same bounded reader/stage pool handles both chunks; there is no new thread.

Current peer demands take priority, immediate cache/steering boundaries stop
lookahead, and runtime chunk changes still affect only later jobs. Restore,
cancellation and a failed parent retire dependent hints; issued I/O remains
charged and late errors are reported after the sequence has closed.
The next phase clock starts on demand/promotion, so speculative I/O overlapping
the preceding chunk cannot inflate summed PP time. Preparation bytes/waits
include hints; promotion does not count as another read.

Preparation ABI is now 3; info ABI 1, numerical execution and persisted state
contracts are unchanged. The [host receipt](development/validation/qwen-lookahead-host-2026-10-10.json)
records ASan/UBSan controls, actual command exits and the production row consumer
with order-3/EOS history. Expanded steering checks exposed an older fixture
assumption that every pair of short MTP replies must batch. The previous worker
reproduces that failure. Controls now cover both fair and sweep scheduling,
retaining the explicit simultaneous-row assertion under sweep.
These CPU fixtures do not establish GPU parity or a
prefill speedup. Full-model continuation/cache/restore, C2 drift, R3 device
completion and the default corpus-walk migration remain open. No Terminal Bench,
GPU workload, merge or push was performed.

The subsequent [local gfx1151 build](development/validation/reactive-prefetch-halo-build-2026-10-10.json)
compiles and links the provider, server and benchmark from `ac40d155`, including
the complete optimized Q2 composition and its separate MMQ archive. Model-free
build identities and ELF dependencies pass inspection with GPU visibility masked.
This supplies candidate executables for the original-weight gates above; no
remote stage or GPU admission occurred.

## Qwen preparation connected to the core — October 10, 2026

The actual Qwen n-gram reader now implements the shared owner's preparation
capability. C17 retains exact physical tokens/history, authoritative sequence
generations and revisions, and bounded plans. Restore and other mutations
invalidate stale plans. Cancellation frees sequence references immediately but
retains issued I/O storage through completion and reports late read failures.
Empty-reader geometry is checked before enabling the capability; permanent
allocation failures cannot become endless capacity waits.

Preparation ABI 2 adds owner-published accounting. API, Prometheus, human-readable
logs and core bench expose the same read/byte/memory counters. Observed wait
includes planning and dispatch delay and can overlap GPU work; core phase-union
and executor-service timers remain distinct. No inference thread is added.

The [host receipt](development/validation/qwen-preparation-host-2026-10-10.json)
retains focused sanitizer tests, independent pristine and bound-consumer oracles,
ON/OFF host syntax checks and actual failures. Provider verification also had a
stale sampling inventory count (129 versus 135 actual inputs) and obsolete
synthetic manifests; both are corrected without weakening hash/refusal checks.
These are local CPU checks, not original-weight or performance qualification.
The later lookahead slice is recorded above. GPU continuation/cache/restore,
C2 numerical drift and R2/R3 executor ownership/completion remain open. Default corpus-walk remains direct
backend; only the core suite traverses this path. No new Terminal Bench run,
GPU job, merge or push was performed.

## Core preparation readiness and retirement — October 10, 2026

The C17 inference owner now supports optional nonblocking preparation tickets.
Pending reads leave other jobs runnable; completion joins the existing poll
set. Cancellation detaches the sequence, retains independent I/O buffers and
drains them before model close. Late I/O failure remains observable. The owner
stays a single thread. Chunk frontiers remain immutable through preparation.

The overlap ledger is integrated for this capability: per-job elapsed time
includes preparation, while core PP counts the interval union once per completed
cohort. Pending phases make rates unavailable rather than hiding I/O. Serial
execution diagnostics remain separate. API, stdout and Prometheus share this
ledger; throughput ABI is 2 and diagnostics ABI is 3.

The live HTTP control also exposed stale monitor validation: three intentional
unavailable loop gauges were rejected, the inventory was capped at 32 instead
of the registry's 64 families, and newer counter families were not recognized.
These are corrected with strict negative parser controls. Newly added
preparation indicators initialize to finite zero even without a loaded model.
Shutdown checkpoint capture still records the last completed frontier after
detaching a pending preparation; retained I/O drains independently.

The [host receipt](development/validation/core-preparation-host-2026-10-10.json)
retains sanitizer controls and command exits. At this earlier checkpoint Gufo
returned unsupported and used its existing synchronous path. The model binding
and subsequent lookahead are covered above; original-model qualification remains
open. No GPU use, Terminal Bench restart, merge or push occurred.

## Refuse known unrepresentable schema strings before inference — October 10, 2026

Core input admission and shared tool-format selection now reject schemas
containing decoded U+0000. The previous literal/enum case could reach grammar
construction even though semantic output and tool history cannot represent its
value. Refusal preserves caller output, creates no sequence and performs no
prefill/decode. Escaped backslash text remains valid; schemas are not rewritten.

Five focused CTest controls pass ASan/UBSan/LeakSanitizer, including an
independent decoded-JSON oracle, bounded spans, nested keys/values, direct core,
rendering and both C17/compatibility sampler bindings. The
[host receipt](development/validation/schema-nul-admission-host-2026-10-10.json)
retains commands and source hashes. Generic string output can still produce
U+0000; complete support needs length-aware output/history and transport changes.
This partial compatibility fix is unrelated to the unproved r9 terminal cause.
No GPU test, benchmark modification, merge or push occurs.

## Headless-terminal r9: locate the first stuck observation — October 10, 2026

Read-only evidence analysis finds a 27,343-byte heredoc before 91 identical
terminal observations. The HTTP history and parsed tool argument match byte
for byte; literal `\x13` text is not an XOFF character. The frozen installed
Harbor selects `paste-buffer`; its inspected base64 construction preserves the
payload in a command recorder. No generated command was executed, no terminal
or benchmark replay was started and no harness was modified.

The [offline receipt](development/validation/core19-r9-headless-offline-2026-10-10.json)
records hashes, checks and limits. Actual PTY delivery/pane state remains
unobserved, so this is a narrowed failure investigation, not a proved repair.
The one failed decode belongs to final deadline cancellation. R9 remains
closed with eight passes, one timeout and ten unattempted tasks.

## Overlapping preparation timing prerequisite — October 10, 2026

A bounded C17 interval ledger now distinguishes the union of active work from
the sum of per-request elapsed times. It retains failed/cancelled intervals,
refuses stale tickets and detects invalid clocks and overflow. An independent
coverage oracle and serial-throughput controls pass ASan/UBSan/LeakSanitizer;
the existing worker/API timing contract still passes. See the
[host receipt](development/validation/work-clock-host-2026-10-10.json).

At this earlier checkpoint it was only a tested timing primitive.
The owner integration above now uses it for the optional preparation capability;
the later Qwen binding above publishes preparation wait separately from owner
service, binds row completion wakeups and preserves authoritative sequence and
restore identities. Earlier qualified Gufo binaries keep their recorded clocks.
No model inference, GPU test, merge or push was performed for this slice.

## Original Mini r9 closed at the first failed task — October 10, 2026

Eight original Core-19 tasks passed. The ninth, `headless-terminal`, reached
Harbor's unchanged 10,800-second agent deadline with reward zero; ten tasks
were not attempted. The traceback cancels an outstanding model request but
does not establish the cause of the long agent run. The original harness,
tasks and verifier were unchanged. Independent review verified 1,411 collected
files; owned workloads, containers and the five original leases are retired.
No new run has started. Retained local evidence is
`evidence/halo-original-core19-q2-full-20261010-r9/{independent-review,watcher-result}.json`.

## Retain prepared rows independently of executor scratch — October 10, 2026

The C17 staging pool now retains two immutable row plans with a 64 MiB budget.
Model/sequence/generation/revision/frontier keys and actual row IDs must match
before a single consumption loan is issued. Cancellation makes a ticket stale
without freeing buffers still used by I/O. Allocation refusals, I/O errors and
destructor draining retain their actual outcomes; a separate reader slot stays
available to required reads. The reader worker count is unchanged.

The private Qwen binding can explicitly select a ready plan, copy it into the
existing pinned staging address and retire it through `WaitRead`. Mismatches
refuse without silently launching a replacement read. The normal path remains
available. This is an implemented consumer binding, but automatic next-chunk
submission and owner wakeup handling are not yet wired into `worker.c`.
Authoritative sequence-generation tracking, cancellation/restore integration
and canonical PP timing must be connected together in that next step.

Three focused tests pass ASan/UBSan/LeakSanitizer, including the pristine and
bound consumers, exact F32 values, held I/O, required-read progress, stale
identity/rows, injected allocation/read failures and destruction while a real
read is held. The [host receipt](development/validation/row-stage-host-2026-10-10.json)
retains commands and limits. No GPU/model/performance claim is made; the frozen
original Mini r9 executable and harness were unchanged.

## C17 n-gram planning and bounded row I/O — October 10, 2026

The transitional provider now calls a C17 physical-row planner and a reusable
C17 row reader. Hashing preserves EOS/history boundaries and chunk partitions.
The reader owns bounded tickets, compressed-row caching, deduplication, demand
priority, selective pool wakeups and eventfd completion. Cancelling an issued
read retains its output borrow until collection; shutdown joins its own readers.
BF16/IQ4_NL expansion preserves the pinned F32 bytes without model forward.

The production binding and independently pinned original path pass CPU oracles:
666,144 physical row IDs, all 65,536 BF16 patterns, every F16 scale with all
IQ4_NL codes, and synthetic cached/direct-I/O gathers. Delayed reads, allocation
and I/O failures, priority, stale tickets and retirement pass sanitizers. The
[host receipt](development/validation/ngram-reader-host-2026-10-10.json)
retains commands and the initial compiler failure. The new build option
`LIE_C17_ROW_READER` defaults ON; OFF retains the original provider path.
Matching provider and consumers must rebuild together. The complete optimized
Q2 numerical recipe is unchanged.

This completes the local row-preparation prerequisite, not the core's pending
GPU execution contract. The compatibility `WaitRead()` still blocks; next-chunk
staging, sequence/restore identity checks, GPU lifetime and actual core wakeup
integration remain in G4/R2/R3. No original-model or performance claim is made.
Original Mini r9 continues on its frozen executable and unchanged harness.

## Shared tool format reaches request execution — October 10, 2026

The core, Qwen renderer and transitional sampler now use one C17 tool policy.
Entirely strict, representable tool lists select native calls. Other strict
schemas keep full JSON constraints; mixed lists preserve each strict schema.
Required/named non-strict calls constrain the envelope and selected name,
while complete argument validation remains mandatory. Optional non-strict
text generation retains its previous behavior.

Host checks exercise the actual renderer, greedy sampler and complete/streaming
parser in both C17 and compatibility modes. Separate core controls verify
required/named dispatch, and a deliberately faulty provider keeps testing final
validation. Qwen rendering options advance to ABI 2; executor/request and
persisted cache layouts are unchanged. The public output header now exposes
C linkage to C++ consumers. Commands, sanitizer results and initial failures
are retained in the [qualification receipt](development/validation/native-tool-format-host-2026-10-10.json).

This activates supported native generation in local source. Broader native
schema shapes, image literal protection and original-model continuation remain
open. Escaped NUL in JSON arguments also needs alignment with the semantic
parser's NUL-free contract. Original Mini r9 uses its frozen runtime; this
checkpoint changes neither the running server nor the benchmark.

## Native tool factories reach the sampler — October 10, 2026

The private provider now exposes thin parameter/envelope factories over the C17
frontend and composition APIs. The existing C17 caches retain their compiled
programs. A C17 byte key includes every model delimiter and the reserved marker;
parameters compiled for a different syntax, or for JSON objects, cannot be
mixed into a native envelope. Schema strictness remains unchanged.

The CPU fixture passes 2,058 token-prefix checks and 2,041 actual greedy sampler
draws, with invalid continuations ranked above valid tokens before masking.
It covers EOS, vocabulary pieces, required/automatic/parallel calls, reasoning,
copied-state rollback, concurrent cache access and use after eviction. Two
pristine/fallback JSON witnesses remain byte-identical. All three tests pass
ASan/UBSan/LeakSanitizer; [commands and limits](development/validation/native-tool-provider-host-2026-10-10.json)
are retained. No GPU or performance result is inferred.

At this checkpoint the factories were ready for request-format selection.
`lie_sequence_constrain` and chat rendering still selected the JSON path; changing
them together, broader native schema shapes and original-model qualification
remain open. Original Mini r9 continues on its frozen runtime.

## Align reserved tool markers and JSON output — October 10, 2026

The native parameter compiler and model declaration now distinguish framing
from the reserved unquoted close marker. Qwen's complete and incremental output
parsers skip `</parameter>` inside quoted JSON values, respecting escaped quotes
and backslashes. Raw strings exclude the reserved marker; finite and predicate
paths agree even when a marker overlaps the value/framing boundary. Tool-syntax
ABI 2 adds the model-owned marker; the lexical state stays 24 bytes.

Seven focused core/schema/HTTP tests pass with ASan/UBSan/LeakSanitizer. The
native fixture adds 6,141 exhaustive marker/framing cases, typed values with
quoted tags and append-only JSON reconstruction at every byte boundary. An
isolated build with the previous parser reproduces the typed-value failure.
The [receipt](development/validation/native-tool-reserved-markers-host-2026-10-10.json)
retains actual commands and exits. These are CPU parser/ownership controls;
native provider selection, broader schema shapes and model qualification remain
open. The active original Mini r9 remains on its frozen executable.

## Native tool grammar construction and argument fixes — October 10, 2026

G2 now has shared C17 APIs for model-declared envelopes and typed parameter
blocks. The same schema frontend validates strict requirements, numeric and
container constraints, string lengths/patterns/formats and finite values.
Small objects permit any parameter order without duplicates. Larger objects
retain bounded schema order. Unsupported shapes refuse explicitly; no loose
schema fallback or HTTP/model-name switch is added.

The delimiter-aware raw string predicate retains the existing Unicode/string
policy in a fixed 24-byte state. It preserves literal quotes, backslashes and
controls across token boundaries. A Qwen syntax declaration and an independent
alternate-format fixture use the same construction code. These APIs are not
yet selected by `lie_sequence_constrain`: the provider still uses the previous
JSON tool grammar and guidance. Native output parser alignment for all reserved
delimiter spellings, root references/unions and the provider's common format
selection must be completed before changing that path.

Integration fixtures also reproduced two existing output-parser bugs: a literal
`<tool_call>` inside a string was refused, and a final CR was lost with LF
framing. Both are corrected in the core, including append-only streamed JSON
arguments. The original and isolated legacy-parser failures are retained.
Eight core/schema/HTTP controls and two pristine/fallback provider comparisons
pass ASan/UBSan/LeakSanitizer; the native test includes 245 injected allocation
failures and exact value reconstruction at every UTF-8 split. See the
[host receipt](development/validation/native-tool-grammar-host-2026-10-10.json)
for actual commands, failures and limits. This is CPU qualification only.
Original Mini r9 continues on its frozen executable and unmodified harness.

## Literal prompt content and cache continuation — October 10, 2026

The default C17 Qwen text path now marks literal message, reasoning, tool-result,
definition and argument content. A shared C17 planner disables special-token
matching only for spans containing actual vocabulary spellings. Ordinary
history keeps its existing BPE merges. No hardcoded model-name rule is added to
the HTTP layer or core scheduler.

Review also found that textual cache rebasing could turn a literal suffix back
into control tokens. The core now checks cached control IDs and byte positions,
copies the prepared suffix, and tokenizes only a partial ordinary token when a
checkpoint ends inside it. Compatible noncanonical BPE prefixes remain reusable;
incompatible framing falls back to the prepared physical prompt. RAM and SSD
use the same check. Exact physical prefixes need no extra vocabulary inspection.

Thirteen focused CPU tests pass with ASan/UBSan/LeakSanitizer, including the real
pinned tokenizer with synthetic vocabulary, 11,796 pristine renderer cases,
ten RAM/SSD rebase cases, semantic events and HTTP. The previous worker fails
the new physical-ID regression; its actual failure is retained with initial
build/fixture corrections in the [receipt](development/validation/literal-prompt-cache-host-2026-10-10.json).
Both adapter configurations pass syntax checks. This is a local G2 prerequisite,
not completion of native constrained tool grammars or original-weight validation.
Image rendering and the legacy OFF renderer are unchanged. Original Mini r9
continues on its frozen binary; no task runner, GPU job or remote build changes.

## Correct long reasoning markers in grammar construction — October 10, 2026

The model-format API added at `b1c69c2d` admits 64-byte markers, but its grammar
builder retained work buffers sized for the old 11-byte tool prefix. A new
12-byte fixture reproduces an out-of-bounds transition access under UBSan.
Admission and both buffers now use the same public 64-byte bound.

Six focused core/HTTP controls and two pristine/fallback grammar and cache
comparisons pass with sanitizers. Lengths 1, 8, 11, 12, 13, 63 and 64, overlapping
prefixes, copied marker lifetimes and partial-construction work-budget refusal
are covered. The [receipt](development/validation/reasoning-marker-bounds-host-2026-10-10.json)
retains the original exit8 and the corrected checks. The frozen Qwen benchmark
uses an 8-byte marker; this finding does not establish a cause for its anomalies.
Native constrained tool arguments remain a separate open integration.

## Gufo functional updates in the shared C17 path — October 10, 2026

G1 and the CPU part of G3 are implemented locally. Qwen now renders late
system/developer instructions in stable leading order, preserving tool results,
reasoning and original media indices. Chat/Responses keep split assistant calls
together across those instructions. The sampler accepts `top_p=0`, merges sorted
penalty counts and skips only vocabulary blocks whose bounds prove they cannot
change selection. The APIs agree on nullable standard controls and identify
invalid numerical fields; repeat/DRY defaults remain neutral.

The C17 sequence policy now checks completed prefill identities, geometry and
exact retained position before success publication. Invalid inference batch
descriptors refuse before row access. Fifteen focused core/API CTest controls and
five provider-host controls pass with ASan/UBSan/LeakSanitizer. The renderer
passes 11,796 pristine byte/refusal cases; complete distribution, draw, history
and RNG witnesses match the reference on the shared domain. The new zero boundary
is checked separately because the old upstream reference rejects it. Native and
fallback adapter syntax checks also pass. Initial parser-oracle and fixture-link
failures remain in the [host receipt](development/validation/gufo-functional-host-2026-10-10.json).

This is local CPU qualification. R9 remains on its frozen executable and original
Mini/Harbor. Native constrained tools, actual asynchronous prefetch, GPU numerical
and state ports, and C2 parity remain open in the [roadmap](BACKEND.md#current-roadmap).
No model payload, GPU run, remote build, merge or publication is part of this slice.

## Roadmap refreshed against Gufo main — October 10, 2026

The [current roadmap](BACKEND.md#current-roadmap) now lists seven concrete
upstream integration groups: message ordering, native constrained tools,
sampling, reactive prefetch, numerical prefill, checkpoint ownership and MTP
replay. The audit pins Gufo `a41e88da` against base `f783fedb`: 99 commits and
331 changed paths, with focused code review rather than inherited qualification.
The [portable audit](development/validation/gufo-main-roadmap-audit-2026-10-10.json)
records full pins, source identities and the implementation gaps.

The plan retains premature EOS, optimized C2 divergence, executor ownership and
the corpus-walk migration through the core. It adds bounded I/O completion and
retirement to the [prefetch slice](INFERENCE-REACTIVE.md#next-chunk-prefetch-in-the-shared-core),
preserves the Q2 optimization chain and leaves other agents' projects outside
this queue. The README now uses a stable roadmap link; historical dated links
remain valid. This update changes documentation only. Original Mini r9 and its
frozen binary continue unchanged; no GPU run, build, merge or push is performed.

## Model-declared reasoning formats — October 10, 2026

The correction branch adds a bounded C17 model description for reasoning
opening text, the channel-close marker and the complete forced suffix. Both
physical usage accounting and semantic events copy it at admission. The
stream decoder is now shared code rather than a Qwen module; the Qwen renderer
and provider consume the same declaration. Inconsistent closing token IDs
refuse before sequence creation or prefill. The C17 grammar builder also
accepts a model-supplied marker; its existing Qwen compatibility call remains.

Twelve focused CTest checks pass with ASan/UBSan/LeakSanitizer, including
alternative/UTF-8/max-length markers, every byte split, copied lifetimes,
AR/MTP, RAM reuse, structured output, HTTP and unavailable-provider refusal.
All 11,028 pristine Qwen renderer byte/refusal cases remain exact. Both native
and fallback adapter syntax checks pass with GPU visibility masked. Initial
fixture/link failures and the sandbox LeakSanitizer refusal are retained in the
[host receipt](development/validation/model-reasoning-format-host-2026-10-10.json).
There is no new model or GPU qualification. Decoder ABI 2 requires rebuilding
its consumers; full message/tool rendering remains model-specific and there
is no arbitrary-template file/HTTP override. The already admitted r9 continues
with its frozen `c9f686f7` executable and original Mini/Harbor.

## Original Mini r9 started with the qualified correction — October 10, 2026

R9 is admitted on `.157` at **08:00:40 UTC** after all three exact peer
declarations, with all five original FDs acquired before staging. It reuses the
existing original Mini/Harbor installation. The API probe and doctor pass;
`break-filter-js-from-html` starts as task 1/19. C1, RAM4096, output16384 and
reasoning8192 match r8; repetition/DRY remain neutral. CPU ceiling is explicitly
100 C. The independent observer reports each task and collects/closes/releases
the window after completion or the first failure. This is a
[start receipt](development/validation/core19-q2-r9-start-2026-10-10.json),
not a completed-suite result.

## Q2 corrections checked on the Halo GPU — October 10, 2026

Source `c9f686f7` passes the admitted `.157` C1 core/cache/state checks and seven
cold HTTP diagnostic requests. Neutral 8K output remains identical to the
qualified optimized provider; the RAM repeat reuses all 8192 tokens. Fresh,
restored and capture-only SQLite arms have identical full logits and outputs.
All three pairs stop without emitting a token, so premature EOS remains open.

The long HTTP replay now completes the three-token reasoning suffix and stops
with three commands accepted by the retained original Harbor parser. The old
server instead reaches 10,240 tokens with unparseable repetitive text. DRY
removes the exact repetition episodes in this selected replay, but still uses
the reasoning ceiling; task quality and general loop prevention are unproven.

The first cold 8K prefill records **684.29 token/s**; the next fresh prefill,
used as the RAM warmup, records **1521.91 token/s**. Decode records 27.45–27.94
token/s. These ordered samples are not a statistical performance comparison.
CPU/GPU peaks are 86.5/84 C with the explicit CPU ceiling at 100 C. All 97
collected files verify; review, workload closure, five-FD release, external
retirement checks and three notices complete. No Mini task runs in this window.
The [receipt and raw evidence](development/validation/q2-corrections-gpu-2026-10-10.json)
retain exact inputs, output IDs, rates, parser checks and remaining limits.

## Compose sampling corrections with the r8 core — October 10, 2026

The sampling branch now includes the runtime corrections from `b4ecfc87`,
retaining inherited reasoning ceilings, whitespace-only completion observations,
request/physical-ID witnesses and matched state-capture controls alongside
repetition/DRY and complete reasoning-close sequences. A new boundary regression
finds one additional refusal: an inherited cap shorter than a model's full close
sequence. It now disables forced closing for that request; explicit incompatible
client budgets still fail. No answer or EOS is fabricated.

Seven focused CTest checks pass under ASan/UBSan/LeakSanitizer after composition:
reasoning, completion observations, core OpenAI controls, lifecycle, state
capture and HTTP AR/MTP. The reasoning fixture covers both 8- and 11-ID closing
sequences, caps below/equal/above the sequence length, short output limits and
reactive cancellation/credits. The prior assertion failure is retained in the
[composition receipt](development/validation/penalties-r8-composition-2026-10-10.json).
Provider archives compile locally for gfx1151 with GPU visibility masked,
including the complete optimized Q2 chain and MMQ. No GPU or model runs here.
Server and benchmark executables are linked from source `c9f686f7` and retain
matching build identities. Model-free `--build-info` exits 0 for both; ELF
dependency names match the saved r8 binaries, without establishing remote
runtime compatibility. The [linked-build receipt](development/validation/penalties-halo-build-2026-10-10.json)
binds exact executable/provider hashes and CPU observations (peak 85.5 C).
Original-weight suffix/penalty quality and cost, early EOS and C2 parity remain
open; malformed prompt-only JSON is not repaired by this host qualification.

## Original Mini stopped; bounded-reasoning and replay diagnostics — October 10, 2026

At the owner's request, r7 closes during its first task without a verifier
receipt. Collection/review and all five original lease releases pass; three
peer notices complete at 22:02:59 UTC on October 9. Strong closure is `a92f503d`.
The interruption is not a failed or successful task score.

Inherited reasoning caps now fit smaller request limits. Completion ABI 2
separates whitespace-only answers from byte presence across core/API/Prometheus
and readable logs. Optional HTTP request witnesses retain original bodies and
physical prompt/output IDs without modifying the reference client. State
qualification adds matched non-aligned frontiers and an in-place capture control.
Seven native tests pass normally and with ASan/UBSan/LeakSanitizer, including an
injected mutating-capture failure. [Host receipt](development/validation/core19-r8-host-corrections-2026-10-10.json).

Original-model qualification and a new Mini restart are pending. The next run
uses an explicit 8192-token reasoning ceiling inside 16384 total tokens, unchanged
DS4 text-prefix caching and report-only loop detection. This bounds length
exhaustion; no early-EOS causal repair or C2 parity is claimed.

## Complete model-declared reasoning close — October 10, 2026

The core used to stop forcing as soon as its byte parser saw `</think>`, even
when the provider declared trailing separator tokens. It now completes every
declared physical ID on the existing reactive decode path, one accepted token
per dispatch, before resuming MTP. Consumer credits, cancellation and other
active jobs retain their normal behavior. The Qwen provider obtains
`\n</think>\n\n` from the owned C17 chat renderer; the scheduler has no
model-specific close IDs. Output/forced counts include the entire sequence,
while post-close separators belong to answer usage.

A new regression fails on the previous core and passes after this change.
Four focused CTest checks pass under ASan/UBSan/LeakSanitizer, covering AR and
synthetic MTP, cold/hot cache, minimum budget, natural early close, logprobs,
JSON whitespace, cancellation at the marker, paused tail credits and peer
progress. The pristine Gufo oracle passes 11,028 renderer byte/refusal cases;
normal prompts remain byte-identical. Its stale reasoning-options initializer
is also corrected. Adapter syntax checks cover the C17 and fallback renderers.
The [receipt](development/validation/reasoning-suffix-host-2026-10-10.json)
retains baseline failure, initial build refusal/failure and source hashes.

This is a proven core contract repair with CPU fixtures. No model, GPU, remote
build or active Core-19 profile is changed. Original-weight forced-close
quality/cost, early-EOS empty responses, prompt-only JSON failures and C2
numerical drift remain separate qualification or diagnosis tasks.

## Shared-core repetition/DRY controls — October 10, 2026

The optional C17 DRY sampler and repetition controls now reach the provider
through the shared generation contract. Server CLI defaults, direct-core
policy/request overrides and Chat/Responses use the same values; fixed-size
strings are copied at admission. CLI spellings match the pinned llama.cpp
reference. Default repeat=1 and DRY=0 preserve existing selection. Frequency
and presence retain LIE's existing generated-only semantics. This is soft
suppression, not a hard consecutive-sequence ban or a repair for empty/JSON
answers.

Thirteen focused native CTest checks pass under ASan/UBSan/LeakSanitizer, covering
parser errors, policy inheritance, state ownership, history, dense/compact
sampling, core OpenAI/reasoning, provider provenance and native benchmark reports.
Eleven provider host checks pass under the same sanitizers: complete neutral
probability/RNG/history/compact witnesses match independent pinned Gufo and
C17-OFF controls; enabled DRY covers greedy, grammar, logprobs, clone/reset and
synthetic MTP, while C17-OFF explicitly refuses it. Normal CPU sampler/core/
parser checks and the composed adapter syntax check also pass. Native reports
record all penalty controls and refuse mismatched comparisons; historical
neutral reports normalize compatibly.

Generation/request/policy ABI is 4/11/3; dense/ranked sampler ABI is 2.
Provider receipts bind the exact DRY recipe and 129 owned sampling files.
The [receipt](development/validation/sampling-penalties-host-2026-10-10.json)
retains commands, source hashes, initial failures and temperature observations.
One check is refused before launch at 94.25 C, then passes later; no thermal
termination or tuning occurs. There is no GPU run or remote build, and the
live original Core-19 configuration remains unchanged. Enabled-penalty quality,
cost, actual cache/MTP behavior and the C2 numerical drift require later gates.

## Completion observations and corrected prefill clocks — October 9, 2026

Core prefill timing now excludes the metadata gate and begin-trace publication,
matching decode's executor-only interval. A synthetic-clock regression covers
the trace-enabled path. Full configured chunks and remainders receive separate
weighted rates from the same canonical ledger; this is diagnostic accounting,
not a demonstrated inference speedup.

Additive core/job completion snapshots record the selected terminal ID when
available, reasoning-open/close state, partial marker bytes and answer presence.
Immediate EOS, unclosed reasoning and closed-but-empty output are distinct.
`--debug-completions`, `/actuator/llm.completions` and Prometheus use these same
observations. Latest record retention is bounded; counters include all jobs.
The provider recipe and scoped observer header are hash-bound; only three
observational edits differ from the previously composed optimized engine.

Eight focused CTest checks pass normally and with ASan/UBSan/LeakSanitizer,
including AR/MTP HTTP, shared API/Prometheus counters, terminal scope isolation,
physical output accounting, timer/trace exclusion and provider provenance.
Adapter and composed engine syntax checks pass without GPU access. The
[receipt](development/validation/completion-prefill-host-2026-10-09.json)
preserves initial compiler errors and sandbox socket refusal as well as final
results. No model load, remote build, .157 lease or GPU job is performed.
Original-model observation/overhead and the empty-reply cause remain open;
generation, sampling and consecutive-sequence suppression are unchanged.

## Core-19 stopped by owner; Q2 prefill rechecked — October 9, 2026

The owner ends the original Mini r6 run after two verifier passes:
`break-filter-js-from-html` and `fix-ocaml-gc`. The third task, `pypi-server`,
is interrupted; sixteen tasks never start. This is two completed receipts,
not a completed Core-19 suite. Session exit 1 records the requested interruption;
independent review exits 0. Process groups, containers and all five lease FDs
are retired, and three final notices finish at 19:53:51 UTC.

The subsequent unchanged Q2 `lie-bench` recheck measures **1588.45, 1515.70,
1500.85 and 1487.92 prefill token/s** at 2K/4K/6K/8K, with 2048 new tokens
per point. The 8K point is below 1500. Decode measures 27.53–27.98 token/s.
All four output sequences and prefill/decode logits hashes match the earlier
optimized walk. CPU peaks at 80.5 C. Review, strong closure, five-FD release
and three final notices finish at 19:59:09 UTC. No GPU window remains active.
The [receipt and raw results](development/validation/q2-prefill-recheck-and-core19-close-2026-10-09.json)
bind the two runs, original source/binary identities, timing and closure.

The API rejected-field correction, shared C17 sequence admission and token-loop
diagnostics are applied after that baseline. Their implementation is unchanged
from the focused normal/sanitized CPU checks below. The GPU results qualify the
baseline binary, not these later changes. Default loop mode remains REPORT;
consecutive-sequence suppression during sampling is not implemented. Empty
answers, exact terminal-token observation, C2 drift and the remaining agent
prefill gap remain open. Earlier active-run observations below are historical.

## Token-loop detector: local CPU implementation — October 9, 2026

The shared core now observes exact consecutive accepted output-ID repetition,
reporting period, repetitions, output offsets and reasoning/answer phase.
Default REPORT preserves output; OFF skips the scan and explicit STOP cancels
only the affected job after its completed AR/MTP burst. Existing request ABI,
sampling and reasoning-budget behavior stay unchanged. API, Prometheus and
`--debug-loops` read the same authoritative snapshots. The current GPU benchmark
is unchanged and has no detector retrofitted into its frozen binary.

Seven focused CTest cases pass normally and with ASan/UBSan/LeakSanitizer:
period bounds and interruptions, unchanged report output, admission copies,
peer isolation, AR/MTP usage, core reasoning, HTTP and metrics. Initial setup
failure (new CMake target before regeneration) and HTTP startup failure (the
new metric families exceeded the old 32-family bound) remain in the
[host receipt](development/validation/token-loop-host-2026-10-09.json).
The bounded registry now supports 64 families, with refusal-at-capacity tested.
GPU overhead, diagnosis of the actual repeated period in r6 and model quality
remain unqualified. Detection is a diagnostic heuristic, not an inference fix.

## Original Mini empty-answer audit and local checkpoint — October 9, 2026

The first r6 task subsequently **passes at 18:05:17 UTC**. The final audit
matches seven empty replies to seven JSON warnings and seven core thought-only
STOPs, plus one 16,384-token reasoning truncation. These replies consume
80,679 of the core's 87,460 generated tokens (92.2%). No executor or semantic
failure is recorded. Local sanitized replay passes 351 framing controls;
core/HTTP fixtures pass as well, without demonstrating a lost answer in those
layers. Numerical state/input parity and actual terminal-token observation
remain open. The [final task audit](development/validation/core19-r6-first-task-final-audit-2026-10-09.json)
observes task 2 running at 18:10:46 UTC; it is not a suite-completion receipt.

At 17:55 UTC the frozen r6 original-Mini Q2 run remains on its first task,
with 11 saved steps and no verifier result. Seven saved agent replies contain
reasoning and no answer/commands, accounting for 64,295 completion tokens.
Identical paragraphs repeat up to 38 times. The earlier 17:45 core snapshot
records six thought-only stops and zero executor/semantic failures; later
trajectory entries are not retroactively attributed to that earlier snapshot.
Decode remains about 27.8 token/s. The [observation](development/validation/core19-r6-empty-answers-2026-10-09.json)
retains timestamps, the collected trajectory hash, limits and matched-input
controls. It does not identify a numerical or cache defect. Raw wire replies
and the actual selected EOS IDs are missing; a normalized trajectory cannot
replace them. GPU comparisons remain deferred; Mini/client/profile are unchanged.

The separate local worktree also corrects unknown Chat/Responses field errors:
`error.param` now names the rejected field without exposing its value. A C17
sequence policy extracts prefix/batch admission and completed-frontier checks
from the transitional adapter and shares them with inference. Five focused
CPU controls pass normally and with unsuppressed ASan/UBSan/LeakSanitizer;
base and state-enabled adapter syntax checks pass. Initial manual compiler
setup failures are retained in the [host receipt](development/validation/reactive-sequence-api-host-2026-10-09.json).
No GPU forward, C2 repair, async execution or performance acceptance is claimed.
Further reactive work is parked while the owner prioritizes the empty replies.

## Core-19 restart uses the original client — October 9, 2026

The owner requires unmodified Terminal Bench Mini and Harbor. The next Q2
run uses the pinned Mini `07034484` runner directly and its default agent
configuration. Private Harbor recovery/schema patches and launcher overrides
are excluded. The 232 suite files and the installed upstream Harbor source
hashes match the retained originals. Historical patched-client results remain
separate evidence; their profile is not the reference benchmark.

The r5 diagnostic reproduces the original `apt-get` timeout after 120 seconds,
while downloading the 8.8 MB Debian package index. No model or task starts;
collection, review, five-FD release and three final notices finish at 16:57 UTC.
The same command previously succeeded in the passed first task and r3.
Host HTTP/HTTPS samples are also slow at 45–62 kB/s. Pausing the peer-owned BF16
download on `.155` raises the same ranges/endpoints to 949–1,013 kB/s. After
that download resumes with a 1.5 MiB/s total cap, samples reach 1.61–2.33 MB/s.
This identifies shared network contention as the setup bottleneck. In R6 the
same setup then passes in 56.6 seconds, and the real Harbor task also completes
installation and starts its terminal recording.

No host package installation, task/grader change, client patch or benchmark
timeout increase is introduced. R6 is admitted at 17:06:11 UTC and the original
runner starts at 17:07:36 UTC. At the verified 17:12 UTC snapshot, the first task
has parsed an LIE response and executed terminal commands; its next model call
is active. Task-only counters show 4,195 decoded tokens in 151.54 executor
seconds (27.68 token/s), excluding prefill and the startup probe, with zero
executor failures. The [restart receipt](development/validation/original-mini-restart-2026-10-09.json)
records the source/configuration and live-process checks. This is a successful
restart, not a task verdict or a completed suite. The monitor remains active for
all 19 sequential tasks, one attempt each, stopping at the first failure and
owning collection, review and final closure.

## Optimized Q2 Core-19 r4: container setup timeout, closed — October 9, 2026

The requested single-agent suite passes the corrected Harbor startup check,
C1 RAM cache reuse, RAM/seeded full-logit and generated-prefix restores, HTTP
probe and doctor. Its first task then stops during container setup after
156.587 seconds: installing `tmux`/`asciinema` via `apt-get` reaches Harbor's
120-second command timeout. Docker wraps the timeout as `RuntimeError`, which
the outer best-effort tools handler does not catch. The precise package/network
stall is unknown because the failed command's output is not retained.

Canonical task deltas are zero prefill and decode calls/tokens; the agent makes
no model request. There is one setup exception, no verifier score, and 18 tasks
never start. The [final receipt](development/validation/optimized-core19-q2-r4-closed-2026-10-09.json)
supersedes the start snapshot. Independent review passes, all five FDs release
at 16:15:08 UTC, and strong closure/three notices complete at 16:15:12 UTC.
No automatic retry starts. Container prerequisites need a separate preflight
before another GPU window; this failure is separate from LIE inference/C2.

## Optimized Q2: C1 passes, C2 diverges — October 9, 2026

The original-Q2 shared-core gate on `.157` reproduces the optimized 8K walk's
128 output IDs in C1: 1,519.204 prefill token/s and 27.976 decode token/s,
with the two executor durations measured separately. C2 then fails with
`reproducible output drift`. Its first recorded user differs from C1 at
zero-based token 22; the old bench omits the second offending output.
The other seven qualification commands never start. The
[raw failure and reviewed closure](development/validation/q2-optimized-core-c2-failure-2026-10-09.json)
retain exit 1; all five original FDs release and three final notices complete.
This is a concurrency qualification failure, not a Terminal Bench score.

The benchmark now preserves an `output_drift` event before failing: both output
sequences, first differing index/tokens (null for a missing token), reference
and actual repetition/user, and executed batch/single-call counters. Native
fixtures cover token changes and shorter/longer output; normal and ASan/UBSan
[checks pass](development/validation/core-bench-drift-diagnostics-host-2026-10-09.json).
This instrumentation does not change model inference or weaken
the parity gate. The complete optimized provider still needs C2 qualification.

The [source audit](development/validation/q2-c2-source-diagnosis-2026-10-09.json)
identifies a concrete arithmetic-path difference: the optimized one-row F16 HC
down projection reduces across 16 waves, whereas C2 uses the generic one-wave
projection. Scalar HC fusion and Q2 expert down dispatch also differ. The
first divergent operation still needs a matched numerical witness; none of
these observations alone proves a pointer/state defect or the task-failure cause.

## Optimized Core-19 stopped at first launcher failure — October 9, 2026

The complete numerical provider and shared-core fixes merge into `develop` at
`aa968697`, with the reviewed feature tree unchanged. No push occurs.
The owner requests all 19 original-Q2 Core-19 tasks, one attempt/C1, stopping
before the next task on the first failure. The new explicit private Harbor
recovery/schema profile uses thinking xhigh, greedy AR, output16384 and
reasoning8192. Original task, grader and pinned runner files are unchanged;
this agent profile is distinct from the historical baseline.

The `.157` r3 HTTP reasoning/tool/Responses/metrics probe and doctor pass.
The first trial, `break-filter-js-from-html`, ends after 94.93 seconds with
HTTP 400 `unsupported_request_field`, before any task prefill or decode.
It has no verifier result; the remaining 18 tasks never start. This is a
launcher exception, not a scored 0/19. Independent review and strong closure
finish at 15:09:42 UTC, all five original leases release and three relevant
peers receive final notices. DGX is excluded by owner instruction.

Mini's startup hook imported installed Harbor before our entry selected its
private patched copy. A CPU reproduction confirms the resulting client-option
leak onto HTTP. The corrected launcher sets the search path before a fresh
interpreter starts, then verifies actual module origins, versions and hashes.
All six real SDK transport controls pass with the actual hook active. The
trial reader also accepts Mini's exact `terminal-bench/` namespace; twelve
CPU controls preserve stop-on-failure and reject wrong/unfinished receipts.
The [failure, closure and CPU repair receipt](development/validation/optimized-core19-launcher-2026-10-09.json)
retains the original failure. No GPU suite is restarted after this first failure;
task quality with the corrected launcher remains unqualified.

The subsequent [CPU window-entry check](development/validation/core19-window-entry-2026-10-09.json)
exercises Mini's actual `PATH` entry and original command environment, verifies
the private modules and real Harbor executable, and checks the schema/budget8192
HTTP body. Changed launcher bytes are refused. Twelve controls also pass through
the staged per-task gate. This prepares the corrected entry; no GPU retry or
additional task score is claimed.

## Complete retained Q2 provider — October 9, 2026

The complete retained Q2 numerical source is now composed with the current
core, replacing the previous format-only selection by default. The explicit
OFF build remains available. Source hashes cover all 21 numeric files and
the current features; GPU-masked provider and server/bench builds pass locally.
The matched `.157` corpus walks through 8K improve from 481–497 to
1,503–1,590 PP token/s and from 21.77–21.85 to 27.42–27.65 TG token/s.
Both use identical physical inputs/profile, one walk and zero warmup. This
isolates the slowdown outside HTTP/Harbor and recovers the retained numerical
path. Output IDs/logits differ between implementations; task quality, optimized
C1/C2 parity and other-model regressions remain open. Both windows pass review
and strong closure, with five original FDs released and four notices delivered.
See the [complete table and reproduction command](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#q2-optimized-corpus-walk-through-8k--october-9).

Pipeline diagnostics now publish on normal ticks and completion, including
standalone Prometheus; the new regression fails on the prior server and passes
after correction in normal and ASan/UBSan builds. SSD identities include the
numerical recipe so an optimized executor cannot restore format-only state.

## Pipeline diagnostics and recovery transport checks — October 9, 2026

The shared core gains optional pipeline observations, exposed through the same
server/API/Prometheus ledger and the direct core benchmark. Prefill call-size
buckets separate small tails from large calls; cache work, owner work, poll
waits and overlapping per-job decode gaps remain distinct. The new CLI controls
are `--diagnostics` and human-readable `--debug-pipeline`, both default off.
The AUTO response journal now reserves the admitted job's output bound atomically.
Native monitor counter types and the core benchmark's nested multi-megabyte
stack allocations are corrected. Seven focused controls pass in normal and
unsuppressed ASan/UBSan/LSan builds; GPU-masked local linking passes. These are
CPU checks, not original-weight performance evidence. The
[receipt](development/validation/pipeline-recovery-host-2026-10-09.json)
preserves initial failures, final exits and source hashes.

Six real Harbor 0.20.0/LiteLLM 1.103.2 loopback controls pass in a private package
copy on `.157`, with GPU visibility masked and no installed-package changes.
The wire contains the explicit Terminus schema and reasoning budget; truncated
usage, thought-only recovery, attempt limits and deadline cancellation pass.
Requested schema forwarding now disables silent SDK parameter dropping.
The twelve synthetic method checks also pass. Full original-model recovery
and task quality remain pending.

The 18-task continuation was admitted at 13:42:24 UTC and deliberately
interrupted to prioritize the fixes. Probe and doctor passed; `fix-ocaml-gc`
was cancelled before a graded receipt. Session/window exits 1 are retained.
Collection verifies 170 files, independent review passes and strong closure
finishes at 13:46:18 UTC; all five original descriptors are released and four
notices delivered. No new score: the corrected runtime remains 1 selected
task passed, 18 pending. The
[closure receipt](development/validation/core19-remaining-interruption-2026-10-09.json)
is retained separately.

The historical original-Q2 2K reference is **1,570–1,578 PP / 27.4–27.6 TG**,
and its corpus walk reaches **1,598.5 PP / 27.88 TG**. The later 628–660 PP /
21–22 TG functional checks do not replace that performance target. Different
provider lineages, workloads and clocks require matched diagnosis.

## Reasoning recovery implementation and timing reconciliation — October 9, 2026

The shared C17 core now supports an explicit reasoning budget, default zero,
with provider-declared closing tokens processed by normal inference. The
reactive owner, cancellation, accepted-token ledger, grammar and KV/history
contracts remain shared by direct and HTTP clients. Chat/Responses and the
server CLI expose the option; API/Prometheus/readable debug classify thought-only
stops, length phase and forced tokens. Executor/request/policy ABIs are 5/10/2.

Seven focused host and unsuppressed sanitizer tests pass; the
[host receipt](development/validation/reasoning-recovery-host-2026-10-09.json)
retains actual commands, failures and source hashes. Local GPU-masked compilation links
server/bench/probe consumers. None of this is original-weight forced-closure
qualification. The optional hash-bound Harbor patch passes twelve synthetic
method controls and remains uninstalled; LIE gains no Python dependency.

The [timing reconciliation](development/validation/q2-first-task-timing-2026-10-09.json)
assigns 45m22s of the 66m20s first task to empty/truncated response decode,
21s to prefill and 4m18s to agent work outside executor calls. Requested terminal
waits total 175.6s. Q2's 21.73 t/s lies within the October 8 direct-Q2 observations
of 21.46–21.94 t/s. The higher historical Q2 reference is retained above and
in the failure analysis; this functional range does not explain that gap.

The owner now requests the remaining Core-19 tasks in order, stopping at the
first failure. A new `.157` admission is being prepared; no new GPU job is
authorized by the earlier closed window. The first passing task stays recorded.

## Post-run recovery analysis — October 9, 2026

The [source and offline audit](development/CORE19-FAILURES.md#recovery-analysis-and-proposed-corrections--october-9)
maps all four JSON errors to empty answers with retained reasoning, totaling
42,755 completion tokens. Five CPU transport controls confirm lost truncated
usage/history, recovery recursion beyond one episode and both schema-capability
branches. No terminal commands or model inference execute.

Corrections are specified for attempt accounting, bounded recovery and typed
empty-answer diagnostics. LIE's requested JSON/schema constraints already exist;
the unchanged benchmark does not request them. A separate reasoning token budget
is absent and proposed for the shared core, with model-specific closing tokens
and explicit quality gates. These are plans, not runtime changes or new scores.
Queued AUD-04 covers recursive recovery; AUD-05 records the unused Harbor
Responses route's omission of reasoning items. No GPU window is opened.

## Corrected Q2 first task passes and closes — October 9, 2026

`break-filter-js-from-html` passes the original verifier at 11:47:29 UTC:
reward 1, no exception, one attempt. Source `1ce36d29`/server `02912d5d`,
original Q2 weights and the admitted inference/task/harness/grader profile are
unchanged. The [completion receipt](development/validation/reasoning-eos-q2-first-complete-2026-10-09.json)
retains the task result, 174 checked collected files and complete closure.
The trial lasts 66 min 20 s, including 63 min 58 s of agent execution. Its
16 recorded agent responses contain 12 command batches and 17 commands.
This is 1/1 selected task, not a 19-task score or a matched performance result.

Final accounting also reproduces queued issue AUD-02 with real evidence:
Harbor reports 60,952 completion tokens, while the canonical server counters
minus the HTTP probe give 77,336. The omitted 16,384 tokens exactly match the
single length-exhausted response; the missing input/cache counts are 2,159/919.
Original harness totals remain intact. CPU/GPU/NVMe peaks are 84/69/55.85 C.

Independent review passes before the five original FDs release at 11:47:45 UTC.
Two process scans, absent owned groups/containers, empty KFD, free ports and
unchanged model stats establish strong closure at 11:47:50 UTC; four final
notices are delivered. Root has no remaining job, lease, waiter or reservation
on `.157`. No subsequent workload is admitted. Cold-versus-restore causality,
the remaining Core-19 tasks and the queued collateral fixes stay open.

### Earlier admission and live snapshots

The EOS correction at `1ce36d29` builds locally with one compiler and GPU
visibility masked. All three build/link commands exit 0; CPU peaks at 88 C.
The [host build receipt](development/validation/reasoning-eos-host-build-2026-10-09.json)
binds the provider inputs and the `02912d5d` server. The earlier preparation is
interrupted when the owner selects LIE-first validation; no standalone Gufo
build is performed.

After GLM r2 closes and four specific declarations are received, the new
`halo-eos-core19-q2-first-20261009-r1` window is admitted on `.157` at
10:40:33 UTC. The corrected runtime passes twelve HTTP controls/seven generations:
thinking ON/OFF, supplied history, strict tools, Responses JSON/SSE/storage and
API/core/Prometheus accounting. Totals remain 282 output/234 reasoning tokens.
Doctor exits 0; the original first-task runner starts at 10:41:03 UTC. The
[start receipt](development/validation/reasoning-eos-q2-first-start-2026-10-09.json)
preserves the exact admission and raw HTTP controls.
Only `break-filter-js-from-html` runs, one attempt/C1, with unchanged tasks,
harness, grader and the prior inference profile. This is not a full-suite score.

At this start snapshot no verifier result exists. The exact-window watcher
handles collection/review/closure while the remote supervisor retains the five
original descriptors; a separate read-only notifier reports the first-task
verifier result. No automatic
retry or future GPU grant is admitted. The [handling audit](development/CORE19-FAILURES.md#model-handling-audit)
records the confirmed client history/truncation behavior and the still-unqualified
cold-versus-restored path. Neither is evidence that Q2 quantization causes failure.
The [offline cache audit](development/validation/q2-cache-control-audit-2026-10-09.json)
confirms medium/low are cold misses with different rendered prompts, not matched
xhigh controls. A subsequent [physical-input audit](development/validation/q2-physical-cache-audit-2026-10-09.json)
confirms with CPU fixtures that byte-prefix reuse can change token IDs despite
identical request text. Normal and unsuppressed sanitizer checks pass. The local
comparison plan now has five arms, including text-prefix reuse off with RAM
still enabled; full physical witnesses remain a prerequisite. No runtime policy,
active GPU profile or admission changes.

At 11:07:24 UTC the corrected first-task run still has only one saved agent
step and no verifier result. The client has logged output exhaustion and a
reply without valid JSON; core output-validation errors remain zero. This live
snapshot does not establish task recovery or a final task failure.

The 11:24:17 UTC snapshot records five agent responses, including three command
batches and two thought-only replies; commands resume after the earlier stall.
No verifier result exists at that snapshot. A further
[audit](development/validation/q2-secondary-audit-2026-10-09.json) reproduces a
shared retained-record budget mismatch at raised automatic output limits and
the external harness's omission of usage on length-exhausted calls. Both are
queued with the contradictory output-limit documentation in the
[collateral fix list](BACKEND.md#collateral-fixes-queued--october-9-2026), as requested;
no runtime or harness correction is deployed. Four sampler contracts pass in
normal and unsuppressed sanitizer builds. Original-Q2 restore causality remains
unqualified.

## Thought-only EOS correction and Q2 diagnosis — October 9, 2026

The shared C17 event layer no longer turns natural EOS inside plain reasoning
into a client error. It preserves the thought, physical usage and an empty
answer. Required/named tools and structured output still validate. Six focused
CPU fixtures pass normally and with unsuppressed ASan/UBSan/leak detection,
covering core/history and Chat/Responses JSON/SSE in AR/MTP. The
[source-bound receipt](development/validation/reasoning-eos-host-2026-10-09.json)
retains the initial incorrect HTTP test expectations and their exit codes.
There is no ABI change or GPU deployment of this correction.

Two separately admitted Q2 replay windows use the unchanged `581c6d8b` runtime.
The [first diagnostic](development/validation/q2-reasoning-diagnosis-2026-10-09.json)
matches the saved first-turn observables and a 512-token prefix-restore control.
Both greedy and the pinned model sampling preset consume 8,192 tokens entirely
in reasoning at xhigh. The [effort control](development/validation/q2-reasoning-effort-2026-10-09.json)
also exhausts that budget at medium. Low returns an answer after 5,393 output
tokens, including 5,033 reasoning tokens, but its JSON is malformed: the exact
installed Harbor parser returns `No valid JSON found in response` and no commands.
This is not a recovered task or benchmark pass. No generated commands execute.

Raw SSE reassembly and API/core usage agree on all seven diagnostic requests.
The original four semantic errors remain causally unresolved because their raw
responses were not retained. Full Core-19 stays paused with zero graded tasks
in the reasoning-enabled run. Both diagnostic windows finish collection,
independent review, whole-group closure, five-FD release and four final notices;
the latest strong closure is at 09:53:37 UTC. There is no active root GPU job or
future grant at that closure. The corrected-runtime first-task window is
recorded above; see the [failure analysis](development/CORE19-FAILURES.md).

## Shared reasoning and output policy — October 9, 2026

`feature/core-reasoning` integrates the reactive C17 scheduling/throughput
checkpoint and adds thinking/history to the engine. Chat/Responses expose
reasoning separately in JSON/SSE, retained replay and continuation. Only answer
bytes enter stop/tool/schema validation. Reasoning usage/metrics and logprobs
share accepted-token accounting in AR/MTP. Policy defaults to thinking ON,
history preserved and output16,384; setters affect later admissions only.

The renderer passes 11,028 pristine byte/refusal cases. Fourteen focused fixtures
pass normally and with explicit unsuppressed ASan/UBSan/leak detection; additional
cancellation, captured-policy, choices/tool and logprob checks pass normally and
with unsuppressed sanitizers. The
[CPU receipt](development/validation/core-reasoning-host-2026-10-09.json) binds
source, actual exits and portable raw evidence. These are NOT-INFERENCE.

The current HIP build of `581c6d8b` passes all three compiler/link commands on
Strix Halo `.157`; independent collection/review and strong closure finish before
the separately admitted original-Q2 window. Its HTTP probe passes thinking
ON/OFF, supplied reasoning history, strict tools, Responses JSON/SSE/storage and
metrics. API totals (282 generated, 234 reasoning) match the core ledger exactly;
the Prometheus reasoning counter agrees. These are selected functional controls,
not numerical or performance qualification.

Unchanged full Core-19 starts at 08:27:17 UTC with Q2, native context 262,144,
prefill chunk 2,048, RAM cache 4,096 MiB, C1, greedy AR, thinking ON/xhigh,
output limit 16,384 and MTP/SSD off.
The run is intentionally interrupted before the first task finishes: one agent
step, 53,567 generated tokens including 53,323 reasoning tokens, and four
semantic validation errors. These counts include the initial HTTP controls.
There are zero graded tasks; this is not a 0/19 score. Collection, independent
review and strong closure finish at 09:13 UTC; all five original leases are
released and four peers notified. The [interruption receipt](development/validation/core19-reasoning-interruption-2026-10-09.json)
preserves actual exits and raw evidence. The subsequent sampling, prefix-restore
and effort diagnostics are collected and closed as recorded above.
The original
Terminus client keeps `interleaved_thinking=false`; core history preservation
is tested separately in the probe. The [HIP/probe/start receipt](development/validation/core-reasoning-halo-2026-10-09.json)
preserves source/binary identities, actual commands and bounded raw evidence.
UD has not started. The owner requests unchanged full Q2 Core-19 before UD;
[historical failures](development/CORE19-FAILURES.md) remain preserved.

## Prometheus endpoint and native monitor — October 9, 2026

The new rates/counters now have direct HTTP/Prometheus equality checks. The
native monitor correctly recognizes per-phase counters and optional null/NaN
gauges before generation, while keeping required measurements finite. Focused
normal and unsuppressed sanitizer controls pass for the registry, parser and
live native monitor in idle, measured and no-model states. An independently
collected read-only bundle from the frozen `.157` server also passes native
checking normally and with sanitizers. That earlier binary exports seven metric
families and still lacks the new PP/TG gauges. The
[receipt](development/validation/prometheus-throughput-host-2026-10-09.json)
binds code, actual commands and saved bundle; no deployment or GPU run occurs.

## Shared core throughput and human stdout — October 9, 2026

`feature/reactive-core-inference` now exposes a tagged C17 throughput snapshot,
using the existing completed executor-call clocks. It separates restored RAM/SSD
tokens from executed prefill and counts shared decode batch duration once.
API, metrics/Prometheus and optional `--debug-timings` human stdout use the same
ledger and rate helper. Current service-chunk speed and weighted core-lifetime
mean are explicit; invalid or missing measurements remain unavailable.

All ten focused fixtures pass normally and with explicit, unsuppressed
ASan/UBSan/LeakSanitizer. Coverage includes weighted means, clock/overflow
refusal, in-flight/credit exclusion, shared batches, RAM/SSD and MTP restores,
unavailable gauges and exact API/stdout parity at display precision. The
[source and command receipt](development/validation/core-throughput-host-2026-10-09.json)
preserves two earlier build-target mistakes, the sandbox loopback restriction,
an integer-reading mistake in the HTTP test and every actual exit. CPU peaks
at 71.875 C; no guard trips. These are NOT-INFERENCE checks. Original-weight
overhead and numerical qualification remain open; the live `.157` Core-19
campaign continues with its unchanged frozen runtime. No Gufo/DS4 model source,
numerical kernel or extra inference worker is introduced by this increment.

## Native C17 Qwen text renderer — October 9, 2026

The separate `feature/reactive-core-inference` branch starts the model-family
ownership work with `lie/qwen_chat.h` and `src/models/qwen_chat.c`. HTTP and direct
engine clients use the same native text path by default; OFF retains the previous
adapter control. The formatter preserves current thinking-off prompts, Unicode
stripping, strict-function guidance, reversed tool-result correlation and bounded
refusals. GGUF template recognition, tokenizer, image rendering, model/session
ownership and forward execution remain in the transitional provider.

Both focused CPU tests pass normally and with explicit leak detection and
halt-on-error ASan/UBSan/LeakSanitizer, without suppressions. The pristine
reference comparison passes all 919 byte/refusal cases. ON and OFF adapter
bindings also compile as CPU-only objects. The
[source and command receipt](development/validation/c17-qwen-chat-host-2026-10-09.json)
records actual exits and thermal telemetry. These are NOT-INFERENCE checks;
original-weight token/cache/continuation and performance qualification remain
pending. The active `.157` Core-19 campaign keeps its unchanged frozen runtime.

## C17 scheduler implementation — October 9, 2026

The separate `feature/reactive-core-inference` branch begins R0/R1 with a shared
FAIR/SWEEP policy and a bounded, disabled-by-default 128-record trace ring.
FAIR preserves queued admission order, rotates active work and reconsiders
decode between prefill chunks, including after full RAM-cache restoration.
The previous sweep remains an explicit comparison control. No extra scheduler
thread, numerical kernel, state/cache format or existing public layout changes.

Twenty focused CPU fixtures pass normally and with unsuppressed
ASan/UBSan/LeakSanitizer. Five repetitions of mixed-arrival, prefix-cache and
timing checks also pass. The [source and command receipt](development/validation/reactive-scheduler-host-2026-10-09.json)
retains the earlier lifetime-helper failure, historical sweep assumptions,
cache-ready sleep and queued-order failures, plus the sandbox's LeakSanitizer
restriction and all actual exits. These are NOT-INFERENCE checks; GPU numerical,
latency/throughput and complete R0/R1 resource/preparation gates remain open.
The full owned model controller, true asynchronous numerical completions and
whole-engine Gufo retirement remain subsequent implementation work. The active
Core-19 window uses its unchanged separately frozen runtime.

## Reactive completion source audit — October 9, 2026

The separate `feature/reactive-completion-plan` branch audits the integrated
`9e793a64` sources and five verified pristine Gufo files. The
[completion plan](INFERENCE-REACTIVE.md#completion-plan--source-audit-of-develop-october-9-2026)
records the implemented credit/loan and native ready-batch path, the fixed
prefill-before-decode sweep, blocking executor ABI, shared numerical scratch
and already asynchronous SSD file worker. It proposes ordered changes and
correctness/latency/resource gates, starting with observability and scheduler
fairness, then owned C17 model control before complete async execution. The
owner's clarified destination is one LIE executor for both model origins;
removing the whole Gufo engine from the product path is a completion gate.
Each model's matched performance must be preserved independently. Gains are
measured outcomes, not inferred from the move to C17.
No product source, ABI, kernel, model or active runtime changes.

This is documentation/source analysis while the separately frozen `.157`
Core-19 campaign runs; it launches no additional GPU or remote build. The
historical statements below retain their original windows and qualification
scope. A planning receipt does not qualify future asynchronous execution.

The current r70 `.161` recall ladder passes both cold turns through near-1M
physical inputs with YaRN4 and seed 77. Original 100-pair FFN learning also
passes complete capture, independent bank reconstruction and strong closure.
The first held-out steering run saves 68/70 responses before HTTP429. After
correcting response retention, the unchanged complete cohort finishes: all
seventy wire responses and stored policies independently verify, but quality
fails. Baseline arithmetic is 6/10; twenty negative-scale outputs truncate.
Collection, whole-container retirement, four-peer release and portable evidence
verification pass. The separate `.161` 786K cohort now also passes both exact
answers, independent saved-wire review, collection and complete retirement.
The near-1M cohort now passes complete independent saved-wire review and
whole-container retirement. Root owns no remote window; no future window is reserved.
All six root tasks remain open; Terminal Bench stays last.

## Current Q2/walk original-weight integration gate passed — 2026-10-08 UTC

The combined `9e95e4c4` source, with production code unchanged from
`f902ad45`, passes all fourteen native commands in
`halo-develop-q2-functional-20261008-r2`, manifest `49cea499`.
Four specific declarations and the 20:12:17.829905 UTC fresh observation
precede original five-FD admission. Controller31728 and supervisor17633 finish0.
The prepared r1 is superseded before staging or GPU work; its files remain.

Independent offline review passes0: original Q2 and UD-Q4 walks at
2K/4K/6K/8K have identical physical inputs, PP/TG logits hashes and output IDs
under snapshot/replay and matched original sampling. All twenty samples
produce TG128. Restores use pristine sequences and remain outside timed PP/TG.
Current Q2 core C2 at 8K matches the walk C1 continuation with 128 real batch
calls. UD-Q4 direct/core C1/C2 output parity also passes; greedy MTP emits the
same 32 IDs with 28 draft and 12 accepted tokens. The held-output peer-progress
and cancellation probe and thirteen generated GPU component cases pass.

Original lease descriptors close at 20:20:37.061544 UTC. Collection and strong
closure at 20:21:09.657704 UTC verify 104 artifacts, 27 identity records,
15 whole groups in two scans, empty KFD, eight unchanged model stats and all
five original leases free and released. All four final notices are delivered.
CPU/GPU/NVMe peaks are 87.75/89/72.85 C; no CPU or SSD guard trips.
The [receipt and independently rehashed 176-member archive](development/validation/develop-q2-halo-functional-2026-10-08.json)
preserve the complete commands, raw corpus, outputs, phase measurements,
build bindings and actual exits.

This passes the selected current-provider format/walk gate required for the
final `develop` integration. It does not promote the optimized historical Q2
capsule or erase its C2+ failure. Matched performance and the six broader
roadmap tasks remain open. Root owns no remote job, handle, GPU client, lease,
waiter, reservation or future grant.

## Combined Q2/walk Halo HIP build verified and closed — 2026-10-08 UTC

The exact compile-only window `halo-develop-q2-build-20261008-r1`, manifest
`2e08ae71`, uses source `9e95e4c4` after four new specific non-use declarations
and fresh global/original-FD admission on `.157`. Existing native ROCm7.2.4
targets gfx1151 with one compiler job. Both primary C17 sampling ON and its
matched OFF provider include the original Q2/IQ2 format recipe; all four
compiler commands and seven linked consumers finish with exit0. Product
configuration disables Python discovery and historical Python oracles.

Controller34966 retires0 and the five original lease descriptors close at
19:23:23.742237 UTC. Collection/strong closure at 19:24:50.182704 UTC verifies
24 artifacts, all 3,015 frozen sources, seven binaries, six provider archives,
eight unchanged model stats, two complete process/group scans, empty KFD and
all five original leases free. All four peers receive final release. CPU/NVMe/
GPU peaks are 76.125/47.85/39 C; no guard trips. No model payload/hash/conversion,
GPU kernel, service, installation, tuning or Terminal Bench runs.

The [receipt and 59-member portable archive](development/validation/develop-q2-halo-hip-build-2026-10-08.json)
bind actual commands and selections. Root holds no job, lease, waiter or future
grant. Original-weight walk/Q2 and UD-Q4 regression gates still precede the
final `develop` merge; the separate `develop-integration` worktree is prepared
at `30598a3` without merging. Broader roadmap acceptance remains open.

## Source branch consolidation — 2026-10-08 UTC

Checkpoint `78e5833e` includes the complete OpenAI/reactive `db2031a0`,
million-context `f7879b34`, C17 sampling `43239127`, native Gufo curve `b598e4c1`
and Q2 handoff `6d0098a0` histories. Current timeout, walk, prefill and source
verification corrections are preserved. Historical Q2 numerical experiments
are explicitly labeled and remain outside canonical product inputs; their
C2+ output mismatch is retained. DGX/CUDA and GLM remain separate owned branches.

An exact Git comparison verifies that canonical build, core, provider, native
benchmark and test sources are unchanged from `f902ad45`; the walk and Q2 HOST
receipts retain their qualified scope. No new GPU or remote operation occurs.
`develop` remains at `30598a3`. Combined HIP compilation and original-weight
walk/Q2 regression gates precede the final integration merge and push. Broader
context/feature acceptance and matched performance remain open; Terminal Bench
stays last.

## Historical Q2 model-owned matrix — 2026-10-08 UTC

These observations belong to the isolated Q2 capsule. They do not qualify
the current provider composition; its C2+ continuation mismatch remains open.

2026-10-08 15:47 UTC: Q2 model-owned core 2K/4K/6K/8K × C1/C2/C4/C6/C8
completes on .157 (20/20 original-weight arms, 128 output tokens/user,
exact Promessi physical prompts, chunk2048/cache off/IOMMU off). Serial PP
at8K is1508.53 tok/s C1 and1472.41 C8; native TG grows27.95→91.33,
while whole-cohort wall output grows12.70→18.22. All C2+ arms issue128
native batches of full cohort width. Crucially, C1 outputs match the saved
DS4 walk at all four depths, but C2+ continuations differ from C1 (first
difference at output token14/7/10/15 for2K/4K/6K/8K); no batch output-parity
claim. All205 result files/1,750,372bytes hash-verify on both hosts. Release
SHA3b8764a6, independent strong closure15:47:47 SHA53cb819e:32 identities/
31 groups retired, KFDempty, five free original leases, unchanged seven
reference and GLM model stats. Four peer notices delivered. Q2 owns no host,
job, lease, waiter or next reservation. [Full table, graph and limits](Q2-CORE-MULTI-2K8K.md).

2026-10-08 15:21 UTC: prepare a model-owned core benchmark of exact
Promessi 2K/4K/6K/8K physical prompts at C1/C2/C4/C6/C8. The benchmark
submits jobs only; `src/worker.c` serializes prefill and sends ready rows to
native reactive decode. Add unique model-owner phase counters and physical
PP/TG rates to avoid summing overlapping per-job decode time. Focused Debug
and ASan/UBSan CTests both pass 2/2; their synthetic fixture is not GPU
evidence. The earlier `ds4-walk-multi` prefix-cloning prototype was reverted
as a59f7228; its measurements must not represent independent users. GPU
coordination and original-weight results remain pending.
[Contract and planned matrix](CORE-MODEL-FLOW.md).


## Original Qwen IQ2/Q2 format source transfer — 2026-10-08 UTC

The current provider recipe now applies the selected `patches/gufo-q2.patch`
through 38 exact JSON replacements in 15 official-Gufo files. Default-ON
`LIE_QWEN_Q2_FORMATS` selects original IQ2_XXS AR experts, padded Q2_K down
storage and exact F16 HC injection widening. The unused MXFP4 predictor has
descriptor recognition only. Existing C17 core/state/sampling/reactive source
remains unchanged; historical optimized provider/core capsules are excluded
from canonical build inputs. Source/patch provenance and boolean selection
are checked in both provider and client receipts, including coherent OFF
controls and the Point build route. Older receipts require an explicit rebuild.

The independent patch application matches every selected file in pristine and
current-feature composition; unrelated provider hashes stay identical with
the format option OFF/ON. Synthetic metadata checks preserve logical640 and
physical768 widths, recognize only the pinned legacy RoPE profile and refuse
malformed metadata. The [HOST receipt](development/validation/qwen-q2-formats-native-host-2026-10-08.json)
records 5/5 Debug and 5/5 unsuppressed ASan/UBSan/LeakSanitizer checks, no skips.
The initial relative-path test failure is retained; correcting test path
normalization changes no numerical code or acceptance threshold. Peak CPU is
89.625 C, below CPU98; no GPU/model or remote work occurs. Coherent HIP build
and original-weight qualification of this new composition remain pending.

## Native C17 advancing walk — 2026-10-08 UTC

The current `synapse-lie-bench` now selects `--suite ds4-walk` explicitly.
It tokenizes one raw UTF-8 corpus, records the used physical IDs once and
advances contiguous frontiers with appended-token PP accounting. Prefix state
is captured before TG within 1 GiB; larger/unsupported state uses replay.
Checkpoint and pristine-sequence restore/replay have separate monotonic
durations outside PP/TG. Mutating transfer failures terminate the run.
The report verifies prefix hashes, phase bounds and restore chronology;
CSV/JSON summarize phase durations and SVG/PNG use separate PP/TG scales.
The [usage guide](guides/BENCHMARKS.md#incremental-raw-corpus-walk) has current
options. The earlier Q2 page now labels its distinct historical CLI and binary.

Focused Debug and unsuppressed ASan/UBSan/LeakSanitizer groups pass 3/3 each:
the new walk contract, existing native benchmark and state components.
Snapshot/replay, warmups, EOS, bounded replay, capture/restore failures,
malformed evidence and incompatible RoPE/measurement comparisons are covered.
The 511-frontier/1M boundary is synthetic accounting, not inference.
Direct reference header syntax also passes against independently fetched
pinned Gufo; it refuses scaled RoPE. The [HOST receipt and portable logs](development/validation/ds4-walk-native-host-2026-10-08.json)
preserve actual failures and final exits. Peak CPU across these builds/checks
is 74 C; no thermal guard trips. No GPU/model or remote operation runs.
The selected Q2/IQ2 format port, coherent HIP build and current-weight walk
qualification remain pending before consolidation into `develop`.

## Single-command native GPU build — 2026-10-08 UTC

`make strix-halo` and `make strix-point` select gfx1151 and gfx1150 and drive
the existing pinned-source, provider and product CMake recipes without Python.
The standard build emits six user programs in `build/<target>/`, keeps the
separate Gufo OFF control in the advanced recipe, and reuses a provider only
after independent source/archive/options and target checks. A changed provider
gets a new immutable build directory; original failure logs and exit codes
remain under `evidence/<target>-build/`. README and usage commands use the
actual standard output paths.

The HOST build-entry fixture runs the actual Makefile and CMake driver with
isolated synthetic provider scripts and a no-language Ninja project. It checks
first build, reuse, preserved drift rebuilds, both architecture selections,
wrong-target and invalid parallelism refusals, and retained configure failures.
The standalone HIP target verifier now invokes its check in script mode;
matching and mismatching target receipts are tested. This is orchestration
evidence, not a new coherent HIP compile or original-weight GPU qualification.
Focused CTest passes 4/4: build entry, source paths, provider verification and
HIP target verification. Debug configuration disables Python discovery.
No GPU window is opened. The separate incremental DS4 walk port remains in
progress and is excluded from this build-entry checkpoint.

## Current r70 Strix Halo functional qualification closed — 2026-10-08 UTC

The owner's `.157` authorization is used for one new exact window,
`halo-r70-functional-20261008-r2`, manifest `5be81479`, after all four specific
non-use declarations and fresh global/original-lease checks. The prior r1 is
superseded before GPU admission after local metadata exposes an insufficient
binary-size bound. Both preparations remain in portable evidence.

All seven native commands and controller91074 exit0: HIP/rocBLAS, thirteen
generated WMMA cases, original UD-Q4 C1 primary/reference, production core C1/C2
and a direct-core output-loan/backpressure/cancellation probe. Physical2048,
TG32, context4096, chunk256, greedy and cache-off settings are fixed. Complete
frontier hashes and all output IDs match the reference; both C2 jobs also match
C1. The core records 32 real decode batches and 64 rows. Independent raw-byte
and output review exits0.

Original five descriptors close at 16:28:42.084904 UTC. Collection and independent
strong closure at 16:29:35.677619 UTC verify 88 files, eight actual PID/start
identities/eight whole groups absent in two complete scans, empty KFD, unchanged
seven reference model stats plus GLM stats, and all five original leases free.
All four peers receive final release. CPU/GPU/NVMe peaks are 82.5/84/71.85 C;
no guard trips. Root owns no remote job, handle, lease, waiter or reservation.

The [receipt and full portable archive](development/validation/halo-r70-functional-2026-10-08.json)
contain 137 members. The first local archive recipe exits1 on a wrong guard
record path before publication; corrected sealing exits0 without GPU replay.
This selected short UD-Q4 qualification is distinct from Q2's numerical lineage,
model long-context acceptance, feature/task quality and matched performance.
All six roadmap tasks remain open; Terminal Bench remains last.

## Current r70 YaRN4 near-1M recall verified and retired — 2026-10-08 UTC

Both cold answers pass at physical 1,048,062/1,048,170 inputs and natural outputs
38/74. Completed-call rates are PP 187.678/187.413 tok/s and TG 8.007/7.960 tok/s;
TTFT is 5,586.228/5,594.716 s. Chunk/scratch 256, seed 77, YaRN4, capacity
1,048,576 and RAM/SSD prefix cache off remain frozen. These are quality-workload
timings, not repeated fixed-output performance comparisons.

Original controller87744 and watcher55234 retire with exit0. Explicit HTTP
collection verifies 18 files. Strong closure at 16:08:53.519479 UTC proves all
five actual PID/start identities and the complete container/cgroup absent in
two complete scans, ports8000/46787/60465 empty, four model stats unchanged,
router391245 restored and original lease66308/105946405 free and released.
Lease release is 16:07:24.373711 UTC. All four peers receive actual release.
Independent full-SSE sealing and complete archive postcheck exit0.

The [receipt and complete raw data](development/validation/recall-yarn4-near1m-ar-point-2026-10-08.json)
retain the original review refusal and clarified fresh admission. The 8,965
native thermal samples peak CPU83/GPU82/NVMe68.85 C without a guard trip.
Read-only core progress and sampled thread counts do not establish reactive
speedup. Six of 39 current-r70 AR profile/size/seed cohorts are now qualified;
33 remain prepared and unadmitted. All six root tasks remain open.

## Isolated Q2 source integration — 2026-10-08 UTC

Branch `feature/integrate-antirez-qwen`, created from `develop`, combines the
root checkpoint `8a857fe5` with the Q2 qualification lineage `3a6d3095`.
The canonical C17 build and runtime sources remain unchanged. Historical Q2
targets are isolated behind `LIE_Q2_QUALIFICATION_ONLY=ON`; their Python test
oracles require the separate, default-off `Q2_LEGACY_PYTHON_TESTS` option.
Both compositions configure with Python discovery disabled. The standard
native benchmark fixture passes; its initial sandbox loopback failure remains
in local evidence. These HOST checks do not qualify Q2 original-weight serving.

The [Q2 handoff](Q2-MAIN-HANDOFF.md) identifies the selected numerical patches
and the advancing DS4 walk to port into the current provider and native bench.
Neither port is complete here; no historical binary or qualification is
substituted for a new current-core build. The owner now authorizes `.157`
tests. Read-only discovery finds existing native ROCm 7.2.4 and a ROCm 10
toolchain image, without installing dependencies or starting a build/GPU job.
The original `.161` near-1M window continues independently.

The separate `.157` `gfx1151` build, manifest `ab718484`, now completes using
the existing native ROCm 7.2.4 packages. Primary C17-sampling ON and matched
OFF providers, product configuration with Python discovery disabled, and seven
linked consumers all exit 0. CPU peaks at 72.375 C; no guard trips or model
load occurs. Controller53221 retires 0; original lease descriptors close at
15:07:48.726704 UTC. Independent collection/closure at 15:14:32.948099 UTC
verifies 24 artifacts, 3,000 unchanged input source files, seven binary and six
archive hashes, two complete process/group scans, unchanged model stats,
empty KFD and all five original leases free. All four peers receive final
verified release. Root holds no `.157` job, lease, waiter, reservation or
future grant. Compilation alone qualifies neither original-weight inference
nor numerical/performance parity; the selected Q2 ports remain pending.

## Current r70 YaRN4 near-1M recall admitted — 2026-10-08 UTC

After the 786K cohort is fully collected, closed, released, independently
verified and checkpointed at `bddff391`, four new specific declarations cover
one `.161` near-1M window. Manifest `57e76ff82` retains the r70/`4c703b3d`
runtime, seed 77, YaRN4, capacity 1,048,576, physical target 1,048,064 and
chunk/scratch 256. It runs three unscored calibrations and two cold natural
TG128 turns, with RAM/SSD prefix caching disabled.

Automatic review rejects the initial launch by applying another agent's
`.157` stop request to this `.161` task. The user explicitly clarifies that
the request concerned the other agent. The same action is then reviewed and
accepted after new global checks at 12:57:41 UTC and original in-lease checks.
Both the initial rejection and fresh admission records are retained; no
launcher or GPU process was created by the rejected attempt.

Controller87744 is live. At 12:59:07 UTC, supervisor282037/start8037304 holds
original lease66308/105946405 on FD3, and init282267/start8037442 belongs to
the full recorded container. GPU loading has not started at that observation;
no native GPU identity or completed inference is inferred. All four peers
receive actual admission identities. CPU98/NVMe85 guards and GPU-only
observation remain unchanged. Root owns this window through collection,
independent wire review, whole-container closure and all four release notices.

At 13:01:15 UTC, GPU server PID 283788 (start ticks 8047083) belongs to the same
full container, using private API port 46787 and management port 60465. Three
calibration replies complete. The 13:02:35 read-only native view then observes
active scored prefill, with 115 calls started and 114 returned. The GET takes
1.441 ms; CPU, GPU and NVMe readings are 76.875, 76 and 46.85 C respectively.
Two exact own-process snapshots later count 28 OS threads over 10.002 seconds;
one TID consumes 9.99 CPU seconds. These observations establish neither thread
roles, a bottleneck nor reactive speedup. All four peers receive the actual
GPU identity. Source/runtime and frozen quality criteria remain unchanged.

## Current r70 YaRN4 786K recall verified and retired — 2026-10-08 UTC

After full steering collection, closure, four-peer release and checkpoint
`0fd741e6`, four new specific declarations and the 10:26:17 UTC global check
admit manifest `4fc4b1e5` on `.161`. Original controller92498 runs one server:
capacity1048576, physical target786432, YaRN4/seed77/chunk256/C1, three unscored
calibrations and two cold natural-TG128 turns, with prefix caching off.

The 10:28:17 witness verifies supervisor203585/start7125960, init203816/start7126087
and actual GPU owner205318/start7135478 in the full recorded container cgroup.
At 10:30:36 the read-only C-core view reports three completed calibrations and
active prefill, with 128 calls started and 127 returned. The GET takes 5.397 ms;
CPU/GPU/NVMe readings are 76.75/76/47.85 C. This is a discrete progress and
responsiveness witness, not matched performance, completed recall or reactive
speedup. Source and native runtime remain unchanged. Root owns only this `.161`
scope through collection/oracle/strong closure and four-peer release; Terminal
Bench and future windows remain unadmitted.

At 11:35:06 UTC the first complete saved response matches its exact oracle at
786,430 physical prompt tokens and stops naturally after 38 output tokens.
Its completed-call rates are PP 198.139 tok/s and TG 8.409 tok/s; observed TTFT
is 3,970.928 s and total request time is 3,975.378 s. The second cold turn was
still running at that observation. The original controller and its read-only
observer subsequently retire with exit0. Both responses stop naturally and pass
independently reconstructed saved-SSE answers:

| Turn | Physical input | Output | Prefill tok/s | Decode tok/s | TTFT s | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Middle binding | 786,430 | 38 | 198.139 | 8.409 | 3,970.928 | 3,975.378 |
| Start/end bindings, full history | 786,538 | 74 | 197.833 | 8.436 | 3,977.603 | 3,986.305 |

These are single-request quality-workload timings, with chunk/scratch 256 and
zero cached tokens. They are not repeated fixed-output performance comparisons.
The [receipt and complete raw data](development/validation/recall-yarn4-786k-ar-point-2026-10-08.json)
retain 18 verified remote artifacts, all five actual process identities, full
container retirement, restored router and original lease release. All four peers
receive the verified release. The 6,450 thermal observations peak CPU 80.75,
GPU 82 and NVMe 68.85 C; CPU/NVMe guards do not trip.

The initial generic collector saves seven files and exits0; a subsequent local
closure check exits1 before remote execution because the HTTP helper file is
missing locally. Recollection with explicit `--kind http-recall` saves all 18
files. Both initial records are retained in the portable archive; no inference
is repeated. Complete wire/archive review and postcheck exit0.

Read-only progress observes 235 native views and a maximum observed loopback
GET time of 5.397 ms. Two own-process snapshots count 28 OS threads and one busy
TID over ten seconds; source has one model owner. This establishes neither
thread roles nor an inference bottleneck or reactive speedup.

Before completing this 786K window, the near-1M target 1,048,064 receives locally
prepared frozen inputs, admission, closure and offline-review recipes. Both
local preparation guards exit0 at CPU 48.125 C. Preparation performs no remote
staging or next-window admission. After verified 786K collection, strong
closure, four releases and archive postcheck, the separate near-1M window is
admitted as recorded above.

The complete frozen r70 AR matrix has 39 profile/size/seed combinations:
six verified YaRN4/seed77 cohorts, including the completed near1M run, and
33 locally prepared but unadmitted cohorts. All remaining
33 sets of inputs and staging recipes are prepared without remote operations
or a job queue; their local guard exits0. Historical native-RoPE r68 controls
remain reference evidence and do not count as current-r70 qualification.

## Complete steering cohort fails quality; retention and closure pass — 2026-10-08 UTC

Checkpoint `6deadec6` retains the failed first run and its HOST-qualified
response-storage correction. The new manifest `bfdb4a39` freezes the same r70
model, 100-pair FFN bank, questions, scales, seed and output budget. Only the
optional supervisor's response store changes from 64 to 256 MiB.

Four current specific non-use declarations and the 09:59:16 UTC global check
admit `steering-conciseness-quality-point-20261008-r2`. Original controller32304
finishes with exit1 and `QUALITY_FAILED`. Both native clients and owned server
retirements exit0. All seventy responses and actual stored application policies
independently verify; 31 arithmetic answers are correct and fifty outputs stop
naturally. Absent-bank/zero text and physical-count parity passes 10/10. Both
negative scales truncate all ten outputs. The frozen length-effect gate is not
evaluated after failed arithmetic/natural-stop prerequisites.

The [complete failed-quality receipt](development/validation/steering-conciseness-quality-point-2026-10-08.json)
retains 82 verified portable members, separate from the earlier incomplete run.
Collection, independent review, strong closure and archive postcheck exit0.
Release at 10:17:42 UTC and closure at 10:18:37 retire all seven actual identities,
the complete container/cgroup and five ports. All 38 collected hashes and four
model stats match; original lease is free, router202966 restored and all four
peers receive release. Native CPU/GPU/NVMe peaks are 69.875/75/66.85 C across 872
samples. Local review/seal CPU peaks at 52.25 C. Source, quality criteria and
bank are unchanged. No matched performance, general quality or reactive speedup
is inferred. Separate 786K recall preparation performs no remote operation or
future reservation. Terminal Bench stays last.

## Response storage corrected for the frozen steering cohort — 2026-10-08 UTC

The optional supervisor now gives retained responses 256 MiB instead of 64 MiB.
The actual C17 synthetic server reproduces `response_store_full` after 58 records
at the old bound. The new bound retains all seventy records at both 256- and
512-token output budgets, without evicting early snapshots. Thirteen supervision
and seventeen profile checks, plus one focused CTest, pass in Debug and
unsuppressed ASan/UBSan modes
([receipt](development/validation/steering-quality-response-capacity-host-2026-10-08.json)).
This is HOST fixture evidence. Native source, ABI/state/metrics, the Python-free
default products and original quality criteria remain unchanged. Two existing
builds are reused; local CPU peaks at 62.625 C. Sandbox socket/LeakSanitizer refusals
and the stale fixture-server option refusal remain recorded with actual exits.
The first archive includes its own still-changing guard; postcheck detects this,
retains the complete attempt and seals only closed artifacts. Independent
verification passes without repeating tests. A new original cohort still needs
fresh helper/model/admission bindings.

## Held-out steering failure retained and machine released — 2026-10-08 UTC

The unchanged original r70 runtime and 100-pair FFN bank produce ten absent-bank
and 58/60 bank replies before HTTP429. Independent partial review checks every
saved SSE, actual request and available absent-policy snapshot. Six of ten
baseline arithmetic answers are correct; absent and zero outputs match 10/10.
Twenty negative-scale outputs reach the 256-token limit. Bank applied-policy
snapshots are unavailable after the client failure, so neither the full effect
nor bank application is qualified. Questions, scales and thresholds are unchanged.

The [failed receipt](development/validation/steering-conciseness-quality-failed-point-2026-10-08.json)
retains 97 independently verified portable members. Original control/container
exits are 1; collection, partial review and strong closure are 0. All seven
process identities, the complete container/cgroup and five ports retire; 37
hashes/four model stats match, original lease is free and router191210 restored.
Four peers receive verified release. Native CPU/GPU/NVMe peaks are
69.625/75/67.85 C. A separate local 786K recall plan is prepared only; it grants
no subsequent admission.

## Complete steering response collection prepared — 2026-10-08 UTC

The optional response collector now retains both serial phases' native wire,
requests, logs, stored snapshots and execution identities. It binds the frozen
manifest/helpers/training inputs, uses the existing streamed transfer primitives
and rechecks every local content identity. Quality failures retain all available
scores and wire; infrastructure failures retain partial files and actual exits.
Twelve local HOST checks pass, including nested transfer, source drift,
symlink/FIFO/foreign-file refusal, receipt replay and timeout without restart
([receipt](development/validation/steering-quality-collection-host-r2-2026-10-08.json)).
This runs no model or remote operation and changes no native runtime, default
build dependency or build directory. Local CPU peaks at 48.375 C. The complete
remote relative path is validated before creating a local parent or transferring
bytes; the earlier eleven-check receipt and source remain in the portable evidence.

Private offline review and full closure recipes are prepared for the frozen
70-response cohort. Both serial GPU server identities must match actual host
telemetry; both clients, supervisor, launcher, init and entire cgroup must retire.
Four exact-scope non-use renewals and the 05:58:56 UTC global observation pass,
but automatic approval review again rejects the launch as conflicting with an
earlier test deferral. No process, handle or lease is created. The owner has
subsequently confirmed proceeding with this specific launch; current peer/global
admission must be renewed, and expired observations grant no run.
All six tasks stay open and Terminal Bench stays last.

## Original 100-pair FFN bank independently verified — 2026-10-08 UTC

Two hundred original-weight prefills on `.161` yield 9,600 FFN rows from four
branches, 393,216,000 raw bytes and one 491,520-byte DS4-format bank. Independent
reconstruction matches every coordinate; maximum layer norm error is 2.820e-9.
Inputs contain 8,168 physical tokens, 36–51 per prompt, with native RoPE,
context 8192/chat/chunk256. Generated response quality remains unqualified.

All control/native/collection/review/closure exits are 0; 19 hashes and four
model stats verify. Release at 05:19:29 and strong closure at 05:27:11 retire
the exact identities and entire container/cgroup. Lease is unchanged/free,
router restored and all four peers receive release. The
[receipt](development/validation/steering-conciseness-original100-point-2026-10-08.json)
retains 67 independently verified portable members in five ordered gzip parts,
each at most 80 MiB. No duplicate combined archive, model copy, new build directory
or GPU repeat is created. Native source remains `4c703b3d`/r70.

Native telemetry records 169 samples with CPU 68.375/GPU 69/NVMe 65.85 C. A saved
live observation sees CPU 86.375 C during the post-native oracle; continuous
sampling is not claimed for that phase. Local offline review peaks at 87.125 C.
The native GPU owner has 27/43 observed OS threads; this establishes neither
worker count nor reactive speedup. The completed receipt satisfies the held-out
profile's full model/runtime/corpus/bank provenance checks. Its 70 original
responses still require a separately coordinated GPU window.

## Steering response campaign dispatch integrated — 2026-10-08 UTC

After the near-512K recall seal, the coordinator now dispatches the existing
steering response body through its ordinary owned campaign. The entry checks
bounded regular source through one stable descriptor and executes the exact
admitted bytes. Hash/type/symlink/FIFO/directory failures and a post-hash source
swap refuse before model opening; complete training provenance and independent
saved-wire checks stay in the shared qualification body.

Eight dispatch checks pass per Debug/native unsuppressed sanitizer mode,
including two actual C clients and 70 synthetic replies per mode; all 89
existing ownership/restore checks pass. The
[receipt](development/validation/steering-quality-campaign-host-2026-10-08.json)
retains the candidate and actual-source checks. Source r70/`4c703b3d`, native
runtime/ABI/state/metrics and Python-free default products remain unchanged.
No GPU model, new build directory or second window is opened. Original
100-pair learning and response quality remain pending. All six root tasks
stay open; Terminal Bench stays last.

## Current r70 YaRN4 near-512K recall passes — 2026-10-08 UTC

Both exact answers pass at physical inputs 523774/523882, with complete history,
chunk 256, C1, RAM/SSD caching off and natural outputs 38/74. Prefill is
210.096/209.716 tok/s and decode 9.026/9.027 tok/s. The
[same platform table](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime)
contains all eight current-runtime rows with full PP/TG durations, TTFT and wall
time; this quality workload is separate from matched fixed-output benchmarks.

All controller/native/collector/review/strong-closure exits are 0. Eighteen
artifact hashes and four model stats reverify. The lease releases at 04:31:38
UTC; strong closure at 04:34:42 retires supervisor 128106, launcher 128206,
init 128334 and GPU 129537 by their exact start identities and proves the full
container/cgroup absent in two complete 381-process scans. Router 175797 is
restored, original lease 66308/105946405 free and all four peers receive verified
release. The [receipt](development/validation/recall-yarn4-near512k-ar-point-2026-10-08.json)
retains 53 portable members and 4104 thermal samples: CPU 80.5/GPU 81/NVMe
65.85 C. Source remains `4c703b3d`/r70. Physical 786K/1M, other seeds/profiles,
MTP and matched comparisons remain pending. All six root tasks stay open;
Terminal Bench stays last. This completed window grants no subsequent run.
The standalone postseal first expects `tg` inside the settings object and exits
1; the corrected check uses the unchanged seven settings fields and both actual
`max_tokens:128` requests. All 53 members, closure and table values then verify
with exit 0, without repeating inference or changing qualified artifacts.

## Bounded steering training collection passes HOST checks — 2026-10-08 UTC

The optional `.161` transfer helper now supports FFN-only training and raw files
up to 512 MiB/640 MiB aggregate. It hashes in 1 MiB blocks through stable owned
regular descriptors, retains failed native/staging files, publishes without
overwrite and rechecks every local content identity. Terminal/released state
and the admitted manifest are required. Collection remains separate from the
learning oracle, response quality and strong container closure.

Sixteen HOST checks pass per Debug/native unsuppressed sanitizer mode, including
65 MiB synthetic streaming, mutation/copy/replay failures and actual 100-pair
FFN-only C17 fixture construction; two focused CTests pass per mode. The
[receipt](development/validation/steering-build-collection-host-2026-10-08.json)
preserves the first command's wrong CTest-driver selection, actual native -6
and test exit 1, then the unchanged corrected fourteen-case runs and final
sixteen-case CLI/local-recheck coverage. No model, GPU, remote collector,
runtime/ABI/state/metrics change or new build directory is involved. The original
100-pair inputs remain prepared only; the separate near-512K recall window
continues on `.161`. All six root tasks remain open; Terminal Bench stays last.

## Steering campaign body and supervision bounds pass HOST checks — 2026-10-08 UTC

The optional campaign body now binds all five helpers before staged imports,
the corpus, complete original 100-pair training provenance, model/runtime and
the FFN bank. It independently reconstructs all 70 saved responses and checks
actual exits, serial lifetimes and unchanged input identities. Quality failures
retain complete scores; partial-read failures still preserve model postflight.
Geometry comes from the model receipt, without fixed Qwen dimensions.

Seventeen profile and twelve supervision checks pass per normal/sanitizer mode;
two focused native CTests pass per mode. Across both suites four actual C
clients consume 140 synthetic HTTP responses per mode. The deadline now reserves
600 seconds for snapshots, client margins, owned retirement and setup, replacing
the incomplete 180-second allowance. The
[receipt](development/validation/steering-quality-profile-host-2026-10-08.json)
retains both source versions and all actual commands. Model servers, snapshots
and training metadata are simulated: original learning and response quality
remain unqualified. The coordinator stays frozen until the active near-512K
recall window is sealed; its new dispatch hook remains pending. Native runtime,
ABI/state/metrics and Python-free product dependencies are unchanged. No new
build directory or second GPU window is created. All six root tasks remain
open and Terminal Bench stays last.

## Current r70 YaRN4 near-256K recall passes — 2026-10-08 UTC

Both cold Chat SSE turns pass at physical inputs 261630/261738 on `.161`,
with full history retained, seed 77, chunk 256, C1, cache off and natural
outputs 38/74. Independent saved-wire reconstruction confirms both exact
answers and actual executor phases. Prefill is 224.678/223.663 tok/s; decode
is 9.670/9.684 tok/s. The [same platform table](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime)
includes PP/TG durations, TTFT and complete wall time.

Controller/native/collector/strong-closure/review exits are 0. All 18 artifact
hashes and four model stats verify. The lease releases at 02:55:35 UTC; strong
closure at 02:56:25 proves all four observed identities and the whole container
retired, router restored and unchanged original lease free. All four peers
receive verified release. The [receipt](development/validation/recall-yarn4-near256k-ar-point-2026-10-08.json)
retains 55 portable members and 2028 thermal samples: CPU 82.875/GPU 83/NVMe
65.85 C. Capacity 1048576 is configured; physical 512K–1M, other seeds/profiles,
MTP and matched comparisons remain pending. All six root tasks stay open;
Terminal Bench stays last. Root has no remote job or standing reservation.

## Steering response supervision passes HOST checks — 2026-10-08 UTC

The optional qualification helper runs absent-bank and admitted-bank servers
serially with the existing native HTTP benchmark. It records actual child
identities/exits, complete request/SSE files and raw stored-steering HTTP replies;
checks exact applied plans and arithmetic/length criteria independently; and
requires unchanged bank SHA/size/inode/timestamps. Deadline-sized record retention
prevents early observations expiring. Failures preserve partial evidence and
retire only owned children before another model opens.

Eleven HOST checks per normal/sanitizer mode pass, including two real C clients
and 70 synthetic responses per mode, timeout/load/snapshot/retirement failures,
same-byte bank replacement, actual self-interruption and replay refusal. One
focused native CTest per mode passes. The
[receipt](development/validation/steering-quality-supervision-host-2026-10-08.json)
keeps sources, commands and thermal observations. No new build directory,
product dependency or native runtime/ABI/state/metrics change is introduced.
Model servers and steering snapshots are simulated; original response quality
and outer campaign integration remain pending. All six root tasks stay open,
with Terminal Bench last. The separate `.161` near-256K recall cohort remains
active on the frozen r70 runtime; no second GPU window is admitted.

## YaRN4 8K/128K recall and streamed steering review pass — 2026-10-08 UTC

The current `4c703b3d`/r70 runtime passes both cold Chat SSE turns with YaRN4,
capacity 1048576, seed 77, chunk 256, C1, cache off and actual inputs 8190/8298.
Independent saved-wire reconstruction verifies the middle and start/end answers
with the full ledger retained. All process, collector and strong-closure exits
are 0; 18 artifact hashes and four model stats verify. CPU/GPU/NVMe peaks are
74.125/74/63.85 C. Lease release at 01:10:00 and strong closure at 01:12:52 retire all
four observed identities and the full container/cgroup; router restored and
original lease free. The [receipt](development/validation/recall-yarn4-8k-ar-point-2026-10-08.json)
and [same platform table](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#yarn4-short-recall-control-current-r70-runtime)
retain complete PP/TG/TTFT/wall values. The separate
[128K cohort](development/validation/recall-yarn4-128k-ar-point-2026-10-08.json)
also passes both exact answers with physical inputs 131070/131178, prefill
236.240/235.401 tok/s and natural outputs 38/74. Its 18 collected hashes, saved
SSE/full continuation and strong closure verify; CPU/GPU/NVMe peaks are 79.5/80/65.85 C.
Lease release at 01:47:02 and strong closure at 01:50:48 retire all four observed
identities and the entire container/cgroup. All four peers receive verified
release. The same platform table contains all four current-runtime rows;
larger inputs, other seeds and profiles remain pending.

The optional steering reviewer now admits 128 pairs/512 MiB and streams hashed
raw rows through one stable descriptor. Twenty-one checks per Debug/sanitizer
mode include analytic 100-pair native construction and mutation/refusal lifetimes;
focused CTest passes in both modes and 89 supervisor checks pass. Both saved
original cohorts re-review exactly, without repeating inference. The
[HOST receipt](development/validation/steering-build-scaled-review-host-2026-10-08.json)
preserves an initial sealer exit 1 caused by a different CTest summary spelling;
the actual CTests pass with exit 0 and the corrected sealer uses the same results.
Native products/source, ABI/state/metrics and Python-free default build remain
unchanged. All six root tasks stay open; Terminal Bench remains last. Root owns
no remote job/handle/lease/reservation; longer inputs and learned quality remain open.

The [held-out steering protocol](development/protocols/STEERING-QUALITY-GPU-PROTOCOL.md)
now has a bounded saved-SSE checker and native HTTP request cohorts: 100 unique
paired training questions, ten disjoint evaluation questions, absent/zero
controls and six FFN scales. Thirteen HOST tests per Debug/sanitizer mode include
70 complete synthetic responses through the real C client, actual-plan schema
refusals and quality failures distinct from missing evidence. The
[HOST receipt](development/validation/steering-quality-checker-host-2026-10-08.json)
retains the initial duplicate-dataset/sandbox failure. Original learned-bank
execution and supervised campaign integration remain pending; these fixtures
qualify checking code, not response quality on a model.

## Original multi-chunk and one-token-tail capture passes — 2026-10-08 UTC

The frozen `4c703b3d`/r70 C17 builder passes the same eight prompt pairs with
chunk16 on `.161`. All sixteen physical inputs match the qualified chunk256
cohort: 500 total tokens, 28–35 per prompt. Four final chunks contain one token.
All 1536 raw attention/FFN rows and both normalized banks are byte-identical
to the parent; independent local and remote reconstruction pass. Native,
controller, collector, review and strong closure all exit 0; 19 artifacts
hash-verify and four model stats remain unchanged. CPU/GPU/NVMe peaks are
58.625/57/64.85 C.

The first frontend status read occurs after retirement. That absence is retained;
actual supervisor-recorded init PID/start, 57 live Docker state records and the
original GPU cgroup corroborate complete closure. All four identities and the
whole container/cgroup are absent, two scans are empty, router restored and
original lease unchanged/free. The
[receipt](development/validation/steering-build-tail16-point-2026-10-08.json)
stores new control proof and references byte-identical raw/bank payloads in the
unchanged parent archive, avoiding another 38.4 MiB copy. No generation, learned
response quality or performance is qualified. All six root tasks remain open;
Terminal Bench stays last. Root owns no remote job/handle/lease/reservation.

## First original steering banks pass independent reconstruction — 2026-10-08 UTC

The frozen `4c703b3d`/r70 C17 builder completes eight formal/casual prompt pairs
on `.161`: sixteen fresh prefills, 1536 attention/FFN rows, 48 layers, width 2560
and four FFN branches. Both local and remote independent reconstruction match
all serialized bank coordinates; maximum observed absolute error is 0 and layer
norm error is below 3.6e-9. Each DS4-format bank is 480 KiB. Actual prompts are
28–35 physical tokens, with capacity 8192/chunk 256; this qualifies original
single-chunk capture and construction, not steering response quality or speed.

Controller/native/collector/closure/review pass with actual exits 0; 19 artifacts
hash-verify and four model stats stay unchanged. CPU/GPU/NVMe peaks are
59/56/69.85 C. Exact identities and the whole container/cgroup are retired, two
complete scans are empty, the router is restored and the original lease is free.
An initial local review supplies a relative path and exits 1; the canonical-path
correction passes on the same artifacts without a GPU repeat. The
[receipt and portable raw archive](development/validation/steering-build-original-point-2026-10-08.json)
preserve that failure, all rows and acceptance/closure proofs. Multiple chunks,
one-token tails, learned quality, parity/fault/vision and matched cost stay open.
All six root tasks remain open; Terminal Bench stays last. Root owns no remote
job, handle, lease, window, waiter or reservation.

## Native steering capture qualification path prepared — 2026-10-07 UTC

`modern-steering-build` now runs the native builder directly through the owned
`.161` campaign path. Admission binds settings, prompt bytes, reviewer and runtime;
predictors, helper/data drift and existing outputs refuse. Actual process success
and complete prefill/row metadata are required. An independent raw-row oracle
recomputes branch means, target-minus-contrast and unit-L2 directions, rejecting
self-consistent forged banks. Model stats and partial hashes remain recorded on
failure; no retry, HTTP server or extra inference owner is added.

Eighteen checking-code tests pass with each Debug and unsuppressed ASan/UBSan/LSan
C17 fixture; 89 supervisor checks pass. The initial fixture omits its required
authorization field; actual exit 1 and original source are retained before fixing
that setup. The [HOST receipt](development/validation/steering-build-gate-host-2026-10-07.json)
and [bounded protocol](development/STEERING.md#original-weight-capture-gate) separate
these synthetic fixtures from original inference. Existing C17/numerical/ABI and
state sources remain unchanged; runtime `4c703b3d`/r70 remains the frozen build.
No new GPU/model window is admitted. Original captures and held-out learned
quality remain required. All six root tasks stay open; Terminal Bench remains
last. Root owns no remote job, handle, lease, window, waiter or reservation.

## Native C17 paired-prompt steering builder integrated — 2026-10-07 UTC

`lie-steering-build` composes the existing model-neutral observer, collector and
learner. It validates both prompt lists before model admission, retains source
hashes/physical IDs/raw borrowed rows, uses fresh unsteered sequences and observes
only the last cumulative prefill chunk. Callback failures cannot veto or retry
inference. Complete successful pairs accumulate target-minus-contrast in FP64;
unit-L2 layer banks are written as DS4-compatible headerless little-endian F32.
Exclusive staged output requires actual exit 0 and a final `complete` event.
Input/host/output bounds preserve partial failure evidence without publishing an
accepted incomplete bank. No extra threads, HTTP dependency or Python product
dependency is introduced. The [usage command](guides/USAGE.md#directional-steering)
and [artifact contract](development/STEERING.md#native-bank-builder) are documented.

Four focused native CTest checks pass normally and with unsuppressed ASan/UBSan/
LSan, including 32 owned CLI fixture executions per mode. Twelve mocked modern
build-coordination checks pass, including missing/drifted seventh-consumer
refusals. Initial fixture compile warnings and its attention-only row-budget
mistake are corrected without weakening checks. A sanitizer run under the
sandbox fails because LSan cannot operate under its tracing restriction; the
same binaries/tests pass outside that restriction with leak detection enabled.
All failed command exits remain in the
[HOST receipt](development/validation/steering-build-host-2026-10-07.json).
Only the two routine local build directories are reused. The matching
`4c703b3d`/r70 device-hidden ROCm10 build now passes both complete providers and
all seven consumers. Collected commands bind the native builder, learner and
collector to C17 objects and the primary provider. All 32 collected artifacts
verify; independent reconstruction checks 43 recipes, 342 replacements, 1019
pinned files and ten owned steering files per provider. CPU/NVMe peaks are
75.125/50.85 C. The original lease releases at 23:01:02 UTC; strong closure at
23:06:24 verifies exact process identities, the whole container/cgroup absent,
two complete scans, restored router and unchanged original lease free. The
[HIP build receipt](development/validation/steering-build-point-build-2026-10-07.json)
binds the seven binaries and portable raw evidence. No GPU/model executable runs.
Original captures, learned quality, wider runtime/fault/resource and matched
cost remain open. All six root tasks remain open; Terminal Bench remains last.
Root owns no remote job, GPU handle, lease, window, waiter or reservation.

## Steering capture and direction learning prepared in C17 — 2026-10-07 UTC

Model-neutral bounded C17 collectors now validate unique component/layer rows at
one physical prompt token, average FFN branches and require complete successful
prefill before publication. The learner accumulates paired target-minus-contrast
with compensated FP64 sums and normalizes each layer to immutable binary32.
The opt-in provider recipe captures trunk attention/FFN rows at the last prompt
token, including one-token tails, without predictor or decode contamination.
It preserves the existing owner and reactive scheduler; diagnostic device copies
and waits are excluded from performance comparisons.

Nine CTest checks plus the borrowed-row fixture pass in both normal and
unsuppressed ASan/UBSan/LSan builds. Exact pinned recipe composition and ON/OFF
adapter syntax checks pass. Four initial syntax commands fail because their
include path and then feature macros are incomplete; corrected commands pass
without changing source or weakening checks. The
[HOST receipt](development/validation/steering-capture-host-2026-10-07.json)
binds source, commands and failures. Existing ABI layouts/cache framing are
unchanged. Native builder, coherent HIP build, original-weight captures and
learned quality/cost remain pending; all six tasks stay open and Terminal Bench
remains last. No new GPU window or remote build is admitted.

## Original-weight native near-256K recall passes — 2026-10-07 UTC

The frozen `90a88455`/r68 runtime passes both cold native Chat SSE turns on
`.161`, seed 77, capacity 262144/chunk 256/C1/cache off. Physical inputs are
261630/261738 tokens, outputs 38/74 with natural stops. Saved SSE independently
retrieves the middle binding, then both original start/end bindings with the
full ledger and actual first answer retained. PP is 227.420/226.864 tok/s,
TG 9.655/9.661; the [same platform table](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-recall-8k-128k-and-near-256k)
lists all phase durations, TTFT and wall time beside 8K/128K.

All actual job/client/server/collector/closure/review exits 0 and 18 collected
artifact hashes verify; four model stats stay unchanged. 1937 thermal samples
peak CPU 80/GPU 81/NVMe 67.85 C. Release 21:35:07 UTC and strong closure 21:39:49
verify all four actual PID/start identities, entire container, two complete
process scans, restored router 75008 and original lease free. All four peers
receive verified release. The [receipt](development/validation/recall-native-near256k-ar-point-2026-10-07.json)
binds 47 portable members, including an interim-reader exit 1 after supervisor
retirement, with no repeated GPU work. It does not qualify new steering code,
other seeds, YaRN/MTP or 512K–1M quality. Root remote state is empty; all six
tasks stay open and Terminal Bench remains last.

## Original-weight native 128K recall passes — 2026-10-07 UTC

The same `90a88455`/r68 runtime passes both cold native Chat SSE turns on `.161`,
seed 77, capacity 262144, chunk 256 and C1 with caching off. Actual inputs are
131070/131178 tokens, outputs 38/74 with natural stops. Independently assembled saved SSE
retrieves the middle binding, then both original start/end bindings with the
full ledger and actual first answer retained. PP is 238.781/238.027 tok/s,
TG is 10.018/10.033 tok/s; the [platform table](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-recall-8k-128k-and-near-256k)
also lists full phase durations, TTFT and wall time alongside the 8K control.

Controller, supervisor, helper, client, server, collector, closure and review
exit 0. All 18 artifacts hash-verify and four original model stat identities stay
unchanged. 1000 thermal samples peak CPU 78.75 / GPU 80 / NVMe 64.85 C.
Lease releases at 20:41:34 UTC; strong closure at 20:43:14 verifies all four
actual PID/start identities and whole
container absent, two complete scans without members/unreadable entries, router
51500 restored and original lease free. All four peers receive verified release.
The [receipt](development/validation/recall-native-128k-ar-point-2026-10-07.json)
binds 49 portable raw members. No GPU work repeats or acceptance changes.

A contemporaneous prefill snapshot records 28 OS threads, one active sequence,
and management GETs completed in 4.877/0.316 ms while owner dispatch is in prefill.
This is one read-only responsiveness observation, not a thread-role census,
latency distribution, internal-forward or concurrency speedup. Other seeds,
near 256K–1M, YaRN/MTP, faults/resources, steering and matched cost remain open.
All six tasks remain open; Terminal Bench stays last. Root has no remote job,
handle, lease, window, waiter or reservation after verified closure.

## Original-weight native 8K recall control passes — 2026-10-07 UTC

The current `90a88455`/r68 runtime and checkpoint `2b157729` coordinator pass
both cold Chat SSE turns on `.161`, seed 77, native RoPE, capacity 262144,
chunk 256 and C1.
Actual inputs are 8,190 and 8,298 tokens, outputs 38 and 74 with natural stops.
The second answer correctly retrieves the two original bindings absent from
the first reply. Three small calibrations are unscored. This qualifies one
8K control, not other seeds, YaRN, MTP, longer inputs or matched performance.

All actual controller/supervisor/helper/native-client/server/collector/closure
exits 0; all 18 artifacts and separately assembled SSE answers verify. Peaks are
CPU 72.625 / GPU 73 / NVMe 63.85 C across 124 samples. Original model stats remain
unchanged. Lease releases at 19:50:16 UTC; strong closure at 19:53:59 verifies
all four actual PID/start identities and whole container absent, two complete
383-process scans empty, router 38612 restored and original lease free.
All four peers receive the verified release. The
[receipt](development/validation/recall-native-8k-ar-point-2026-10-07.json) retains
42 portable raw members, an initial bookkeeping correction and a local sealing
exit 1: its reviewer incorrectly expected EOS after one-token budget-limited
calibrations. The corrected saved-wire review passes 0 without repeating GPU
work. Root has no remote job/handle/lease/window/waiter/reservation; all six
items stay open and Terminal Bench remains last.

## Native recall campaign prepared; original weights pending — 2026-10-07 UTC

The optional `modern-http-recall` route starts a separately bound server and
native C benchmark for one cold, two-turn corpus. It records actual server
context/RoPE/chunk, complete request history, physical calibration, independent
seeded answer checks and partial/final artifacts. Quality misses retain both
turns and actual exit 1; transport/timeouts and cleanup failures stay separate.
Explicit GTT/RAM budgets are required for 512K/1M-capacity windows. The
[protocol](development/protocols/LONG-CONTEXT-RECALL-GPU-PROTOCOL.md) defines the
ladder and three distinct seeds, with short controls for each RoPE profile.

HOST checks use mocked ownership and synthetic loopback responses, including
the real native C client: 18 grouped checks pass normally and with unsuppressed
ASan/UBSan/LSan; the native recall CTest passes in both builds and 87 existing
supervisor checks pass. The [HOST receipt](development/validation/recall-campaign-host-2026-10-07.json)
binds 67 portable raw members. These do not qualify GPU/model behavior. The initial
stale-build target exit2 and coordinator/native metadata mismatch exit1 are
preserved. No production C/C++/HIP source, ABI, scheduling, state format or
metrics contract changes; no remote window is admitted or reserved. All six
tasks remain open and Terminal Bench remains last.

## Complete MTP tool-transition gate passes on original weights — 2026-10-07 UTC

The same `90a88455`/r68 runtime passes 71 frozen new checks and five baseline
controls with original Q4/Q8 MTP on `.161`. Independent complete-wire review
verifies 48 ordinary requests, twelve reversed-result continuations, eight
refusals before executor work and three exact stored-stream replays. Actual Chat
counters record 362 drafted and 230 accepted tokens. No fast GPU greedy claim
or performance conclusion follows from this functional workload.

Controller/supervisor/helper/server/collector/closure exit0; all 15 artifacts
verify and all five original-model stat identities remain unchanged. Peaks:
CPU73.5/GPU75/NVMe65.85 C. Lease releases at 18:38:51 UTC; strong closure at
18:44:36 verifies all four actual process identities and entire container cgroup
absent, two complete scans empty, router35665 restored and the original lease
free. All four peers receive the release. The
[MTP receipt](development/validation/tool-transitions-mtp-point-r2-2026-10-07.json)
retains portable raw evidence and a local checking-order exit1: the review
started before the closure receipt existed, then passed unchanged after closure.
No GPU test repeats. Wider quality/fault/resource gates and matched comparisons
remain required; all six tasks stay open and Terminal Bench stays last.

## Complete AR tool-transition gate passes on original weights — 2026-10-07 UTC

The `90a88455`/r68 runtime passes all 71 frozen new HTTP checks and five baseline
controls on `.161`. Greedy, DS4 and filtered profiles pass Chat/Responses JSON
and SSE, twelve reversed-result continuations, eight refusals without executor
work and three byte-identical stored stream replays. Independent collected-wire
review also verifies retained Response seed/filters and actual AR counters.

Controller/supervisor/helper/server/collector/closure exit0; all 15 artifacts
verify and four original-model stat identities remain unchanged. Peaks are
CPU73.125/GPU74/NVMe64.85 C. Original lease releases at 18:08:46 UTC; strong closure
at 18:10:40 verifies all four actual identities and the whole container cgroup
absent, two complete process scans empty, router31873 restored and lease free.
All four peers receive the verified release. The
[AR receipt](development/validation/tool-transitions-ar-point-r5-2026-10-07.json)
preserves complete wire and portable raw evidence. MTP is prepared but unadmitted;
its equivalent gate, wider quality/fault/resources, comparisons and Terminal Bench
remain required. All six tasks stay open; Terminal Bench stays last.

## Responses generation controls compiled on Point — 2026-10-07 UTC

The `90a88455`/r68 ROCm10 build passes both full private providers and all six
consumers with controller/supervisor/child exit0. All 32 collected artifacts
verify. Independent reconstruction checks the pinned upstream and owned
recipes; actual compiler/link commands bind `chat.c`, `responses.c` and
`server.c` as C17 into the primary server. No model or GPU executable runs.

Peaks are CPU73.5/GPU46/NVMe55.85 C. The original lease releases at 17:51:33 UTC;
strong closure at 17:53:36 verifies the observed process identities, container
and whole cgroup absent, two complete process scans empty, router27938 restored,
port8000 empty and the unchanged lease free. All four peers receive the release.
The [build receipt](development/validation/responses-generation-controls-point-build-2026-10-07.json)
binds source, binaries and portable raw evidence. Original-weight AR/MTP checks
remain required; all six tasks stay open and Terminal Bench stays last.

## Responses generation controls pass local parser and HTTP checks — 2026-10-07 UTC

Responses now admits and normalizes seed and frequency/presence penalties
through the existing C17 Chat parser and shared generation configuration.
Completed/stored response objects retain the supplied controls. Both APIs
refuse supplied seeds outside signed 64-bit nonnegative range, preventing
unsigned JSON integers from silently saturating. Defaults and all numerical
algorithms, reactive threads, public layouts and state formats stay unchanged.

Eight grouped Release and eight unsuppressed ASan/UBSan/LSan checks pass.
Coverage includes the exact r66 HTTP400 request, both Responses input forms,
seed zero/INT64_MAX, penalty bounds, explicit-null/type/range refusals and native
HTTP AR/MTP fixture retention. These CPU fixtures use private loopback ports
and owned children; they do not qualify model inference. An initial checking
fixture incorrectly reads `strict` outside the nested function definition;
its actual CTest exit8, original source and binary are preserved before fixing
that check. The [HOST receipt](development/validation/responses-generation-controls-host-2026-10-07.json)
binds commands, source and all outcomes. New coherent HIP compilation and
unchanged original-weight AR/MTP checks remain required. The r66 MTP preparation
is stale and unlaunched. No root remote job or reservation remains; all six
tasks stay open, comparative benchmarks follow and Terminal Bench stays last.

## Original Chat correlation passes; Responses seed refusal blocks the gate — 2026-10-07 UTC

The `64fa7c2a`/r65 runtime passes 14 new original-weight AR checks and five
baseline controls. Both unchanged reversed-results questions now return
alpha137/beta941 in Chat JSON and SSE; parallel calls and all four pre-forward
Chat refusals also pass. The next `greedy_responses_auto-text_json` receives
HTTP400/`invalid_responses_request`. Source diagnosis finds `seed` absent from
the Responses field allowlist and normalization. The checking request, seed123,
profiles, question, output budget and acceptance remain unchanged. One check
fails and 56 remain unexecuted; this is a protocol refusal, not model quality.

Controller/supervisor/helper exit1 and owned server exit0. All 15 files collect
and hash-verify. Peaks are CPU63.75/GPU66/NVMe65.85 C. Original lease66308/
105946405 releases at 17:12:05 UTC. Strong closure at 17:13:21 verifies actual
supervisor/launcher/init/GPU identities and the entire container cgroup absent,
two complete process scans empty, original lease free and router21757 restored.
Peers receive the verified release. The [receipt](development/validation/tool-transitions-ar-point-r4-2026-10-07.json)
preserves partial wire and all actual outcomes. MTP stays prepared but unadmitted;
the parser correction needs local checks and a new coherent runtime before
unchanged AR/MTP requalification. No root remote job or reservation remains.
All six tasks stay open; matched comparisons follow and Terminal Bench stays last.

## Correlation correction compiled on Point and build closed — 2026-10-07 UTC

The `64fa7c2a`/r65 coherent `.161` ROCm10 build finishes both complete private
providers and all six consumers with controller/supervisor/child exit0.
Independent reconstruction verifies 1,019 pinned upstream files, 42 recipes,
338 replacements and 122 owned provider inputs per variant. All 32 collected
compile/control/coherence artifacts verify. The actual compiler commands show
`src/chat_history.c` built as C17 and its shared library linked into server,
bench and capture. No numerical source, reactive threads or state formats change;
no model or GPU executable runs during compilation.

Fresh Point/DGX/Q2 declarations and global/in-lease checks precede the build.
CPU/GPU/NVMe peaks are 74.375/46/49.85 C. The original lease66308/105946405
releases at 16:49:06 UTC. Strong closure at 16:54:50 verifies the actual
supervisor/init identities, container and entire recorded cgroup absent; two
complete process scans find no members or unreadable entries. The lease is
unchanged/free/released, router18900 restored and HTTP8000 empty. Peers receive
the verified release. The [build receipt](development/validation/tool-result-correlation-point-build-2026-10-07.json)
binds source, all six binary hashes, actual exits and portable raw evidence.
The unchanged original-weight AR/MTP workload remains required; the r63 failure
is not relabeled as fixed. Its prepared MTP manifest stays stale and unlaunched.
Root has no remote job or reservation. All six tasks remain open; matched
comparisons follow functional acceptance and Terminal Bench stays last.

## Shared C17 tool-result correlation passes locally — 2026-10-07 UTC

`lie_chat_tool_result_order` builds a bounded, allocation-free render index from
actual call IDs. Complete contiguous tool-result groups follow their assistant
call order; borrowed input and all other message positions remain unchanged.
Invalid, incomplete, duplicate or mismatched groups leave the output untouched.
The text/vision model binding moves complete owned messages only after validation
and reserve, after attaching images at their original indices and before guidance.
The pinned Qwen renderer, numerical source, reactive threads and state formats
are unchanged. Full rendered bytes remain the text-prefix cache identity.

Six focused Release and six unsuppressed ASan/UBSan/LSan checks pass. A separate
protocol-free, ICU-OFF C17 core build and correlation check also pass. The
formatter regression demonstrates the former collision between different valid
ID/value associations and verifies its removal, equivalent arrival-order
rendering, unchanged ordinary formatting and preserved image storage/offsets.
These are HOST fixtures, not model inference. The
[HOST receipt](development/validation/tool-result-correlation-host-2026-10-07.json)
preserves commands, exits and source identities. A new coherent HIP build and
unchanged original-weight AR/MTP workload are required. The r63 failure remains
unresolved on GPU; its prepared MTP manifest is now stale and remains unlaunched.
No root remote job or reservation is created. All six tasks remain open;
matched comparisons follow functional acceptance and Terminal Bench stays last.

## Parallel calls pass; reversed result correlation fails on Point — 2026-10-07 UTC

The corrected `acfb9d26`/r62 runtime passes the unchanged original-weight greedy
Chat JSON question requesting `alpha` and `beta` together. Both valid function
calls finish naturally. The next fixed question sends beta941 then alpha137,
using the actual call IDs, and asks for their mapping. The valid HTTP200 answer
is alpha941/beta137. Five new checks pass, one fails and 65 remain unexecuted;
five baseline controls pass. The client retains its `model_quality` failure.
Source review identifies a loss of correlation: the pinned Qwen renderer emits
tool contents in received order and omits call IDs. A correction is pending;
no changed question, expected answer or weakened acceptance is introduced.

Controller/supervisor/helper exit1, owned server exit0. All 15 files collect and
hash-verify; model stat identities stay unchanged. Peaks are CPU59.5/GPU62/
NVMe63.85 C. Lease66308/105946405 releases at 15:29:28 UTC. Strong closure at
15:32:52 verifies actual supervisor/launcher/init/GPU identities, container and
its full cgroup absent, two complete process scans empty, original lease free
and router12606 restored. The [receipt](development/validation/tool-transitions-ar-point-r3-2026-10-07.json)
preserves both outcomes and raw evidence. A local preparation guard initially
refuses a provenance-only README change; its failure and explicit correction
remain evidence. MTP is prepared but unadmitted. No root remote job or
reservation remains; all six tasks stay open and Terminal Bench stays last.

## Corrected tool prompt compiled on Point and build closed — 2026-10-07 UTC

The coherent `.161` ROCm10 build of `acfb9d26` passes both complete private
providers and all six consumers. Independent reconstruction verifies 1,019
pinned upstream files, 42 recipes and 338 replacements; collected compiler
commands verify C17 ON/OFF flags and consumer linkage. All 32 compile/control/
coherence files verify. The model-layer correction is compiled, with no model
or GPU executable run and no performance or quality acceptance claimed.

The initial read-only preflight refuses a changed mount device after reboot.
The same filesystem UUID and original lock inode are preserved; fresh peer
declarations and boot-bound global/in-lease checks precede the build. Peaks are
CPU74.5/GPU46/NVMe55.85 C. The lease releases at 15:12:21 UTC; 15:14:50 closure
verifies actual supervisor/init identities, container and recorded cgroup absent,
two complete process scans empty, original lease free/released and router restored.
The [build receipt](development/validation/tool-prompt-guidance-point-build-2026-10-07.json)
retains source, exits, initial refusal and portable raw evidence. The original
two-call quality miss remains unresolved. All six items stay open; no root
remote job or reservation remains and Terminal Bench stays last.

## Constrained tool prompt alignment passed on HOST — 2026-10-07 UTC

Diagnosis finds a concrete missing upstream behavior: the sampler accepts JSON
tool frames, while LIE's pinned Qwen template still instructs XML. The model
binding now adds syntax-only JSON guidance for strict functions, following
upstream `ConstrainChatRequest`. Both text and vision use it; images attach by
original message index before a system message can be inserted. Ordinary text
and non-strict tool formatting remain unchanged. Public ABI, C17 reactive
scheduling, worker counts, numerical algorithms and cache formats do not change.

Six focused native CTests pass in Release and unsuppressed ASan/UBSan/LSan.
The exact failed-run argument schema permits a second call when parallel is
enabled and natural EOS after the first. All eight grammar modes and 848
prefix masks agree across original/C17/OFF in both configurations. A checking
fixture initially lacks byte continuation pieces and fails with CTest exit8;
its source/logs remain evidence before correction. A sanitizer approval-review
deadline precedes execution; the explicitly permitted retry passes. CPU peak is
78.5 C without a guard stop. The
[HOST receipt](development/validation/tool-prompt-guidance-host-2026-10-07.json)
preserves source, actual exits and portable witnesses. No model, GPU or remote
operation runs. A new coherent HIP build and the unchanged original-weight
question are required; the r60 quality miss remains unresolved. All six items
stay open; Terminal Bench is last.

## Wider original-weight AR tool gate failed on Point — 2026-10-07 UTC

The unchanged r56 native runtime with the qualified r59 HTTP client fails
`greedy_chat_parallel_json`: the fixed question requests `get_value` for both
`alpha` and `beta`, but the valid HTTP200 response contains only `alpha`.
Four new checks pass, including prose before a function in JSON/SSE; five
baseline controls pass. One new check fails and 66 are unexecuted. The client
classifies this as `model_quality`; the model/template/grammar cause is still
unresolved. `parallel_tool_calls:true` permits multiple calls; it does not itself
require two. The question and acceptance criteria remain unchanged.

Controller/supervisor/helper exit1, while the owned server exits0. All 15 remote
files collect and hash-verify. CPU/GPU/NVMe peaks are 56.75/61/62.85 C without a
guard stop. At 13:59:00 UTC, exact supervisor/launcher/observed-init/GPU identities,
the container and its entire cgroup are absent; two complete process scans find
no members. The original lease is free and router restored. MTP is prepared but
never admitted or run. The [failed receipt](development/validation/tool-transitions-ar-point-r2-2026-10-07.json)
preserves the wire, provenance, actual exits and closure. No native source
changes, benchmark, Terminal Bench or repeated GPU run. All six items stay open.

## Wider function transition client prepared on HOST — 2026-10-07 UTC

The optional final-phase HTTP client now declares 71 checks across Chat/Responses,
JSON/SSE and greedy/DS4/filtered seeded profiles. It covers text-only automatic
choice, prose plus calls, two independent calls, parallel-disabled single calls,
distinct reversed results and full/retained continuation. Eight malformed
histories require HTTP400 with unchanged actual executor counters. Independent
stream assembly validates complete indexed call identities and JSON/SSE equality;
model-quality misses remain failures distinct from protocol errors.

Grouped offline tests pass 8 transition oracles, 87 ownership/supervisor controls,
18 capture regressions and 8 existing OpenAI controls. An initially misplaced
fixture assertion fails with exit1, is corrected and remains evidence. All are
HOST mock checks, not original-weight inference. No native/core/ABI/numerical
source changes; no new HIP build is required for these optional client scripts.
The supervisor also records the observed live Distrobox init PID/start ticks
and refuses replacement rather than inventing a missing identity. Further
original-weight AR/MTP runs require fresh coordination and admission.
See the [frozen workload](development/protocols/TOOL-TRANSITIONS-GPU-PROTOCOL.md).
All six roadmap items remain open; comparative benchmarks and Terminal Bench
follow functional qualification, with Terminal Bench last.

## Original-weight required-tool MTP replay passed on Point — 2026-10-07 UTC

The same r56 Q4/Q8 runtime completes six strict `describe_stack` calls with
natural EOS; all select the requested `LIFO` and 3. Original/C17/OFF Release
and unsuppressed ASan/UBSan/LSan agree on all 226 observations, 169 complete
target masks (41,966,080 bits per program), probabilities, compact proposals,
acceptance/residual/deferred RNG and complete output frontiers. There are 57
proposals, 14 accepted verifications, 21 rejections and 21 deferred draws.
Proposal samplers intentionally have no grammar mask; target/verification
masks enforce the constraint. Greedy covers the host head only.

All 407 files collect and verify. The initial collection started before batch
prefetch finished and refused a partial file; it is retained, then succeeds
after both handles retire. The first closure refuses the missing init PID.
The completed 12:46:43 UTC closure instead proves the exact GPU, launcher and
supervisor identities absent, the entire recorded container cgroup absent and
two complete process scans empty. Init PID remains explicitly unknown; no
missing-PID success is claimed and the GPU run is not repeated. Router and
unchanged original lease are restored/free. CPU/GPU/NVMe peaks are
58.875/62/62.85 C; local sanitizer CPU peak is 83.75 C. Native GPU process
thread counts are 27 and 43; this direct diagnostic adds no HTTP/core worker.
The [numerical receipt](development/validation/sampling-mtp-tools-point-2026-10-07.json)
preserves failures and portable raw proof. Wider tool transitions, steering,
long-context quality, faults/resources and matched cost remain open. All six
items stay open; Terminal Bench is last.

## Original-weight MTP numerical replay passed on Point — 2026-10-07 UTC

The r56 runtime captures six frozen original Q4/Q8 text profiles on `.161`,
with 16 confirmed tokens each. All 192 target/proposal/verification observations
replay identically in original/C17/OFF Release and unsuppressed ASan/UBSan/LSan:
78 proposals, 43 accepted verifications, 18 rejections and 18 deferred draws.
Independent mass, integer proposal, acceptance/residual RNG and full committed
frontier checks pass. Greedy covers the host head only; capture I/O is outside
performance measurement. Required-tool MTP masks, wider quality/fault/resources,
long-context recall and matched cost remain open.

All 203 files collect and verify. Strict closure at 12:08:08 UTC binds the
observed init identity, retires the exact processes/container, verifies the
unchanged original lease free and restores the router. Sampled CPU/GPU/NVMe
peaks are 58.375/56/62.85 C; local sanitizer replay peaks at CPU 88.375 C,
without a guard stop. A failed source-path lookup and a supplementary review's
incorrect role spelling are retained; native capture/replay pass without reruns.
The [numerical receipt](development/validation/sampling-mtp-text-point-2026-10-07.json)
includes portable raw evidence. All six items remain open; Terminal Bench last.

## Native MTP capture client compiled on Point — 2026-10-07 UTC

The device-hidden `.161` ROCm 10 build of `c6625f09` completes both coherent
C17 ON/OFF providers and all six consumers with exit 0. Collection verifies
25 compile files, four control logs and three linkage witnesses. Independent
reconstruction matches both 1,019-file variants, all 42 recipes and the 122
owned sampling files. No model or GPU executable runs. Sampled CPU/GPU/NVMe
peaks are 73/46/55.85 C, without a guard stop.

Strict closure at 11:53:58 UTC verifies the exact supervisor/init/container
retired, the unchanged original lease free, port 8000 empty and the router
active. Fresh Point/DGX/Q2 replies report their own non-use; no future window
is reserved. The [build receipt](development/validation/mtp-capture-point-build-2026-10-07.json)
binds source, artifacts and portable raw evidence. Original-weight MTP
probability/controller observations and independent replay remain required.
All six roadmap items stay open; matched comparisons follow functional
qualification and Terminal Bench is last.

## Native MTP capture and independent replay passed locally — 2026-10-07 UTC

The C17 capture client now accepts explicit `--mtp-model` and `--draft-tokens`
controls. Schema v3 records actual target/proposal/verification observations,
exact RNG frontiers, borrowed history/penalties, checksummed raw rows and grammar
masks, and complete committed cycles. Existing AR v1/v2 field sets remain intact.
Positive-temperature profiles exercise MTP; greedy reserves one output and is
explicitly a host-head baseline, not GPU greedy-verification coverage.

Original/C17/OFF offline replay agrees on every saved probability, proposal,
acceptance, residual/deferred correction, RNG and output frontier. Independent
long-double mass, integer proposal, residual-draw and byte-walk grammar oracles
also pass. Focused Release and unsuppressed ASan/UBSan/LSan pass 11 controls
each; text/tools/128-token fixtures and 22 MTP refusals are included. Eighteen
optional mocked supervisor/collector controls pass. Two initial fixture failures
are retained: disabled penalties were reported incorrectly, then a mutation
targeted an empty array. Neither numerical algorithms nor sampling policy change.

The final local group peaks at CPU 80.5 C and NVMe 32.85 C without a guard stop.
The [HOST receipt](development/validation/mtp-capture-host-2026-10-07.json)
binds current source and portable raw witnesses. No model, GPU or remote job
runs. A newly coherent HIP build and original-weight MTP probability/controller
qualification on `.161` remain required. All six roadmap items stay open;
matched comparisons follow functional qualification and Terminal Bench is last.

## MTP numerical observation prepared locally — 2026-10-07 UTC

The additive C17 `lie/sampling_observer.h` contract exposes a synchronous,
owner-only observed MTP call. Private adapter glue projects completed target
draws, compact proposals and target verification, including exact RNG frontiers,
penalties, history and the current grammar mask. Callbacks borrow data only for
their duration, cannot veto numerical work and are removed on every return.
The ordinary call has no installed observer; no thread or HTTP option is added.

Release and unsuppressed ASan/UBSan/LSan pass six focused controls each for
ON/OFF draw equivalence, borrowed lifetimes, masks, proposal/residual/deferred
draws, ABI linkage and provider provenance. The initial sandboxed sanitizer
run exits 8 because LeakSanitizer cannot inspect processes under ptrace; that
failure is retained. This is HOST-NOT-INFERENCE preparation. The AR capture
client remains unchanged; its MTP writer/replay and a new coherent HIP build
are still required before original-weight probability/controller acceptance.
The [HOST receipt](development/validation/sampling-observer-host-2026-10-07.json)
binds exact source, actual exits, completed witnesses and portable raw evidence.

## MTP live prefill and RAM/SSD parity passed on Point — 2026-10-07 UTC

The current r50 runtime passes original Q4/Q8 MTP probes with 8,192 input
tokens, 32 output tokens, context 16,384 and reserved prefill capacity 8,192.
The C2 live probe verifies an in-flight chunk change, immutable admitted choices,
peer progress while output credit is withheld, borrowed-output stability and
zero-output prefill cancellation with recovery. Separate C1 RAM/SSD probes pass
five cold/hot namespace stages each, with prefill calls 4/0/1/0/0. Every complete
output matches the same-runtime serial AR reference. Each cache probe accepts
117 of 123 speculative proposals; this is selected greedy correctness evidence.

SSD reads the full 8,192-token prefix with RAM cache disabled; two writes drain
without errors. Controller, supervisor, native client, all 33 collected files
and independent reviews pass. Strict closures verify the exact processes and
containers absent, original lease free, port 8000 empty and router restored.
Combined sampled CPU/GPU/NVMe peaks are 75/80/69.85 C. The
[functional receipt](development/validation/prefill-mtp-original-point-2026-10-07.json)
includes portable raw evidence. Exact DS4 cache payloads remain raw in both
storage modes. Broader MTP probability/filter/grammar, steering and 1M quality,
fault/resource and comparative performance gates remain open. Terminal Bench
follows those gates; all six roadmap items remain open.

## Original RAM/SSD prefill cache passed on Point — 2026-10-07 UTC

The r50 runtime passes separate native AR RAM and SSD probes with 8,192 input
tokens, 32 output tokens, C1, context 16,384 and reserved capacity 8,192. Each
probe runs initial cold/hot, changed cold/hot and initial-restored hot. All ten
complete outputs match; prefill calls are 4/0/1/0/0 in each mode. Every hot run
restores the complete 8,192-token prefix. SSD uses RAM cache zero and records
two completed writes, real reads, no errors and no pending work.

Controller, supervisor, native client, collection and independent review exit 0.
Strict closures at 09:44:10 and 09:49:51 UTC verify the exact processes and
containers absent, original lease free, port 8000 empty and the router restored.
Combined sampled CPU/GPU/NVMe peaks are 75.125/80/65.85 C. The
[functional receipt](development/validation/prefill-cache-original-point-2026-10-07.json)
retains all 22 collected artifacts and portable raw proof. DS4 payloads remain
raw; compression capability being enabled does not imply actual packing.
MTP, broader quality/fault/resources and performance remain open. All six
roadmap items remain open; matched benchmarks and Terminal Bench follow those gates.

## Original-weight live prefill passed on Point — 2026-10-07 UTC

The r50 runtime passes the native AR probe with a 32,768-token prompt, 32-token
output, two concurrent requests, context 65,536 and reserved capacity 32,768.
An actual in-flight prefill call keeps the active request's chunk 2,048 and the
queued peer's chunk 32,768 while the core selection changes twice. The active
and peer requests complete 16 and one prefill calls respectively. All 32 peer
output IDs match the cold baseline and the fresh request after cancellation.
The peer finishes while the other request holds a borrowed output and has no
credit. Cancellation during prefill retires without output or failed requests.

Controller, supervisor and native client exit 0. Independent saved-data review
and collection of all 11 remote artifacts pass. Sampled CPU/GPU/NVMe peaks are
79/85/62.85 C; peak GTT is 110,823,370,752 bytes. Strict closure at 09:32:55 UTC
verifies all owned process/container identities absent, the original lease free,
port 8000 empty and router 280054 restored. The
[functional receipt](development/validation/prefill-live-original-point-2026-10-07.json)
binds the complete witnesses and portable raw evidence. RAM/SSD, MTP and broader
quality/fault/resource/performance gates remain open. All six roadmap items
remain open; matched benchmarks follow qualification and Terminal Bench is last.

## Prefill qualification client compiled on Point — 2026-10-07 UTC

The device-hidden `.161` ROCm 10 build of `cb75a48f` completes both coherent
C17 ON/OFF providers and all six consumers with exit 0. The new native prefill
probe is now in the compiled benchmark. All 25 compile files, four control logs
and three linkage witnesses are collected and verified. Independent reconstruction
matches both 1,019-file provider variants and all 41 source recipes. No model or
GPU executable runs. CPU/GPU/NVMe peaks are 74/44/47.85 C, without a guard stop.

Strict closure at 09:09:03 UTC verifies the exact supervisor/container identities
retired, the unchanged original lease free, port 8000 empty and router 277870
restored. An initial closure check ran before bundle sealing and refused; its
actual exit 1 is retained. The build was not repeated. Fresh Point/DGX own-state
replies are explicit; Q2 non-use on `.161` is inferred from its current local/
`.157` scope, with that limitation preserved. No future machine window is reserved.

The qualification supervisor now uses existing cache controls to isolate one
complete input checkpoint in RAM/SSD probes. Intermediate/continued/final
checkpoints can otherwise add prefill calls or evict the input snapshot. The
DS4 format, compression and utility remain enabled; engine/server defaults and
native code are unchanged. All 83 optional mocked controls pass locally, CPU
peak 65 C. This later host-only runner change is separate from the frozen
compiled source. The [build receipt](development/validation/prefill-probe-point-build-2026-10-07.json)
binds both identities and the collected failures. Original-weight live/RAM/SSD,
quality/fault/resources and matched performance remain open. All six roadmap
items remain open; Terminal Bench stays last.

## Native live-prefill and cache qualification clients — 2026-10-07 UTC

The C17 benchmark adds explicit functional `--prefill-probe live|ram|ssd` modes.
Live qualification binds an actual in-flight call, immutable active/queued
choices, complete peer output against a greedy baseline, withheld-credit peer
progress, borrowed-output stability, prefill cancellation and fresh inference
after retirement. RAM/SSD modes require five cold/hot trials across a selection
change and restoration, with identical complete outputs and full-prefix reuse.
SSD has RAM disabled and requires drained writes without errors.

Native Release and unsuppressed ASan/UBSan/LSan checks pass 5/5 each, with six
AR/MTP synthetic probes, fourteen CLI refusals and a deliberately failed prefill.
The optional Point supervisor passes 82 mocked controls, binding complete token
arrays, typed counters, queue choices and cache stages. Native/historical report
readers refuse functional probe files as throughput input. Default CTest and the
benchmark remain native; no Python product dependency is added.

The [HOST receipt](development/validation/prefill-probe-host-r2-2026-10-07.json)
retains actual failures and their corrections, all native outputs and source
bindings. Initial local failures were a negative-case fixture argument error
and sandbox loopback access. Supervisor checks then corrected an invalid AR
batch requirement for MTP and rejected duplicate completion records. Final CPU
peaks are 75.125 C (Release), 76.25 C (sanitizers) and 48.5 C (mocked supervisor).
No GPU/model/remote run occurs in this client-preparation phase.

Provider, numerical engine, public ABI and reactive scheduler remain unchanged.
A newly bound `.161` client build and original-weight live/RAM/SSD gates remain
open. All six roadmap items stay open; matched benchmarks follow functional
qualification and Terminal Bench remains last.

## Original-weight prefill chunk parity through 32K — 2026-10-07 UTC

The current r45 runtime passes three original-weight `.161` arms on the same
32,768 physical input tokens and 32 confirmed greedy output tokens. Selected
chunks 2,048/16,384/32,768 use a fixed 32,768 scratch reservation, 64K context
and one active sequence. Every output ID matches; completed prefill calls are
16/2/1. Native admission and completed attention-dispatch accounting agree,
with no geometry or mask-pitch refusals. RAM/SSD cache, MTP and vision are off.

All controller, supervisor and native exits are 0; all 33 remote files verify
and four model stat witnesses remain unchanged across all three windows.
Maximum sampled GTT is 108,574,511,104 bytes. Combined supervisor and additional
live observations reach CPU/GPU/NVMe peaks of 79/84/64.85 C without a guard stop.
These are sampled observations, not exact allocator accounting or general fit.
The final strict closure at 08:01:37 UTC verifies retired own processes/container,
the original lease unchanged/free, port 8000 empty and the named router restored.

The [32K functional receipt](development/validation/prefill-original-32k-point-2026-10-07.json)
preserves complete input/output IDs, progress, dispatch, thermal observations,
actual exits, retained preparation failures and source/runtime bindings. The preceding
[8K receipt](development/validation/prefill-original-point-2026-10-07.json)
retains its original, narrower scope. No numerical, ABI or scheduler code changes.

This qualifies selected static chunk configurations, not matched performance,
long-recall quality or full runtime acceptance. Original-weight live setter and
queued/active immutability, cache identity, cancellation/fairness, faults and
broader resources remain open. All six roadmap items stay open; matched
benchmarks follow those gates and Terminal Bench stays last.

## Larger-chunk qualification supervisor — 2026-10-07 UTC

The optional Point campaign supervisor now admits the engine's complete
1–32,768 chunk range and a separate explicit `prefill_capacity`. It refuses
invalid types and reservations smaller than the selected chunk before model
access. Explicit capacity and larger chunks require matching native identity
and per-job chunk/capacity/revision witnesses; old frozen small-chunk receipts
retain their original interpretation. No engine, ABI, scheduler or numerical
code changes. Server and native benchmark dependencies remain unchanged.

All 74 mocked campaign controls pass locally, including reservation forwarding,
admission refusal and rejection of false or mismatched completed witnesses.
The [HOST receipt](development/validation/prefill-supervisor-host-2026-10-07.json)
binds those source changes and actual exit 0. This qualifies the development
supervisor only. Original-weight larger-chunk parity/cache/cancellation/fairness
and performance remain open and require fresh `.161` admission.

## Current-runtime MTP HTTP controls — 2026-10-07 UTC

The coherent r45 runtime now passes **37 OpenAI controls and 66 bounded-integer
controls** on an MTP-enabled `.161` server with the original Q4 weights and Q8
predictor. Tools, JSON/SSE, output budgets and retained Responses lifecycle pass.
Independent saved-wire checks verify 60 integer outputs, six HTTP400 refusals
and 30 JSON/SSE pairs. All 19 collected remote files match their recorded hashes;
controller, supervisor, HTTP helper and server each exit 0. Five model stat
witnesses remain unchanged.

Saved counters confirm actual drafted and accepted tokens. Requests with stop
strings, logprobs or logit bias use the existing per-request AR fallback; this
qualification does not imply that every check executes MTP. The
[functional receipt](development/validation/integrated-point-mtp-2026-10-07.json)
records the exact runtime, complete wire data, scoped counters and portable raw
evidence. A local counter reviewer initially counted a stored metadata update
twice; the corrected review counts creation endpoints only. Its actual failure
is retained, and no GPU test is repeated.

CPU/GPU/NVMe peaks are 66.75/70/63.85 C. Strict closure verifies retired own
processes/container, the original lease free, port 8000 empty and the named
router restored. This run uses the default 2,048-token chunk and capacity; it
does not qualify larger chunks, full MTP target-distribution/controller behavior,
faults, quality or comparative cost. All six roadmap items remain open.
Comparative benchmarks follow the remaining functional acceptance gates;
Terminal Bench stays last.

## Required-function AR numerical qualification — 2026-10-07 UTC

The current coherent r45 runtime completes six original-weight required-function
profiles on `.161`: greedy, DS4 temperature/min-p, top-k, nucleus/min-p and positive
and negative generated-token penalties. All six calls choose the requested
`LIFO`/3 arguments and finish with natural EOS. The 152 full logit rows and
248,320-token vocabulary are collected and hash-verified.

Original Gufo, C17 and OFF samplers produce identical complete replay outputs
in Release and unsuppressed ASan/UBSan/LSan, with all six native commands exiting
0. Independent byte membership checks cover every mask bit; long-double mass,
history, RNG and unit-proposal residual checks pass. An additional saved-data
review agrees within `6.7e-16` absolute mass error. Its initial entry-order and
F32-input assumptions are corrected and retained alongside their actual failures;
no GPU capture or native replay is repeated.
The [numerical receipt](development/validation/sampling-required-tools-ar-point-2026-10-07.json)
binds the new runtime, unchanged host-sampler sources, complete outputs and portable
raw data. GPU-run CPU/GPU/NVMe peaks are 58/61/60.85 C; offline sanitizer CPU peaks
at 84.625 C. Strict closure verifies retired processes/container, the original
lease free and router restored. Larger prefill chunks, MTP controller, wider tool
behavior, faults, resources, long-context quality and comparative cost remain open.
All six roadmap items stay open; benchmarks and Terminal Bench follow qualification.

## Live shared-engine prefill chunk — 2026-10-07 UTC

The C17 core separates its selected chunk from scratch capacity reserved at model
load, bounded at 32,768. An additive setter changes future admissions while
queued/active jobs retain their immutable choice. It performs no allocation or
numerical call and adds no thread. Typed core/job snapshots expose both values
and revision without changing existing public structure layouts. RAM/SSD scope
composition binds selected chunks, preserving the historical capacity-equals-
chunk identity. The verified provider uses its reserved capacity; an unmodified
provider refuses above 2,048. HTTP management only projects the shared API.
Native benchmarks and comparative reports carry chunk/capacity consistently.

Focused native lifetime, live-owner/queued-job, both cache formats, HTTP parser
controls, MTP/vision composition and report consistency pass 26/26 in Release
and 26/26 with unsuppressed ASan/UBSan/LSan. Both changed public headers compile
as strict C17/C++17, existing core layouts remain identical, and all 41 guarded
recipes compose from 1,019 independently verified pinned source files. Local CPU
peaks at 77.5 C under the 98 C guard; no model or GPU executable runs. That local
increment created no remote job, lease, window or reservation. The preceding r43 build and r44
generated GPU attention receipt retain their exact scope; neither qualifies
larger chunks. Current-source GPU numerical/resource/fairness acceptance remains
in the final integrated phase; comparative performance and Terminal Bench follow.

Both complete sampler ON/OFF providers compile locally with HIP 7.2 for `gfx1150`;
server, bench, reference bench, probe, sampling capture and attention client all
link with devices hidden and actual exit 0. The native unavailable-backend product
targets also build. HIP compilation peaks at CPU 82.875 C without a thermal stop.
The [local validation receipt](development/validation/prefill-runtime-local-2026-10-07.json)
binds checkpoint `d6431db8`, exact sources and independently verified archive
members, retains the two initial test failures and records the remaining GPU gates.

Matching `.161` ROCm 10 compilation now passes for both coherent providers and
all six consumers. The [Point build receipt](development/validation/prefill-runtime-point-build-2026-10-07.json)
binds `2ec9798b` to the unchanged `d6431db8` code, complete recipe reconstruction,
actual exits and verified process/container/lease closure. CPU peaks at 73.875 C;
the container has no GPU devices and no model executes. Larger-chunk numerical,
memory, cache, cancellation, fairness and performance acceptance remains open.

## Long sparse-prefill workspace implemented — 2026-10-07 UTC

The owned attention recipe adds a separate 8,192-word sparse WMMA specialization
through 1M visible tokens. Default-ON `LIE_LONG_CONTEXT_WMMA` keeps the original
2,048-word kernel for short spans; OFF preserves its scalar fallback at deeper
frontiers. Full allocation pitch, compact-list threshold, selected-key order and
WMMA/softmax arithmetic are retained. Provider and Point build receipts require
a matching typed boolean selection, including the coherent OFF-sampler control.
Public ABI/state layouts and the reactive scheduler remain unchanged; no thread,
stream or extra global buffer is added.

Local device-hidden HIP 7.2 compilation for `gfx1150` completes the ON sampler,
OFF sampler and disabled-feature providers. Emitted instruction sequences and
resource fields for all three original kernels match the preceding local build.
Both long specializations declare 54,304 shared bytes and zero private-stack or
register-spill counts. These are compiler observations, not runtime performance.
All five enabled consumers and four disabled-feature consumers link coherently;
the [source and local compilation receipt](development/validation/prefill-long-wmma-local-hip-2026-10-07.json)
preserves their identities, emitted device code and actual exits. Local CPU peaks
at 84.5 C under the 98 C guard; no thermal stop occurs.
Focused checks cover 25 extent boundaries, provider receipt refusals and eight
mocked development-controller controls; Release and unsuppressed sanitizers pass.
Matching `.161` ROCm10 compilation now passes in the
[coherent build receipt](development/validation/integrated-point-attention-hip-build-2026-10-07.json);
original-weight numerical/quality/resource acceptance remains pending.
Final campaigns follow functional integration;
comparative benchmarks and Terminal Bench remain last. No GPU/model run is launched
in this source increment. Constant prefill throughput is not established.

## Sparse prefill admission correction — 2026-10-07 UTC

The shared C17 dispatch policy now separates visible mask words from allocated
row pitch. A 1M allocation can therefore admit the unchanged sparse WMMA kernel
while the visible frontier stays within 262,144 tokens; deeper frontiers retain
the existing fallback. The policy also rejects a short row pitch and arithmetic
overflow. It adds no worker, allocation or change to reactive scheduling.
Seventeen boundary cases and existing dispatch controls pass 1/1 in both Release
and unsuppressed ASan/UBSan/LSan; local CPU peaks at 51.125 C, with GPU masked.
Composition of all 41 pinned recipes confirms that only the host WMMA guard
changes; kernel bodies, full mask stride and workspace limits are unchanged.
[Focused host receipt](development/validation/prefill-visible-mask-host-2026-10-07.json)
preserves sources, executable identities, actual exits and all 36 verified
portable archive members.
The first source check guessed the base recipe count incorrectly and retains
actual exit 1; the corrected check binds the full recorded set, including KVC.
Local HIP 7.2 cross-compilation for `gfx1150` now builds both complete providers
and links all five consumers, with all four stage exits0 and CPU peak80 C.
Devices are hidden and no resulting executable or model is run.
The [local compilation receipt](development/validation/prefill-visible-mask-local-hip-2026-10-07.json)
binds the source, libraries, artifacts and 88 archived log/source members.
Matching `.161` ROCm10 compilation now passes; original-weight/quality/performance
acceptance remains pending. Preserve the frozen r38 original-policy comparator;
rebuilding both comparison arms with this guard cannot measure its benefit.

The prepared r40 required-tool GPU capture was rejected by automatic approval
review before process creation, citing a newer decode/prefill optimization
priority with qualification on standby. No model, GPU job, lease, router change
or remote handle was started. r40/r41 plans are local and now also predate this
guard correction; they must not be launched as current-runtime qualification.
The owner's visible instruction now confirms implementation before further test
campaigns, resolving the sequencing question. No rejection bypass or retry
occurs. The already sealed r39 receipt remains historical evidence for its exact binary.
All six acceptance items remain open; benchmarks and Terminal Bench stay last.

## Current sequence: implementation, qualification, benchmarks, eval

The owner's latest instruction defers further tests until all remaining functional
implementation and integration are complete. Compile the source first; group
required focused local CTest and ASan/UBSan checks at the end of integration,
then qualify the integrated runtime on `.161`, run matched benchmarks and run
Terminal Bench last. No intermediate test campaign or qualification-only client
expansion is queued. The native numerical attention fixture client is now
integrated into the final validation phase, after functional source completion.
Its [usage and scope](development/PREFILL-ANALYSIS.md#long-workspace-component-qualification)
cover 13 generated cases and full saved outputs through 1M, exact long/short
comparison, an independent uniform-softmax sanity bound and explicit disabled-
feature refusals. The canonical Point build requires its sixth consumer artifact;
the model-free supervisor and bounded collector preserve failures and partial
data. Core/model numerics, public ABI, HTTP and reactive scheduling are unchanged.
Focused native Release and unsuppressed sanitizer checks pass with the feature
ON and OFF. Local device-hidden HIP consumers link against their exact existing
ON/OFF providers; neither executable is run. Matching `.161` ROCm10 compilation
now passes in the corrected r43 build below; original-weight GPU acceptance
remains pending. The generated attention component passes in r44 below.
No remote job, lease or reservation is held.
The final device-free `.161` build of `c2a9697f` compiles both providers and
configures with exit0, then fails the native HIP client link with exit1 because
the Fedora HIP driver defaults to PIE and the static provider contains non-PIC
objects. Strict closure verifies both owned identities retired, original lease
released and router restored. `60370fc3` selects the compatible private link mode
and pins the package GPU target before discovery. Corrected local HIP7.2 ON/OFF
configure/link checks pass without executing either binary. The following r43
build completes matching ROCm10 linkage; GPU gates remain open.
The [closed failure and correction receipt](development/validation/point-attention-link-2026-10-07.json)
preserves stage exits, collection/packaging failures, complete source bindings,
telemetry and raw logs. No inference or benchmark was run.
The corrected device-free `.161` r43 build of `120e2fce` now completes both
providers, configure and all six consumer links with exit0. Independent offline
verification reconstructs all 41 recipes and binds both complete provider
inventories, C17 ON/OFF linkage and the native HIP attention client. Collection
and fresh strict closure pass; original lease66307/105946405 releases at
04:13:45 UTC and closure at 04:18:03 verifies the owned identities/container
retired, HTTP8000 empty and router248523 restored. Remote CPU peaks at 73.75 C.
The [coherent ROCm10 build receipt](development/validation/integrated-point-attention-hip-build-2026-10-07.json)
preserves actual exits, raw logs, telemetry and artifact hashes. Matching
compilation is complete; GPU numerical, quality, fault, resource and performance
gates remain open. No model or LIE GPU program is executed by this build.
The same compiled native attention client then passes all 13 generated `.161`
r44 cases through 1M: 270,336 finite values match the unchanged short kernel
bit for bit. All 73 collected files verify; independent offline review checks
full masks/key order and 86,016 zero-query output values against exact rational
uniform means under the predeclared bound. CPU/GPU peaks are 37.125/36 C.
The [component GPU receipt](development/validation/attention-fixture-point-2026-10-07.json)
retains 107 verified archive members. Lease release at 04:22:36 UTC and strict
closure at 04:23:11 verify both owned identities/container retired, original
lease free and unchanged, HTTP8000 empty and router249393 restored. The first
observer preparation exits1 locally before SSH; its corrected read-only check
passes. No GPU test is repeated and no model is loaded. This completes generated
component parity only; indexer, original-weight, disabled-feature GPU, fault,
resource, quality and comparative performance gates remain open.
The [portable HOST and compilation receipt](development/validation/attention-fixture-host-2026-10-07.json)
retains the exact source checkpoint, actual stage exits, raw outputs and archive
hashes. It is component tooling evidence, not original-weight qualification.
The [current roadmap](BACKEND.md#current-roadmap--2026-10-08-utc)
separates integrated source from open acceptance gates. The owned functional
source is integrated; at that checkpoint all 650 files match the final HOST receipt.
Open validation items are not missing implementations. The prepared r37 MTP
manifest is not admitted or launched. No new remote campaign, lease or machine
reservation is queued; existing coordination does not schedule a future run.

The already finished r37 AR run passes 37 OpenAI and 66 bounded-integer checks
on the coherent current runtime. All 19 collected artifacts verify; independent
exact-rational review of its saved wire verifies 60 integer outputs, six HTTP400
refusals and 30 JSON/SSE replay pairs without inference. CPU/GPU peaks are
65.25/69 C. Lease release at 23:30:59 UTC and strict closure at 23:32:40 verify
owned processes/container retired, HTTP8000 unbound and the router restored.
The [AR receipt](development/validation/integrated-point-ar-2026-10-06.json)
preserves actual exits and the local observer/packaging failures. Saving these
records repeats no test. Current MTP and broader numerical, fault, quality,
long-context and performance gates remain open; none of the six items closes.

## Native numerical qualification tooling — 2026-10-07 UTC

The unavailable backend now exports `lie_model_token_is_stop`, matching the
public C contract. It returns `LIE_UNSUPPORTED`, preserves caller output and
accepts omitted output/error pointers. The existing ABI fixture checks linkage
and behavior in Release as well as unsuppressed ASan/UBSan/LSan: 1/1 each,
without model or GPU execution. The first standalone link omitted its existing
dispatch dependency; actual build1 and consequent CTest8 remain preserved.
Corrected checks pass; peak local CPU52.75 C.
[Focused receipt](development/validation/executor-stop-host-2026-10-07.json).
This closes a source gap before further campaigns; all six acceptance items
remain open and the implementation-first sequence remains in force.

The r39 AR capture is finished, collected and strictly closed. Its 96
original-weight rows pass full probability/history/RNG comparison in original/
C17/OFF Release and unsuppressed sanitizer replay, with independent mass and
forced unit-proposal residual oracles. All six complete 1,442-line witnesses
match. [Original-weight AR receipt](development/validation/sampling-original-ar-point-2026-10-07.json)
binds all raw rows, six replay executables, exact source snapshots and 191
verified archive members. It preserves both local provenance/log-label failures;
the Release wrapper exit1 remains distinct from its three native exits0 and
saved-output verification0. No capture or Release replay is repeated.
GPU-run CPU/GPU/NVMe peaks are 56.875/56/61.85 C; offline sanitizer CPU peaks
at 91.875 C. Required tools, actual MTP controller, faults, quality, resources
and cost remain separate open gates. Functional source is complete for the
owned queue after the unavailable accessor fix; subsequent runs belong to the
final integrated phase and require fresh admission. There is no active remote
job, lease or reservation. Benchmarks and Terminal Bench stay afterward.

The optional Point supervisor now routes the C17 capture client directly and
collects native raw data, including partial/uncommitted failure rows. Its bounded
receipt checks bind all six profiles, row hashes, committed frontiers, natural
tool stops and complete call arguments. The actual probability/mask replay stays
a separate numerical gate. Fifteen focused local transport/receipt controls and
seven existing ownership/build regressions pass, with commands mocked and GPU
masked; peak local CPU53.75 C. [Supervisor preparation receipt](development/validation/sampling-capture-supervisor-host-2026-10-07.json).
The twelve native client/replay source files remain unchanged from their earlier
sanitizer-qualified receipt and matching final HIP build. Only optional development
orchestration changes; no native/core ABI, HTTP, reactive or numerical code changes.
No remote operation, model load, test campaign or machine reservation is started.

The canonical Point build now links and hashes `lie-sampling-capture` alongside
the server, native benchmark, coherent OFF reference and probe. The optional
legacy compile helper uses the same target/hash list. This closes a packaging
integration gap before the final build; the historical four-binary r37 receipt
is unchanged. The supervisor also requires all five artifacts and checks their
hashes; three mocked local controls accept the complete bundle and refuse a
missing or altered capture executable. The already admitted device-free r38
build of `df0780dd` now passes all four compilation stages and links all five
consumers. Independent verification binds 41 recipes, both complete provider
variants and the C17 capture's primary-provider linkage. All 126 portable archive
members verify. [Build receipt](development/validation/integrated-point-capture-hip-build-2026-10-07.json).
No model is loaded or test campaign started. CPU peaks at 74 C; the original
lease releases at 00:55:11 UTC and fresh strict closure at 00:56:41 verifies
owned identities/container retired, HTTP8000 unbound and router232427 restored.
No machine is reserved. Further campaigns follow completion of functional work.

The native client additionally accepts `--tools` for six strict required-function
sessions, preserving raw vocabulary bytes and model-neutral stop metadata.
The shared C17 output validator admits only the entire completed call; it executes
no function. Offline original/C17/OFF replay compares every grammar-mask bit,
full probability mass, history/draws, natural-stop frontiers and saved call
arguments, using independent byte membership and long-double mass oracles.
The sampled live EOS ID is not exposed by the executor: replay checks the stop
class and exact unadvanced frontier, not a recorded live EOS identity.

Focused Release and unsuppressed ASan/UBSan/LSan controls pass 3/3 each, plus
1/1 main-project linkage/format control. All 36 synthetic tool rows have identical
304-line witnesses across arms/builds; the 48 unconstrained rows keep their
preceding complete witness unchanged. Ten additional refusals cover policy,
premature stop, saved arguments, vocabulary hash/length/FIFO/symlink/stop flag/
piece bounds and missing completion. Two initial focused link failures remain
preserved; corrected dependencies link the exact integer/transform helpers and
the main client uses the full core. CPU peaks at 79 C, GPU masked/observed only.
The [required-tool receipt](development/validation/sampling-tools-host-2026-10-07.json)
and portable raw archive verify all 2,339 members without another test/build.
The additive owner-only accessor changes no executor ABI layout, numerical
algorithm, HTTP behavior or reactive scheduling. Matching final HIP compilation
is now verified; original-weight tool probabilities, MTP branches, wider
transitions and quality/fault/resource/cost gates remain open. No GPU campaign
or lease is queued.

The C17 `lie-sampling-capture` development client now records full raw logits
before the ordinary AR draw, binding their binary hashes to committed outputs
and fixed generation profiles. Offline pristine/C17/OFF replay emits every
probability and draw, checks live tokens/history/RNG, compares mass with an
independent long-double oracle and exercises forced residual correction.
[Usage and scope](development/protocols/DS4-SAMPLING-GPU-PROTOCOL.md#complete-row-capture-and-offline-probability-replay).

Focused native Release and unsuppressed ASan/UBSan/LSan checks pass 2/2 each:
48 synthetic rows have identical complete witnesses across all three samplers;
nine corruption/incomplete-data refusals retain actual exit 1, including named
pipes that must refuse before any blocking read. Main-project capture linkage
and its one focused native control also pass. The initial
configure/build failures remain preserved: the read-only host provider is an
overlay, and the compiler requires an explicit file deleter type. Corrected
configuration/linking and checks exit 0. This is tooling preparation, not a
GPU probability, MTP-controller, model-quality or performance result. Runtime
numerics, core ABI, HTTP and reactive scheduling are unchanged. No GPU/remote
build/run, lease or reservation is created; all six acceptance items stay open.
[Tooling receipt](development/validation/sampling-capture-host-2026-10-07.json)
binds source, commands, full witnesses and CPU78.25 C; all 2,307 members of the
portable archive verify without repeating a build or test.

## Current integrated HIP build collected and closed — 2026-10-06 UTC

The `.161` build of source `d63b9b7b` / code `88d4c4e5` completes both private
sampler ON/OFF120 providers, the two-file default-ON observer and server/native
bench/reference/probe consumers. All four stages and supervisor/container/
controller exit 0. Independent verification reconstructs all 41 recipes and
1,019 variant files per provider, with matching private consumer flags.
The [build receipt](development/validation/integrated-point-hip-build-2026-10-06.json)
and [portable evidence](development/validation/raw/integrated-point-hip-build-2026-10-06.tar.gz)
bind six base, 25 compilation and three coherence artifacts; all 128 archive
members verify. No build or test is repeated for collection.

The compiler has no GPU devices and loads no model. CPU peaks at 72.625 C
under CPU98/NVMe85/lower guards. The original lease releases at 23:12:47 UTC;
fresh closure at 23:13:53 verifies owned identities retired, container removed,
HTTP8000 unbound and router224255 restored as the only KFD client. No subsequent
window is admitted or reserved. Original-weight functional/quality/fault gates,
matched benchmarks and Terminal Bench last remain open in that order.

## Integrated final HOST checkpoint — 2026-10-06 UTC

The current functional source is integrated at `88d4c4e5`. Final local checks
pass 101/101 native controls and 67/67 complete provider controls in both Release
and unsuppressed ASan/UBSan/LSan, plus 69/69 headless ICU-OFF controls. All 68
public headers compile strictly as C17 and C++17. The 30 full witness groups
agree across builds; all 267 preceding captures remain unchanged.

The [current HOST receipt](development/validation/integrated-final-host-2026-10-06.json)
and [portable evidence](development/validation/raw/integrated-final-host-2026-10-06.tar.gz)
bind 650 source files, 120 sampler-provider files, two observer files and 1,019
pinned Gufo files. Independent archive verification covers 534 witness captures
and 1,823 members. Four earlier link attempts retain their actual exit 1;
explicit dispatch dependencies fix all five standalone fixture consumers and
the transitional runtime. Corrected builds and final checks exit 0.

Peak local CPU is 94.625 C under CPU98/NVMe85/lower guards; GPU is masked.
Collection repeats no tests and starts no remote operation. All six items remain
open for GPU/quality/fault/performance acceptance. Implementation precedes those
campaigns, benchmarks follow functional qualification and Terminal Bench is last.

## Build coherence and source readiness — 2026-10-06 UTC

The observer's build identity now requires a JSON boolean. Native provider
controls cover ON/OFF matching, missing/type-invalid identities, source/header
changes, short/extra/missing inventories and recipe hash/missing/drift refusals.
The initial control failed with CTest exit 8 because its synthetic receipt still
omitted the new observer identity; that failure is preserved. Corrected source,
receipt and HIP-target controls pass 3/3 in each Release/sanitizer configuration.
These are CMake/manifest controls, not sanitized numerical execution.

The Point build coordinator now selects complete canonical CMake ON/OFF provider
recipes, with identical state/cache/observer options, before linking the runtime.
Its command-routing fixture passes with every compiler/subprocess mocked; no HIP
compilation or inference is claimed. Peak local CPU is 78.625 C. No remote build,
GPU/model run, lease, window or reservation is prepared or started.
[Receipt](development/validation/dispatch-build-coherence-host-2026-10-06.json)
binds this correction and its source-only fixture scope.

Source review maps every current functional requirement to integrated code:
1M/RoPE/recall, native matched-workload/report/graph/dispatch methods, steering
bank/live/planned/cache semantics, generation filters and the three owned C17
sampler responsibilities. No additional model/controller/kernel replacement is
added to item 7. The implementation phase is ready for final combined local
qualification and a coherent `.161` build after fresh coordination, followed by
original-weight functional/quality/fault gates, comparative benchmarks and
Terminal Bench last. Source readiness does not close any of the six root items.

## Shared C17 prefill-dispatch observer — 2026-10-06 UTC

The model-neutral inline observer stages actual matrix/scalar, dense/sparse
attention selections, classifies geometry/mask-pitch refusals and distinguishes
confirmed numerical completion from unconfirmed work. The owner publishes copied
snapshots to shared-core clients; native benchmark sample/progress JSONL reports
cohort deltas/cumulative counts with explicit unavailable values. It adds no heap,
device work, worker, HTTP meter, cache framing or scheduling change. Production
instrumentation is default ON and can be disabled at compilation.

Focused Release and unsuppressed ASan/UBSan/LSan controls pass 3/3 each, covering
staging/refusal/overflow, copied publication while the owner is held, cancel,
poison/shutdown and native report unavailability. Public headers compile as C17
and C++17. Exact variants derive with and without KVC from all 1,019 pinned files;
the numerical kernel prefix is unchanged by this new recipe. Initial exit 8
records preserve a fixture admission hook error and the sandbox LSan restriction;
initial source-checker exit 1 preserves an incorrect pristine-prefix comparison
that omitted preceding valid sampler recipes. Corrected checks pass. Peak local
CPU is 83.125 C; no GPU, model or remote build is run.
[Receipt](development/validation/attention-dispatch-host-2026-10-06.json) and
[portable evidence](development/validation/raw/attention-dispatch-host-2026-10-06.tar.gz)
bind the source and actual results. Coherent HIP compilation, actual GPU dispatch,
observer cost and final integrated qualification remain deferred. This provides
observability for the high-context hypothesis, not an optimized attention kernel
or a measured performance improvement. All six root items remain open.

## Native associative recall and continuation client — 2026-10-06 UTC

`synapse-lie-bench --suite http --preset long-context-recall` prepares three
seeded key/value bindings among numeric distractors at start/middle/end.
Two-turn mode asks for the middle key first, then retrieves previously unanswered
keys from the original ledger. Exact C17 JSON oracles, physical-count calibration,
copied requests/positions and separate quality/infrastructure outcomes are wired.
Quality misses retain every remaining turn and repetition. No model/HTTP/core
ABI, cache policy, reactive scheduling or inference thread is changed.

Focused Release controls pass 2/2. The HTTP fixture passes ASan/UBSan/LSan and
the corrected standalone recall fixture passes its subsequent sanitizer run;
earlier CTest exit 8 records retain the invalid NUL-fixture construction and
Release loopback sandbox refusal. Peak local CPU is 80.625 C under CPU98/NVMe85
guards; GPU is masked. These are client/algorithm fixtures, not inference.
[Receipt](development/validation/native-recall-host-2026-10-06.json) and
[portable evidence](development/validation/raw/native-recall-host-2026-10-06.tar.gz)
record exact source scope and actual results.
Original-weight recall through 1M and full integrated qualification remain open.
No remote run, lease or reservation is prepared; Terminal Bench stays last.

## Combined final HOST qualification passes — 2026-10-06 UTC

For code checkpoint `77bcdc1c`, all 98 native functional controls pass in both
Release and ASan/UBSan/LeakSanitizer, all 67 complete provider controls pass in
both builds, and all 68 headless controls pass with ICU disabled. Public headers
compile strictly as C17 and C++17. HTTP/core/reactive/cache/events/metrics and
native benchmark controls use isolated synthetic executors, not model inference.

[The HOST receipt](development/validation/c17-final-functional-host-2026-10-06.json)
and [portable evidence](development/validation/raw/c17-final-functional-host-2026-10-06.tar.gz)
bind 642 owned source files, the 120-file private provider inventory and 1,019
independently pinned Gufo files. All 30 complete witness groups are byte-identical
between Release and sanitizer builds; all 267 preceding captures remain unchanged.
Independent archive verification covers 534 witness captures and 1,833 members.
The earlier null parity failure, strict build/ptrace refusals and packaging
count/coverage corrections remain preserved. No test is repeated for packaging.

Peak local CPU is 95.125 C under CPU 98 C/NVMe 85 C/lower guards. In this HOST
phase GPU is masked and observed only; no model forward, remote build, lease or
service change occurs. The subsequent matching r36 HIP provider ON/OFF120 and
private consumers build with exit 0; all 25 collected artifacts and both complete
1,019-file variant maps verify locally. The first collection checker exit 1 is
preserved: it assumed three individual recipe fields that the authoritative
receipt instead binds through the complete variant map. Corrected offline
verification passes without repeating a build or starting inference.
The owned build processes/container are retired, the original lease is released
and the router is restored. Original-weight `.161` AR/MTP,
branch/fault/quality/resources/cost gates remain deferred, pending fresh admission.
All six owned tasks remain open; Terminal Bench stays last and unreserved.

## Finish source corrections before further tests — 2026-10-06 UTC

The remaining context/client limits, benchmark methods, steering/sampling paths
and three sampler extractions have source integration at `a4bc6a8a`. An initial
combined local qualification attempt found a missing schema/Unicode static link
dependency and a strict indentation failure; both have source corrections.
The subsequent selected C17 Release and unsuppressed ASan/UBSan/LSan runs pass
13/13 each. The complete host provider run passes 66/67, with actual CTest exit 8:
`schema-values-reference-parity` rejects lazy JSON null inputs while pristine and
OFF witnesses agree. Logs, temperature observations and failures remain preserved
under local `evidence/final-*`; this partial result is not final acceptance.

The native schema arena now accepts a NULL copied source as JSON null for direct
clone/member/array operations, matching the underlying JSON-value contract.
Typed const inputs retain lazy, immutable ownership; schema-node readers/writers,
mutation targets and root transfer still require actual nodes. Native/typed
regressions are prepared for null copies, duplicate/NUL keys, scope retirement,
allocation and admission refusal. This correction is **unverified**: no subsequent
configure, build, test or model execution is started.

Per the owner's sequencing, finish remaining source corrections before resuming
the combined functional/CTest/sanitizer phase. Matching `.161` original-weight,
fault, quality and performance gates follow with fresh coordination. Terminal
Bench remains last. All six root items remain open. There is no root remote job,
build, lease, window, waiter or reservation; earlier receipts remain immutable.

## Sampler history and probability buffers owned by C17 — 2026-10-06 UTC

The shared `lie/sampling_storage.h` contract owns bounded token/penalty and
probability buffers, growth, accounting, transactional logical clones and exact
move transfer. Inline initialized owners allocate no initial heap; moving a
history rebinds its native callback context. Growth preserves unpublished C
algorithm staging, charges simultaneous old/new buffer bytes and refuses before
publishing logical state. Default requested heap limits are 64 MiB per owner.

The default-ON private sampler now holds native history and distribution owners.
Dense/ranked/residual/proposal paths write directly into C workspaces; production
results transfer into distributions without a C++ row copy. Span, exception,
config, RNG and handle projections remain private. Public vector constructors
are compatibility input boundaries; original OFF algorithms/layouts stay guarded.
Matching complete provider/core/numerical/client rebuilds are required because
private sampler/distribution layouts change. Existing public C engine/HTTP/state/
cache/event/metric contracts and reactive scheduling remain unchanged by design.

**Implemented, unverified:** 20 exact source edits and 120 provider files are
recorded. Native and private integration fixtures cover FIFO/count oracles,
independent clones, move identity, callback rebinding, staging growth, requested
memory limits, allocation refusal, copied pending draws and MTP calls. No new
configure/build/test/GPU campaign is started. Final qualification combines every
unverified increment, complete ON/OFF witnesses, unsuppressed sanitizers and
matching `.161` original-weight faults/quality/resources/cost. Earlier receipts
remain frozen. Current item 7 is limited to grammar/masking, sampler history and
compact speculative distributions; complete model/controller/kernel replacement
is an architectural boundary, not an added root task. All six items remain open
until their acceptance gates pass; Terminal Bench stays last, without reservation.

## Production schema frontend implemented in C17 — 2026-10-06 UTC

`lie_schema_frontend` connects native JSON readers, compiler state, body/visit/
reference/container/enum policies, exact numeric/string leaves and publication.
It registers and owns predicate tables, retains diagnostic details before staging
retires and publishes independently owned program/prompt/table results. Programs
borrow the sealed predicate table, whose owner must outlive all programs/states.
The default-ON production `Compile`/`Object` paths use this frontend; private C++
glue projects error classes and shared handles. Original OFF and retained helper
probes remain available. Unrestricted string programs reuse within a compilation,
with an optional caller-owned reusable program; no C global cache/thread is added.

**Implemented, unverified:** source/recipe inventories contain 117 files. Native/
typed fixtures are written for complete languages, retained helper comparisons,
cache identity, references, enum filtering, output/error lifetime and allocation
refusals. No configure/build/test/GPU campaign is started. Matching strict build,
unsuppressed sanitizers, complete ON/OFF witnesses and `.161` original-weight
AR/MTP, faults, quality/resources/cost remain final gates. Earlier receipts retain
their frozen sources. Remaining sampler buffer ownership and broader acceptance
keep all six tasks open; Terminal Bench stays last, without a reservation.

## Native C17 string-schema construction — 2026-10-06 UTC

`lie_schema_string` admits ordered length/pattern/format fields, narrows hostname
length, composes the C17 Unicode/regex compiler and publishes independently owned
lexemes. A bounded allocation-free plan borrows pattern bytes and owns expanded
format bytes. The adapter retains its lazy unrestricted-program reuse and typed
error projection; original OFF construction remains guarded. This completes
native string leaf construction, with full frontend/model-controller work still open.

**Implemented, unverified:** native/typed fixtures are written for finite-language
oracles, Unicode/NUL spans, pattern/format intersection, error order, independent
lifetime, reuse, callback/allocation/work refusals. Planned provider inventories
contain 114 files. No configure/build/test/GPU run is started. Final qualification
must combine this source with all earlier unverified increments and complete
ON/OFF witnesses, then matching `.161` original-weight AR/MTP, faults, quality and
cost. Earlier receipts remain unchanged. All six tasks stay open; Terminal Bench
stays last, without a machine reservation.

## Native C17 schema construction replaces typed staging — 2026-10-06 UTC

The reusable `lie_schema_arena` owns temporary native JSON roots and implements
scalar/container creation, copied trees, member/array mutation and exact root
transfer. Native readers expose ordered raw nodes and length-delimited strings/
keys without C++ projections. Format expansion and combined `multipleOf` reuse
the C17 policy/codec modules. Underlying refusal reasons remain available to C
clients; the private adapter retains typed views and exception projection.
Default-ON schema transformation and normalization staging use this binding;
original OFF construction remains guarded. The source inventory now includes
111 owned provider files. Existing model/HTTP/cache/event/metric layouts remain.

**Unverified:** no configure, build, CTest, sanitizer or GPU run is started.
Native and typed construction/transfer/refusal fixtures are written, including
NUL spans, ordered/duplicate members, immutable sources, surviving taken roots,
allocation refusals and cumulative admission bounds. Complete schema/body/
normalization/format witnesses and matching `.161` original-weight AR/MTP,
fault/resource/quality and cost gates remain for the final phase. Earlier receipts
remain frozen and do not qualify these changes. All six tasks remain open;
Terminal Bench stays last.

## Compilation bootstrap and temporary ownership move into C17 — 2026-10-06 UTC

The model-neutral `lie_schema_compiler` owns the builder, reference/predicate
memos, derived-root store, primitive IDs and counters. C17 handles partial
creation, ordered whitespace/JSON bootstrap, one-shot publication and retirement.
Explicit phases reject reuse after failure/publication. Program and prompt keep
independent ownership; their predicates and allocator hooks retain their required
lifetimes. The private adapter projects callbacks, errors and borrowed fields.
Original OFF algorithms remain guarded. Provider source inventories include
the three added files; no HTTP or model-specific contract is introduced.

**Unverified:** no configure, build, test or GPU run is started. Native lifecycle/
allocation/phase/publication fixtures and typed callback/root/prompt controls
are written for final qualification. New-source core/provider/sanitizer, complete
ON/OFF parity, original-weight AR/MTP, fault and cost gates remain pending.
Reactive/worker/cache/event/metric behavior is unchanged by the source design;
preservation still needs final regression checks. All six tasks remain open,
GPU tests stay on `.161` in the final phase and Terminal Bench stays last.

## Final decimal schema validation implemented; tests deferred — 2026-10-06 UTC

The shared core uses exact output spans for fractional min/max/exclusive
constraints, numeric enum/const equality (including nested objects/arrays) and
`multipleOf`. It removes rounded output comparisons and the floating quotient
tolerance. Additive model-neutral C17 comparison/divisibility APIs reuse the
existing bounded decimal implementation. Comparison uses bounded stack storage;
divisibility retires one caller-allocator workspace without constructing a policy.

Schema numbers retain the transitional compiler's binary64 admission/shortest
decimal domain. Integer intervals retain exact represented binary64 boundaries.
Output digits are preserved; invalid/nonpositive divisors and resource/work
refusals reject the final value. API refusal preserves its result. Reactive,
worker, model, cache, event and metric contracts are unchanged.

**Unverified:** no build, CTest, sanitizer or GPU run is started for this increment.
Independent integer/rational, close-boundary, underflow/overflow, nested-value,
allocator/work/resource and alias fixtures are written for the final phase.
Earlier HOST/GPU receipts qualify their frozen sources only. Final acceptance
must cover numeric grammar/final-validation agreement, original-weight AR/MTP,
faults and cost; no complete schema or performance claim is made.

## Implement remaining functionality before final tests — 2026-10-06 UTC

The owner defers new CPU and GPU test campaigns until the remaining functional
implementation is ready. Source changes after a qualified checkpoint remain
explicitly unverified. Focused CTest and sanitizer gates stay required in the
final phase, alongside GPU, quality and performance qualification; GPU work uses
`.161` with fresh coordination. Terminal Bench runs last. Completed receipts
remain immutable and do not qualify subsequent changes. All six owned tasks
stay open, with no intermediate remote job or machine reservation queued.

## Default schema-number conversion stays inside C17 — 2026-10-06 UTC

Initialized numeric descriptions now call the owned C17 binary64 codec directly;
serialization and parse hooks are independent optional overrides. C17 owns the
native conversion error record and preserves refused outputs. Arithmetic and
number spelling are unchanged. The private adapter retains borrowed typed views,
final exception projection and custom-hook capture, with no standard C++ codec
trampoline. Existing public layouts, reactive scheduling, workers and RAM/SSD
payloads remain unchanged.

[HOST receipt](development/validation/c17-schema-codec-host-2026-10-06.json)
and [complete portable evidence](development/validation/raw/c17-schema-codec-host-2026-10-06.tar.gz)
record five Release, five ASan/UBSan/LSan, 58 provider and three contract checks,
all passing. The independent C fixture has 1,581 grid/LCM/literal/control oracles,
37 callback and 18 allocation refusals with no remaining allocations. All 30
preceding witness groups and 267 files remain byte-identical. Four custom C++
exceptions and the native overflow diagnostic remain exact; the selected
numeric bridge retains zero C++ allocations. Read-discovery failures and the
initial packaging recipe-name assertion exit 1 remain preserved. Packaging is
corrected without repeating build or inference.

Peak local Strix Halo395 CPU temperature is 92.25 C, under CPU98/NVMe85/lower
guards; GPU is masked and observed only. These checks finished before the owner
deferred further campaigns. Matching new-source HIP ON/OFF and original-weight
AR37+66/MTP37+66 on `.161` remain pending in the final qualification phase and
require fresh admission. Root holds no remote job, lease, waiter or reservation on `.161`, does
not use `.157/.158`, and keeps all six owned tasks open. Terminal Bench stays last.

## JSON ownership passes selected original-weight GPU gates — 2026-10-06 UTC

The sealed `dbdac28d` source builds coherent 105-file HIP ON/OFF providers and
private LIE/model/reference consumers on `.161`. Both original-weight modes
pass **37 general OpenAI controls and 66 separate integer checks**, including
60 exact JSON/SSE outputs and six expected HTTP400 refusals per mode.
[GPU receipt](development/validation/c17-json-slot-point-gpu-2026-10-06.json)
and [portable complete evidence](development/validation/raw/c17-json-slot-point-gpu-2026-10-06.tar.gz)
bind source, binaries, fresh admissions, outputs, exit codes and closure.
All three runs and their collections exit 0 against the matching HOST105
inventory. The preceding HOST receipt retains its original scope; its lifetime
fault checks do not become GPU fault qualification. Initial read-discovery
exit 2 remains retained; no build or inference rerun occurs.

Peak CPU temperatures are 73.625 C for the device-free build, 66.25 C for AR and
68.25 C for MTP. Both inference windows observe 44 whole-process threads;
the JSON ownership port adds no inference worker or measured speedup. CPU98,
NVMe85/lower guards and GPU observation remain unchanged. Fresh closure at
18:43:45.687731 UTC verifies all three exact supervisor/init/container identities
absent, HTTP port 8000 unbound, the original lease (device 66307 / inode 105946405)
free and released, and router PID 208314 restored. Root holds no remote job, lease, waiter or reservation
and does not use `.157/.158`. All six owned tasks remain open; Terminal Bench
stays last. Typed schema/grammar construction/bootstrap/callback errors and
model/controller ownership, broader numerical/branch/fault/resource/quality and
matched-cost gates remain open.

## JSON ownership and lazy state move into C17 — 2026-10-06 UTC

The model-neutral `lie_json_value_slot` API owns root/borrowed admission, lazy
initialization, copy/move construction and assignment, scalar moved state, root
transfer and getters. The default-ON Gufo facade delegates these policies to C17;
typed references, synchronized string projections and exception translation
remain private C++. The complete original OFF Value class is unchanged.

[HOST receipt](development/validation/c17-json-slot-host-2026-10-06.json) and
[portable complete evidence](development/validation/raw/c17-json-slot-host-2026-10-06.tar.gz)
record five Release, five ASan/UBSan/LSan, 58 provider and three contract checks,
all passing. The new C fixture has 27,395 checks, 78 allocator and 37 view
refusals, with zero remaining allocations. All 30 complete preceding witness
groups and 267 files are byte-identical; private Value/Array/Object sizes remain
152/168/8 bytes. Source105 changes only the JSON header, C implementation and
private facade. The initial CTest exit8 incorrectly expects nonfinite setter
refusal; corrected tests preserve the original internal-value/dump policy. The
failure, initial packaging drafts and read-discovery errors remain retained.

Maximum local Strix Halo395 CPU temperature is 91.875 C with CPU98/NVMe85/lower
guards and masked/observe-only GPU. No dependency, model forward, worker or
reactive-policy change occurs. Matching new-source HIP ON/OFF builds and
original-weight AR37+66/MTP37+66 on `.161` require fresh admission and remain
pending. Root holds no remote job, lease, waiter or reservation and does not
use `.157/.158`. All six owned tasks stay open; Terminal Bench remains last.

## Exact integer correction passes original-weight AR and MTP — 2026-10-06 UTC

The sealed `050ae826` source rebuilds coherent 105-file HIP ON/OFF providers
and private LIE/model/reference consumers on `.161`. Both original-weight modes
pass **37 general OpenAI controls and 66 separate integer checks**, including
60 exact JSON/SSE outputs and six expected HTTP400 refusals per mode.
[GPU receipt](development/validation/output-schema-integer-point-gpu-2026-10-06.json)
and [portable wire/build/telemetry evidence](development/validation/raw/output-schema-integer-point-gpu-2026-10-06.tar.gz)
bind source, binaries, admissions, outputs and actual exits0. The earlier r33
HTTP502 and its HOST reproducer remain preserved. A collector inventory mismatch
exits1 after 25 successful transfers; corrected local validation passes without
rebuilding, retransferring or repeating inference.

Peak CPU temperatures are 74.875 C for the device-free build, 65.5 C for AR and
68 C for MTP. Both inference windows observe 44 whole-process threads. Guards
remain CPU98/NVMe85/lower exposed limits, with GPU observation only. Fresh
16:59:57.826465 UTC closure verifies all three exact supervisor/init/container
identities absent, HTTP8000 unbound, original lease free/released and router198758
restored. Root has no remote job, lease, waiter or reservation and does not use
`.157/.158`. All six owned roadmap items remain open; Terminal Bench stays last.
General fractional-number bounds, numeric enum/const, `multipleOf`, broader
quality/fault/resource/performance qualification and model/controller ownership
remain open. README now presents setup, usage and model/platform benchmark links;
the build examples select matching ON/OFF providers and target architecture.

## Exact final integer validation passes HOST regression — 2026-10-06 UTC

The original r33 rejection is reproduced locally with CTest exit8, preserving
its complete log. The shared C17 core now compares mathematical integer output
spans to exact represented binary64 bounds instead of rounded output doubles.
Integral decimal/exponent forms and signed zero remain supported; fractions
hidden by rounding or underflow are rejected for integer schemas. The comparator
borrows input, uses constant stack/no heap and preserves results on refusal.
General fractional-number bounds, numeric enum/const equality and `multipleOf`
retain their prior implementation and broader precision gates remain open.

[HOST receipt](development/validation/output-schema-integer-host-2026-10-06.json)
records 9,855 independent numeric checks, four Release, seven ASan/UBSan/LSan
and three provider contract tests, all passing. Sanitizers run outside ptrace,
with options unset and no suppression. Maximum local CPU is 75.5 C; CPU98,
NVMe85/lower guards and masked/observe-only GPU remain active. The initial
expanded build mistakenly requests a nonregistered core-only target and exits1;
its log and read-discovery failures remain retained. No dependency is added.
Reactive scheduling, workers, engine/state/cache/event/metric layouts stay intact.
Matching new-source HIP ON/OFF builds and complete AR66/MTP66 qualification
are still pending. Root has no GPU job/lease/waiter/reservation or `.157/.158`
activity. All six owned tasks remain open; Terminal Bench stays deferred last.

## Bounded-integer GPU gate exposes final-validation error — 2026-10-06 UTC

The freshly admitted `.161` AR session reuses the qualified `9a4f45b1` runtime
with the `7fb62c5a` protocol. It passes 26 of 66 integer checks, including exact
binary64-maximum output in JSON and SSE, then returns HTTP502 for the interval
`exclusiveMinimum: 1e18, maximum: 1.0000000000000001e18`. The final shared-core
validator compares rounded doubles, which cannot distinguish the allowed integer
`1000000000000000001` from the excluded lower endpoint. The original-weight
failure remains retained; HOST reproduction and a shared C validator correction
are next. This result does not qualify the complete integer protocol. MTP was
not started. The earlier general AR37/MTP37 result retains its original scope.

Collection exits 0; server exit is 0 and child/controller/supervisor exits are 1.
Closure at 2026-10-06T15:52:14.222826 UTC verifies the exact owned processes gone,
container removed, HTTP8000 unbound, original lease free then released and the
preexisting router restored. No root GPU job or reservation remains. Closure is
a dated observation, not admission for a later run. All six [owned roadmap
items](BACKEND.md#current-roadmap--2026-10-08-utc) remain open; Terminal Bench
stays stopped, collected, closed and deferred until modifications are finished.

## Bounded-integer original-weight protocol prepared — 2026-10-06 UTC

The optional developer campaign adds 66 separate checks, using bounded integer
schemas without enum/const shortcuts. Fifteen cases cover signs, zero, inclusive/
exclusive and fractional endpoints, prefix transitions, exact magnitudes beyond
int64 and through binary64 maximum. Both APIs use JSON and SSE; three invalid
schemas require HTTP400 per API. Independent integer oracles preserve all digits.
The 37 general GPU controls keep their existing count and scope.

Three focused HOST CTest groups pass (63 supervisor, five existing output-budget
and five new oracle tests). The initial mock omitted its bundle path and exits8;
the corrected fixture and frozen failed log are retained. Atomic-patch and
read-discovery failures remain local evidence. All105 provider files stay
hash-identical to qualified `9a4f45b1`; no C lifetime/parser/metric or model
source changes occur. Prior HOST sanitizer evidence retains its original scope.
[Protocol receipt](development/validation/schema-integer-gpu-protocol-host-2026-10-06.json).
Original-weight `.161` runs still need fresh admission. No GPU job/lease/waiter/
reservation is created by these HOST fixtures; `.157/.158` stay unused and no
dependency is installed. Python remains optional developer supervision only.
All six tasks stay open; Terminal Bench remains stopped/collected/closed/deferred last.

## Signed integer-bound source passes matching GPU controls — 2026-10-06 UTC

The sealed `9a4f45b1` source builds coherent 105-file HIP ON/OFF providers and
private LIE/model/reference consumers on `.161`. Actual compiler blocks verify
the model/frontend flags and the complete OFF archive linkage. Unchanged
original-weight AR37/MTP37 pass under separate fresh admissions; all server,
child, controller and supervisor exits are 0. The official Gufo HTTP frontend
is retained source only. [GPU receipt](development/validation/c17-schema-integer-point-gpu-2026-10-06.json)
binds the source, binaries, complete logs and retirement. Independent HOST58,
focused C1, Release4 and 30 complete witnesses retain their separate scope.
The existing enum-based GPU schemas do not independently exercise each new
bounded-integer branch; broader branches, faults, quality, resources and cost
remain open. No inference worker is added.

AR CPU 62.875 C, GPU 65.0 C, NVMe 64.85 C / MTP CPU 66.375 C, GPU 68.0 C, NVMe 66.85 C. Whole-process thread maxima are 44/44.
CPU98/NVMe85/lower guards and GPU observation remain intact. Fresh closure at
2026-10-06T15:22:54.143956+00:00 verifies all three supervisor/container-init identities gone,
containers removed, HTTP8000 unbound, original lease free then released and
router 187232 restored/only KFD. Model stat identities stay unchanged.
No remote job/client/build/lease/waiter/reservation or live local handle remains;
`.157/.158` stay unused. No tuning, dependency installation or push occurs.

Independent pinned-source analysis identifies the 2,048-word sparse-WMMA
dispatch guard and 8,192-word pitch at configured 1M capacity. This is a
source finding, not a measured cause of the frozen prefill decline or proof
of a speedup. Actual dispatch/quality/resource profiling remains in item 4.
All six owned tasks stay open; Terminal Bench remains stopped, collected,
closed and deferred last until functional changes and qualification finish.

## Signed integer-bound compilation passes HOST controls — 2026-10-06 UTC

The shared C17 integer compiler now owns ordered bounds, rounding, exact
represented binary64 magnitudes, exclusivity, empty intervals and signed
grammar alternatives. The default-ON adapter retains only native views/error
translation; three exact recipe edits preserve the original OFF algorithm.
All previous 102 provider files retain their identities; three new files make
the coherent inventory 105. The identical test-only compiler exposure is now
compiled once per arm and shared by its five consumers, with no skipped fixture.

[HOST receipt](development/validation/c17-schema-integer-host-2026-10-06.json)
records 58/58 ASan/UBSan/LSan checks, one focused C check and four Release checks.
Independent C controls cover 16,383 formats, 4,716 language decisions, 20 callback
refusals and 38 allocator failures. The new complete original/ON/OFF witness
agrees for 283 cases, 9,226 magnitude calls, 4,927 states and 574 masks. All 29
earlier complete groups (258 files) stay byte-identical. Initial test setup
misused the whitespace bootstrap symbol and exits 8; its log and the corrected
standalone integer fixture are retained. Read-discovery errors are also retained.
The first receipt generator exits 1 after counting three generated C++ files
as binaries; the corrected generator binds 119 executables/archives without
rerunning tests, and retains both metadata outcomes.
Sanitizers run outside ptrace with options unset and no suppression. CPU maximum
is 94.625 C under CPU98/NVMe85/lower guards; GPU remains masked/observe-only.

Matching new-source HIP ON/OFF/private consumers and original weights on `.161`
remain pending. The `33d12a02`/r31 GPU receipt excludes this increment. Typed
construction/bootstrap/errors and model/controller remain transitional; broader
quality, faults, private resources and matched cost remain open. No remote
job/lease/waiter/reservation is created, `.157/.158` stay unused and no push occurs.
All six owned tasks remain open. Terminal Bench stays stopped, collected,
closed and deferred last until functional changes and their qualification finish.

## Native HTTP deadlines cover the recorded 1M duration — 2026-10-06 UTC

The shared C HTTP transport, ordinary workload, canonical Gufo curve and
prepared multi-user client now accept deadlines up to 86,400 seconds. The
long-context preset defaults to 14,400 seconds; ordinary, curve and multi-user
defaults stay unchanged. The frozen physical 1M run took 7,478.56 seconds,
exceeding the former 7,200-second client maximum. Client declarations do not
configure the server or campaign supervisor.

[HOST validation](development/validation/native-http-deadlines-host-2026-10-06.json)
records three Release and three ASan/UBSan/LSan CTest contracts, all passing.
Tests cover the maximum in every client, ordinary/long-context defaults,
invalid values, exact report identity and existing HTTP/report/graph behavior.
Synthetic children use private ephemeral loopback ports and a PATH without
Python. The long-context fixture intentionally refuses nonlinear synthetic
calibration; it is not original-weight recall or performance evidence.
Sanitizers run outside sandbox ptrace with options unset and no suppression.
Maximum local build/test CPU is 76.75 C under the existing guards; GPU is
masked/observe-only. No new remote job, lease or reservation is created.
The capability matrix is corrected to retain current AR37/MTP37 and fixed
physical PP1,048,448/TG128 scope. All six owned tasks remain open; Terminal
Bench stays stopped, collected, closed and deferred last. No push occurs.

## C17 schema publication passes matching GPU controls — 2026-10-06 UTC

The sealed `33d12a02` source builds coherent 102-file HIP ON/OFF providers and
private LIE/model/reference consumers. Actual Ninja compiler/linker blocks
verify the complete OFF reference selection. The unchanged 37 original-weight
OpenAI controls pass in each AR/MTP mode on `.161`, with server/child/controller/
supervisor exits 0. [GPU receipt](development/validation/c17-schema-compile-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-schema-compile-openai-r31.tar.gz)
retain source identity, telemetry and actual closure. HOST56 and all 29 previous
complete witness groups keep their separate scope. The official Gufo HTTP
frontend is retained source only, not built or qualified by this gate.
Typed construction/bootstrap/callback-error and model/controller remain
transitional. Integer-bound interval construction is a remaining C++ algorithm.
Broader branch/fault/probability/quality/private-resource/matched-cost and 1M
recall gates remain open. No new performance or reactive C1 gain is claimed.

AR/MTP CPU maxima are 60.25/65.25 C; GPU 62.0/67.0 C; NVMe 62.85/64.85 C. Whole-process thread maxima are 44/44; the source adds no inference worker.
CPU98/NVMe85/lower guards and GPU observation remain unchanged. The local
read-location failure exits 2; the initial closure observer exits 1 because it
expected bundle absence after bundle creation. Both are retained; corrected
fresh closure passes, with no build/inference restart.
Fresh 2026-10-06T13:54:18.806004+00:00 closure verifies all three exact supervisor/container-init
identities retired, owned containers removed, HTTP8000 unbound, original lease
free then released, and router 177938 active/only KFD. Model/
predictor stats stay unchanged. All actual handles are collected. Root has no
remote job/client/build/lease/waiter/reservation; `.157/.158` remain unused.
No tuning, install, deployment or push occurs. All six owned tasks remain open;
Terminal Bench stays stopped/collected/closed/deferred last.

## C17 compilation and prompt publication pass HOST controls — 2026-10-06 UTC

The shared C17 workflow now owns root/Visit sequencing, native prompt
serialization, finalization, predicate binding, program creation, initial-state
validation and atomic output publication. Independent immutable prompt bytes
are shared by reasoning/tool facades. Typed construction/bootstrap/errors and
model/controller remain transitional; the autonomous C executor is unfinished.

[HOST evidence](development/validation/c17-schema-compile-host-2026-10-06.json)
records 56/56 ASan/UBSan/LSan checks, one final focused C check, three Release
provider gates and 29 complete unchanged original/ON/OFF witnesses (258 files).
Four publications, 15 refusals, 15 allocation faults and four typed exception
categories pass. Eight exact edits preserve original OFF behavior; 102 provider
files include 90 first-party and 12 vendor/provenance files. Original upstream
and all 99 previous provider files retain their identities. The source-wiring
failure exits 1; the first sandbox-ptrace LSan execution exits 8. Both are
retained. Final sanitizers run outside ptrace with options unset, no suppression
and no source workaround. Maximum build/test CPU is 88.625 C; existing CPU98,
NVMe85/lower guards and masked/observe-only GPU remain unchanged.

Matching `.161` HIP ON/OFF providers and frontend consumers must be rebuilt and
qualified; the earlier `72e9e831`/r30 receipt excludes this new source. No new
GPU, quality, performance or C1/reactive gain is claimed. All six owned tasks
remain open. All local test handles are collected; no root remote job/client/
build/lease/waiter/reservation is created. Terminal Bench remains stopped,
collected, closed and deferred last. Assigned DGX/weight-format/Point work stays
outside this queue. No push, deployment or tuning occurs.

## C17 derived schema roots pass matching GPU controls — 2026-10-06 UTC

The sealed `72e9e831` source compiles coherent 99-file HIP ON/OFF providers and
matching private model/frontend consumers. Actual Ninja commands verify the
whole OFF reference linkage. The new build passes the unchanged 37
original-weight OpenAI controls in each AR/MTP mode on `.161`, with all
server/child/controller/supervisor exits 0. The
[GPU receipt](development/validation/c17-schema-store-point-gpu-2026-10-06.json) and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-schema-store-openai-r30.tar.gz) retain actual runs,
source identities and closure. These selected controls complement the frozen
HOST54 and 29 complete unchanged witness groups; they do not prove every
compiler branch, quality, faults, private resources or performance. Remaining
compiler orchestration, typed construction/errors/prompt and model/controller
are transitional.

AR/MTP CPU maxima are 60.75/65.875 C, GPU 66.0/66.0 C and NVMe 64.85/62.85 C. Whole-process thread maxima are 44/44; no inference worker is added.
CPU98/NVMe85/lower guards and GPU observation remain intact. The initial
build-log collector selected the wrong kind and exits 1; its metadata is
retained and the corrected collection exits 0. No build or inference rerun
results from that collection error.

Fresh 2026-10-06T12:41:26.066915+00:00 closure verifies all three exact supervisor/container-init
identities retired, owned containers removed, HTTP8000 unbound, original lease
free then released and router 168702 active/only KFD.
Model/predictor stats remain unchanged. Root has no remote job/client/build/
lease/waiter/reservation or live local handle; `.157/.158` remain unused.
No tuning, install, deployment or push occurs. All six owned tasks remain open;
Terminal Bench stays stopped/collected/closed/deferred last until functional
modifications and matching qualification finish.

## C17 derived schema root ownership passes HOST controls — 2026-10-06 UTC

Per-compilation derived values and transformation/normalization staging now
share the C17 root collection. Adoption and result extraction preserve native
root/child/view identities without cloning; C17 owns cumulative admission,
bounded collection heap and retirement. Typed views/errors and the remaining
compiler orchestration/model controller are still transitional. Two exact guards
preserve original OFF compiler storage and algorithms; provider identity binds
99 files and the new recipe. Reactive scheduling, workers, request/KV formats
and default dependencies remain unchanged.

The [HOST receipt](development/validation/c17-schema-store-host-2026-10-06.json)
records 54/54 ASan/UBSan/LSan tests in one complete run, two final focused C
checks and three corrected Release provenance gates. All 29 complete previous
original/ON/OFF witness groups (258 files) remain byte-for-byte unchanged.
The C fixture covers 32,810 checks and ten refusals, including growth overlap;
1,025 native roots and 2,049 typed insertions retain stable identities. The
initial provenance run exits 8 because its strict count remained 96; the
corrected 99-file run passes and both outcomes are retained. CPU maximum is
94.625 C under CPU98/NVMe85/lower guards; GPU remains masked/observed only.
This source has no matching GPU or performance qualification yet; `ad53e681`/r29
remains separate. All local handles are collected. No remote job, client, build,
lease, waiter, reservation or publication is created. All six owned tasks remain
open; Terminal Bench stays stopped/collected/closed/deferred last until functional
modifications and matching qualification finish.

## Immutable C17 grammar storage passes selected GPU controls — 2026-10-06 UTC

The matching sealed `ad53e681` source compiles complete 96-file HIP ON/OFF
providers and all matching private model/frontend consumers. Both providers
bind the six-edit storage recipe, and the reference links whole OFF archives.
It passes the unchanged 37 original-weight OpenAI controls in each AR/MTP mode
on `.161`; every server/child/controller/supervisor exits 0. The
[GPU receipt](development/validation/c17-grammar-storage-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-grammar-storage-openai-r29.tar.gz)
preserve these selected integrated controls separately from the frozen HOST52,
29 complete language/state/mask witnesses and nine untimed handoff probes.
There is no new direct or throughput comparison. Remaining typed construction/
value/error/prompt facades and model/controller are transitional.

AR/MTP CPU maxima are 61.625/66.75 C, GPU 63/68 C, and NVMe
67.85/66.85 C. Whole-process thread maxima are 44/44;
no inference thread is added. CPU98/NVMe85/lower guards and GPU observation
remain intact. Fresh 11:37:22 UTC closure verifies all three exact
supervisor/container-init identities retired, owned containers removed,
original lease free then released, router 159528 active/only KFD and
HTTP8000 unbound. Model/predictor stats are unchanged. Root has no remaining
remote job/client/build/lease/waiter/reservation or live local handle;
`.157/.158` remain unused. No tuning/install/deployment/push occurs. Broader
branch/fault/probability/quality/private-resource and matched-cost gates
stay open. All six owned tasks remain open; Terminal Bench stays stopped,
collected and deferred last until functional changes and qualification finish.

## Duplicate C++ grammar tables removed; HOST checks pass — 2026-10-06 UTC

Default-ON finalization/composition now publish the finished C program without
copying rules, sequences or classes into private C++ vectors/bitsets. Six exact
guards preserve original OFF storage and algorithms. Provider receipts bind the
new recipe and reject missing, changed or drifted identities. The private layout
changes, so providers and consumers must rebuild together; public C ABI, request/
KV state, reactive scheduling, metrics, workers and dependencies do not change.
Remaining typed construction/value/error/prompt facades and model/controller
are transitional.

The [HOST receipt](development/validation/c17-grammar-storage-host-2026-10-06.json)
records 52/52 ASan/UBSan/LSan tests in one complete run, three focused Release
provider checks and all 29 preceding complete original/ON/OFF witness hashes
unchanged. Nine matched final-handoff probes compare exact prior C17 helper/
library/header bindings with the corrected current fixture. At 4,096 extra
rules, previous builder/reasoning/tool C++ calls are 8,201/8,232/8,212; every new
handoff uses one 32-byte shared-pointer control allocation. Private object size
is 120/72 bytes before/after on the tested host. These are untimed C++ heap
observations, excluding C buffers, whole construction/model costs and GPU speed.
Six owner refusals in each control preserve unpublished data; source owners retire
before language checks and every traced predicate retires finally.

The initial new fixture passes an allocator instead of its description (build
exit 2), then incorrectly requires whitespace while its tool text omits it
(two test exits 8). Failed sources/binaries/logs remain; the fixture now checks
empty/nonempty JSON whitespace and production source is unchanged by correction.
Sanitizers run outside ptrace with options unset and no suppression. Peak local
CPU is 91.625 C under CPU98/NVMe85/lower guards; GPUs are masked. The no-model
server and native bench link; these are not original-weight serving results.

This source needs its own sealed HIP ON/OFF build and original-weight gates on
`.161`; `3c4cac56`/r28 excludes it. Broader branches, faults, probabilities,
quality, private resources and matched cost stay open. All six owned tasks stay
open. Terminal Bench remains stopped/collected/closed/deferred until functional
modifications and matching qualification finish. No remote run/build/lease/waiter/
reservation/restart, push or deployment occurs in this HOST increment.

## Root schema admission passes host and selected GPU checks — 2026-10-06 UTC

The default-ON compiler now uses shared C17 for root reference traversal,
cycle identities, resolved object-root validation, original-schema Visit
admission and whitespace/body root construction. A lazy bounded C memo retires
before Visit/return; one work budget covers the whole chain. JSON-object mode
skips schema readers/visitors and reuses the C generic builder. Two exact guarded
edits retain original OFF behavior. Private prompt/value/exception views,
construction facades/template projections and model/controller remain
transitional. No reactive worker, RNG, request/KV payload or dependency changes.

The [host receipt](development/validation/c17-schema-root-host-2026-10-06.json)
binds 47 independent C oracles, 24 callback refusals, six allocation refusals
and chains through 129 identities. Three focused ASan/UBSan/LSan C contracts
pass. The complete host run passes 50/51 checks; its sole failure is a new
fixture that omitted the original dead-prefix mask exception. Correcting only
that fixture and rerunning its comparison passes, giving 51 unique host checks
cumulatively, without a second complete run. The new original/ON/OFF witness
has 86 cases, 29 successful compilations, 78 accepted values, 3,870 transitions
and 4,410 mask queries, including 2,693 identical refusals. All 28 prior complete
witness hashes are unchanged; the total is now 29 groups.

Four focused Release checks pass, including provider/target refusal gates.
All 59 public headers compile strictly as C17/C++17; the new C object has no
C++ imports. The no-model server and native bench link. The provider binds
96 files (84 first-party and 12 vendor/provenance), preserving all 93 prior
file hashes. Peak local CPU is 88.125 C under CPU98/NVMe85/lower guards, with
GPUs masked. The failed exact-edit ordering, its follow-on empty build,
sandbox/ptrace LSan refusals, initial root witness and offline QA assertions
retain their actual exits; no sanitizer is suppressed.

The matching sealed `3c4cac56` build on `.161` verifies both complete 96-file
HIP providers, ON primary/OFF reference private consumers and all three OFF
numerical/core archives. It passes the unchanged 37 original-weight OpenAI
controls in each AR/MTP mode. The
[GPU receipt](development/validation/c17-schema-root-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-schema-root-openai-r28.tar.gz)
retain this qualification separately from the unchanged host receipt and r27.
No new direct C1 or performance measurement is recorded. The host root witness
is not coverage of every root branch on GPU.

AR/MTP CPU peaks are 62/66.5 C, GPU peaks 63/68 C and NVMe peaks
65.85/64.85 C. Recorded whole-process thread maxima are
44/44; no inference worker is added. Fresh 10:31:42 UTC closure verifies
all three exact supervisors/container-init identities retired, owned containers
removed, the original lease free then released, router 150313 active/only KFD
and HTTP8000 unbound. All server/child/supervisor/controller exits are 0; model
and predictor stats are unchanged. An observer's exclusive local output-name
refusal is preserved with actual exit 1; its correction never restarts inference.
Two offline verifier errors retain exits 1: ignored HOST fixtures require their
frozen hashes, and a removed Ninja reader helper needs restoration. The corrected
verifier passes; its sources and refusals have a separate portable supplement.
Broader branches, faults, probabilities, quality, private resources and matched
cost remain open. All six owned roadmap tasks remain open. Root has no remote
job/client/CPU/GPU/build/lease/waiter/reservation or live local handle.
Terminal Bench remains stopped/collected/closed/deferred until functional
modifications and matching qualification finish. No push or deployment occurs.

## Request grammar state ownership passes host and selected GPU checks — 2026-10-06 UTC

Default-ON byte/token transitions, completion, canonicalization and mask queries
now borrow owned C snapshots directly; results transfer an owned C handle.
Repeated vector/string import/export is removed from this runtime path.
Sampler/MTP copies use independent C17 deep duplication with saved allocator
and limits. Copy assignment publishes after success; move/clear retire only
their owned snapshot. Explicit legacy-vector transfer remains available outside
the default-ON runtime. Private C++ value/error/view glue remains, alongside
schema/regex/template construction and the model/controller. This does not
complete the autonomous C executor or establish a speedup.

The [host receipt](development/validation/c17-request-state-host-2026-10-06.json)
binds 2,080 independent frame-copy oracles, 68 C copy allocator refusals, three
private assignment refusals, 306 pristine/ON/OFF complete-state copy witnesses
and four joined readers completing 256 iterations each. The selected state
borrow/copy/move/advance path performs zero C++ allocations. All 50 sanitizer
host checks pass and all 27 preceding complete witness hashes remain unchanged;
the new complete-state group brings the total to 28. Three focused C sanitizer
checks pass. Release checks pass cumulatively at 87 unique: the first full run
passes 86, then the corrected provider verifier passes its focused rerun.
The 58 public headers compile as C17/C++17 and the no-model server/bench link.
Peak observed local CPU is 93.125 C under CPU98/NVMe85/lower guards; GPUs are
masked and observe-only.

Three exact guarded edits preserve the original OFF state/algorithms. The
provider inventory now binds 93 files (81 first-party and 12 vendor/provenance).
Private C++ request types require the provider's selected flag; the independent
vocabulary header-view fixture retains its narrower size/layout scope. Initial
alias, stale generated variant, mixed-private-type fixture and inventory-count
failures retain their actual exits. Recipe dependencies now trigger exact
variant regeneration. A lost detailed test log and its offline writer failure
are retained; a single C test rerun binds the missing allocation/lifetime detail.
No sanitizer suppression, foreign process action or new dependency occurs.
The benchmark control now builds/links a complete OFF provider instead of
interposing an OFF sampler over ON numerical/controller objects. Host receipt
gates accept OFF and reject ON or mismatched-target archives. Build instructions identify the
second provider and the option to omit this comparison executable.

The matching sealed `117cbae6` build on `.161` compiles both complete HIP
providers and passes 37 original-weight OpenAI controls in each AR/MTP mode.
Collected Ninja commands verify ON primary/OFF reference private consumers and
all three OFF numerical/core archives. Two direct C1 controls at prefix depths
0/4,096 have identical complete physical inputs, 128 output IDs and full prefill/
final-decode frontier hashes between LIE and Gufo. Warmup0/rep1 controls qualify
these selected paths; they do not establish a speedup. The
[GPU receipt](development/validation/c17-request-state-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-request-state-openai-r27.tar.gz)
retain source, options, complete witnesses and actual exits separately from the
unchanged host receipt and the earlier `688b74c5` evidence.

AR/MTP CPU peaks are 61/65.625 C, GPU peaks 63/66 C and NVMe peaks
62.85/67.85 C. HTTP modes observe 44 whole-process threads; direct controls
observe 43. No inference worker is added. Fresh 09:24:11 UTC closure verifies
all five exact supervisors/container-init identities retired, owned containers
removed, the original lease free then released, router 140911 active/only KFD
and HTTP8000 unbound. All server/child/supervisor/controller exits are 0 and
model/predictor stats are unchanged. An observer's mistaken terminal-phase
assertion and an offline closure-script syntax failure are retained; corrected
observations and validation never restart inference. Broader correction/fault/
probability/quality/private resource/matched-cost gates and all six owned tasks
stay open. Root has no remote job/client/CPU/GPU/build/lease/waiter/reservation
or admitted restart and preserves `.157/.158` non-use. Terminal Bench stays
stopped/collected/closed/deferred until modifications and qualification finish.

## Primitive ownership passes host and selected GPU checks — 2026-10-06 UTC

`lie/grammar_lexeme.h` now owns immutable whitespace/number/string predicates,
ordered retained tables, construction-only schema identity memo and C-only hot
runtime dispatch. Numeric/DFA policies have additive atomic retains; final
release retires dependencies. Table growth, self-import, clone and memo
first-publication semantics preserve pinned order/identity. Sealing refuses
mutations. Refusals preserve logical contents and outputs, with documented
capacity/accounting exclusions. No inference thread, RNG, reactive frontier,
KV payload format or production dependency changes. Six guarded edits retain
complete original OFF classes/vector/map. C++ facades/errors, schema/regex
compilation, template projections, request-state vectors and model/controller
remain transitional; this does not complete the autonomous C executor.

The [host receipt](development/validation/c17-lexeme-host-2026-10-06.json) binds
34,889 C assertions, eight ownership allocator and two numeric-query refusals,
16 joined readers completing 1,024 iterations, all 27 earlier complete witness
hashes and the new 92-file inventory (80 first-party + 12 vendor/provenance).
All 87 native Release, 60 core ASan/UBSan/LSan and 48 full host checks pass.
Three additional optional allocation-retirement checks also pass; the actual
focused selection runs four including a repeated numeric check, for 51 unique
host checks. Local CPU peaks at 94.75 C under CPU98/NVMe85/lower guards,
with GPU masked and observe-only. The 58 public
headers compile together as C17/C++17 and the no-model server/bench link.
Initial host build exit 2 is retained: the compiler's predicate-map field needed
the same guarded C memo type as its normalized-value bridge. Corrected builds
pass. No sanitizer suppression or foreign process action occurs.

The matching sealed `688b74c5` HIP build on `.161` binds all 92 provider files,
followed by 37 selected original-weight OpenAI controls in each AR/MTP mode.
All server/child/supervisor/controller exits are 0 and model/predictor stats
remain unchanged. The
[GPU receipt](development/validation/c17-lexeme-point-gpu-2026-10-06.json) and
[portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-lexeme-openai-r26.tar.gz)
bind this increment separately from the preceding `5227bf4f` evidence. The host
receipt retains its original host-only scope.

AR/MTP CPU peaks are 60.25/64.875 C, GPU peaks 63/64 C and NVMe peaks
61.85/64.85 C. Both modes observe 44 whole-process threads, including runtime
helpers; there is still one device-owner worker. Fresh 08:10:48 UTC closure
verifies all three exact supervisor and container-init identities retired,
owned containers removed, the original lease free then released, router 128711
active/only KFD and HTTP8000 unbound. All handles are collected with exit 0.
Broader branches, faults, independent probabilities, private resource,
quality and matched-cost gates stay open; all six owned roadmap tasks remain
open. Root has no remote job/client/build/lease/waiter/reservation and keeps
`.157` non-use. Terminal Bench stays stopped/collected/closed/deferred until
functional modifications and matching qualification finish. No performance
gain is claimed.

## Typed JSON ownership passes host and GPU checks — 2026-10-06 UTC

`lie/json_value.h` now owns scalar/string/key bytes, ordered object/array child
storage, clone/move/replacement, typed parsing and serialization. Refusals retain
content and output handles; child identity survives sibling insertion. Copies
stage before replacement, moves retire sources after success, and destruction
is iterative through the 512-level bound. The private C++ facade translates
references/errors and locks lazy string projections; immutable reads never mutate
or create a C tree. No inference worker, reactive/event/RNG/cache-format or
production dependency changes. The full original OFF Value/parser remain.

The [host receipt](development/validation/c17-json-value-host-2026-10-06.json)
binds 18,499 C assertions, 113 allocator, 11 view and 54 output refusals, 11
private projection allocation refusals, and 2,007 complete pristine/ON/OFF value
witnesses. All 26 prior complete hashes, including 34,071 JSON parser cases,
remain unchanged. All 86 Release, 59 ASan/UBSan/LSan core and 51 final host checks
pass. Each arm's eight immutable readers completes 512 iterations and joins all
fixture threads. The 57 public headers compile together as C17/C++17; the no-model
server and bench link. Peak observed local CPU is 94.25 C with CPU98/NVMe85/lower
guards, GPU masked and observe-only. Initial ptrace/socket/inventory/build/test
selection failures retain actual exits; the empty exit0 selection is not a pass.

The provider binds 89 files: 77 first-party and 12 vendor/provenance; 84 earlier
bindings and all 1,019 official Gufo/11 Ryu files are unchanged. The matching
sealed `5227bf4f` HIP build passes on `.161`, followed by 37 selected
original-weight OpenAI controls in each AR/MTP mode. All server/child/supervisor/
controller exits are 0, and target/predictor stats remain unchanged. The
[GPU receipt](development/validation/c17-json-value-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-json-value-openai-r25.tar.gz)
bind the exact provider/application, collected results and retired processes.
Host-only checks keep their original scope; these selected GPU controls do not
qualify every typed-value branch or private projection cost.

AR/MTP CPU peaks are 61/66.375 C, GPU peaks 66/67 C and NVMe peaks both 64.85 C.
Both modes observe 44 whole-process threads, including runtime helpers; no new
inference worker or performance gain is claimed. Fresh 06:55:39 UTC closure
verifies all three exact supervisors retired, owned containers removed, the
original lease free then released, router 121639 active/only KFD and HTTP8000
unbound. Unrecorded AR/MTP init identities remain unknown. Predicate/model/
controller ownership and broader numerical/fault/private-resource/quality/
matched-cost gates stay open. All six owned tasks remain open. Root has no remote
job/client/build/lease/waiter/reservation and preserves `.157` non-use. Terminal
Bench remains stopped/deferred until modifications and qualification finish.

## Complete JSON parser passes matching GPU controls — 2026-10-06 UTC

The sealed `904774da` source builds on `.161` in the pinned ROCm 10 image,
with all 86 provider bindings exact: 74 first-party and 12 vendor/provenance.
Separate original-lease windows pass the unchanged 37 OpenAI controls in each
AR/MTP mode, including functions, strict JSON output, choices, probabilities,
Responses lifecycle and automatic output budgets. All native/server/controller
exits are 0 and target/predictor stats are unchanged. The
[GPU receipt](development/validation/c17-json-parser-point-gpu-2026-10-06.json)
and [portable raw evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-json-parser-openai-r24.tar.gz)
bind the new parser recipe, build, actual processes and all collected results.
The [host receipt](development/validation/c17-json-parser-host-2026-10-06.json)
retains its original scope.

AR/MTP CPU peaks are 64.5/66.25 C, GPU peaks 65/66 C and NVMe peaks 61.85/64.85 C.
Both modes observe 44 whole-process threads, including runtime helpers; the C
parser adds no thread. CPU98/NVMe85/lower guards and GPU observation remain active.
Fresh 05:37:41 UTC closure verifies the three exact supervisors retired,
containers removed, original lease free then released, router 114617 active/only
KFD and HTTP8000 unbound. Unrecorded AR/MTP container-init identities remain
explicitly unknown. The initial observer hash mismatch, local summary error and
corrected stale peer status remain retained; no inference is replayed for them.

Selected integrated paths qualify; typed JSON/key/value/predicate containers,
model/controller ownership and broader branch/fault/probability/private-resource/
quality/matched-cost gates remain open. All six owned tasks remain open. Root has
no standing remote job/client/build/lease/waiter/reservation and keeps `.157`
non-use. Terminal Bench stays stopped/deferred until functional modifications
and matching qualification finish. No performance gain is claimed.

## Complete JSON parser passes host checks — 2026-10-06 UTC

Complete single-root syntax, iterative traversal, UTF-8/escape/surrogate decoding
and decoded duplicate-key detection now use the shared C17 core. The private
adapter constructs typed trees and translates exceptions. The public events
contract defines borrowed spans, complete staging discard on refusal, allocator
cleanup and bounded input/work/storage. It preserves the existing tools API,
default-ON selection, original OFF parser and current worker/event/RNG contracts.

The [source-bound host receipt](development/validation/c17-json-parser-host-2026-10-06.json)
records 1,301 independent C checks, 368 allocator and 602 callback refusals,
34,071 complete pristine/ON/OFF tree/bit/dump/error witnesses, and all 25 earlier
unchanged witness groups. Eighteen focused Release checks, 18 sanitizer checks
and 43 full host comparisons pass. All 56 public headers compile together in
C17/C++17; the no-model server and bench link. Initial provider-fixture omission,
fixture buffer overflow and public-name conflict retain their actual failures.

The provider now binds 86 files: 74 first-party and 12 unchanged vendor/provenance
files. All 1,019 pinned official Gufo files remain unchanged. This is host
qualification only; the existing `20777005` GPU receipts do not qualify the new
parser. Matching sealed HIP build and original-weight AR/MTP controls remain
pending. Peak local CPU is 90.125 C with CPU98/NVMe85/lower guards; GPU is masked and
observe-only. No new dependency, cache-format change, inference thread, speedup,
remote GPU build/run or root `.157` activity is claimed. All six owned tasks
remain open. Terminal Bench stays stopped and deferred until modifications and
matching qualification finish; root creates no standing remote reservation.

## Bank refusal and zero-scale controls qualified — 2026-10-06 UTC

On the unchanged `20777005` runtime, separate `.161` AR/MTP windows each pass
three original-weight successes and twelve exact admission refusals. Absent
bank, admitted sparse nonzero bank at zero scales, and fresh core after refusals
retain identical 272 physical inputs and 32 outputs, also equal across modes
([receipt](development/validation/steering-admission-point-gpu-2026-10-06.json)).
Malformed geometry/nonfinite/nonregular/missing files retain actual native exit
1 before readiness or a numerical job. MTP drafts six and accepts zero in each
positive case; this qualifies drafting/output parity, with no accepted-burst
claim. The original MTP QA exit 1 remains preserved and collected.

AR/MTP CPU peaks are 56.625/57.875 C, NVMe 69.85/70.85 C, whole-process threads
44/44, including runtime helpers. Sixteen host and 61 campaign checks pass.
The portable archive retains 176 members, without model/KV payloads. All three
windows are collected/retired; fresh 04:33:39 UTC closure verifies original lease
free/released, HTTP8000 unbound and router 107144 active/only KFD. Unrecorded
container-init identities remain explicit; exact supervisor retirement and owned
container removal are verified. CPU98/NVMe85/lower guards remain active.

No runtime/ABI/format/dependency/thread change, GPU rebuild/conversion/heavy hash
or `.157` activity occurs. Learned-bank quality, independent graph/correction/GPU
fault oracles, vision and matched cost remain open. All six owned tasks remain
open; Terminal Bench stays stopped/deferred, with no standing reservation.

## MTP admission oracle corrected; raw failure retained — 2026-10-06 UTC

The first original-model AR admission window passes all three successes and
twelve native refusals. Its MTP counterpart completes the absent-bank native
process with exit 0, drafts six tokens and accepts zero. The QA wrapper exits 1
because it incorrectly demands positive acceptance for this equivalence test.
All raw exits/logs are collected; fresh 04:29:00 UTC closure verifies both windows
retired and the original lease free/released with router 105618 active/only KFD.

The corrected oracle requires actual drafting and valid acceptance counters,
including zero accepted; exact confirmed output equality remains mandatory.
Sixteen host checks and the unchanged 61 campaign checks pass
([receipt](development/validation/steering-admission-draft-host-2026-10-06.json)).
This does not qualify an accepted MTP burst. Original scheduled steering already
retains its independent three accepted proposals. A new MTP campaign requires
fresh admission. Runtime/ABI/cache/dependencies/threads remain unchanged and
Terminal Bench remains stopped/deferred.

## Steering bank admission gate prepared — 2026-10-06 UTC

Fifteen host refusal/equivalence checks and 61 campaign checks pass
([receipt](development/validation/steering-admission-host-2026-10-06.json)).
The optional `modern-core-steering-admission` profile requires three original-weight
successes per mode: absent bank, admitted nonzero bank at zero scales, and a fresh
core after twelve exact loader refusals. Successful physical inputs and all 32
confirmed output IDs must match. Truncation, oversized/empty files, NaN/infinities,
directory, symlink, FIFO and missing file must each retain native exit 1 before
readiness or a numerical job. Host fixtures are not GPU qualification.

The `20777005` runtime's 83 provider bindings remain unchanged. No product/default
CTest Python dependency, ABI, cache format or inference thread is added. CPU peak
is 46 C. Original-weight execution requires fresh `.161` admission; no standing
lease or remote job is created. All six tasks remain open and Terminal Bench
stays stopped/deferred until modifications and matching qualification finish.

## Scheduled steering/cache passes selected GPU cases — 2026-10-06 UTC

The unchanged qualified `20777005` runtime passes separate original-weight AR/MTP
windows on `.161`, with six independent native processes per mode. A sparse
nonzero 48-by-2560 fixture exercises FFN/attention changes at physical indices
128, 273 and 279. Plans retain the fresh 272-token history, reject a divergent
2,064-token saved spelling, and restore exactly 128 compatible SSD tokens before
the first unapplied step. All three scheduled requests per mode produce the
same 32 output IDs and final policy history, also equal across AR/MTP. MTP drafts
14 and accepts 3 in every scheduled case. All twelve native processes and both
supervisors exit 0 ([receipt](development/validation/steering-physical-index-point-gpu-2026-10-06.json)).
Eighteen host gate and 60 campaign tests pass; the
[host receipt](development/validation/steering-restart-host-2026-10-06.json)
retains its original host-only scope.

Both windows are collected and retired. Fresh 04:04:00 UTC closure verifies
their exact identities absent, the original lease free then released,
HTTP8000 unbound and router 101740 active/only KFD. CPU peaks are 64/65.5 C,
NVMe peaks 71.85/75.85 C and whole-process thread maxima 44/44, including runtime
helpers. CPU98/NVMe85/lower guards remain active. No new runtime, ABI, format,
dependency, inference thread, GPU build or `.157` activity occurs. Learned DS4
direction quality, independent graph/correction/fault oracles, vision, later
mixed-history lookup and matched cost remain open. All six owned tasks remain
open; Terminal Bench stays stopped/deferred and root has no standing reservation.

## SSD text reconstruction passes selected original-weight cases — 2026-10-06 UTC

On `.161`, distinct cold/hot core processes recover the exact saved physical
history from identical visible text: 2,048 tokens in AR and 2,064 in MTP,
versus 256/272 tokens from fresh BPE. Both hot requests have zero prefill and
32 output IDs identical to their cold counterparts. MTP drafts 28 and accepts
21 in each process. The [receipt](development/validation/ssd-text-restart-point-gpu-2026-10-06.json)
binds the unchanged qualified `20777005` runtime, all raw exits and the
[portable report](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#ssd-text-reconstruction-across-processes).

AR passes with exit 0. Two earlier MTP attempts retain their missing-predictor
mount failure and refusal of a plain repeated-character case with no accepted
draft. All four processes in the final MTP case exit 0, but its wrapper exits 1:
the test expected the early 2,048-token checkpoint instead of the full 2,064-token
prompt already captured before decode. Corrected strict offline validation
passes; raw failures remain unchanged and no GPU replay occurs. Twelve parser
and 59 campaign host tests pass. Product dependencies, runtime/ABI/format and
inference thread count are unchanged.

All four windows are retired and collected. Fresh 03:26:37 UTC closure verifies
the original lease free then released, HTTP8000 unbound and router 97498 active
as the only KFD owner. Selected AR/MTP CPU peaks are 63.875/65.125 C; the earlier
rejected MTP case peaks at 70.75 C. Whole-process thread maxima are 44, including
runtime helpers. CPU98/NVMe85/lower guards remain active. Root has no standing
job, client, build, lease, waiter or reservation and retains `.157` non-use.
Scheduled physical-index steering, broader quality/fault/probability and matched
cost gates remain open. All six owned tasks remain open; Terminal Bench stays
stopped and deferred until modifications and matching qualification finish.

## Matching composition/codec GPU controls pass — 2026-10-06 UTC

The sealed `20777005` source builds on `.161` in the pinned ROCm 10 image,
with 83 exact provider bindings: 71 first-party files and 12 vendor/provenance
files. Separate fresh original-lease windows pass 37 unchanged OpenAI controls
in each AR/MTP mode, including strict schemas/functions, choices, logprobs,
seeded replay, stored/background Responses and automatic output budgets.
The [receipt](development/validation/c17-binary64-point-gpu-2026-10-06.json)
binds all source/binaries and actual exits. The build and both servers exit 0;
target/predictor stats stay unchanged. CPU peaks are 71.5 C
for the build, 61.5 C for AR and 66.25 C for MTP.
Whole-process thread maxima are 44/44, including runtime helpers;
no new inference thread or speedup is claimed.

All three supervisors/container identities and their leases are retired and
collected. Fresh 2026-10-06T02:25:58.888806+00:00 closure verifies the original lease free
then released, HTTP8000 unbound and restored router 91291 active/only KFD,
with no foreign client or hot guard. CPU98/NVMe85/lower guards stay active and
GPU temperature is observed only. No tuning, installation, deployment or `.157`
activity occurs. A failed read-only AR observer and receipt-only filename
errors retain their actual exits; observation is corrected on the same owner,
with no inference restart or gate change. The portable archive retains all 97
members and preserves the previous archive-index bytes.

This qualifies selected integrated paths in the newer composition/codec source.
Typed containers/lexer/predicate/model/controller ownership, individual branches,
independent probability/fault/quality/allocation-exact/matched-cost and SSD BPE
gates remain open. All six owned roadmap tasks stay open; Terminal Bench remains
stopped and deferred until modifications and matching qualification finish.

The dedicated `modern-core-ssd-text-restart` qualification profile now has ten
passing host rejection/comparison checks
([receipt](development/validation/ssd-text-restart-host-2026-10-06.json)). Four
independent core processes calibrate a character token, measure fresh BPE,
persist 2,048 separated physical tokens, then restore that longer history from
the same visible text. Cold/hot confirmed output IDs must match; RAM retention
is off and SSD drain/hit counters must confirm actual persistence/reuse.
This is optional developer tooling, with no new product/default-CTest dependency,
runtime code, ABI or format change. Original-weight execution and scheduled
physical-index qualification remain pending.


## JSON binary64 conversion uses the shared C17 core — 2026-10-06 UTC

The model-neutral `lie/binary64.h` ABI now supplies shortest JSON number spelling
and full-span nearest-even parsing to the schema adapter and provider JSON
conversion. Pinned bundled Ryu supplies the C shortest formatter and short
parser; first-party C code owns spelling, strict JSON syntax and exact long
decimal conversion. The latter keeps 800 significant digits and a sticky tail,
so later nonzero digits still affect midpoint decisions. Caller text/work bounds
and refusal preserve outputs. No locale, floating environment, heap allocation,
mutable cache or inference thread is introduced by these public codec calls.

The [source-bound host receipt](development/validation/c17-binary64-host-2026-10-06.json)
records 17 focused Release, 17 ASan/UBSan/LSan and
42 pristine/default-ON/OFF host checks. The 106,273 complete
JSON witnesses agree; all 24 earlier witness hashes remain unchanged.
Independent C fixtures cover 77 bit/rounding oracles and 122 refusals,
including normal/subnormal midpoints and a nonzero digit beyond 17,000 zeros.
The MPFR decimal and independent shortest/bit QA probe reports
1,013,356 combined checks; allocator hooks observe
zero heap calls during the selected public C calls only. All 55 public
headers compile as C17/C++17. Provider binding grows to 83 files: 71 first-party
files and 12 vendor/provenance files. Ryu's eleven unchanged files retain their
upstream licenses, with BSL-1.0 selected; they are not first-party MIT source.
Default products and default CTest remain Python/MPFR-free.

The initial fixture build exits 1 on a strict indentation warning; it is fixed
without relaxing warnings, and the actual failure is retained. An initial
official-source DNS failure also retains curl exit 6. Final sanitizer checks
run outside ptrace with overrides unset and no disabled checks. CPU peaks
92.625 C under the CPU98/NVMe85/lower exposed guards. No GPU run,
remote build, lease or reservation is added. The latest matching original-weight
source remains `a24875f` (66 files); it does not qualify this composition/codec
increment. Typed containers/lexer/predicate storage and model/controller
ownership, matching provider/application and original-weight gates, individual
branches/faults/resources/cost and SSD BPE remain open. All six owned tasks stay
open; Terminal Bench remains stopped and deferred until modifications and their
qualification finish.


## Immutable reasoning/tool composition uses C17 — 2026-10-06 UTC

The shared `lie/grammar_composition.h` contract now owns marker automata,
ordered alternatives, JSON tool-name quoting, argument-program identity reuse,
rule/class/lexeme remapping and completion/parallel policy. The private adapter
copies typed templates and retains immutable predicates; construction policy
is C17. Three exact recipe edits retain both original OFF algorithms. The
additive program-description API exports borrowed immutable tables without
calling predicates or changing the existing grammar ABI.

The [host receipt](development/validation/c17-composition-host-2026-10-06.json)
records 16 Release/16 sanitizer/40 pristine-ON-OFF checks.
All 23 earlier complete witness hashes stay unchanged. New comparisons
cover 327 cases and 19002 complete prefix states/masks, including all 256
name bytes, repeated predicate imports, nested reasoning and strict/parallel/plain
modes. Independent C checks cover 582 oracles and 43 refusals, every observed
construction allocation failure and exact requested-byte accounting. Sealed
runtime tables survive composition retirement. All 54 headers compile as C17/C++17;
provider source/header/glue inventory now has 69 files.

The first sanitizer test exits 8 because LeakSanitizer refuses ptrace; its actual
log is retained. Two new comparison-fixture attempts also retain their explicit
root-object and no-valid-token diagnostics; only the fixture was corrected.
The same tests pass outside ptrace with ASan/UBSan/LSan enabled
and overrides unset. CPU peaks 90.125 C under CPU98/NVMe85/lower exposed guards;
GPUs remain masked. No new remote build/run/lease/reservation, worker or speed
claim is added. The latest matching original-weight evidence remains `a24875f`
(66 files); it does not qualify this newer increment. Binary64 codec, opaque
private containers/model/controller and independent GPU branch/resource/cost
and SSD BPE gates remain open. All six owned tasks remain open; Terminal Bench
stays stopped and deferred until functional modifications and gates finish.


## Matching 66-file GPU build and AR/MTP controls pass — 2026-10-06 UTC

The sealed `a24875f` provider/application includes the later C17 numeric,
format and reasoning/tool cache modules. Its independently admitted device-free
build and original-weight AR/MTP windows on `.161` pass, with 37 OpenAI controls
per mode ([receipt](development/validation/c17-schema-policy-point-gpu-2026-10-06.json)).
All 66 compiled owned files agree with the host inventory. Six build run files,
17 compile files and 17 files per inference mode are collected; the portable
archive contains 90 source/receipt/log members, without models or binaries.

The build releases at 00:47:27 UTC, AR at 00:54:27 and MTP at 00:58:42.
Fresh 00:59:10 closure verifies all three exact supervisor/container identities
retired, HTTP8000 unbound, original lease device 66307/inode 105946405 free then
released and router 84458 active/only KFD. The initial build-closure observer
failed reading a retired PID; the initial AR observer assumed only ADMITTED
instead of RUNNING_DISTROBOX. Both actual failures are retained and corrected
read-only observations pass; neither job was restarted.

AR peaks CPU 61.25 / GPU 65 / NVMe 62.85 C, MTP CPU 66.375 / GPU 70 / NVMe 63.85 C. Build CPU
peaks 69.75 C. CPU 98 / NVMe 85/lower guards remain active; GPU is observed only.
Both inference modes observe at most 44 whole-process threads, including runtime
helpers; no inference worker is added. GTT peaks are recorded, without a matched
resource or speed claim. Model/predictor stats remain unchanged. Selected
integrated paths now have matching GPU evidence; individual numeric/format
branches, SSD BPE, independent probability/fault/resource/cost/quality remain
open. All six owned tasks remain open. Terminal Bench stays stopped/deferred;
root retains `.157` non-use and no standing reservation after closure.

## Reasoning/tool cache policy uses C17 — 2026-10-06 UTC

Ordered lookup, duplicate reuse before eviction, synchronization and smallest-key
eviction for reasoning/tool grammars now use the shared C17 core. The
[host receipt](development/validation/c17-composition-cache-host-2026-10-06.json)
records 15 Release/15 sanitizer/39 pristine-ON-OFF checks. All 22 previous
complete witnesses retain their hashes. Actual entry-point comparisons cover
200 reasoning cases, 240 tool cases, 16950 prefix decisions and 1600 concurrent
reuse calls. Independent C tests cover 12029 ownership/policy oracles, 32
refusals and 1600 concurrent put/get pairs; all handles retire. The provider
binds 66 owned files, and all 53 public headers compile as C17/C++17.

The first host configuration refused an exact include replacement aimed at a
lexeme-only header; it was corrected to the actual unique body include. Two
initial builds refused guessed target names before compilation; the qualified
target names were read and corrected. Actual failures/logs remain preserved.
CPU peaks at 94.5 C below CPU98/NVMe85/lower exposed guards; GPUs remain masked.
Opaque typed key/value storage/comparisons and immutable grammar composition
stay private. Binary64 codec/model/controller and private resource/cost gates
remain open. Matching original-weight GPU qualification for this 66-file
increment is pending; the older `6a48da3` runtime includes none of the later
numeric, format or composition-cache ports. All six owned tasks remain open;
Terminal Bench stays stopped and deferred until modifications and gates finish.

## Pinned format expansion uses C17 — 2026-10-06 UTC

The nine existing JSON Schema format patterns, ordered IPv6 alternatives and
hostname bound now use the shared C17 core. The
[host receipt](development/validation/c17-schema-format-host-2026-10-06.json)
records 14 Release/14 sanitizer/38 pristine-ON-OFF checks. Patterns, 45 language
examples, 616 prefix decisions and 81 intersections agree. All 21 earlier
complete witness hashes remain unchanged; 89 independent C publication/capacity
oracles and 29 writer refusals pass. The provider binds 63 owned files, and all
52 public headers compile as C17/C++17.

The synthetic selected-provider fixture initially omitted the newly required
recipe/digest. Both actual CTest failures are retained; corrected hash/missing/
drift controls pass without weakening verification. CPU peaks at 95 C below
CPU98/NVMe85/lower exposed guards; GPUs stay masked for these host fixtures.
The old original-weight runtime `6a48da3` includes neither this format port nor
the later numeric port. Their sealed provider/application GPU qualification is
still pending. Binary64 codec, private composition/model/controller and broader
resources/cost/quality remain open. All six owned items remain open; Terminal
Bench stays stopped and deferred until functional changes and qualification finish.

## Numeric schema leaf control uses C17 — 2026-10-06 UTC

Ordered numeric constraint preparation, scalar acceptance, exact LCM
representability and numeric literal publication now use the shared C17 core.
The [host receipt](development/validation/c17-schema-number-host-2026-10-06.json)
records 13 Release/13 sanitizer checks and 37 pristine/ON/OFF checks, including
578 new complete numeric cases. All 20 earlier complete witness hashes remain
unchanged. The bridge keeps the existing binary64 codec and typed exceptions;
an untimed selected-path probe verifies zero added C++ heap allocations.
The provider binds 60 files; all 51 public headers compile as C17/C++17.

Initial strict Release warning and stale provider inventory-count failures are
retained and corrected without disabling gates. Host fixtures use CPU98/NVMe85
or lower exposed guards with GPUs masked; CPU peaks at 94.875 C with no guard
breach. These are not model inference or
performance evidence. The matching original-weight runtime remains `6a48da3`;
the new numeric increment still needs its own sealed build/GPU gates. Binary64
codec, format/composition/model/controller ownership and broader qualification
remain open. All six owned roadmap items stay open, and Terminal Bench remains
deferred until functional modifications and qualification finish.

## Matching C17 schema GPU controls pass — 2026-10-05 UTC

Source `6a48da3` now has a successful device-free gfx1150 provider/application
build and **37 original-weight OpenAI controls in each AR/MTP mode** on `.161`.
The [receipt](development/validation/c17-schema-body-point-gpu-2026-10-05.json)
binds all 57 owned sampling/schema files to the host-qualified source and
records actual collection and retirement of all three windows. The
[78-file portable evidence](benchmarks/models/qwen3.8-flash-next/strix-point/data/rocm10-schema-body-openai-r18.tar.gz)
retains commands, wire results, telemetry, model-stat and lease/service closure.
Earlier failed r17 remains retained; corrected optimized compilation passes.

Inference-window maxima are CPU66.25/GPU69/NVMe65.85 C. Both modes observe 44
whole-process threads, including runtime helpers; the extraction adds no
inference thread and makes no performance claim. Original weights/predictor
stay unchanged. Fresh final observation verifies the original lease free,
HTTP8000 unbound and restored router77726 as the only current KFD client.
Root continues `.157` non-use and holds no standing reservation.

These gates qualify selected tool/grammar/output/lifecycle paths. Individual
GPU branches/faults, independent probabilities, allocation-exact resources,
matched cost and new original-weight SSD BPE regression remain open. Numeric
leaves and private composition/model/controller extraction continue. All six
owned roadmap tasks remain open; Terminal Bench stays deferred until functional
modifications and matching qualification finish. No publication occurs.

## Release validation and SSD text-prefix correction — 2026-10-05 UTC

The [host receipt](development/validation/release-cache-host-2026-10-05.json)
records 79 Release, 79 ASan/UBSan/LSan and 35 pristine/ON/OFF checks passing.
All 20 earlier complete witness hashes remain unchanged. Schema-body locals
are explicitly initialized for strict optimized compilation. Test targets retain
assertions in Release, including core-only builds; production flags are unchanged.

The full suites exposed a real SSD restore ordering bug: a saved five-token
spelling was rejected against a fresh four-token spelling before reconstruction.
Scope validation now precedes reconstruction; the physical frontier is checked
against the rebuilt history. Existing RAM/SSD cache expectations pass unchanged.
New aligned/KVC fixtures verify this with a direction bank, then verify that
scheduled steering preserves its original physical token indices and rejects
the changed spelling without uploading state. The worker's stale zero-output
rejection oracle now checks the implemented automatic budget. No ABI, payload
format, reactive ownership or thread count changes.

CPU peak is 90.25 C under CPU98/NVMe85/lower guards, with GPUs masked and all
sanitizers enabled outside ptrace. Failed checks and fixture/generator corrections
are retained; passing current native-bench checks do not diagnose the earlier
closed-stderr SIGABRT.

The device-free `.161` r17 HIP provider builds, but the application fails at
strict optimized C compilation on the uninitialized-local warning. Its actual
exit is 1; no model is attempted. The build is collected and freshly verified
closed, with the original lease released and router restored. A corrected sealed
build and matching original-weight gates remain pending. Terminal Bench stays
deferred until functional modifications and qualification finish; all six owned
tasks remain open. No publication occurs.

## C17 schema body host qualification — 2026-10-05 UTC

The [body receipt](development/validation/c17-schema-body-host-2026-10-05.json)
records full `VisitBody` control in shared C17: ordered definitions, local
reference/anyOf distribution, enum/const base validation and counts/filters,
declared canonicalization and rule composition. Two exact default-ON/OFF edits
join the 57-file provider inventory. Private JSON staging/retention, scalar
leaves and exceptions remain translation; binary-double leaf policy and private
composition/model/controller ownership remain pending.

Ten Debug/ten sanitizer/35 pristine-ON-OFF checks pass: 72 independent C oracles,
2,204 callback refusals, all 279 selected construction allocation sites, 16
private exception controls and 106 complete cases / 10,660 transitions. All 19
prior full hashes remain unchanged. Fifty public headers and strict C17 checks
pass. CPU peak is 94.375 C with GPU devices masked, CPU98/NVMe85/lower bounds
active. Fixture/generator failures and actual nonzero exits are retained; the
older closed-stderr native SIGABRT is not diagnosed by these passing checks.

The frozen GPU checkpoint `2359488` excludes memo/dispatch/Visit/body changes.
New sealed GPU provider/application build and matching original-weight AR/MTP,
branch/fault/resource/cost gates remain open on freshly admitted `.161` windows.
No root `.157` or `.161` build/run/client/lease/waiter/reservation is started for
this host slice. Terminal Bench remains deferred until the functional work and
qualification finish; all six owned roadmap tasks remain open.

## Recursive schema Visit sequencing moves to C17 — 2026-10-05 UTC

The C17 core now owns identity-first Visit lookup, rule reservation, recursive
placeholder publication, body invocation, successful/empty rule commitment and
result publication. The body retains schema-specific recursion and diagnostics;
private glue translates borrowed JSON views and exceptions. Failure retires
the whole compilation pair. Remaining VisitBody definitions/reference/anyOf/
finite-choice policy, binary-double leaves and model/controller/composition
remain C++. Default-ON retains the exact original OFF body; reactive worker,
event/RNG and DS4 RAM/SSD contracts are unchanged. No thread is added.

The [host receipt](development/validation/c17-schema-visit-host-2026-10-05.json)
records 9 focused Debug, 9 ASan/UBSan/LeakSanitizer and 34 pristine/ON/OFF checks.
Independent C fixtures cover 1,376 oracles, 68 body refusals and all 28 selected
construction-allocation sites. Four C++ callback exception paths are checked.
The 112 three-arm cases produce 61 compilations, 156 accepted values and 7,503
identical transitions; all eighteen prior complete witness hashes stay unchanged.
The provider binds 54 owned files and two exact recipe edits; 49 public headers
compile as C17/C++17. The visitor adds no separate allocator. Local CPU peak
is 94.125 C under CPU98/NVMe85/lower guards with GPUs masked; no tuning occurs.
The first focused selection omitted the standalone builder contract; the
corrected selection includes it and both 9-test suites pass. Upstream fixture
warnings remain recorded; no new/changed owned source emits a warning. The
older native-bench SIGABRT remains undiagnosed.

This source has no matching GPU rebuild or original-weight qualification.
The owner-stopped Core-19 run used frozen `2359488` and includes none of this
Visit, dispatch or memo code. Terminal Bench stays deferred until functional
modifications and qualification finish; there is no restart or reservation.
All six owned roadmap tasks remain open. No publication occurs.

## Terminal Bench stopped and deferred — 2026-10-05 UTC

The owner stops the full Core-19 evaluation at 21:42 UTC and defers it until
the functional modifications are finished. No task completed; there is no
qualified full score. The earlier first-attempt smoke **1/1** is unchanged.
The [stop receipt](development/validation/terminal-full-stopped-point-2026-10-05.json)
binds fifty collected files and actual closure: `.157` client/children/groups/
task container and original CPU lease, `.161` model/supervisor/HTTP8000 listener/
original GPU lease, temporary HTTP rule and restored router. Exit codes are
preserved as cancellation: runner 130, CPU supervisor 1, GPU child 137/supervisor 1;
both collectors exit 0. The stale endpoint READY file is retained and does not
describe the stopped process. Models and the foreign `.157` GPU register are
unchanged; Q2 receives the fresh CPU handover. No evaluation restart, migration
or standing reservation is scheduled. Remaining functional work continues.

## Schema type and ordered branch dispatch moves to C17 — 2026-10-05 UTC

The shared C17 core now validates type/nullable arrays, keyword/type
compatibility and selects ordered object/array/integer/number/string/primitive
routes. It invokes opaque leaf/child callbacks and composes IDs through the
shared builder. Classification allocates nothing; refusal preserves published
plans/results. Earlier private child/builder changes retire after failure.
Definitions/reference/anyOf/finite-choice orchestration, binary-double leaf
and model/controller/composition state remain transitional C++.
The default-ON selection retains exact original OFF bodies; worker/events/RNG
and DS4 RAM/SSD payloads are unchanged. There is no new inference thread.

The [host receipt](development/validation/c17-schema-dispatch-host-2026-10-05.json)
records 7 focused Debug and 7 ASan/UBSan/LeakSanitizer checks, 33 complete host
checks followed by the corrected dispatch-only comparison. Independent C
fixtures cover 12,936 oracles, 14 reader/work refusals, 10 leaf refusals and
all 11 selected builder allocation sites. Four hundred nested schema cases
yield 13,904 identical transitions, 88 successful compilations and 212 accepted
values. All seventeen earlier complete witness hashes remain unchanged.
Forty-eight public headers compile as C17/C++17, and the provider inventory
binds 51 owned files plus three exact dispatch recipe edits. Local CPU peak
is 91.375 C, with GPUs masked and every sanitizer enabled outside ptrace.

The first new comparison had inadequate coverage: most primitive roots were
refused before dispatch, yielding only 248 transitions despite exit zero.
Its source, binaries and outputs are retained. The corrected fixture nests
types beneath a valid object root and requires actual compilation/acceptance.
Only three fixture executables rebuild; all 64 runtime-library/other-probe
hashes and the other 32 checks remain applicable. A new fixture indentation
warning is also fixed; the initial successful log is preserved. An initial
documentation patch mismatch makes no mutation and is corrected from the
actual NOTICE. The older native-bench SIGABRT remains undiagnosed.

Core-19 stays frozen at `2359488`, code `5bdd405`; it includes neither this
dispatch nor the newer reference memo. Read-only observation at 21:06 UTC
confirms actual CPU client/runner/Harbor and GPU supervisor/model/permit
identities alive, both original leases held by their own descriptor 3,
first task running / eighteen pending / zero infrastructure errors and no
final aggregate. No second GPU build/run is admitted. All six roadmap tasks
remain open; matching new source GPU qualification needs a later fresh window.

## Per-compilation schema reference memo moves to C17 — 2026-10-05 UTC

The shared C17 memo owns opaque node identity lookup, rule-ID assignment,
bounded geometric storage and live-byte accounting. Recursive placeholders
retain the original visitor order. It adds no worker or inference thread and
changes no RNG, reactive event, model state or DS4 RAM/SSD payload. The default
`LIE_C17_SAMPLING=ON` selection retains the exact original OFF implementation.
Visit/VisitBody dispatch and private model/controller/composition remain C++.

The [host receipt](development/validation/c17-schema-memo-host-2026-10-05.json)
records 7 focused Debug, 7 focused ASan/UBSan/LeakSanitizer and 32 pristine/ON/OFF
checks, outside ptrace. Independent C fixtures cover 1,085,705 identity/value
comparisons and allocation refusal at all 14 selected sites. Thirty-two
recursive/reference cases produce 1,706 identical transitions; all sixteen
earlier complete witness hashes remain unchanged. Forty-seven public headers
compile as both C17 and C++17; the provider inventory now binds 48 owned files.
Local CPU maximum is 90.75 C, with GPU devices masked and no tuning. Failed
pre-regeneration build exit 2 and incomplete mock-recipe test exit 8 are
preserved; corrected focused suites pass without weakening verification.
The older native-bench closed-stderr SIGABRT remains unresolved.

This source is host-qualified only. The running Core-19 endpoint stays frozen
at `2359488`, code `5bdd405`, and includes no new memo code. At 20:42 UTC its
actual CPU supervisor/runner/Harbor and GPU supervisor/model are alive; the
first task is still running, eighteen are pending and infrastructure errors
are zero. Harbor's aggregate file has no finish timestamp and is not a final
score. GPU-host CPU/GPU readings are 76.75/77 C. Both owned windows remain
active until actual closure. All six owned roadmap tasks remain open.

## Terminal smoke closes; unchanged Core-19 full starts — 2026-10-05 UTC

The `2359488` original-weight smoke now passes **1/1, first attempt, zero
errors**, with unchanged `git-leak-recovery` instructions/verifier. It records
26,497 input / 1,907 output tokens and 401.330 s task duration.
The [receipt](development/validation/terminal-smoke-point-gpu-2026-10-05.json)
binds 65 portable files, original benchmark pin/source, normalized reward and
transcript, actual CPU/GPU process/container/lease closure, unchanged models,
router restoration and retirement of the own scoped HTTP permit. Client closes
at 19:19:25 UTC; fresh actual CPU closure verifies at 19:30:42; GPU lease releases
at 19:35:47.787692 UTC. GPU-host CPU/GPU/NVMe maxima are 76.75/77/66.85 C;
client CPU maximum is 65.5 C. Previous HTTP timeout failures stay retained.

After Q2 release `b9e05fd2` at 19:46:56 and fresh non-use confirmations, root
verifies 1,099 retired identities / 876 groups, empty `.157` KFD, four unchanged
briefly free original locks, seven unchanged model stats and existing
Harbor/Docker/Compose without installation. The own full client uses a separate
232-file verified official source copy, job, cache and persistent CPU lease.
The full **19-task** run starts at 20:08:35.909805 UTC: supervisor `20794`
(start ticks `179631020`), runner `20860` (start ticks `179631128`) and actual
Harbor `20925` (start ticks `179631192`). Doctor passes all 19 selected tasks.
GPU inference is `.161` only: supervisor `65159` (start ticks `9972757`), model
`65982` (start ticks `9978951`), original lease device 66307 / inode 105946405.
The [startup receipt](development/validation/terminal-full-point-start-2026-10-05.json)
binds these observations. Context 262,144, output ceiling 4,096, AR/C1,
two conditional attempts and three hours per attempt stay unchanged. The outer
supervisor budget covers the source-defined worst case plus cleanup, rather
than imposing a shorter benchmark timeout. HTTP port 8000 is direct, with only
the own client-specific temporary permit. No full score or release is claimed.

All six roadmap tasks remain open. The physical1M PP/TG gate is closed but
recall remains pending; comparisons, nonzero steering, independent sampling
probabilities and further C17 branch/fault/cost coverage remain queued. Separate
agent assignments stay excluded. No push or implicit publication occurs.

## Finite-value/cache GPU controls and real Terminal smoke — 2026-10-05 UTC

The newly sealed `2359488` runtime, code checkpoint `5bdd405`, compiles on
`.161` and passes **37 original-weight OpenAI checks in AR and 37 in MTP**.
The [receipt](development/validation/c17-finite-cache-point-gpu-2026-10-05.json)
binds the new binaries, actual 45-file C17 provider inventory, host oracles and
three independently admitted/closed windows. Forty collected files match SHA;
CPU/GPU/NVMe maxima are 74.125/68/67.85 C. Original models stay unchanged and
all owned processes, named service and original lease close correctly.
These checks qualify selected wire/grammar/tool/lifecycle paths for this
source; per-branch quality/fault/allocations and matched cost remain pending.
The older closed-stderr native benchmark abort is not diagnosed by these runs.

Actual Core-19 smoke `lie-point-r16-core19-smoke-r1` starts at 19:12:36 UTC.
Its persistent CPU supervisor on `.157` is `4191489` (start ticks `179295094`); Harbor 0.20
actually runs the unchanged `git-leak-recovery` task after doctor passes source,
runtime, model and context checks. GPU inference is exclusively the `.161`
HTTP port 8000 endpoint, supervisor `63047` (start ticks `9598139`), model process `63857` (start ticks `9601616`).
Context 262,144 / output ceiling 4,096, AR, C1 and the benchmark's default two
conditional attempts/three hours per attempt are preserved. The server observes
44 whole-process threads including runtime helpers, not a reactive-worker count
or proof of speedup. No task reward or final closure is available yet.

Initial direct HTTP GETs fail because UFW lacks port 8000. The own temporary permit
allows only `.157` to `.161:8000`, with exact supervisor identity and automatic
retirement; foreign rules stay intact. Retried direct GET succeeds without a
tunnel. The CPU client uses an existing read-only Harbor environment and its
own source/cache/job/lease/thermal supervisor; no installation or Q2 mutation
occurs. All six roadmap tasks remain active. No publication occurs.

## Physical 1M prefill and fixed TG128 pass — 2026-10-05 UTC

The newly declared `.161` `1bff953` C1 AR run completes **1,048,448 physical
prefill tokens and 128 output tokens** at YaRN4 capacity 1,048,576, chunk256,
zero warmups, one repetition and no retained prefix cache. Explicit
`--ignore-eos` implements the declared fixed-output policy. Prefill is
140.642 tok/s over 7,454.744 s; decode is 7.741 tok/s over 16.535 s.
The older natural-EOS43 failure remains unchanged.

The [receipt](development/validation/physical1m-fixed-point-gpu-2026-10-05.json)
binds eleven SHA-verified artifacts and the portable raw archive. Supervisor,
child and controller exit zero; the GPU process/kernel KFD retire before
restoring the initially active router. Original lease device 66307 / inode 105946405
releases at 18:42:53.125145 UTC; four original shard stats remain unchanged.
CPU/GPU/NVMe peaks are 78/79/66.85 C, GTT peaks at 109.183 GiB and available
RAM bottoms at 5.379 GiB. Process thread counts are not recorded for this run.
The live progress client has a confirmed final snapshot, distinct from actual
process and lease closure. Full timings and instructions are in the
[model/platform benchmark page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#physical-1m-context-and-fixed-generation).

This closes physical capacity plus fixed generation for the frozen source;
1M recall quality and matched repeated comparisons remain open. All six
owned roadmap tasks remain active. The newer finite-value/cache C17 source
`2359488` (code checkpoint `5bdd405`) is independently sealed for a fresh
device-free `.161` build after this window; no GPU qualification is inherited.
Terminal Bench's CPU client has fresh Q2 release/non-use coordination and
read-only existing prerequisites on `.157`; no task reward exists yet.

## Compiled-schema cache in C17 — 2026-10-05

The core now owns copied-key ordering, bounded insertion/eviction, synchronized
lookup and opaque value retirement. Schema compilation remains outside the
lock; shared-pointer/error translation stays private in the adapter. This cache
holds compiled grammars and is separate from model KV/prefix caching.

The [host receipt](development/validation/c17-grammar-cache-host-2026-10-05.json)
binds 28,822 independent lookup/policy oracles, 23 refusal checks, 24,000
concurrent C operations, actual private-holder allocation failure and 360
pristine/C17/OFF compilation witnesses plus 1,600 concurrent identity checks.
Six Debug, six sanitizer, 31 reference-project and five minimal C/ICU-OFF checks
pass; all 15 earlier complete witnesses remain unchanged. The minimal-build
C++ test-registration failure is preserved and corrected by registering private
glue only after a composition enables C++. All sanitizers stay enabled.

Two exact source edits, the current 45-file inventory and named cache recipe
hash require a matching new provider/application build. The 46 public headers
and strict C17/import checks pass; host CPU peaks at 90.875 C. The live `.161`
1M gate remains frozen at `1bff953`, without new workers or a reactive speedup
claim. Dispatch/reference memo, private composition/model/controller ownership
and all six roadmap tasks remain open. No publication occurs.

## Finite values and container construction in C17 — 2026-10-05

The previously preserved draft now executes finite JSON type/filter/reference/
branch normalization, ordered canonicalization, JSON string/key quoting,
object suffix/array bound rule construction and iterative character accounting
in shared C17. One property/character state includes nested child visitor work;
private staging and scratch retire on refusal. The provider retains cached leaf
predicates, binary-double serialization, dispatch/reference memo and compile
cache. No worker, HTTP/event/RNG ABI or DS4 RAM/SSD layout changes.

The [host receipt](development/validation/c17-schema-values-host-2026-10-05.json)
records 258 independent tree/language/boundary oracles, 115 callback refusals,
16 C allocation refusal points and 628 complete pristine/C17/OFF witnesses.
All 14 earlier full witness hashes remain unchanged. Four Debug, four
ASan/UBSan/LeakSanitizer, 30 reference-project and four ICU-OFF checks pass;
45 public headers and strict C17/symbol checks pass. Local CPU maximum is
93.125 C, below the existing 98 C guard; no tuning occurs.

The preparation-script indent failure, ambiguous unsigned test-value build
and sandbox/LeakSanitizer `ptrace` failures remain recorded. Corrected fixture
casts and reruns outside `ptrace` preserve assertions and every sanitizer.
Nine exact source edits, the 42-file private inventory and named recipe hash
require new matching sealed provider/application builds. The active `.161`
physical1M test and earlier AR37/MTP37/profile results remain bound to frozen
`1bff953`; they do not cover this new slice. All six owned roadmap tasks remain
open, including Terminal Bench rewards, TG128/recall, matched depth/concurrency,
nonzero steering and broader original-weight grammar/sampling/resources/cost.

## Integrated C17 runtime on Strix Point — 2026-10-05

Checkpoint `1bff953` builds and passes **37 original-weight OpenAI controls in
AR and 37 in MTP** on `.161`. Six native sessions also complete PP1500/TG128:
greedy AR and the DS4 temperature-1/min-p-0.05 profile in AR/MTP, two sessions
per profile with exact same-seed token replay. MTP drafts 228 tokens and accepts
124 across its two profile sessions. These are functional controls and short
generation samples, not matched Gufo cost or independent model-quality proof.

The [GPU receipt](development/validation/c17-sampling-point-gpu-2026-10-05.json)
binds source/binaries, all five collected runs, temperatures and closure.
Their CPU/GPU/NVMe maxima are 71.125/71/67.85 C. The observed model process has
up to 44 threads, including runtime helpers; this is not the number of reactive
workers or evidence of a scheduling speedup. The earlier two build failures
remain collected: missing private adapter include path, then GCC's rejection
of partial live-steering snapshot initialization. Both fixes preserve strict
warnings, and the fixed device-free build succeeds. No dependency installation,
tuning or publication occurs. The unfinished finite-value extraction is saved
separately in Git and is excluded from this checkpoint.

The physical PP1,048,448/TG128 gate is now running with explicit YaRN4,
`--ignore-eos` and progress snapshots under fresh `.161` admission. Completion,
recall, matched long-context benchmarks, nonzero steering and broader sampling/
grammar faults/resources/cost remain open. Terminal Bench source and existing
client prerequisites are checked; no task reward or task run exists yet.


## JSON Schema transformation C17 host slice — 2026-10-05

From `7f385c3`, structural JSON equality, local reference resolution,
supported-key validation and complete conjunction traversal/distribution/merging
now use the shared C17 contract. The provider supplies borrowed views, private
staging and error translation, plus format/binary-double multipleOf leaf policy.
Schema visiting, finite-value normalization, compile cache and model/controller
storage remain transitional. Default ON keeps explicit original OFF bodies.
Reactive worker/events/RNG, engine ABIs and DS4 framing do not change.

The [source-bound host receipt](development/validation/c17-schema-transform-host-2026-10-05.json)
records 29 Debug, 29 sanitizer, 29 pristine/ON/OFF and five minimal ICU-OFF checks,
plus strict C17 and 44 public C++ headers. Independent fixtures cover 1645
tree/boundary oracles, all 192 callbacks in the declared composite path, six
owned allocation refusals and a 4096-level iterative equality chain. Complete
transformation witnesses match in 1996 cases; all thirteen earlier complete
witness hashes remain unchanged. Fixture hooks do not qualify private provider/
ICU/GPU allocation faults or whole-process resources/cost. CPU maximum is 92 C.
Initial Debug and sanitizer builds refused six misleading-indentation warnings
in the new test fixture; logs/exits are retained and the fixture formatting is
corrected without weakening checks. No test command fails in this slice.

Five exact source edits and the 38-file private inventory require matching new
sealed provider/application builds. Fresh `.161` observation finds the Gemma
training process gone, but `llama-router` still holds the GPU devices. No root
GPU build/run/hash/conversion, service mutation, foreign signal, standing lease
or waiter occurs. All six owned tasks remain open; original-weight continuation,
allocation-exact resources and matched cost still require fresh GPU admission.


## Grammar construction C17 host slice — 2026-10-05

From `2bbb2e6`, the shared C17 builder owns concrete rule/class/literal and
repetition construction, JSON byte primitives, depth-bounded generic values,
shared-prefix unsigned intervals, productive/nullable fixed points, iterative
non-consuming-cycle checks and dead-alternative pruning. The selected provider
compiler calls these operations; its original bodies remain the explicit OFF
reference. Base runtime tables come directly from C. The adapter still copies
private templates for reasoning/tool composition. Schema traversal, reference
resolution, conjunction, finite-value normalization, binary-double normalization,
compile cache and model/controller storage remain transitional.

The [host receipt](development/validation/c17-grammar-builder-host-2026-10-05.json)
records 28 Debug, 28 sanitizer and 28 pristine/ON/OFF checks. All thirteen prior
complete witness hashes remain unchanged. Independent fixtures cover 11,169
language/boundary oracles, the 512/513-digit boundary, a 4096-rule chain and all
113 owned allocation refusal points. Requested fixture payload peaks at 38,090
bytes, excluding headers/provider/ICU/process/GPU costs. No new original-weight
GPU correctness, fault, fit, allocation-exact cost or performance is claimed.
Four minimal-core ICU-OFF checks, 43 public headers and strict C17/symbol checks
also pass. Local CPU maximum is 91.5 C without tuning.

The private inventory grows from 32 to 35 files, with 21 additional exact
runtime edits; matching sealed provider/application rebuilds are required.
No inference worker, event/RNG/engine ABI or DS4 framing changes. All six root
tasks remain open. `.161` still runs foreign Gemma/router processes, so root
performs no GPU build/run/model hash/conversion or foreign mutation. One initial
recipe-preparation assertion guessed the old edit count incorrectly and refused
before any writes; the preserved failure is corrected against the actual HEAD.


## Snapshot read/write bridge C17 host slice — 2026-10-05

From `2514938`, C17 now owns snapshot import construction, export planning,
capacity/overlap validation and payload copies. Synchronous reader/writer hooks
expose typed views and private staging buffers without retaining input/context.
Partial imports/plans retire on all failures; payload export starts only after
all destinations pass validation. Provider glue keeps container access/growth
and exception translation. Its original vector/string State layout remains;
JSON Schema compilation and model/controller/container storage are transitional.

The [host receipt](development/validation/c17-grammar-snapshot-host-2026-10-05.json)
records 27 Debug, 27 sanitizer and 28 pristine/ON/OFF checks, plus final 2 Debug/
2 sanitizer contracts. There are 2080 frame oracles, 8192 maximum-frame copies,
36 C allocation refusals, 17 callback refusals and four overlap/capacity cases.
All 84 actual C++ staging allocation points refuse in both fixtures, preserving
source hashes. Complete 65-snapshot/2080-frame witnesses match; all twelve prior
full witness hashes are unchanged. Three minimal-core checks with ICU OFF,
42 public headers and strict C17/symbol checks pass. Local CPU maximum is 90.5 C.

The 32-file source-bound inventory/runtime recipe requires new matching
provider/application builds. Shared reactive ownership/events, worker count,
RNG, engine ABIs and DS4 framing are unchanged. No GPU build/run/hash/conversion,
service mutation, foreign signal or reservation occurs. The `.161` foreign
Gemma/router workload still occupies the GPU. All six root tasks remain open;
original-weight continuation/fault/fit/cost and JSON Schema extraction are pending.

## Unicode-set registry/input C17 host slice — 2026-10-05

From `65d7edb`, the reusable C17 Unicode context owns full-set identity, private
copies, scalar-range translations, handles and replacement UTF8/UTF16 input
buffers through ICU C APIs. ICU remains the property/set/conversion dependency,
including its C/C++ implementation. Provider glue is context RAII, borrowed input
and enum/error translation. JSON Schema compilation and snapshot marshalling
remain open; this does not complete the autonomous model executor.

The [source-bound host receipt](development/validation/c17-grammar-uset-host-2026-10-05.json)
records 26 Debug, 26 sanitizer, 25 pristine/ON/OFF and 5 minimal-core OFF checks,
42 public headers and strict C17/symbol checks. There are 84 language oracles,
123 owned allocation refusals, 1,181,953 complete decodings and 38 set operations.
All eleven prior complete witness hashes are unchanged. ICU internal allocation
faults are unqualified. Two initial surrogate-fixture failures are retained and
corrected without weakening implementation checks. Local CPU maximum is 89.875 C.

The 32-file private inventory and changed recipes require matching provider/
application rebuilds. A previously combined compiler/parser source filename is
fixed and covered by source-path validation; no GPU build is claimed. Worker/
events and DS4 framing are unchanged. Fresh `.161` still has Gemma/router in
actual/kernel KFD, GPU 100%; no root GPU build/run/hash/conversion, service change,
foreign signal, waiter or reservation occurs. All six owned queue items remain
open. The next local slice is JSON Schema compilation or snapshot marshalling.

## Regex syntax/assertion-expansion C17 host slice — 2026-10-05

From checkpoint `57a551c`, C17 now owns regex syntax parsing, bounded AST
lifetimes and iterative assertion expansion into the owned expression compiler.
Groups, alternatives, repeats, anchors, lookaheads, word boundaries, character
classes and escapes retain the pinned behavior. Input/group bounds remain
16,384 bytes/32 levels; AST/work budgets are 65,536 nodes/32 million units.
UTF8 decoding and Unicode-set storage/property/full-set identity remain provider
glue, along with JSON Schema compilation and snapshot marshalling.

The [source-bound host receipt](development/validation/c17-grammar-parser-host-2026-10-05.json)
records 24 Debug, 24 ASan/UBSan/LeakSanitizer and 24 pristine/ON/OFF tests,
41 public headers and strict C17/symbol checks. Independent C tests cover
10,930 finite-language queries and 55 allocation refusal points, with all
temporary handles/AST/expansion memory retired. The source-pinned comparison
covers 2,138 patterns at three bounds, 1,155 compilations, 5,259 exact syntax
refusals, 139,755 full prefix states and 2,515,590 scalar transitions.
All ten earlier complete witness hashes remain unchanged. Local CPU maximum
is 91.875 C. These are synthetic host checks, not numerical GPU or cost evidence.

Two exact edits and the 30-file provider inventory require matching sealed
provider/application rebuilds. Worker/events and DS4 framing remain unchanged.
Fresh `.161` observation still finds Gemma training/router in actual/kernel KFD
with GPU 100%; no root GPU build/run/hash/conversion, service change, foreign
signal, waiter or standing lease occurs. All six owned queue items remain open;
remaining Unicode/input/schema/marshalling work can proceed locally.

## Regex expression/derivative/DFA compiler C17 host slice — 2026-10-05

From checkpoint `afdeaea`, C17 now owns normalized expression DAGs, minimum
widths/eight nullable contexts, memoized iterative derivatives, Unicode membership
partitioning and BFS state construction. Sealing copies an immutable runtime
program and retires temporary graph storage. Regex syntax/assertion expansion,
ICU property/full-set identity, JSON Schema compilation and provider snapshot
marshalling remain transitional; this is not the full autonomous C executor.

The [source-bound host receipt](development/validation/c17-grammar-compiler-host-2026-10-05.json)
records 23 Debug, 23 ASan/UBSan/LeakSanitizer and 23 pristine/ON/OFF tests,
40 public headers and strict C17/symbol checks. Independent tests cover 66,540
finite-language queries, all 1,112,064 scalars, 91 allocation refusal points,
budgets and a 4,096-edge expression DAG. The new complete comparison covers
104 compilations, 20 syntax refusals, 242 reachable states, 81,180,672 scalar
transitions and 4,356 finish queries. All nine earlier witness hashes remain
unchanged. Local CPU maximum is 90.125 C. No numerical GPU or performance
qualification is added; no inference worker, reactive event or DS4 format changes.

Three exact edits and the 27-file provider inventory require matching sealed
provider/application rebuilds. `.161` remains occupied by external Gemma LoRA
training and llama-router in actual/kernel KFD; the latest read-only observation
still shows GPU 100%. No root GPU build/run/hash/conversion, service change,
foreign signal, reservation or standing lease occurs. All six owned queue items
remain open; further schema/syntax/property extraction can proceed locally.

## Vocabulary trie/transition/mask-cache C17 host slice — 2026-10-05

From clean checkpoint `c803cd2`, C17 now owns copied vocabulary bytes/trie,
iterative traversal, exact state interning, token acceptance and canonical-key
mask-cache lookup/eviction/publication. Storage is model-neutral; the adapter
retains vector/shared_ptr, mutex and exception translation. Hash buckets grow
with occupancy, and full/noncacheable state caches use the direct path without
changing the language. Provider temporary Piece/trie vectors retire after seal.
Ten exact edits and the 24-file private inventory require matching provider and
application rebuild. The inline vocabulary getter is option-independent;
two opposite-option header-consumer controls pass.

[Source-bound commands and complete witnesses](development/validation/c17-grammar-vocabulary-host-2026-10-05.json)
retain 22/22 Debug, 22/22 ASan/UBSan/LeakSanitizer and 22/22 pristine/ON/OFF
reference-project checks, plus final two Debug/two sanitizer provider/cache
rechecks, 39 public headers and strict C17/symbol checks. Independent token
oracles cover 1,718,772 cases; all 52 vocabulary allocation-refusal points and
separate cache constructor/key-clone faults preserve outputs/ownership. The
small fixture's requested-payload peak is 3676 bytes, excluding allocator helper
headers and real provider/process/GPU cost. A 4096-byte copied path uses bounded
iterative depth; no inference thread is added.

Complete witnesses retain 11 grammars, 283 pieces, 950 masks, 84,352 accepted
encoded states and 260,360 token-by-token checks. Four host caller threads
exercise 384 cache queries and 24 retained snapshots. Eight previous complete
witness hashes are unchanged. Initial source-location `rg` failure (exit 2) is
retained; no failed build/test command occurs. Upstream initializer warnings and
the older unresolved closed-stderr benchmark abort remain recorded.

Local CPU maximum is 92.125 C; no thermal trip/tuning occurs. Fresh readonly
`.161` at 10:32:59.150260 UTC still observes training PID 29223/start 2470351
and router PID 29377/start 2474081 in actual/kernel KFD, GPU 100%, CPU 89.25 C.
Lease, boot/filesystem and original four model stat identities are unchanged.
There is no root GPU build/run/hash/conversion, service mutation, foreign signal,
waiter or reservation. GPU work remains `.161` only after fresh admission.
All six root tasks remain open. Regex derivative/schema/Unicode partition
compilers, provider snapshot marshalling and new original-weight continuation,
fault/fit/actual resources/matched cost remain unqualified; no GPU speedup or
complete autonomous C executor is claimed.

The [current roadmap](BACKEND.md#current-roadmap--2026-10-08-utc) records completed
r11 OpenAI AR/MTP controls and six open tasks: Terminal Bench, full 1M acceptance, requested
benchmark methods, DS4 directional steering and sampling temperatures, and the
identified C17 sampling extractions. Assigned platform/weight-format work and
undefined future features are excluded. Earlier platform and long-context
matrices remain explicitly historical; raw receipts and failures are unchanged.

## C17 string and Unicode-DFA runtime; host parity — 2026-10-05 UTC

Root continues task 7 from `4aa7478` in the persistent context/OpenAI worktree.
`lie/grammar_regex.h` and `src/grammar_regex.c` own copied scalar classes/raw DFA
tables, unique successor/predecessor construction, shortest accepting distances,
edge pruning, range lookup, bounded length reachability and Brent cycle skipping.
`lie/grammar_string.h` and `src/grammar_string.c` own UTF8, JSON escapes,
surrogate pairs, pending ranges, decoded lengths, completion, copied mask-key
canonicalization and the 32-byte formatting-whitespace predicate.

Eleven exact regex and three string edits route the pinned provider through
storage/JSON/error glue under the existing default-ON/OFF selection. After C
sealing the adapter retires temporary C++ state/alphabet vectors. The strict
receipt binds 21 owned source/header/glue files and both new recipes. The direct
legacy reference now compiles regex methods too; its original-weight build/link
and continuation remain unqualified. Regex derivative/schema compilation and
vocabulary trie/transition/cache still need extraction in the same grammar task.

Independent C checks cover 5,832 automata, 507,384 finite-language queries and
all 1,112,064 scalar codepoints in patterned/scalar modes with literal and escaped
spellings: 4,448,256 full quoted-string checks. Constructor/query/work/capacity
faults, malformed phases/shift states, copied tables and mask-key isolation pass.
Complete pristine/ON/OFF witnesses match 14 admitted string policies, 2,018 byte
steps, 10,090 canonical keys, 423,424 byte branches and 756 DFA query pairs.
All seven prior probability/history/byte/numeric witnesses keep their exact hashes.
Final 21 Debug, 21 ASan/UBSan/LeakSanitizer and 19 sanitizer reference-project
tests, 38 public C++ headers and strict C17/symbol checks pass. No failed build
or test command occurs in this slice; the older closed-stderr abort remains open.
[Commands, sources, witnesses and limits](development/validation/c17-grammar-unicode-host-2026-10-05.json).

Local Strix Halo CPU peak is 90.625 C, with no guard trip or tuning. Regex queries
allocate at most 12 bytes per state only when their minimum requires reachability
scratch; scalar decoding needs no additional allocator. This is not provider
allocation-exact cost, memory-fit or a speedup measurement. One inference device
owner remains, and no model operation, runtime thread, RNG or DS4 format changes.

Fresh `.161` read-only witness at 09:34:11.650086 UTC still observes foreign Gemma
PID 29223/start 2470351 and router PID 29377/start 2474081 in actual/kernel KFD;
GPU 100%, remote CPU 91.875 C. Original lease/boot/filesystem/four model stats
remain unchanged. No root GPU build/run/hash/conversion, service mutation,
foreign signal, waiter or standing lease follows. All six owned tasks remain open.

## C17 exact-decimal numeric grammar; host parity — 2026-10-05 UTC

Root continues task 7 in `feature/context-million-openai` from `39b237e`.
`lie/grammar_number.h` and `src/grammar_number.c` now own canonical decimal
parsing/comparison, exact division/product, strongest bounds, empty interval/grid
refusal, integer `multipleOf` reduction, prefix interval intersection and exact
LCM. Four source-bound edits route the pinned provider through storage/JSON/error
glue with the existing default-ON selection; OFF retains the numerical reference.
Schema-number representability remains a JSON-adapter responsibility.

Independent C checks pass 7,413 fixed-point/integer value oracles and 1,600 LCM
pairs, allocator/work/buffer refusal, copied policy and 4096-byte scalar limits.
Complete pristine/ON/OFF witnesses agree for 49 admitted policies, 16,954 prefix
checks, 539 values and 196 intersections. All six previous complete
probability/history/byte-state/mask witness hashes remain unchanged. Final
20 Debug, 20 ASan/UBSan/LeakSanitizer and 18 sanitizer reference-project checks
pass, plus 36 public C++ headers and strict C17/symbol checks. Matching final
provider/number contract rechecks pass 2 Debug and 2 sanitizer tests.

CPU peak is 91.875 C, with no guard trip or tuning. The measured host policy is
24,680 bytes; each numeric call owns/retires 114,856 bytes of scratch, copying
only live digits. Original-weight allocation/cost remains unqualified. The first
strict compiler warning and sandbox-only socket failures are retained with their
actual exits in the [source-bound receipt](development/validation/c17-grammar-number-host-2026-10-05.json).
The older closed-stderr abort remains unresolved; no numerical/GPU speedup is claimed.

The read-only `.161` witness at 08:51:41.633432 UTC still observes foreign Gemma
PID 29223 and router PID 29377 in actual/kernel KFD, GPU 100%, CPU 89.25 C.
Original lease, boot/filesystem and four model stats remain unchanged. No root
GPU build/run/hash/conversion, service mutation, foreign signal, waiter or standing
lease follows. All six owned tasks remain open. String/Unicode-DFA/regex
predicates, schema compilation and vocabulary trie/transition/cache extraction
remain within the same grammar task, alongside its original-weight gates.

## C17 byte-grammar runtime; complete host state/mask checks — 2026-10-05 UTC

Rule expansion, byte branching, stack/lexeme ordering, canonical snapshots and
completion now use C17, together with dense/compact logit mask application.
Programs deep-copy immutable tables; snapshots own bounded state, and allocation
refusals preserve input/output ownership. Provider glue seals independent
programs after schema/reasoning/tool composition. ON/OFF layouts agree; matched
source/archive/application rebuilds are required. Reactive owner, request/RNG
semantics and DS4 RAM/SSD framing remain unchanged.

Final 19 Debug, 19 ASan/UBSan/LeakSanitizer and 17 pristine/ON/OFF host checks pass,
with 35 public headers and strict C17/symbol checks. Independent C fixtures cover
134,402 transitions. Full witnesses compare 13,700 byte states and 7,089 masks
across 20 grammars/23 texts; older probability/history witness hashes agree.
CPU peak is 90.75 C, without guard trips. [Source-bound commands and limits](development/validation/c17-grammar-runtime-host-2026-10-05.json)
retain the older unresolved closed-stderr abort without claiming a fix.

Schema compiler, primitive exact-decimal/string/Unicode-DFA predicates and
vocabulary trie/cache algorithms still need extraction within the same grammar
task. New original-weight continuation/resources/cost remain unqualified. At 08:12:22.016655 UTC,
the read-only `.161` witness still observes foreign Gemma PID 29223 and router
PID 29377 in KFD. No root GPU build/run/hash, service mutation, foreign signal,
waiter or standing lease occurs. All six owned tasks remain open.

## C17 compact distributions and host MTP arithmetic — 2026-10-05 UTC

Ordered/compact normalization, mapped penalties, p-q residual correction and
exact host proposal/verification arithmetic now belong to the shared C17
sampler. Caller-owned storage and refusal checks preserve published results and
RNG. The default-ON provider recipe uses storage/options/error glue; OFF retains
Gufo numerical behavior and the same layouts. Reactive device/controller
ownership and DS4 RAM/SSD framing are unchanged.

Final 18 Debug, 18 ASan/UBSan/LeakSanitizer and 16 pristine/ON/OFF host checks pass,
with 34 public C++ headers and strict C17/symbol checks. Complete 1,728-profile /
6,912-decision witnesses agree byte-exactly. CPU peak is 88.375 C; no guard trips.
[Source-bound commands, full witnesses and limits](development/validation/c17-distribution-host-2026-10-05.json)
retain the tooling failure and the older unexplained closed-stderr abort.

Original-weight continuation/resources/cost remain unqualified. Grammar/masking
is still the remaining source extraction in the identified three-component task;
model/controller and GPU-resident numerical kernels remain transitional. The
fresh `.161` witness at 07:28:56.951902 UTC still observes Gemma training PID 29223
and router PID 29377 in descriptor/kernel KFD. No root remote GPU build/run/hash,
service mutation, foreign signal, waiter or reservation starts. All six owned
tasks remain open.

## C17 sampler history; host checks only — 2026-10-05 UTC

Prompt-tail repetition and committed generated-token counts now use the owned
C17 history contract, selected with the existing default-ON sampler option.
Construction/reset/acceptance/free-distribution bookkeeping is wired through
storage-only provider glue; OFF retains Gufo. Inputs are borrowed, growth is
caller-controlled and refusals preserve published state. The owner/reactive
path and DS4 prefix framing remain unchanged.

Seventeen Debug and seventeen ASan/UBSan/LeakSanitizer checks pass, plus fifteen
pristine/ON/OFF sanitizer checks and 33 public C++ headers. The independent
FIFO/count oracle covers 14,400 transitions; complete history witnesses cover
1,728 transitions and 48 profiles. The failed sandbox run and unsupported root
schema fixture remain in the [host receipt](development/validation/c17-history-host-2026-10-05.json).
Local CPU peak is 90.875 C; no thermal guard trips or tuning occurs. The older
closed-stderr abort remains unexplained.

History GPU continuation and cost are still unqualified. Grammar/masking and
compact speculative distributions remain delegated. The fresh `.161` witness
at 06:24:10.934843 UTC observes the external training PID29223 and router PID29377
in descriptor/kernel KFD. No remote build/run/hash, service change, waiter or
reservation starts. All six owned roadmap tasks remain open.

## HTTP steering plans and independent choices — 2026-10-05 UTC

Both HTTP APIs now accept `dir_steering_plan`, copied into the shared C17 core
before protocol storage is freed. Multi-choice admission gives every child an
independent plan with existing seed offsets and rollback. Stored controls use
`/steering/{choice}` for one selected child; GET retains tickets, actual policy
and attempted/applied plan steps after the foreground closes. Additional stored
choice references are charged only with a direction bank and released on disposal.
The network loop still performs admission/snapshots only; no inference thread,
JSON dependency in core contracts or Python product/default-test dependency is added.

Final 24 Debug and 24 ASan/UBSan/LeakSanitizer checks pass, with three build-off
tests and 32 public C++ headers. Coverage includes concurrent AR/MTP schedules,
both creation routes, exact prompt/decode positions, malformed/duplicate plans,
early-EOS unreached steps, live choice isolation, deletion and no-bank retirement.
The initial suites exposed release of a null extra-choice reference when the
bank was absent; the guard fixes that regression without changing assertions.
Both failed exit-8 commands remain in the
[host receipt](development/validation/steering-http-plan-host-2026-10-05.json).
Local CPU peak is 71.875 C. The older closed-stderr abort remains unexplained.

Original-weight GPU continuation, quality and cost remain pending. The fresh
read-only `.161` witness at 05:43:05.088403 UTC still observes external
PID29223/start2470351 and router PID29377/start2474081 in descriptor/kernel KFD
inventories. No remote build/run/hash, service mutation, waiter or reservation
starts. The six open tasks and frozen GPU/task-evaluation evidence remain.

## Scheduled steering and HTTP controls — 2026-10-05 UTC

The shared C17 core now copies an immutable steering plan and applies it at
declared retained token positions. Prefill chunks, AR rows and MTP bursts stop at
each boundary; prefix lookup cannot skip the first unapplied change. The native
bench accepts `--dir-steering-plan`, reports actual application positions and
history, and rejects incomplete plans or comparisons with different steering.
Stored single-choice Chat and Responses requests expose asynchronous GET/POST
`/steering` controls through the same inference owner. No inference thread or
Python product/default-test dependency is added.

Final checks pass: 21 Debug, 21 ASan/UBSan/LeakSanitizer, three build-off tests and
32 public C++ headers. They cover exact boundaries, concurrent policies, RAM/SSD
reuse, cancellation, provider failures, strict report identities and both HTTP
routes. Local CPU peak is 75 C. The initial boundary-crossing failure, compiler
failures and corrected EOS fixture remain recorded with actual exit codes in
the [host receipt](development/validation/steering-schedule-host-2026-10-05.json).
The previous closed-stderr sanitizer abort remains unexplained; subsequent
passing checks do not establish its cause or a fix.

Original-weight GPU continuation, numerical quality, graph/correction behavior
and cost remain unqualified. HTTP multi-choice control and creation-time plans,
and replay-based lookup of later mixed-history checkpoints, remain open. The
fresh `.161` witness at 05:01:54.702189 UTC still observes external
PID29223/start2470351 and router PID29377/start2474081 in descriptor/kernel KFD
inventories. No remote build/run/hash, service mutation, waiter or reservation
starts. All six open roadmap tasks and frozen GPU/evaluation receipts remain.

## Live steering on the existing inference owner — 2026-10-05 UTC

The shared C17 core now admits one copied scale change per job and returns an
asynchronous ticket. The owner applies it at a scheduling boundary, preserving
past retained tensors/logits, history and separate image identity. Snapshots
retain completion through retirement. Scope refresh after each completed forward
prevents mixed steering history from reusing a uniform prefix. Mutating failure
poisons the shared model; pure refusal preserves the job. No inference thread or
Python product/default-test dependency is added, and absent-bank dispatch keeps
its ordinary path.

The provider source invalidates private graphs and MTP controller/proposal
scratch while preserving an already sampled residual correction for unchanged
boundary logits. Nine ON/OFF/unavailable provider syntax checks pass; this is not
GPU proof. Final host checks pass: 16 Debug, 16 ASan/UBSan/LeakSanitizer, three
build-off and 32 public headers. They include concurrent isolated policies,
AR/MTP/vision RAM/SSD capture, copied inputs, saturation, cancellation and failure.
Local CPU peak is 80.875 C.

One sanitizer native-bench run aborted in its deliberate broken-stderr case.
The original failure remains; its cause is unresolved. The fixture now retains
sanitizer diagnostics on file without disabling checks. A diagnostic native rerun,
32 isolated fault repetitions and the final suites pass; these do not prove the
previous abort fixed. Compiler/fixture failures and a stale-binary check excluded
from qualification are retained in the [host receipt](development/validation/steering-live-host-2026-10-05.json).

Dynamic HTTP/bench controls and original-weight live continuation, graph,
deferred-correction, quality and cost gates remain open. The `.161` read-only
witness at 04:06:49.060745 UTC still observes external PID29223/start2470351 and
router PID29377/start2474081 in actual/kernel KFD inventories. No GPU admission,
remote build/run/hash, service mutation, waiter or reservation starts. All six
open roadmap tasks and the frozen GPU/task-evaluation limits remain unchanged.

## Shared core steering and initial server/bench controls — 2026-10-05 UTC

The additive core constructor copies bank options/path before return and admits
them on the existing inference owner. READY snapshots project bank hashes and
host/device vector data without calling the provider from a client thread.
Complete steering/image scope is composed before RAM/SSD text or token lookup,
then checked by capture/restore. Zero-scope legacy reads and unused-bank state
remain compatible. Executor/request/generation/state ABIs and unversioned core
options/info layouts are unchanged; no inference thread or Python dependency is added.

Server and native core bench share DS4's initial file/FFN/attention controls.
Native reports validate actual admission against requested scales and refuse
matched comparisons whose bank or scales differ. Sixteen Debug and sixteen
ASan/UBSan/LeakSanitizer checks pass, covering synthetic AR/MTP/vision and joint
RAM/SSD process restart, copied option lifetimes, both HTTP APIs in JSON/SSE,
and native reports. Three build-off checks and 32 public C++ headers pass.
Local CPU peak is 78.5 C. Retained failures comprise the sandbox socket refusal,
an integer accessor for fractional scale, a missing strict-client fingerprint
and missing requested Chat SSE usage; fixture corrections preserve protocol behavior.

Live scale transitions and actual GPU continuation/numerical quality/cost remain
open. The read-only `.161` witness at 03:20:53.768099 UTC still observes external
PID29223/start2470351 and restored router PID29377/start2474081 in actual/kernel
KFD lists. No remote GPU build/run/hash, service change, waiter or reservation
starts. The six open roadmap tasks and frozen GPU/evaluation results remain.
[Commands, source/artifact hashes and failures](development/validation/steering-core-host-2026-10-05.json).

## Steering model-prefix RAM/SSD binding — 2026-10-05 UTC

The model-neutral C17 state binding plans and validates steering metadata tails
without copying the tensor payload again. The provider source revalidates the
actual model prefix, admits policy/scales/combined semantic scope before transfer,
and commits exactly its observed restored position before suppressing cancelled
delivery. Model codecs still independently validate geometry, image positions
and predictor/controller content. Native Gufo snapshots retain their active
steering refusal; the LIE path uses its owned typed state contracts.

Active or earlier-steered state retains explicit policy metadata. An admitted but
unused bank preserves exact legacy layout, scope and filenames. Existing MTP
and vision auxiliary components remain in place; the DS4 tensor body and leading
client extension are unchanged. A previously steered prefix switched off later
cannot be reused as initially unsteered state. Existing RAM/SSD accounting charges
the tail; no runtime thread, tensor scratch copy or Python product dependency is added.

Ten Debug and ten ASan/UBSan/LSan tests pass, with 32 public C++ headers and
complete-adapter syntax enabled/disabled/without state access. The native tests
exercise actual shared RAM/SSD and C Qwen AR/MTP/vision codecs with synthetic
tensors. Local CPU peak is 65.125 C. Initial build exit 2 from a fixture field-name
typo and test exit 8 from requiring INVALID for an unsupported magic are retained;
production codec behavior is unchanged. These results do not qualify actual
GPU continuation, numerical steering, quality or cost.

Shared-worker resource admission/scoped text lookup, live scale changes and
HTTP/bench exposure remain open. At 01:49:21.180644 UTC `.161` still shows foreign
PID29223/start2470351 and restored router PID29377/start2474081 in actual/kernel
KFD inventories. Root starts no GPU window, build, service mutation, waiter or
reservation; all frozen GPU/evaluation results and the seven-item queue remain.
[Commands, hashes and scope](development/validation/steering-binding-host-2026-10-05.json).

## Direct steering admission and retained-forward binding — 2026-10-05 UTC

The C17 model contract now validates direction options against actual model
geometry before GPU upload. The provider source owns the bank and per-sequence
policy, applies initial scales and confirms only the actual retained frontier
after prefill, AR and batch AR/MTP. Completed work commits before cancelled client
delivery is suppressed; rejected drafts and predictor work are excluded. Failed
post-mutation confirmation poisons the model. No thread or Python product
dependency is added; existing executor/request/generation ABIs are unchanged.

Nine Debug and nine ASan/UBSan/LSan host checks pass, as do all 31 public C++
headers and complete-adapter syntax with steering enabled, disabled and without
state access. The new native fixture uses host files and synthetic positions;
it does not execute a model. Local CPU peak is 67.375 C. No GPU linking or
original-weight numerical/quality/cost qualification exists for this increment.

Shared-worker admission/accounting, model-cache binding, live changes and
HTTP/bench controls remain open. Direction-enabled state transfer refuses even
at zero scales until complete history-aware restore exists. Existing opens
without directions retain their RAM/SSD path. The fresh read-only `.161` witness
at 01:26:22.453930 UTC still finds external PID29223/start2470351 and restored
router PID29377/start2474081 holding KFD. No GPU window is started. The seven
owned tasks and frozen GPU/evaluation results remain unchanged.
[Commands, hashes and scope](development/validation/steering-admission-host-2026-10-05.json).

## Steering metadata and staged RAM/SSD restore — 2026-10-05 UTC

The C17 policy now encodes explicit little-endian, checksummed 192-byte metadata
instead of native structure padding. A pristine destination validates bank,
history/scales and an independently confirmed target frontier before staging.
The immutable plan supplies its combined semantic scope before transfer and
commits only the exact completed restored position. Refusals preserve live state;
plans retain their policy/bank. Capacity and revision remain destination-local.
Absent metadata admits only unsteered legacy state with zero scales.

The additive state role requires an existing cache-scope section and stays after
the KVC auxiliary boundary. Eight Debug and eight ASan/UBSan/LSan host tests pass,
including full independent wire oracles, checksummed malformed frames, scale
history continuation, bank/geometry/frontier incompatibility, owner/stale/discard
lifetimes and actual shared RAM/SSD framing with synthetic model bytes. The
DS4 model payload and leading client extension remain byte-identical. All 31
public C++ headers and complete-adapter syntax pass. Local CPU peak is 75 C.
Two Debug exit-8 fixture failures remain retained: an incorrectly transcribed
oracle length and prematurely unlinking the private file before SSD admission.

This is host protocol qualification, not original-weight or GPU steering. Live
model/session admission, resource metrics, scale transitions, provider/cache and
HTTP/bench wiring remain pending. At 00:52:53.054202 UTC `.161` still has external
PID29223/start2470351 and router PID29377/start2474081 as actual/kernel KFD
clients. No GPU build/run, service change, retry, waiter or reservation follows.
The seven-item roadmap and all frozen GPU/evaluation failures remain unchanged.
[Commands, hashes and scope](development/validation/steering-state-host-2026-10-05.json).

## Directional activation operators and provider hooks — 2026-10-05 UTC

The owned C17 activation descriptor validates row/branch spans, scale and byte
arithmetic. An independently written HIP operator applies DS4's projection edit
to the target attention block before HC combine and every FFN residual branch
after combine, in scalar prefill/decode/verification and native batches. Active
FFN edits invalidate fused normalization and cached F16/Q8 views. The separate
MTP predictor is unchanged; no inference/scheduling thread is added.

The provider's immutable initial bank/scales are private hooks. Public model and
session policy admission, live transitions, history-aware cache compatibility,
HTTP/bench controls and original-weight numerical/quality/cost gates remain open.
Active steering refuses native/provider snapshots and LIE state transfers until
that history is integrated. Unsteered DS4 payload formats are unchanged. The
compile selection is on by default and requires new matching verified archives.

Six Debug and six ASan/UBSan/LSan host tests pass. All 1,019 pristine source hashes
and the exact composed changes verify. Enabled/disabled provider/adapter syntax,
both HIP target syntax checks and all 31 public C++ headers pass without producing
device objects. CPU maximum is 82 C. The first sanitizer run exits 8 under ptrace;
the first executor syntax checks exit 1 on a missing actual provider define.
Both failures remain retained; corrected checks pass without weakening oracles.
At the read-only `.161` witness, external PID29223/start2470351 still owns KFD
alongside the restored router; no GPU admission/build/run or reservation follows.
[Commands, hashes and scope](development/validation/steering-provider-host-2026-10-05.json).

## Original-weight automatic AR budgets qualified; MTP interrupted — 2026-10-04 UTC

The device-free `.161` r12 build verifies all 2,457 capsule files and the 1,019
official Gufo files, compiles `a3066a7`, exits 0 and closes its lease. The separately
admitted AR window passes **37/37** checks: the previous 34 controls plus model
limit agreement and actual automatic output in both APIs. Chat and Responses
each produce 327 tokens with omitted JSON and null SSE limits, with identical
complete constrained text, usage and resolved budget 4,096. All runtime/controller
exits are 0; collection verifies seventeen artifacts. CPU/GPU/NVMe maxima are
61.25/64/62.85 C. Router and original lease are restored at 23:11:50.074654 UTC.

The subsequent MTP window completes the 21 controls sidecar but is interrupted
at 23:16:24 UTC by external Python 3.12 PID29223/start2470351 in `session-424`.
Supervisor/controller exit 1, owned child exit 137 and container-init exit 143
are retained; OOM is false. Sixteen artifacts verify and the actual owned GPU
PID29140/start2464442 is absent. Models are unchanged, router PID29377 is active
and the original lease is free. The new MTP37 gate remains unqualified; the
historical r11 AR/MTP34 gates are unchanged. No automatic retry or standing
root GPU ownership remains. [Combined receipt](development/validation/automatic-output-point-gpu-2026-10-04.json).

Terminal Bench's unchanged official source is separately staged for the existing
Harbor 0.20.0/Docker client. The smoke image is cached; only 4/19 Core-19 images
are present. No dependency is installed and no task is executed. Inference still
targets `.161` over HTTP8000 after a newly admitted server window.

## Automatic shared-core output budgets implemented — 2026-10-04 UTC

The subsequent optional GPU protocol requires actual output past 128 tokens
with omitted JSON and null SSE budgets in both APIs, plus matching advertised
model limits. Its 58 supervisor and five wire-oracle host tests pass; an initial
malformed-JSON exception is retained and normalized without weakening rejection.
This adds no dependency to the product, native graphs or default tests.
[Protocol receipt](development/validation/automatic-output-gpu-protocol-host-2026-10-04.json).

The pinned Terminal Bench runner omits `max_tokens`; the existing Harbor client
raises an output-length error on a length-truncated response. LIE previously
silently selected 128 tokens. Omitted/null HTTP limits now reach the C17 core as
an automatic budget, resolved after prompt preparation to the smaller of the
remaining physical context and the existing 4,096-token ceiling. Explicit
positive budgets retain exact admission; numeric zero remains invalid in HTTP.
The C initializer retains its explicit 128-token default. Admission reserves
bounded storage without a mutable shared request or an extra worker thread.

Request ABI 8 requires callers to rebuild; executor/generation ABI 3 are unchanged.
Prepared job snapshots and Chat timings expose the resolved limit; Responses
and stored replay use `max_output_tokens`. Both model routes advertise context
and output limits. EOS, stop strings and the declared output ceiling still apply.

Nine focused Debug and nine ASan/UBSan/LSan tests pass, covering past-128 output,
near-full context, independent concurrent budgets, immutable admission, exact
positive overflow, natural EOS, MTP's final burst, JSON/SSE and stored replay.
The first Debug run exits 8 on two HTTP assertions: the diagnostic initially
failed to expose the resolved Responses budget. The correction uses its standard
field, and the failed run remains preserved. Local CPU maximum is 74 C.
[Commands, hashes and retained failures](development/validation/automatic-output-host-2026-10-04.json).

These host fixtures do not establish a Terminal Bench score. The subsequent
r12 AR37 GPU window is recorded above; the newer MTP gate remains interrupted.
The frozen r11 receipts are unchanged. No task has run and no harness output
cap or product dependency is added by this slice.

## Original-weight OpenAI MTP controls completed — 2026-10-04 UTC

After the unrelated training process retires, fresh `.161` inspection verifies
the original boot/FS/lease, sole authorized router, temperatures and memory.
The separately admitted `context-r11-openai-controls-mtp-r3` window runs the
frozen `abb69d5` server with the original UD weights and explicit Q8 predictor.
All 34 checks pass, matching the earlier AR set: both JSON/SSE APIs, function
arguments/results/replay, allowed tools, 2/8 choices, seeded replay,
probabilities/bias, stop strings, constrained JSON, storage, disconnected
background jobs, cursor/input pagination, cancellation, deletion and truncation.

Server/client/controller/supervisor exits are 0; collection exits 0 and verifies
all fifteen artifacts. Original model/predictor stats stay unchanged. Owned
processes and KFD clients retire, router PID23248 is restored and the original
lease is free at 22:22:10.325729 UTC. The subsequently stopped Distrobox init's
exit 143 is preserved separately from the successful inference child. Across
97 samples, CPU/GPU/NVMe maxima are 61.5/66/66.85 C, maximum GTT is 87.775 GiB
and minimum available RAM is 25.289 GiB. CPU98/NVMe85 guards remain active;
GPU temperature is observed only.
[Validation receipt](development/validation/openai-controls-mtp-point-gpu-2026-10-04.json).

Roadmap item 1 is complete for this runtime and these wire/lifecycle paths.
The earlier foreign-client refusal and all old receipts remain unchanged.
This is not task evaluation, independent numerical quality or performance,
nor GPU qualification of the later top-k/min-p, fixed-EOS or steering increments.
Root retains no GPU job, waiter or reservation on `.161` or `.157` at closure.

## Owned C17 steering policy/history implemented — 2026-10-04 UTC

The shared library now owns per-session scale transactions and history/cache
identities in separate policy ABI 1, retaining the immutable bank. Preparing
before device work and committing only its completed retained-target frontier
keeps failed, deferred and rejected speculative work out of cache history.
At most two plans are outstanding; policy/staged byte accounting is explicit.
Uniform policy identity is independent of prefill chunks and accepted bursts;
turning steering off preserves earlier steered history. Unused toggles preserve
legacy text/image identities. Owner checks, pins and locked snapshots add no
runtime thread. Executor/request/generation ABIs remain 3/7/3.

Five focused Debug and five ASan/UBSan/LSan checks pass. Native fixtures retain
independent SHA oracles, partial/discard/stale/zero updates, wrong-owner refusal,
plan capacity, image composition, source/bank lifetime and concurrent snapshots.
Both the full adapter and public header compile in C++; these checks are not
model inference. Maximum local CPU is 70.5 C. The initial compiler exit 2 from
a formatting warning is preserved and corrected without suppressing warnings.
[Validation receipt](development/validation/steering-policy-host-2026-10-04.json).

Policy primitives are not yet attached to actual provider/session/cache calls.
HIP attention/FFN edits, normalized-view refresh, MTP/graph invalidation, encoded
history persistence and HTTP/bench controls remain roadmap item 5. No existing
state or DS4 KVC framing changes. Read-only `.161` inspection at 21:31:58 UTC
confirms training PID19916/start1073961 still holds KFD/renderD128 and is present
in the kernel client list. Root admits no GPU window or standing reservation.

## Fixed-token EOS benchmark method implemented — 2026-10-04 UTC

The independently verified official Gufo TG benchmark calls decode with
`stop_at_eos=false`. LIE previously always selected `true`, explaining a method
difference for fixed-output measurements. The native core bench now accepts
explicit `--ignore-eos`, with a per-sequence shared-core policy in AR/batch/MTP.
EOS remains a sampled confirmed token, including its actual ID and possibly
empty text. No masking or replacement draw is added. Normal HTTP serving keeps
EOS; chat, tool, vision, constraint and stop-string combinations refuse ignore.

Request ABI 7 appends the policy; executor ABI 3 and generation ABI 3 stay
unchanged. A violated provider policy poisons the shared result under the
existing failure contract. The native CLI, report and optional Point supervisor
retain full output oracles; result/comparison identity records `eos_policy`,
with historical absence meaning `stop`. No thread or product dependency is added.

Eight focused Debug and eight ASan/UBSan/LSan checks pass, with 56 optional
supervisor fixtures and a complete adapter header check. EOS C2 repetitions,
zero-byte text, MTP bursts, immutable admission, late setter refusal, malformed
policy, mismatched reports and deliberate provider policy violation are covered.
The local CPU maximum is 83.5 C. An initial documentation context-patch refusal
is retained; no test or compiler fails in this slice.
[Commands, hashes and scope](development/validation/fixed-eos-host-2026-10-04.json).

Original-weight fixed TG128, physical 1M and quality/performance remain open.
The prior physical PP1,048,448/EOS43 gate is unchanged, not retrospectively
qualified. Read-only `.161` inspection at 21:08:01 UTC still sees the unrelated
training process PID19916/start1073961; root admits no GPU job or standing lease.

## Owned C17 steering bank implemented — 2026-10-04 UTC

The shared core library now provides a model-neutral direction-bank loader with
exact flat f32 values, explicit geometry/budget, immutable references and separate
file/geometry identities. Invalid files, nonfinite directions, ABI mistakes,
overflow and over-budget input refuse without changing the output handle.
No HTTP types, GPU work, extra runtime thread or new dependency enters this API.

Four focused Debug tests and four ASan/UBSan/LSan tests pass, including concurrent
reference lifetime, source unlink/mutation, multichunk values and independent
SHA oracles; local CPU maximum is 66.625 C. The loader does not activate steering
in the model. HIP edits, shared admission/session scales, cache binding and
HTTP/bench flags remain roadmap item 5.
[Contract and exact binding requirements](development/STEERING.md) ·
[Validation receipt](development/validation/steering-bank-host-2026-10-04.json).

Read-only DS4 source audit at `0aaea5a` confirms attention's projected-block
edit and FFN's post-combine per-HC-residual edit. The Gufo provider's fused
normalization must be refreshed after an FFN edit; editing only the MoE block
would implement different behavior. DS4 source/workspaces remain untouched.

## Terminal Bench source and client prerequisites prepared — 2026-10-04 UTC

An independently downloaded official Terminal Bench Mini archive at
`07034484346dc724d0e2c47c821fd196add1d6fb` matches all 231 recorded reference
file hashes. The persistent private source keeps the upstream Apache-2.0
license/notice and unchanged tasks; the official loader verifies Core-19 1.0.0
content and its one-task smoke tier. This adds no product/build dependency.
Read-only client checks find existing Harbor 0.20.0 and Docker 29.7.2 on `.157`;
root job directories will be separate from Q2's environment and results.

Actual model inference remains on `.161`, over ordinary HTTP port 8000. No task
is executed, no GPU admission or dependency installation occurs, and the
20:19:42 UTC read-only check still sees the unrelated `.161` training process.
Full task-image/runtime prerequisites must also pass before a long evaluation.
[Pinned source, unchanged task verification and scope](development/validation/terminal-bench-source-preparation-2026-10-04.json).

## DS4 sampling GPU profile admission prepared — 2026-10-04 UTC

The optional Point supervisor accepts an explicit, complete seven-control
`generation` profile, forwards it to the native core bench and verifies the
returned identity. Invalid profiles refuse before model verification/load;
unknown, null, wrongly typed or mismatched result controls cannot qualify.
Historical absent/five-control identities still mean disabled candidate filters.
All 78 optional Point CPU fixtures pass; maximum CPU is 54.75 C. No runtime,
GPU thread or product dependency is added.
[Receipt](development/validation/ds4-sampling-point-supervisor-2026-10-04.json) ·
[AR/exact-MTP sampling protocol](development/protocols/DS4-SAMPLING-GPU-PROTOCOL.md).
Actual inference/profile cost remains pending on a freshly admitted `.161`.

## DS4 candidate filters exposed in the shared core — 2026-10-04 UTC

Top-k and min-p now pass through generation ABI 3/request ABI 6, Chat and
Responses, and the native core benchmark to the transitional sampler. Both
APIs enforce strict numeric types and bounds; Responses retains supplied filter
values in stored objects. Greedy defaults and disabled filters remain unchanged.
Native reports record all seven sampling controls, refuse mismatched or malformed
filters, and normalize missing historical top-k/min-p settings to zero.

All eight focused native Debug checks and the same eight ASan/UBSan/LSan checks
pass. Existing mathematical sampler oracles pass; adapter object and full
state/cache/MTP/vision syntax checks use independently verified pinned source.
The initial null-normalization test failure (exit 8) and a stale-header check
(exit 1) remain preserved. The maximum local CPU reading is 81.25 C, during
source composition. No model or GPU inference runs in this slice.
[Commands, hashes, retained failures and scope](development/validation/ds4-sampling-controls-2026-10-04.json).

Original-weight qualification of the DS4 sampling profile and its AR/exact-MTP
cost remains open. The read-only `.161` check at 20:01:31 UTC still sees the
unrelated training process; no new root GPU lease or job is started. Directional
steering remains a separate task, and DS4-owned files are unchanged.

## Roadmap ownership and DS4 controls — 2026-10-04 UTC

At the owner's request, the active queue excludes separately assigned DGX
Spark/CUDA, Antirez weight-format/quantization and Strix Point port work. Future
weight persistence, further model families and new clients are not active tasks.
General MTP/vision campaign expansion and a complete executor rewrite are not
used as unspecified backlog items; their recorded qualification limits remain.

Two concrete DS4-derived capabilities are added: per-layer directional steering
with FFN/attention scales, and sampling-temperature/filter coverage. Existing
temperature support is not claimed as absent; top-k/min-p client exposure and
AR/exact-MTP profile qualification need completion. The steering task includes
validated `.f32` banks, session/cache behavior, baseline-off equivalence and
original-weight cost/quality checks. DS4's documented Qwen implementation uses
Metal; its existence does not qualify LIE HIP. All GPU tests in this queue use
`.161` under fresh admission. Only LIE-owned code is modified.

## Native progress GPU qualification prepared — 2026-10-04 UTC

The optional Point supervisor now forwards a declared `progress_interval_ms`
to regular core benchmark clients and checks matching result identity. A bounded
streaming reader verifies live observations and retired final jobs against the
actual measured counters/times, preserving raw stderr hashes. A final metadata
flag cannot replace successful inference or a complete fixed-output sample.
Quiet historical runs remain compatible; reactive probes keep progress disabled.

All 75 optional Point CPU fixtures pass, including adversarial progress tests
for synthetic records, missing/fake retirement, wrong counts, duplicate users,
clock/counter regression, interval drift, oversized lines and missing snapshots.
Local maximum CPU is 57.125 C. No C core, inference thread or product dependency
changes; actual GPU exercise remains pending while the foreign `.161` process
uses the device. [Receipt](development/validation/core-progress-point-supervisor-2026-10-04.json).

## Corrected OpenAI AR controls pass on Point — 2026-10-04 UTC

The sealed `abb69d5` r11 runtime passes all **34 original-weight AR HTTP checks**
on `.161`: thirteen model/function checks and twenty-one additional controls.
Disconnected background generation retains all 64 requested output tokens and
its LENGTH completion; cursor replay, cancellation after a witnessed output
delta, storage, truncation, choices, probabilities, bias, stops and structured
JSON all pass. This qualifies wire behavior and lifetimes, not independent
quality or performance. The original r10 retirement failure remains failed.

Controller, child, server, supervisor and collection exit 0. Fifteen artifacts
hash-verify, model stats stay unchanged, owned processes retire, the router is
restored and the lease releases at 19:21:29.872800 UTC. Across 111 resource
observations, CPU/GPU/NVMe maxima are 61.375/63/65.85 C; sampled GTT peaks at
89,905,623,040 bytes and minimum available RAM is 30,831,460,352 bytes.

The first r11 build attempt refuses its unfinished source stage before compiling;
the separately admitted r2 build passes. The first AR r11 attempt stops during
loading on its conservative 112 GiB projected-memory budget, without OOM.
The successful 16K/eight-row AR gate uses a measured-workload budget of 96 GiB
and retains its 1 GiB RAM floor and CPU98/NVMe85 guards. Those failures remain
preserved. MTP r2 then refuses foreign GPU PID19916/start1073961 before model
load, restores the router and releases at 19:27:37.908694 UTC. Four artifacts
hash-verify; no model or container child starts. MTP remains unqualified by
this new gate and requires fresh available-host admission.
[GPU receipt](development/validation/openai-controls-point-gpu-2026-10-04.json).

## Background terminal-demand retirement race corrected — 2026-10-04 UTC

The first original-weight AR OpenAI-control gate passes all thirteen existing
checks and fourteen of the twenty-one additional controls, then fails when a
disconnected background Responses stream becomes cancelled. Child, supervisor
and controller exits are 1; server shutdown and collection exit 0. Fifteen
artifacts hash-verify, model stats are unchanged, owned processes are absent,
the router is restored and the lease released at 18:55:10.267458 UTC.

A deterministic CPU sequence-close barrier reproduces the same shared-record
failure: final output closes demand while numerical teardown and `retired`
metadata are still pending. `lie_record_pump` now treats CLOSED demand as a
normal boundary and continues until semantic TURN_END, preserving the output
and its completion reason. Invalid credit operations still fail. No HTTP type,
additional thread or provider call enters this shared C17 fix.

The original regression exits 8. After correction, seven focused headless,
flow, semantic and AR/MTP HTTP tests pass in Debug and with ASan/UBSan/LSan;
maximum local CPU is 66.25 C during builds and 60 C during checks. These are
CPU fixtures. The separately admitted corrected AR GPU gate now passes above;
the MTP gate still needs an available host and fresh admission.
[Receipt](development/validation/background-retirement-2026-10-04.json).

## Physical 1M prefill completed; TG128 gate failed — 2026-10-04 UTC

The original-weight `.161` C1 AR YaRN4 chunk256 run completes all
**1,048,448 physical prefill tokens** across 4,096 calls. Prefill takes
7,398.225 s (141.72 token/s); generation stops naturally at EOS after 43 tokens,
with 44 decode calls and 5.403 s decode time (7.96 output token/s). The benchmark
footer and child exit are 0. The declared fixed TG128 oracle correctly rejects
43 output tokens: supervisor/controller exits remain 1 and state remains FAILED.
The original predicate is not weakened after observing the result.

Collection exits 0 and all eleven artifacts verify against their recorded
SHA-256. Model stat witnesses remain unchanged; owned supervisor/GPU/container
processes retire, the named router is restored and the lease is released at
18:38:51.721369 UTC. Across 7,155 resource observations, CPU/GPU/NVMe maxima are
78.625/79/66.85 C and minimum available RAM is 6.03 GiB. No OOM or thermal stop
is reported. The repeated tokenizer-ID corpus is stress evidence, not recall
quality, a repeated performance comparison or a successful TG128 qualification.
[Receipt](development/validation/gtt112-boot-capacity-2026-10-04.json).

## Native live prefill observations — 2026-10-04 UTC

The regular shared-core benchmark now accepts `--progress-ms 100..60000` and
emits native JSONL metadata snapshots on stderr. The default is zero. Snapshots
expose completed prefill tokens, cache reuse, target-confirmed output and
consumer-observed output, with per-job timing and global execution phase.
They use the existing locked C17 counters. No provider call, output credit,
additional inference thread or Python dependency is introduced.

An explicit final observation is retained before releasing jobs on success,
failure or deadline. Its `retired` field remains separate from `final_snapshot`;
unfinished or failed prefill contributes no successful-input count. A closed
progress pipe produces a failed result and owned cleanup. Native paired reports
require equal declared intervals; historical records without the field mean zero.

The three native benchmark/report/HTTP contracts pass in Debug and with
ASan/UBSan/LeakSanitizer, using CPU fixtures and an interpreter-free child PATH.
Cases include two jobs, cache reuse, pending calls, injected prefill failure,
deadline, broken pipe, quiet default and historical comparison compatibility.
The first sandbox socket refusal and the missing target in the headless ASan
build remain preserved with actual exits 8 and 2. Maximum local CPU is 67.875 C.
These are client/metadata checks, not new GPU numerical or performance evidence.

The validation receipt retains the live physical1M observation made before
that run terminated. The run used its frozen r10 binary, without the new
progress option; its collected terminal result is recorded above. The new
progress client still needs a separately admitted GPU build and run.
[Validation receipt](development/validation/core-progress-2026-10-04.json).

## OpenAI control qualification prepared — 2026-10-04 UTC

The optional GPU supervisor now stages a hash-bound control gate alongside the
existing HTTP/tool gate. Its 21 checks cover 2/8 Chat choices in JSON and SSE,
prompt usage counted once, seeded replay, token probabilities, positive/negative
bias, cross-token stops, JSON/schema output, stored Chat operations and Responses
disconnect/replay/pagination/cancellation/deletion/truncation. Unsupported APIs
must return an explicit error. The server and shared C17 runtime are unchanged;
the helper adds no product build or benchmark dependency.

All **54 CPU-only protocol/supervisor fixtures pass** (8 controls and 46 campaign
checks), with device visibility masked and a 57.875 C maximum CPU temperature.
The initial fixture-placement failure remains preserved with exit 1. These are
qualification-control checks, not model inference.

Separate AR and MTP manifests pin the previously built `e6f537f` ROCm 10
`gfx1150` runtime, the postboot filesystem binding and exact helpers. Both remain
**prepared at this checkpoint** while the physical 1M window owned `.161`. Its
collected closure is recorded above; fresh admission is required for each gate. Original
weight qualification of these controls and Terminal Bench tasks remains open.
[Preparation receipt](development/validation/openai-controls-preparation-2026-10-04.json).

## GTT112 boot verified; 1M capacity passes — 2026-10-04 UTC

Following the owner's explicit reboot authorization, `.161` returns with a new
boot ID, the same qualified kernel and **112 GiB effective GTT**. GRUB identity,
syntax, lease inode and filesystem UUID verify. The router and both monitor
containers return automatically. The earlier rejected reboot remains historical
evidence of a command that did not execute.

The first capacity attempt refuses the filesystem device renumbering before
model launch; supervisor/controller/collection exits remain 1, with five files
retained and successful ownership closure. Optional staging binding now verifies
the witnessed boot ID, filesystem UUID and exact old/new device numbers while
preserving SOURCE.json and all other stat fields. All 44 CPU control fixtures
pass. No runtime dependency is added.

The separately admitted C1 AR YaRN4 chunk256 capacity-1,048,576 gate passes
PP1500/TG32. Controller, child and collection exit 0; eleven files hash-verify,
model stats stay unchanged, the router is restored and the lease released at
16:31:43.810798 UTC. Peak GTT is 109.18 GiB, minimum available RAM 7.98 GiB,
and CPU/GPU/NVMe maxima 67.75/70/64.85 C. All 32 output IDs equal the 512K gate.
The single cold sample records PP50.21/TG10.47 token/s; prefill is slower than
the short 512K gate and has not been diagnosed or qualified as performance parity.

The subsequent physical PP1,048,448 run completes prefill, then stops at 43
output tokens. The required TG128 gate remains failed; collection and ownership
closure pass, as recorded above. Its repeated tokenizer-ID corpus tests extended
positions, not recall quality or canonical Gufo/Halogen performance.
[Boot and capacity receipt](development/validation/gtt112-boot-capacity-2026-10-04.json).

## Current integration and remaining gates — 2026-10-04 UTC

| Work | Current result | Remaining work |
| --- | --- | --- |
| Strix Point integration | Owner checkpoint `40b2ac7` merged into `develop` as `30598a3`; merge Debug 48/48. | No implicit publication. |
| OpenAI native functions | Corrected runtime `e6f537f` passes all thirteen original-weight HTTP checks on `.161`. Chat/Responses each stream five argument fragments, accept correlated results, and retained Responses replay byte-identically. | Full task evaluation of this runtime; hosted cloud tools remain outside the local API. |
| Context profiles | Native/YaRN2/YaRN4 implemented in shared C17 core; short original-weight gates pass. Capacity accepts 1,048,576 tokens; physical PP1,048,448 completes. | Fixed-output extended-context qualification, recall quality and generic attention performance above 256K. |
| Reduced scratch | C1 chunk256 passes short 4K/512K/1M capacity gates at 78.33/93.68/109.18 GiB GTT with exactly equal output IDs. | Diagnose the cold short-prompt prefill slowdown at capacity 1M; no replicated performance parity claim. |
| Physical 1M fit | GTT112 capacity allocation passes. Physical PP1,048,448 completes with 43 output tokens and 6.03 GiB minimum available RAM. | Required TG128 gate fails on natural EOS; recall quality and canonical comparisons remain open. |

The active work is isolated in `feature/context-million-openai`. Native Debug
passes 51/51 and focused ASan/UBSan/LSan passes 4/4. Build, HTTP and reduced
scratch/capacity windows have collected successful closure. The separate physical
1M window is retired with collected closure and a failed TG128 oracle; there is
no standing GPU ownership or publication.
Earlier failed gates remain failed evidence.
[GPU receipt](development/validation/tool-context-point-gpu-2026-10-04.json) ·
[Context configuration and memory budget](guides/CONTEXT.md).

## Strict JSON function frames and scratch admission — 2026-10-04 UTC

The first original-weight HTTP gate passes complete strict function output but
fails incremental SSE: the provider emits JSON frames, which the first parser
buffered. That exit 1, server exit 0 and successful collected closure remain
preserved. The shared C17 preview now streams exact JSON argument bytes after
the complete function name, ignoring nested names and quoted closing tags.
Independent every-byte prefix oracles and XML/JSON HTTP fixtures pass; Debug
passes 51/51 and focused ASan/UBSan/LSan passes 4/4. The subsequent r10 GPU
gate passes, as recorded above; the failed r9 gate is not reclassified.
[Host receipt](development/validation/tool-json-streaming-2026-10-04.json).

A short original-weight chunk256 gate passes at the prior numerical checkpoint,
but shows no GTT reduction: scratch still allocated 2048 rows. The new adapter
passes the existing C17 prefill bound to model creation, retaining a floor for
admitted decode and MTP rows; indexer score scratch follows that capacity.
The default 2048 allocation is unchanged. Exact source edits and adapter/engine
headers verify. The r10 GPU gate samples a 1.21 GiB GTT reduction and exactly
equal output IDs; PP1500/TG32 records 266.94/10.52 token/s. This single sample
uses capacity 4096, no warmup, AR and both cache tiers off. It is not physical
1M or a replicated performance qualification. The subsequent boot and capacity
gate are recorded above.

## Incremental native functions — 2026-10-04 UTC

The shared C17 core now publishes provisional function starts and append-only
argument fragments (event ABI 2). Chat and Responses project those events into
SSE; successful full-turn validation still commits complete calls. The bounded
record journal owns fragment copies for replay after retirement. Loan retention,
credit accounting and cancellation stay in the shared core, without another
inference thread. `allowed_tools` supports the native function subset shapes
for both APIs, filtering prompt declarations and refusing unknown/duplicate names.

Native Debug passes 51/51. Focused ASan/UBSan/LSan covers parser prefixes,
held/cancelled/abandoned loans, final validation and exact retired HTTP replay;
the seven-test initial suite and four-test final suite both pass. CLI/client and
benchmark dependencies stay native C; optional campaign supervision uses Python.
The corrected GPU HTTP function/result/replay gate subsequently passes all
thirteen checks under a fresh build and admission. The [agent guide](guides/AGENT-CLIENTS.md) gives
actual client requests and distinguishes native tools from the audited Terminus
text command protocol. [Host receipt](development/validation/tool-streaming-2026-10-04.json).

## GPU context profiles and memory budget — 2026-10-04 UTC

The verified r8 HIP build and three original-weight `native`/`yarn2`/`yarn4`
PP1500/TG32 gates pass on `.161`. They use total capacity 4096, C1 and no prefix
retention. Each controller/model child exits 0 and collected closure verifies
router restored, owned processes absent and private lease free. They qualify
short-profile integration only. The r7 hash refusal, private source-copy mistake,
preserved drift and independently verified restoration remain explicit in the
[GPU receipt](development/validation/context-point-gpu-2026-10-04.json).

The initial source-formula estimate for C1 AR capacity 1M is 110.60 GiB GTT at chunk
2048. Extending the present 96 GiB ceiling to 112 GiB is technically possible,
but the observed baseline predicts only 0.72 GiB available RAM left. Host tuning
and reboot have not occurred. The subsequent measured scratch-bound baseline
reduces the estimate to 109.16 GiB. The next actual 512K capacity gate samples
93.68 GiB against the 93.65 projection; rebasing at that gate estimates 109.18
GiB for 1M and 3.15 GiB remaining RAM. The physical prompt is still only 1500
tokens. Fresh RAM admission still precedes physical 1M qualification; the
[context guide](guides/CONTEXT.md#gtt-on-the-point-test-host) records the exact
proposed boot argument and rollback. Long-context recall and generic attention
performance above 256K remain open.

## Context 1M implementation and Point merge — 2026-10-04 UTC

The completed Point checkpoint `40b2ac7` is merged into `develop` as `30598a3`;
48/48 native Debug tests pass on the merge. `feature/context-million-openai`
continues from that integration and carries the native conversation benchmark.

Shared C17 plans now expose explicit native/YaRN2/YaRN4 profiles. HTTP and direct
clients accept total capacity up to 1,048,576. The verified provider variant
uploads the plan for both attention and indexer, preserves mRoPE positions,
grows session/scratch bounds, and binds scaled SSD identity. Defaults remain
native, RAM retention enabled and SSD persistence opt-in. The profile changes
executor ABI to 3; old callers must rebuild.

CPU tests check independent frequency/rotation formulas and an actual 1,048,575
token fixture prefill plus one output. ASan/UBSan/LSan focused tests pass after
rerunning outside the ptrace sandbox; the sandbox failure remains preserved.
State-access adapter headers compile against the fully derived, hash-verified
official source variant. These checks are NOT-INFERENCE: original-weight 1M
memory fit, quality and throughput are not qualified. The larger sparse mask
currently selects generic attention above the 256K WMMA bound.

The owner prefers `.161` for new GPU qualification. Metadata shows 96 GiB GTT
and approximately 123.44 GiB visible physical RAM; increasing GTT requires
separate host-driver configuration, not an inference capacity flag. No host
tuning is performed by this code checkpoint. Commands, initial compiler and
sandbox failures and exact exits remain under `evidence/point-merge-20261004`.
See [usage and limits](guides/CONTEXT.md).

## Native canonical conversation benchmark — 2026-10-04 UTC

`synapse-lie-bench --suite http-curve` implements the independently fetched
Gufo `f783fedb` single-user cached-conversation protocol in C17. Exact seeded
prose/tasks, tokenizer calibration, real prefix replies, carried recalibration
and four-attempt tolerance remain distinct from the simplified direct suite.
Requests, retries, usage, raw responses and physical cache counts are retained.
Offline C reports reconstruct the protocol before exporting statistics and
four separately scaled PP/TG/HTTP-wall/TTFT panels. Comparisons expose dynamic
history/count differences instead of inferring numerical equivalence.

Focused native contracts pass 3/3 in Debug and 3/3 with ASan/UBSan/leak checking.
The new contract checks 22 upstream prompt goldens, a 35-request oracle through
128K with two repetitions and forced recalibration, and independent traces for
thinking, early prefix EOS, four failed retries and a 1M client boundary.
Benchmark/report subprocesses run with a PATH containing no interpreter or
external tools. Synthetic timing/chart values stay private and NOT-INFERENCE.
The standalone Release client also passes the independent wire fixture. Across
the device-masked commands, CPU peaks at 75.25 C under the CPU98 guard, with
separate SSD bounds and observe-only GPU temperatures.
The server/provider/executor ABI and inference scheduler are unchanged.
The provider ceiling remains 262,144; declaring 1M client capacity does not
enable 1M inference. No GPU/model access, remote build, dependency installation
or publication occurs in this implementation window.

The [benchmark guide](guides/BENCHMARKS.md#canonical-gufo-conversation-curve)
contains build/run/report commands. Static oracle provenance is recorded in
[the upstream port receipt](../third_party/gufo-bench-source.json).
Commands, actual failure/success exits, source and binary hashes and temperature
bounds are recorded in the
[host validation receipt](development/validation/bench-curve-native-2026-10-04.json).

## Point cold HTTP AR/MTP through near 256K complete — 2026-10-04 UTC

Sixteen fresh-server original-weight ROCm 10 `gfx1150` windows on `.161`
compare LIE with independently pinned official Gufo in AR and MTP at
8K/32K/128K/near-256K. Each C1 window uses context 262,144, no cross-request
KV prefix reuse, two measured complete 128-token outputs, and server-reported
prefill/decode plus client TTFT/wall timing. All 16 child/controller exits are
0, model stats unchanged, owned GPU processes retired, the named router
restored and the private lease released. The initial LIE timeout-bound pilot
remains a failed historical window with exit 1. The offline release checks
361 archived members and regenerates all eight matched comparisons with
byte-identical CSV/JSON/SVG outputs.

At 258,788 physical prompt tokens, AR LIE/Gufo median prefill is
386.128/384.685 token/s and decode 9.706/9.638. MTP prefill is
378.945/378.643 and decode 14.293/12.097; LIE/Gufo accept 85/65 draft
tokens per measured request. MTP improves the decode phase but increases
median end-to-end wall time by 8.51/8.09 seconds at this cold context. From
8K to near 256K, AR prefill declines 20.3%/19.3% on LIE/Gufo. The C1 curves
are close, so they do not identify the C17 reactive flow as the cause of the
high-context decline. All eight cross-engine output pairs differ in text;
performance matching is not a quality-equivalence claim. Sampled CPU/GPU/NVMe
maxima are 86.125/88/73.85 °C, with GPU temperature observed only. The
[full report](benchmarks/2026-10-04/strix-point/http-depth/README.md) has
per-sample values, draft counts, graphs, raw archives and offline reproduction.
Long-context multi-client HTTP, cold-file loading, allocation-exact HIP peaks
and 1M context remain open; the current server cap is 262,144 tokens.

## Point served HTTP AR/MTP comparison complete — 2026-10-04 UTC

The `128f490` LIE C17 server/native HTTP client and independently pinned
official Gufo `f783fedb` full server now have a matched original-weight
ROCm 10 `gfx1150` comparison on `.161`. Forty performance windows pass:
eight fixed eight-session runs and 32 fresh server runs with sessions equal
to C1/2/4/6/8. Each uses one excluded warmup and three measured 128-token
cohorts. All 16 native pairwise comparisons have complete identical output;
the two initial failed windows remain excluded and archived. The offline
release verifies 725 files, including 682 remote files by SHA-256, and
retains actual child/supervisor exits, model stat witnesses, thermal records,
restored router and released lease. The
[complete HTTP report](benchmarks/2026-10-04/strix-point/http-multi/README.md)
contains all decode/prefill/latency values, graphs, CSV/JSON, three sealed raw
archives and regeneration instructions.

Fresh-server LIE/Gufo AR prose summed decode reaches 32.984/33.316 token/s
at C8. MTP repetition at C1 reaches 21.037/21.496 versus the matched AR
10.423/10.504; MTP prose gains at C1 but is below AR at C8 for both engines.
Measured prefill is all-hit and has no executed PP rate; isolated cold warmup
rates are reported separately. This 4K HTTP campaign does not extend the
previous direct-engine 128K/near-256K qualification to long-context serving;
the separate [cold HTTP depth report](benchmarks/2026-10-04/strix-point/http-depth/README.md)
does that for C1.
The setup notes below preserve the historical sequence and failures.

## Point prepared HTTP qualification setup — 2026-10-04 UTC

The Point branch now includes the integrated native `http-multi` client at
`128f490`. A sealed `gfx1150` r6 source capsule from that commit has 2,302
file hashes verified on `.161`; its device-free Fedora 43/ROCm 10 build passes
with exit 0. The build restores `llama-router.service` and releases its private
lease. The new qualification helper runs that client against a supervised LIE
or separately pinned Gufo server on API port 8000. It fixes context 4,096,
eight active sessions, prefix caching, TG128 and one excluded warmup plus three
measured cohorts. Server, client, corpus and partial failure evidence are kept
separately. This setup is not yet an original-weight HTTP performance result.

The pristine Gufo CMake configuration at the recorded pin accepts only
`gfx1151`. A Point `gfx1150` full-server control therefore needs its own
explicitly recorded architecture/dependency port and GPU smoke qualification;
the existing LIE adapter build does not establish that control.

The first `.161` LIE C1 AR prose run completes all four prepared HTTP cohorts
with native client/server/container exit 0, but its supervisor exits 1 during
GPU PID retirement. The final sampled `/proc/fd` list is empty while kernel
KFD still lists the same earlier owned PID for one sample. Its 16 remote files
are collected by SHA-256; the router and free lease are verified. The supervisor
now accepts this gap only when the PID start tick and container cgroup still
match its previously recorded owned identity. A reused or foreign PID fails.
This failed window remains excluded from performance reporting; a fresh run is
required.

Fresh C1 AR prose r2 passes under the corrected supervisor: one excluded warmup
and three measured cohorts, 2,040 physical input tokens and all 128 output
tokens per request. The measured preparations each reuse all 2,040 tokens, so
their executed PP rate is null; the cold warmup executed 2,040 tokens in
3.97694 s. The native report records median server decode 10.4340 token/s,
common HTTP wall 10.4083 token/s and TTFT 0.116828 s. Client, server,
Distrobox and supervisor exit 0; 16/16 collected file hashes agree, original
model identities are unchanged, router restored and lease free. Sampled
CPU/GPU/NVMe maxima are 63.875/66/65.85 C. This C1 smoke is not the paired
C1–C8 Gufo comparison.

For that control, the Point build recipe verifies all 1,019 files of separately
fetched official Gufo `f783fedb` before copying them into an isolated port
directory. Its only planned source edit admits `gfx1150` in the top-level CMake
architecture guard and is emitted as an exact patch. Private rocWMMA 2.2.0
headers come independently from official commit `48b7db1`, which announces
`gfx1150` support; 116 staged files and the generated version header verify
by SHA-256. No package is installed. The full-server build and GPU control
remain unqualified until their own fresh leased runs.

The first full-server Point build verifies the sources and passes CMake
configuration and 235/236 object compilations, then fails at the final HIP
executable link with Fedora's default PIE and non-PIC upstream static archives
(`R_X86_64_32`). Its compiler child/supervisor exit 1, 13 collected files,
restored service and free lease are preserved. A subsequent build selects an
explicit non-PIE executable link in the private recipe; it does not change
upstream Gufo source or install packages.

## HTTP comparison binaries prepared — 2026-10-04 UTC

Local device-masked builds prepare the frozen `128f490` LIE HIP server, an
unchanged official Gufo `f783fedb` full HTTP control for `gfx1151`, and a separate
Release C benchmark client without HIP/HSA, C++ or Python link dependencies.
Post-build verification checks all 1,019 official source hashes, three reused
provider archives and five owned sampler/decoder files. Gufo's isolated build
uses private, licensed upstream rocWMMA headers; no installation occurs.
The missing dependency/version-header failures and an audit-count error remain
recorded before their successful corrections. This is build preparation,
separate from model serving or GPU performance qualification.

Short graph ticks keep C1–C8 visible without changing validation, statistics or
CSV/JSON exports. The focused ASan/UBSan/LeakSanitizer CTest passes 1/1; the actual
Release client passes the native wire fixture. Four synthetic graph panels are
visually checked privately and are not published as inference results. Across
16 supervised host commands, CPU peaks at 93.75 C under the CPU98 guard; GPU
temperature is observe-only and SSD bounds remain separate. Root has no GPU
lease, job or model access during this preparation.
[Source, binary hashes, commands and exits](development/validation/http-multi-preparation-2026-10-04.json).

## Point reactive/vision evidence integrated — 2026-10-04 UTC

Root integrates Point `c3e9916`, preserving the native prepared HTTP client,
sampling controls and all previous source-bound results. Offline audit verifies
79/79 archived remote files across seven r4/r5 runs, both exit-1 failures, and
exact 92-input/13-output-ID vision AR/MTP parity. The final r5 AR and 8K MTP
held-loan gates pass; short MTP with zero accepted drafts remains failed. All
recorded models/sidecars stay unchanged and every window restores its named
router and releases its lease. These are functional gates, separate from
independent vision quality and statistical performance.

The merged native C files remain byte-identical to the already sanitizer-tested
`74aa208` checkpoint. New supervisor/SSD/thermal fixtures pass 37/37 on `.155`
without GPU/model access, peaking at CPU82.875 C under CPU98/GPU observe-only.
All nine archive-index entries verify; three Point artifacts remain byte-identical
to their checkpoint. Merge conflicts and an initial wrong-directory SHA command
remain recorded with exit1. Fresh `.157` observation at 04:19:51 UTC finds the
shared lease held by live PID3401659/start165253067; root acquires no lease and
continues offline. [Integration receipt](development/validation/point-r5-integration-2026-10-04.json).

## Native prepared HTTP cohorts — 2026-10-04 UTC

The new `http-multi` suite uses a single C event loop for C1/2/4/6/8, stable
per-participant session IDs and a completed preparation barrier. It ships the
pinned Gufo prose/repetition prompts with exact upstream prompt hashes. Reports
keep summed individual server decode rates, common-wall throughput, preparation
PP and HTTP TTFT distinct; native four-panel graphs and CSV/JSON require complete
usage, phase timings, payloads, session identities and full output budgets.
Failed streams and cache-reuse failures retain partial evidence and fail export.
The [benchmark guide](guides/BENCHMARKS.md#prepared-http-multi-user-cohorts)
provides complete commands for LIE/Gufo AR and separately configured MTP.

Focused HTTP sanitizer CTest passes 6/6; final native contracts pass 2/2 with
ASan, UBSan and LeakSanitizer. Native fixtures include 19 corrupt-evidence cases,
actual truncated SSE, bounded positive sub-millisecond deadlines, interrupted
cohort retirement and all-hit PP graphs. The synthetic core client passes 20/20;
its two reactive probes pass 20 repeated invocations. Point `c07bb95`'s bounded
counter wait is integrated without changing the worker: job and aggregate
retirement publication are distinct. Product CLI execution with an empty PATH
confirms the new suite needs no Python. CPU peaks at 88.625 C under CPU98,
GPU observe-only and NVMe85 policies; no model/GPU forward occurs.

The initial fixture compile exit1 and a read-only `.157` debugfs denial exit1
remain recorded. A corrected sysfs observation sees the earlier Q2 PID retired
and KFD empty; root requests canonical handover rather than entering a campaign
gap. Original-weight paired performance for this new client remains pending.
[Source, commands, exits and provenance](development/validation/http-multi-native-2026-10-04.json).

## Point HTTP/SSD and direct-core probe integration — 2026-10-04 UTC

Root integrates Point `080177b`, keeping sampling controls and the optional
native `--reactive-probe`. The probe checks peer progress while a borrowed
output block holds its credits, then cancellation and retirement. Root strengthens
the snapshot check to compare every borrowed byte and covers MTP bursts of 8/13
tokens plus early-EOS/failure cleanup. It adds no inference worker and changes
no executor ABI, provider or model implementation.

Focused ASan/UBSan/LeakSanitizer CTest passes 19/19; the strengthened synthetic
client suite passes 20/20 and the repeated native contract passes 1/1. Mocked
Point supervision/SSD/thermal fixtures pass 34/34. Local CPU peaks at 84.875 C;
CPU guard is 98 C and GPU temperature is observe-only. These are host checks,
with GPU visibility masked and no model forward.

Offline root verification confirms all 34 HTTP and 42 SSD archived SHA entries,
short original-weight AR/MTP JSON/SSE exchanges, four exact cold/hot output
streams, 8,192 restored SSD tokens and zero hot prefill/errors. Native C reporting
accepts the matched SSD comparison. Seven retained Point artifacts stay byte
identical. Original GPU evidence remains bound to `9b109998`; the strengthened
probe still needs its own GPU qualification. Projector-copy bookkeeping retains
the retired temporary SSH agent's exit 2 separately from successful transfer
commands. The [integration receipt](development/validation/point-functional-integration-2026-10-04.json)
binds actual exits, merged source and scope; the [Point page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
keeps results, archives and usage together.

## Seeded shared-core GPU comparison complete — 2026-10-04 UTC

Frozen `5a377aa` completes 18/18 original-weight `.157` arms across greedy,
unfiltered and top-p/penalty profiles. Each variant/profile has nine measurements
in three processes; 54 measured jobs plus 18 warmups complete, and 36 paired output
streams match exactly. C17/control median decode is 26.650/26.643, 25.220/25.593
and 23.837/23.877 tok/s. Slow samples stay visible; stable performance parity,
independent quality and exact allocation gates remain open.

CPU/GPU/NVMe peaks are 86/89/71.85 C, with CPU 98 C guard, GPU observe-only and no
thermal stops. Release at 02:43:25 UTC verifies 37 identities and 36 groups retired,
empty KFD, four unchanged/free original leases, model stats and capsules.
All 233 collected artifacts verify. Root remains offline; Point completes its
separate projector copy and returns `.157` to Q2. The post-run native renderer
now separates coincident markers at every category; a focused ASan/UBSan/LSan
CTest passes and pooled statistics remain byte-identical.
See the [complete results and graph](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#seeded-shared-core-sampler-comparison--october-4)
and [source-bound receipt](development/validation/sampled-core-gpu-2026-10-04.json).

## Core benchmark phase validation — 2026-10-04 UTC

The native report now rejects zero-time executed phases, inconsistent dispatch
counts and combined phase durations beyond the individual job's wall time,
including warmups. Eight malformed timing cases pass the focused CTest with
ASan, UBSan and LeakSanitizer. Six retained Point comparisons reproduce their
metrics and CSVs unchanged; cache-hit prefill remains unavailable rather than zero.

Both new `gfx1151` provider/client variants compile locally with GPU visibility
masked. Seeded greedy, unfiltered and top-p/penalty comparisons are prepared;
GPU admission stays disabled until Q2 releases `.157`. Checker/refusal fixtures
pass, and initial validation/preparation failures remain preserved. CPU guard
98 C, GPU observe-only and separate SSD bounds apply. See the
[host validation receipt](development/validation/core-phase-timing-2026-10-04.json).

## Point RAM and SSD follow-up integrated — 2026-10-04 UTC

Point checkpoint `b58394e` adds four completed original-weight AR/MTP cache
arms at P8192/TG32: RAM and explicit SSD reuse. Every cold/hot output stream
matches; the hot request restores all 8192 tokens with zero new prefill,
one corresponding cache hit and no SSD error. These are one-repetition,
same-process functional checks on source `9b109998`, separate from a restarted
process or independent quality qualification. SSD remains opt-in.

Root verifies the published subset: 46 archived members match their remote SHA
records; 16 container-home records remain outside the portable archive. Both
native CSVs reproduce exactly. Root's earlier single-category marker correction
moves only SVG x coordinates by +/-8 pixels; labels, scales and y coordinates
are unchanged. The initial byte-equality verifier refusal is retained, and no
published graphic or original evidence is rewritten. The focused supervision
and thermal fixtures pass 31/31 without a real GPU or model.
See the [integration receipt](development/validation/point-kv-cache-integration-2026-10-04.json)
and the [Point results](benchmarks/models/qwen3.8-flash-next/strix-point/README.md).

## Strix Point integration into the shared branch — 2026-10-04 UTC

The shared branch integrates Point checkpoint `618d9478` while preserving the
sampler CLI controls and the CPU-only thermal stop policy. `gfx1150` and
`gfx1151` provider targets are explicit and verified before model admission.
The retired LZ4 reader/dependency is removed; Zstandard stays default-ON and
DS4 runtime payloads retain their existing format.

The merged source passes 13/13 focused native CTest checks with ASan, UBSan and
LeakSanitizer, 34 synthetic supervision/build controls and the synthetic HIP
probe's error paths. No real GPU or model is opened by this integration check;
the local CPU peaks at 81.25 C. The integrated native reporter also reproduces
all four retained Point MTP/AR comparisons with exact input/output IDs and
unchanged phase metrics. Published artifacts stay byte-identical to their
recorded Point checkpoint; original logs retain their original whitespace.
Two initial verification command errors remain in local evidence.

The [integration receipt](development/validation/point-integration-2026-10-04.json)
binds source, actual exits and the distinction between offline checks and
historical GPU execution. The [Point platform page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
remains the entry point for results. New GPU performance, target HTTP/vision
qualification and independent quality gates remain open.

## Integrated sampler/vision GPU qualification — 2026-10-04 UTC

The frozen `032d847` composition completes all **12/12** intended original-weight
functional arms on `.157`. AR ON/OFF each pass 32 assertions; MTP HTTP passes 12
and combined HTTP 20. Fifteen matched AR JSON generations retain exact outputs,
usage and logprobs after transport-ID normalization. MTP ON/OFF state streams
match; seven RAM/SSD probes verify **312** fresh/restored dispatch pairs and
**168** complete 248320-logit greedy AR frontiers. The direct-core probe confirms
stalled-loan peer progress, stable cancelled loans, no late publication and
in-flight PP/TG cancellation, with one device owner.

The initial old-checker `prompt_tokens_details` failure remains raw; the server
exits 0 and the failed supervisor/controller exit 1. Corrected R2 consumers come
from the exact historical arms that passed, without a runtime source change.
Nine continuation arms and controller/SSH exit 0. Independent quality, exact GPU
allocation peaks, live RNG-session resume and sampled/MTP/vision performance
remain open. The new parametrized benchmark below is outside these GPU binaries.

Closure at **00:47:22.850674 UTC** verifies 28 retired identities, empty KFD,
unchanged/free original leases, six unchanged model stats and both capsules.
All 129 collected remote artifacts hash-verify. Sampled peaks are CPU84.75/GPU86/
NVMe70.85 C, without CPU/SSD stop or observed crash; OS model-child threads range
1–52 including HIP/runtime workers. Full source/exit/state evidence is in the
[integrated receipt](development/validation/integrated-gpu-functional-2026-10-04.json)
and the [single platform page](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#integrated-runtime-functional-checks--october-4).
Root returns `.157` to Q2; the Point thread continues independent `.161` work.


## Reproducible sampled core benchmark — 2026-10-04 UTC

The native C shared-core benchmark now accepts temperature, top-p, a fixed seed
and frequency/presence penalties through the existing generation ABI. Nonzero
temperature requires an explicit seed; defaults remain greedy. JSON identities
and reports preserve all controls, and comparisons reject mismatched sampling
settings. Historical greedy streams retain their actual defaults.

The focused native benchmark contract passes **1/1** with ASan, UBSan and
LeakSanitizer. Its synthetic provider verifies all five options arrive unchanged,
including `INT64_MAX`; invalid/duplicate CLI arguments, a comparison between
identical outputs with different seeds and unsigned seed overflow are refused.
Local CPU peaks at 69.125 C with no thermal stop. These are NOT-INFERENCE checks;
matched original-weight sampler performance remains pending. Commands and source
witnesses are bound by the
[host receipt](development/validation/core-sampling-benchmark-2026-10-04.json).


## Clocked GPU follow-up complete — 2026-10-03 UTC

Frozen `15c6082` completes ten arms on `.157`: the missing 12288-depth pair,
then balanced fresh 1500 no-warmup and two-warmup process orders. All fifteen
measured pairs and five warmup pairs match physical inputs, confirmed output,
complete logit hashes and dispatch counters. At 12K, C17/control median PP is
1451.67/1454.54 and TG 25.814/25.827 token/s. Native reporting validates phase
bounds and forty sample durations; 90 collected remote artifacts hash-verify.

The 1500 slowdown appears in both builds: process medians split near 23 and
26.6 token/s. Lower measured GPU clocks accompany the slow band, including
after two warmups; this is correlation, not a causal diagnosis. Balanced pooled
TG is 25.55/25.03 without warmup and 25.19/25.17 after two warmups. Wide variation
keeps the stable performance gate open. Greedy GPU argmax excludes dense host
sampling from this measurement; the newer optimized/vision composition remains
separately pending. Full values, PP wait times, source maps and original attempts
are on the [platform benchmark page](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md#clocked-follow-up-12k-depth-and-first-1500-tokens)
and [source-bound receipt](development/validation/clocked-gpu-followup-2026-10-03.json).

R3 records 1027 telemetry samples with CPU 95.75/GPU 98/NVMe 74.85 C peaks,
no CPU/SSD guard stop and no observed hardware crash. The old-policy R2 GPU 101
stop is retained. Closure at 23:30:28.038945 UTC verifies 26 retired identities,
empty KFD and unchanged/free original leases, model stats and capsules. Root
hands `.157` to Point for its separately coordinated predictor copy; no
restart/waiter remains.

The native C renderer offsets comparison markers at a single shared category
so matching series remain visible. Existing charts stay unchanged. Focused
ASan/UBSan/LeakSanitizer benchmark CTest 1/1 and three final exports pass; graphs
retain the same values, zero-based separate PP/TG scales and observed ranges.

## Integrated HIP compositions linked — 2026-10-03 UTC

The `.155` host builds three source-bound `gfx1151` providers and their clients:
sampler/decoder ON/ON, OFF/ON and ON/OFF. All nine configure/build steps exit 0,
and twelve masked identity/help commands pass without opening a model. Fifteen
linked client hashes and provider archives are bound by the
[link receipt](development/validation/c17-vision-link-2026-10-03.json).
These are NOT-INFERENCE checks; no new original-weight runtime qualification
is inferred. The private receipt assembler's incorrect completion-enum failure
is preserved and corrected; actual provider builds remain successful.

Five focused sensor/lifetime tests also pass. Legacy observation manifests remain
readable but their flag cannot remove the CPU guard in new helpers. GPU readings
remain observation-only. Build/test peaks are CPU92/GPU63/NVMe37.85 C, without
thermal stop. The separate `.157` clocked campaign still uses frozen `15c6082`,
and Point's newer-runtime qualification remains in its own target thread.

## CPU-only thermal stop policy — 2026-10-03 UTC

At the owner's correction, new qualification helpers stop at the selected CPU
ceiling and retain the independent SSD bounds; GPU temperatures are observed
without a software temperature stop. Three synthetic sensor/lifetime checks
pass, including GPU 101 C continuation, CPU98 C refusal, SSD separation and
owned-child retirement. No firmware, fan, power or clock setting changes.
The [guard receipt](development/validation/cpu-thermal-guard-2026-10-03.json)
binds the changed helpers, synthetic checks and actual command exits.

The first clocked 12288-depth C17 arm passes on `.157`, but the matched C++ arm
stops at GPU 101 C under the previous GPU98 policy, with CPU96.125 C. Its actual
failure remains preserved; no hardware crash is observed. The separately
prepared R3 continuation repeats all ten arms from unchanged frozen `15c6082`
binaries, with the corrected CPU98/GPU-observed policy and CPU<=60 C preflight.
This continuation remains in progress and is not a completed performance gate.

## Optimized sampler and vision decoder integrated — 2026-10-03 UTC

`feature/c17-sampling` combines sampler checkpoint `ba054bd` with vision
checkpoint `d42ac47`, preserving both histories and their qualified evidence.
The shared C17 sampler, weight decoder and reactive core remain separate from
HTTP. No model kernel, device ownership or scheduling policy changes in this
merge. Default-ON sampler and projector decoding retain explicit build controls.

The resulting source passes **44/44** native ASan/UBSan/LeakSanitizer tests and
**1/1** independently pinned decoder reference test: all 63,488 finite F16 and
16,252,928 Q8 values match at the BF16 rounding boundary. Exact inherited
sampler/glue/fixture hashes preserve the earlier 17-suite host result; it is
not rerun here. Six configure/build/test commands exit 0, with CPU/GPU/NVMe
peaks of 73.375/51/33.85 C and no thermal stop. The
[integration receipt](development/validation/c17-vision-integration-2026-10-03.json)
binds source, raw commands, sanitizer checks and their NOT-INFERENCE scope.
HIP compilation/linking and GPU retesting of this composition remain pending.

The existing Point thread reports the old-source ROCm10 fresh256 LIE arm closed
on `.161`: 2/2 samples, PP382.8545/TG9.7330 token/s, unchanged model stats,
21 verified remote-file hashes and restored router. Gufo fresh256 then starts
under a new target lease. Modern runtime qualification follows separately;
root performs no GPU work on either remote host during this integration.

## Dense-loop sampler follow-up — 2026-10-03 UTC

Mask-free greedy uses its own finite argmax loop; probability normalization now
divides independent entries before stable underflow compaction. This lets the
compiler optimize those loops without an optional mask branch or a moving output
cursor. API, ABI, allocation shape, reactive flow and GPU operations are unchanged.

ASan/UBSan/LeakSanitizer passes 17/17 host-reference suites, 1/1 native C contract
and three cost smokes. All 54 measured distributions/draws/RNG witnesses match
both controls and the original baseline; all 162 allocation scopes retire, and
all twelve measurement processes exit 0 and retire. Worst CPU case ratio versus
Gufo improves from 2.00 to **1.20**; median ratio stays **1.07**. Full-vocabulary
sine greedy measures 53.43/49.94 µs, unfiltered sampling 1549.44/1354.22 µs.
The cost gate remains open; these generated-logit CPU measurements do not
qualify original-weight GPU throughput. Measurement CPU/GPU/NVMe peaks are
84.125/55/33.85 C; no software thermal stop occurs. Original and both optimized
results remain separately bound in the
[sampler guide](development/C17-SAMPLING.md#first-cost-optimization),
[receipt](development/validation/sampling-dense-loops-2026-10-03.json) and full CSV.

Strix Point's ROCm10 old-source fresh128 pair now finishes 10/10 samples per
arm, with matching output IDs and full PP/TG frontiers. At 128K LIE/Gufo medians
are PP401.949/402.066 and TG10.061/10.062 token/s. The Point thread verifies
21 remote-file hashes per arm, exits 0 and owned closure, then starts a separately
admitted old-source fresh256 LIE arm. This is baseline `1877b03`, not qualification
of the newer integrated core or this sampler follow-up.

## First sampler cost optimization — 2026-10-03 UTC

The C17 ranked selector replaces full heapsort with bounded introsort, preserving
its deterministic logit/token order and heap fallback. Linear selection tracks
the maximum while preparing candidates; ordinary host greedy checks improvement
before eligibility. No API, ABI, reactive scheduling, worker or device change.

ASan/UBSan/LeakSanitizer passes **17/17** host-reference tests, **1/1** native
C contract and three cost smokes. The expanded full-vocabulary matrix contains
24 cases, including adversarial orderings. All 54 measured distribution/draw/RNG
witnesses match controls and the original baseline; all 162 allocation scopes
retire, twelve measurement processes exit 0 and retire. New control-relative
median case cost falls from **1.71 to 1.07**, but the worst ratio remains **2.00**.
The performance acceptance gate stays open, with original-weight sampled GPU
qualification still pending. Complete retained baseline/current values are in
the [optimization report](development/C17-SAMPLING.md#first-cost-optimization)
and [source-bound receipt](development/validation/sampling-optimization-2026-10-03.json).
Measurement CPU/GPU/NVMe peaks are 77.875/52/34.85 C, with no guard stop.

The existing Strix Point thread runs its missing ROCm10 fresh128 baseline on
`.161` using the old qualified source `1877b03`; this is not qualification of
the newer runtime. Separately it commits current core/MTP/vision/gfx1150
integration at `b8a3c73` and frozen `bea50d3` phase-clock/QA integration at
`a049bcc`, retaining target-specific receipts and the central benchmark page.
Point's next runtime GPU window remains separately admitted; root accesses
neither remote GPU during this CPU increment.

## Dense sampler host cost measured — 2026-10-03

The editing Strix Halo `.155` completes the host-only 54-case sampler matrix:
three generated-logit vocabulary sizes, three shapes and six configurations.
Pristine official Gufo, C17 and the same-layout OFF control use three balanced
process orders, seven measured repetitions each. All distributions, draws and
RNG witnesses match. Expanded ASan/UBSan/LeakSanitizer CTest passes **17/17**;
three additional cost-probe sanitizer smokes pass. All twelve measurement
children exit 0 and retire, and all 162 counted allocation scopes reach zero.

The **cost acceptance gate fails**: C17/reference per-call time ratios range
from 0.55 to 3.43, with a median across cases of 1.71. Several full-vocabulary
filters regress; top-k often reduces allocations. Complete values, exact scope
and reproducible native commands are in the
[sampler cost section](development/C17-SAMPLING.md#host-cost-and-temporary-allocations)
and its [receipt](development/validation/sampling-cost-2026-10-03.json).
These CPU operator measurements perform no model forward or GPU execution.
They do not attribute the earlier 1500-token GPU regression, whose ordinary
greedy path retains device argmax. Runtime source is unchanged in this checkpoint.

Measurement peaks are CPU82.5/GPU55/NVMe34.85 C; the sanitizer suite peaks at
CPU94.5 C. No thermal stop or hardware shutdown occurs. The failed preparation
argument and initial compiler warnings remain retained; corrected builds and
all validation commands exit 0. No GPU run/staging on `.157` occurs: its Q2
reservation remains in force. The owner separately resumes the existing Strix
Point thread for `.161` qualification and current-core integration; historical
target results remain bound to their original binaries.

## Clocked performance follow-up prepared — 2026-10-03

Ten arms are prepared locally at frozen runtime checkpoint `15c6082`: the
missing 12288-token depth pair at capacity 133760, then balanced C17/control
orders for fresh PP1500/TG128 at capacity 262144. Four arms use no model warmup
and four use two warmups, with three measured samples each. First and later
samples remain distinct; OS file cache is uncontrolled, so these are not
cold-file measurements.

The private supervisor adds read-only optional GPU clock/power and CPU-frequency
snapshots with monotonic bounds, correlated with the new native PP/TG clocks.
GPU-masked build-info/help exits are zero and all ten capsule manifests verify.
**No GPU run, model load/hash or remote staging occurs; admission remains
disabled until a new Q2 handover.** The
[preparation receipt](development/validation/performance-followup-preparation-2026-10-03.json)
binds source, binaries, commands and the planned acceptance checks. The earlier
1500-token slowdown remains unresolved.

The combined published CSV duration headers now correctly say `seconds` rather
than `ns`. All 17 rows and their data bytes remain unchanged; 204 duration cells
match the native summaries. Raw measurements and figures remain unchanged.

## Benchmark phase clocks and durations — 2026-10-03

Native direct benchmarks now record monotonic prefill/decode bounds and a
wall-clock sample start for correlation with supervised telemetry. They exclude
prefix construction, frontier copies and flow setup from the timed calls. The
C report exports duration distributions in seconds to JSON/CSV, validates full
ordered clock tuples and exact duration differences, and retains support for
older raw data without a clock declaration. This is host timing, not a GPU
kernel timeline or preemption claim.

Focused ASan/UBSan/LeakSanitizer `native-benchmark-contract` passes, including
four malformed clock cases, old-evidence compatibility and existing HTTP/SSD
fixtures. Both pinned HIP compositions link with GPU visibility masked. The
first build's incorrect helper name/exit 1 is preserved and corrected. Re-export
of all three original-weight datasets adds duration columns without changing
any existing witness, comparison or SVG/PNG hash. The
[source-bound receipt](development/validation/bench-phase-clocks-2026-10-03.json)
records CPU-only validation; this does not resolve the 1500-token GPU slowdown.

## Local GPU thermal benchmark — 2026-10-03

At the owner's request, the editing ASUS ROG Flow Z13 `.155` completes eight
consecutive rocBLAS FP16 GEMM4096 trials, each with five warmups and 4000 timed
iterations. All child/supervisor exits are 0. The campaign lasts **201.79 s**,
including **185.99 s** in the timed GEMM loops. Median throughput is
**23.766 TFLOP/s**; the last trial is **0.79%** below the first. Sampled peaks
are **CPU93.5/GPU97/NVMe38.85 C**, with no 98 C guard stop, hardware shutdown
or deterioration observed. The last trials generally remain around 92–94 C
under load, with brief GPU peaks. Both existing fan curves select PWM255 from
60 C; loaded fans run at 8700–8900 RPM. No settings change during the benchmark.

This is a **synthetic matrix workload**, not LIE inference or a model token-rate
comparison. Eight short processes do not qualify longer steady-state operation;
there is no controlled comparison with earlier fan settings. The independent
local lease is acquired afresh for each arm. All sixteen owned process identities
retire, KFD is empty and the original lease inode is unchanged/free afterwards.
The [thermal receipt](development/validation/local-thermal-155-2026-10-03.json)
binds every trial, 380 sensor samples, OS thread counts (up to five), raw hashes
and temperature/fan/throughput plots. Raw files stay under local `evidence/`.

## Strix Point core integration checkpoint — 2026-10-03/04

The sealed `.161` ROCm 10 r5 binary now passes original-weight direct C-core
reactive gates in AR (1,500 physical tokens/TG32) and MTP (8,192/TG128).
In each, a borrowed output loan and its credits remain held while a peer
completes its full budget; the held job then cancels and all borrowed bytes
stay unchanged. MTP drafts 100 and accepts 64 at 8K. The retained short MTP
gate fails its accepted-draft condition with zero accepted despite completed
and cancelled counters both equalling one. The same r5 binary passes direct
Q8-projector vision AR and MTP+vision on `.161`: both use the same 92 physical
input tokens and 13 output IDs; MTP accepts 8 drafts. These are functional
GPU checks, not an internal-forward or statistical throughput claim. The
[full Point gate report](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#direct-reactive-core-and-q8-vision-gates)
retains all seven r4/r5 windows, real failures, prefill/decode values,
79/79 fresh remote SHA checks and raw evidence. All windows restore the
authorized router, preserve model/sidecar stat and release their lease.

The original Q8 vision projector was copied directly from `.157` to `.161`
after the coordinated root release, with no source transfer or WAN download.
The destination's complete 616,703,104 bytes match the pinned SHA-256; source
stat identity is unchanged. The copy controller, sender and receiver exit 0,
and the temporary SSH agent is retired. Final `.157` postflight finds KFD
empty and all four established leases unchanged/free; `.161` has only its
restored router PID 108508 in KFD, no LIE container and its private lease
free. The [copy receipt](development/validation/point-projector-copy-2026-10-04.json)
and [destination plan](../config/models-161-projector.plan.json) bind the
source, destination and release. Ownership was returned to Q2/WMMA; the
later r5 vision inference gates are reported above.

The native C17 core benchmark now has an opt-in `--reactive-probe` functional
mode: a direct client keeps one output loan and its credits withheld while a
second row completes, then cancels the held row and verifies the borrowed text
and retirement counters. It uses no HTTP and reports no speedup. The focused
synthetic contract passes in normal and ASan/UBSan builds; the sandboxed first
CTest attempt was blocked by loopback permissions and is retained in ignored
evidence. The later r5 version compares the entire borrowed text, waits for
worker-wide counters after semantic terminals and has passed the original-
weight GPU gates above.

The Point `modern-http` GPU gate now passes for both AR and explicit MTP in
separate lease-supervised ROCm 10 Distrobox windows. It starts the
original-weight server with fresh requests, verifies `/v1/models`, Chat
Completions and Responses in JSON/SSE and records each wire exchange.
Both paths return `4` across both APIs and projections. The backend reports
`synthetic=false`, with `mtp=false` for AR and `mtp=true` for the predictor
run. All 34 collected remote files hash-verify; both servers, children and
supervisors exit zero, model/predictor identities are unchanged and each
window restores the named service and releases the lease. The
[Point HTTP receipt](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#original-weight-http-ar-and-mtp-gates)
includes the raw requests/responses, temperatures and postflight. These are
short loopback functional requests inside the container: external Pi-agent
access, long-context HTTP, tools, and served performance remain untested on
`.161`.

The separate opt-in SSD restart gate now passes AR and MTP with original
weights. Each arm starts a cold direct-core process at 8,192 physical prompt
tokens, persists its KV and exits; a distinct process in the same admitted
Distrobox reads the same SSD directory. Both hot processes restore all 8,192
tokens with zero prefill, one SSD hit, zero SSD errors and exact cold/hot
output IDs. AR and MTP physical/output IDs also match each other; MTP accepts
18 drafts in both processes. Both windows preserve model identities and
restore/release service and lease. The [SSD restart report](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#ssd-kv-reuse-across-inference-processes)
contains 42/42 remote-file SHA checks, raw archive, telemetry and one-sample
decode/wall values. Final `.161` postflight finds only the restored router
PID 106168 in KFD, no LIE container and the private lease free. This qualifies
cross-process persistence, not crash recovery or statistical performance.

`feature/strix-point-ud` integrates the `feature/vision-q8` C17 core, MTP and
vision contracts while retaining explicit `gfx1150` build receipts and HIP
device admission. The provider build now selects and records one HIP target;
the server verifies the receipt, cache and target-policy hash before link.
The local full C/HTTP build passes. Headless CTest passes 25/25 and focused
ASan/UBSan tests pass 26/26. The legacy HTTP suite passes 69/71 on its first
unrestricted run; its two stale expectations rejected supported OpenAI options.
After updating those expectations, both focused tests pass. The initial
sandboxed 21 HTTP failures were loopback-denied fixtures, not serving results.
The first long-context ROCm 10 `.161` baseline remains a separately pinned
pre-integration binary; new runtime/device qualification is pending.
Its paired fresh-prompt ROCm 10 LIE/Gufo arms now pass 10/10 samples each from
1,500 through 131,072 physical tokens, with identical physical input IDs,
outputs and full prefill/decode frontiers at every pair. Both child/supervisor
exits are 0; 21/21 files per arm match remote SHA-256, models are unchanged,
`llama-router.service` is restored and the private lease released. At 128K,
LIE/Gufo median prefill is 401.949/402.066 tok/s and decode is
10.061/10.062 tok/s. The [Point results page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
contains full values, charts, raw bundles and the offline verifier.
The subsequent frozen `bea50d3` merge adds validated prefill/decode phase
clocks to the native benchmark and report. On the Point branch, the C/HTTP
rebuild and five focused native/HTTP/provider tests pass; the ASan/UBSan
native/provider subset passes 2/2. The
[Point benchmark page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
links the complete already-published direct results and keeps new-runtime
measurement pending.
The additional CPU-qualified C17 sampler commits `ff91544` and `ba054bd`
are now merged for the future Point runtime. The Point full C/HTTP rebuild and
five focused CTest cases pass; the corresponding ASan/UBSan subset passes 4/4.
These host checks do not qualify the optimized sampler on `gfx1150`. The
`fresh-256k` paired baseline on the unchanged `1877b03` binary passes 2/2
samples per arm from 258,794 physical tokens through 128 output tokens.
LIE/Gufo physical IDs, output IDs and full prefill/decode frontiers match.
Median LIE/Gufo prefill is 382.855/380.717 tok/s and decode is
9.733/9.715 tok/s. The [Point results page](benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
contains min/max, durations, charts, verified raw bundles and native C17
reproduction commands. Both leases, service states and 21/21 remote files
per arm were verified after collection.
The new ROCm 10 build path is prepared as a CMake helper under the existing
`.161` lease runner. It seals a separate persistent source capsule, selects
`gfx1150` with target-bound provider receipts, leaves GPU devices and network
out of the compiler container, and records configure/link exits. The local
campaign control fixture passes 24/24; a direct host invocation correctly
refuses without the admitted build window. Its first actual device-free `.161`
build completed the gfx1150 provider stage, then failed CMake configure on
missing `lz4.h` in the pinned Fedora image. Child/supervisor exit 1, exact
configure error and source remain in ignored persistent evidence; the service
was restored and lease released at 23:24:26.943766 UTC. LZ4 belonged to a
removed reader, so current source removes codec 1 and the LZ4 build/link
requirement while retaining default-ON Zstandard compression. A clean core
ASan/UBSan build has no LZ4 cache or direct dynamic dependency; focused
checkpoint/store/reactive CTest passes 3/3 with leak detection disabled in
this ptrace sandbox. The first LeakSanitizer attempt failed because LSan
cannot operate under ptrace, not because of a test assertion.
The predictor has since been copied directly from `.157` to `.161`: all
2,786,568,256 bytes match the recorded SHA-256, the source inode/stat is
unchanged, both private leases were released, and both services restored.
The second modern build (with LZ4 removed) again passed its provider stage;
configure failed with exit 1 solely because the pinned Fedora image lacks
`zstd.h`. Its remote logs were copied and SHA-256 checked locally; child and
supervisor both exited 1, `llama-router.service` was restored, and the lease
released at 23:46:01.238465 UTC. The next isolated capsule will stage the
host's Zstandard 1.5.7 header pair and BSD license against the image's
matching 1.5.7 runtime library, preserving compression ON. Modern GPU MTP/AR
qualification was pending that build.

The sealed ROCm 10 modern r3 build from `9b109998` then passed the `gfx1150`
provider, configure and link stages with matching staged Zstandard 1.5.7
headers/license and checkpoint compression ON. Its child/supervisor exits are
zero, binary and remote-file SHA-256 inventories match, the named service was
restored and the lease released at 00:01:00.364029 UTC on 2026-10-04. The
resulting `synapse-lie-bench` needs `libzstd.so.1` and has no ELF dependency on
LZ4. On `.161`, four matched original-weight GPU MTP/AR pairs now pass at
P1500/C1/TG32, P8192/C1/TG128, P131072/C1/TG128 and P8192/C2/TG128. All
eight qualified children and supervisors exit zero, every pair has equal
physical input IDs and full output IDs, all model/predictor stat identities
remain unchanged, and each window restores the authorized service and frees
the private lease. The [Point MTP GPU report](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#modern-c17-core-mtp-vs-ar-on-the-gpu)
contains full prefill/decode/complete-wall values, native C17 graphs, a
collection receipt and raw archives. An initial AR control inference completed
but its supervisor failed on a stale KFD PID; that failure is retained, and a
bounded ownership-aware retirement fix passes 26/26 campaign fixtures before
the fresh successful AR rerun. The native C17 reporter now exports core decode
rates, with focused normal and ASan/UBSan tests passing. Final `.161` postflight
finds the service active, only its PID in KFD, no LIE container and the private
lease free. These are one-repetition direct-core results; served HTTP and
statistically replicated MTP performance remain open.

Four further `.161` original-weight gates pass the modern C17 core's MTP and
AR paths with one cold and one hot 8,192-token/32-output request each. Both
RAM-cache arms restore all 8,192 tokens from RAM; both explicitly enabled
SSD-cache arms restore all 8,192 tokens from SSD, with no new prefill and zero
SSD errors. Every cold/hot output sequence matches across MTP and AR. The
[Point cache report](benchmarks/models/qwen3.8-flash-next/strix-point/README.md#ram-and-opt-in-ssd-kv-reuse-with-mtp)
includes exact decode/wall values, graphs, raw receipts and offline replay.
All four remote inventories pass 62/62 SHA-256 checks in total; all
children/supervisors exit zero, models remain unchanged and each private GPU
window restores the named service and releases its lease. The last `.161`
postflight sees only the restored router PID 101236 in KFD, no LIE container
and the private lease free. SSD remains opt-in; one hot sample per arm does not
establish steady-state performance.

## Original-weight vision, MTP and reactive continuation — 2026-10-03

Frozen checkpoint `bec0955` passes all seven declared functional arms on `.157`:
combined HTTP, combined RAM state, MTP SSD write/read, combined SSD write/read
and direct-core backpressure/cancellation. HTTP passes **20 assertions**, including
red/blue semantics, image-scope isolation, same-image reuse and controlled AR
fallback. The five state arms compare **228 paired dispatches** with full logits,
confirmed tokens and counters; **120 greedy frontiers** also match a fresh forced
target-AR control from the same provider. Sampled text includes three rejected
drafts. SSD reads run in new processes with freshly admitted model identities.

The direct-core arm completes a peer while another row is stalled at eight
confirmed tokens, preserves its borrowed output through cancellation, and
observes in-flight prefill/decode cancellation without late output. It has one
device owner, no HTTP layer and no additional inference worker. This is
functional evidence, not a speedup measurement or independent quality oracle.

Three first attempts fail in private verification code: an omitted optional
zero-cache usage field, missing required DS4 prompt-text metadata, and demand
renewal after producer closure. Corrected consumers also retain cancellation
offsets after a borrowed block. An untraced ASan/UBSan/LeakSanitizer fixture
qualifies the consumer correction; the frozen runtime/numerical source is
unchanged. Failed commands, exits and original artifacts remain preserved.

The window closes at **20:44:19.723712 UTC**: 50 collected files hash-verify,
20 owned PID/start identities retire, KFD is empty, the four original leases
are unchanged and released, and six model file identities and all capsules
remain unchanged. Sampled peaks are CPU80.625/GPU82/NVMe66.85 C; no thermal stop
occurs. The [GPU receipt](development/validation/vision-mtp-gpu-2026-10-03.json)
binds source, commands, exact comparisons and release. Independent quality,
image cancellation/fault handling, allocation-exact fit and matched MTP/vision
performance remain open.

## Vision projector storage admission — 2026-10-03

`feature/vision-q8` starts from `develop` and advances to checkpoint `b72f4e8`
in a persistent worktree. The initial original-weight combined arm refuses the
available Q8 projector before READY: pinned vision requires BF16 dense tensors.
Metadata-only inspection finds 83 Q8_0, 27 F16 and 224 F32 tensors; the F16
feed-forward down-projections have a 4304-wide input, not a Q8 block multiple.
No original model values were converted or changed during this inspection.

The shared C17 decoder now handles both storage types during the first GPU
upload, one bounded staging tensor at a time. It synchronizes each borrowed
buffer before retirement; GPU kernels, reactive device ownership and the DS4
state format remain unchanged. `LIE_VISION_WEIGHT_DECODE` defaults ON with an
explicit BF16-only OFF control. New provider receipts bind the exact edits,
owned source, selected option, recipe and archives.

ASan/UBSan/LeakSanitizer native tests pass **44/44**. An independently fetched
official Gufo control matches all **63,488** finite F16 values and **16,252,928**
Q8 values at the BF16 rounding boundary. Providers ON/OFF and HIP clients build;
these are **NOT-INFERENCE** checks. The first failed admission remains preserved
in `gpu-functional-f0-r4/combined-http` on the sampling worktree. Original-weight
vision/state/cache/SSD/resource qualification remains open, while the separate
sampling performance campaign continues on `.157` from its frozen checkpoint.
The [host receipt](development/validation/vision-weight-decode-2026-10-03.json)
binds source, providers, command exits and CPU thermal observations.

## Dense-loop sampler follow-up — 2026-10-03 UTC

Mask-free greedy uses its own finite argmax loop; probability normalization now
divides independent entries before stable underflow compaction. This lets the
compiler optimize those loops without an optional mask branch or a moving output
cursor. API, ABI, allocation shape, reactive flow and GPU operations are unchanged.

ASan/UBSan/LeakSanitizer passes 17/17 host-reference suites, 1/1 native C contract
and three cost smokes. All 54 measured distributions/draws/RNG witnesses match
both controls and the original baseline; all 162 allocation scopes retire, and
all twelve measurement processes exit0 and retire. Worst CPU case ratio versus
Gufo improves from 2.00 to **1.20**; median ratio stays **1.07**. Full-vocabulary
sine greedy measures 53.43/49.94 µs, unfiltered sampling 1549.44/1354.22 µs.
The cost gate remains open; these generated-logit CPU measurements do not
qualify original-weight GPU throughput. Measurement CPU/GPU/NVMe peaks are
84.125/55/33.85 C; no software thermal stop occurs. Original and both optimized
results remain separately bound in the
[sampler guide](development/C17-SAMPLING.md#first-cost-optimization),
[receipt](development/validation/sampling-dense-loops-2026-10-03.json) and full CSV.

Strix Point's ROCm10 old-source fresh128 pair now finishes 10/10 samples per
arm, with matching output IDs and full PP/TG frontiers. At 128K LIE/Gufo medians
are PP401.949/402.066 and TG10.061/10.062 token/s. The Point thread verifies
21 remote-file hashes per arm, exits0 and owned closure, then starts a separately
admitted old-source fresh256 LIE arm. This is baseline `1877b03`, not qualification
of the newer integrated core or this sampler follow-up.

## First sampler cost optimization — 2026-10-03 UTC

The C17 ranked selector replaces full heapsort with bounded introsort, preserving
its deterministic logit/token order and heap fallback. Linear selection tracks
the maximum while preparing candidates; ordinary host greedy checks improvement
before eligibility. No API, ABI, reactive scheduling, worker or device change.

ASan/UBSan/LeakSanitizer passes **17/17** host-reference tests, **1/1** native
C contract and three cost smokes. The expanded full-vocabulary matrix contains
24 cases, including adversarial orderings. All 54 measured distribution/draw/RNG
witnesses match controls and the original baseline; all 162 allocation scopes
retire, twelve measurement processes exit0 and retire. New control-relative
median case cost falls from **1.71 to 1.07**, but the worst ratio remains **2.00**.
The performance acceptance gate stays open, with original-weight sampled GPU
qualification still pending. Complete retained baseline/current values are in
the [optimization report](development/C17-SAMPLING.md#first-cost-optimization)
and [source-bound receipt](development/validation/sampling-optimization-2026-10-03.json).
Measurement CPU/GPU/NVMe peaks are 77.875/52/34.85 C, with no guard stop.

The existing Strix Point thread runs its missing ROCm10 fresh128 baseline on
`.161` using the old qualified source `1877b03`; this is not qualification of
the newer runtime. Separately it commits current core/MTP/vision/gfx1150
integration at `b8a3c73` and frozen `bea50d3` phase-clock/QA integration at
`a049bcc`, retaining target-specific receipts and the central benchmark page.
Point's next runtime GPU window remains separately admitted; root accesses
neither remote GPU during this CPU increment.


## Dense sampler host cost measured — 2026-10-03

The editing Strix Halo `.155` completes the host-only 54-case sampler matrix:
three generated-logit vocabulary sizes, three shapes and six configurations.
Pristine official Gufo, C17 and the same-layout OFF control use three balanced
process orders, seven measured repetitions each. All distributions, draws and
RNG witnesses match. Expanded ASan/UBSan/LeakSanitizer CTest passes **17/17**;
three additional cost-probe sanitizer smokes pass. All twelve measurement
children exit0 and retire, and all 162 counted allocation scopes reach zero.

The **cost acceptance gate fails**: C17/reference per-call time ratios range
from 0.55 to 3.43, with a median across cases of 1.71. Several full-vocabulary
filters regress; top-k often reduces allocations. Complete values, exact scope
and reproducible native commands are in the
[sampler cost section](development/C17-SAMPLING.md#host-cost-and-temporary-allocations)
and its [receipt](development/validation/sampling-cost-2026-10-03.json).
These CPU operator measurements perform no model forward or GPU execution.
They do not attribute the earlier 1500-token GPU regression, whose ordinary
greedy path retains device argmax. Runtime source is unchanged in this checkpoint.

Measurement peaks are CPU82.5/GPU55/NVMe34.85 C; the sanitizer suite peaks at
CPU94.5 C. No thermal stop or hardware shutdown occurs. The failed preparation
argument and initial compiler warnings remain retained; corrected builds and
all validation commands exit0. No GPU run/staging on `.157` occurs: its Q2
reservation remains in force. The owner separately resumes the existing Strix
Point thread for `.161` qualification and current-core integration; historical
target results remain bound to their original binaries.

## Clocked performance follow-up prepared — 2026-10-03

Ten arms are prepared locally at frozen runtime checkpoint `15c6082`: the
missing 12288-token depth pair at capacity 133760, then balanced C17/control
orders for fresh PP1500/TG128 at capacity 262144. Four arms use no model warmup
and four use two warmups, with three measured samples each. First and later
samples remain distinct; OS file cache is uncontrolled, so these are not
cold-file measurements.

The private supervisor adds read-only optional GPU clock/power and CPU-frequency
snapshots with monotonic bounds, correlated with the new native PP/TG clocks.
GPU-masked build-info/help exits are zero and all ten capsule manifests verify.
**No GPU run, model load/hash or remote staging occurs; admission remains
disabled until a new Q2 handover.** The
[preparation receipt](development/validation/performance-followup-preparation-2026-10-03.json)
binds source, binaries, commands and the planned acceptance checks. The earlier
1500-token slowdown remains unresolved.

The combined published CSV duration headers now correctly say `seconds` rather
than `ns`. All 17 rows and their data bytes remain unchanged; 204 duration cells
match the native summaries. Raw measurements and figures remain unchanged.

## Benchmark phase clocks and durations — 2026-10-03

Native direct benchmarks now record monotonic prefill/decode bounds and a
wall-clock sample start for correlation with supervised telemetry. They exclude
prefix construction, frontier copies and flow setup from the timed calls. The
C report exports duration distributions in seconds to JSON/CSV, validates full
ordered clock tuples and exact duration differences, and retains support for
older raw data without a clock declaration. This is host timing, not a GPU
kernel timeline or preemption claim.

Focused ASan/UBSan/LeakSanitizer `native-benchmark-contract` passes, including
four malformed clock cases, old-evidence compatibility and existing HTTP/SSD
fixtures. Both pinned HIP compositions link with GPU visibility masked. The
first build's incorrect helper name/exit1 is preserved and corrected. Re-export
of all three original-weight datasets adds duration columns without changing
any existing witness, comparison or SVG/PNG hash. The
[source-bound receipt](development/validation/bench-phase-clocks-2026-10-03.json)
records CPU-only validation; this does not resolve the 1500-token GPU slowdown.

## Local GPU thermal benchmark — 2026-10-03

At the owner's request, the editing ASUS ROG Flow Z13 `.155` completes eight
consecutive rocBLAS FP16 GEMM4096 trials, each with five warmups and 4000 timed
iterations. All child/supervisor exits are 0. The campaign lasts **201.79 s**,
including **185.99 s** in the timed GEMM loops. Median throughput is
**23.766 TFLOP/s**; the last trial is **0.79%** below the first. Sampled peaks
are **CPU93.5/GPU97/NVMe38.85 C**, with no 98 C guard stop, hardware shutdown
or deterioration observed. The last trials generally remain around 92–94 C
under load, with brief GPU peaks. Both existing fan curves select PWM255 from
60 C; loaded fans run at 8700–8900 RPM. No settings change during the benchmark.

This is a **synthetic matrix workload**, not LIE inference or a model token-rate
comparison. Eight short processes do not qualify longer steady-state operation;
there is no controlled comparison with earlier fan settings. The independent
local lease is acquired afresh for each arm. All sixteen owned process identities
retire, KFD is empty and the original lease inode is unchanged/free afterwards.
The [thermal receipt](development/validation/local-thermal-155-2026-10-03.json)
binds every trial, 380 sensor samples, OS thread counts (up to five), raw hashes
and temperature/fan/throughput plots. Raw files stay under local `evidence/`.

## Original-weight GPU continuation — 2026-10-03

After the Q2 thread's verified release at 17:37:05 UTC, root takes the `.157`
window under fresh four-lease admission for each arm. Checkpoint `f0f58b3`
passes **32 AR HTTP assertions** with the original UD weights: new sampling
controls, strict schemas/functions, correlated tools, retained Chat/Responses,
stream/replay/cursors, cancellation, truncation and RAM reuse. Child/helper
exit 0. Sampled peaks are CPU74.375/GPU76 C. This is same-provider functional
evidence, not an independent numerical or performance qualification.

The first two attempts preserve verifier failures: nullable logprobs when a
stop hides every token, and the deliberately rejected over-context request
incrementing `failed`. Their servers retire cleanly; no runtime change masks
these outcomes. The successful AR arm is `gpu-functional-f0-r3/ar-http`.

The following MTP arm confirms completed TG128, 95 proposed/accepted tokens
and controlled target-AR fallback, then fails on long-prefix capture. The UD
metadata declares **48 trunk blocks and no nextn field**, while a separate Q8
predictor is actually admitted. The adapter inferred zero predictor layers
from trunk metadata. Its state geometry now binds the admitted predictor;
the C17 codec, cache policy and DS4 payload framing remain unchanged. The
original failed request/exit remain in `gpu-functional-f0-r3/mtp-http`.

The corrected MTP HTTP/cache arm passes **12 assertions**, including actual
2669-token prefix reuse. A C17 probe compares all 248320 logits and confirmed
tokens/counters across fresh/restored predictor state: greedy 24 dispatches,
47/47 accepted proposals; sampled 18 dispatches, 32/35 accepted. All restored
frontiers match exactly, including three rejected proposals and cancellation.
The destination sampler is fresh; this is prefix continuation, not live RNG
session restoration. Peak CPU71.625/GPU61 C for the state probe.

The legacy C++ sampler HTTP control also passes **32 assertions**; fifteen
matched JSON cases have identical output, usage and logprobs. Client timings
from these functional arms are not a paired performance result. Combined
vision refuses the available Q8 projector before READY because the pinned
encoder requires BF16 dense weights. The failed admission is retained; a
separate `feature/vision-q8` checkpoint `bec0955` prepares C17 upload decoding.

The [functional receipt](development/validation/c17-gpu-functional-2026-10-03.json)
binds all eight passed/failed arms, observed OS threads, temperatures and raw
artifact hashes. The [declared protocol](development/protocols/C17-GPU-PROTOCOL.md)
keeps matched performance, process-restarted MTP/vision SSD, real reactive peer
progress and independent numerical/quality gates separate. All six declared
C17/C++ performance arms finish with child/helper exits 0 through full fresh
prefill at 258794 tokens. Their thirty collected result files SHA-verify. All
46 measured and 12 warmup pairs have identical physical IDs, outputs, counters
and full frontier hashes. Native C figures, CSV/JSON and raw compressed JSONL
are now in the single [Strix Halo benchmark page](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md).
TG differs by less than 1% except the retained un-warmed 1500-token point,
which loses 16.64% and keeps the performance gate open. The missing 12288 depth
and exact Gufo HTTP/MTP protocols remain explicit. The `.157` window releases
at **19:41:04 UTC**: all 28 owned process identities retire, KFD is empty, the
four original leases are unchanged/free, and six model stat witnesses and all
used source capsules are unchanged. The controller exits 0; there is no observer,
queued restart or waiter. The prepared vision/SSD/reactive continuation has not
run. No source in `/tmp`, DS4 modification, remote build, installation or tuning
occurs.

## C17 dense sampling extraction — 2026-10-03

`feature/c17-sampling` starts from `develop` in a persistent worktree and
incorporates checkpoint `8992c0b`. The shared C17 library now owns dense greedy
selection, penalties/bias, top-k/top-p/min-p, normalization and random draws.
The verified provider enables it by default; `LIE_C17_SAMPLING=OFF` retains the
C++ control. HTTP and direct clients use the same core. Reactive demand,
cancellation, batching, MTP and the one device-owner worker are preserved.
Sampler ABI is **1**; existing executor/request/generation/state ABIs are unchanged.
History, grammar compilation, compact speculative distributions and model
forward remain delegated; this is the first slice of the autonomous C executor.
See [ownership and build instructions](development/C17-SAMPLING.md).

Final ASan/UBSan/LeakSanitizer suites pass **43/43** native tests, **18/18**
headless MTP/vision-OFF tests and **14/14** host reference tests. Complete
distribution/draw/RNG witnesses agree for **1200** configurations against the
independently fetched official Gufo pin and the legacy control, another **1200**
biased configurations against the prior C++ bias variant, and **12** complete
248320-logit synthetic rows. The pinned HIP provider and server/bench compile
and link. A symbol/metadata audit confirms the direct Gufo reference excludes
the C selector while server and LIE bench include it. These checks are
**NOT-INFERENCE**; no original weights or GPU execution were used.

Read-only admission found `.157` reserved by an enclosing Q2 campaign, so this
turn took the owner's development fallback without a lease or GPU/model access.
The [source-bound receipt](development/validation/c17-sampling-2026-10-03.json)
preserves final identities, actual failures/exits and thermal evidence. Two
owned build children were stopped by a **95 C software guard**; no hardware
shutdown or deterioration was observed. Later serialized provider builds used
the owner's 98 C CPU allowance and stayed below it; there was no fan/clock/power
tuning. Original-weight continuation/cache correctness and matched performance
qualification on `.157` remain open. No speedup is claimed.

## OpenAI generation and retained responses — 2026-10-03

`feature/openai-completion` starts from `develop` and incorporates semantic core
checkpoint `a399052` in a persistent worktree. The C17 core now owns stop matching,
probability normalization, structured-output validation, multiple-choice job
admission, bounded response records/history, oldest-turn context truncation and
an immutable semantic journal. Chat and Responses add token bias/logprobs,
JSON/schema output, strict functions, stored CRUD/pagination, conversation
continuation, background cancellation and Responses stream replay from a cursor.
[Usage](guides/USAGE.md#generation-controls-and-stored-responses) gives HTTP
commands on port 8000; [API coverage](reference/OPENAI-REACTIVE.md) records limits.
Request ABI is **5**, generation ABI **2**, executor ABI remains **2**.

The native ASan/UBSan/LeakSanitizer suite passes **42/42**. Final focused HTTP,
semantic and native-bench checks pass **3/3** after preserving ordinary wire fast
paths; a final headless quota/ownership check also passes. The protocol-independent
MTP/vision-OFF configuration passes **17/17**, then passes the final changed
headless test. The headless build discovers/links no HTTP libraries; the default
HTTP and core builds require no Python. Native fixtures cover split-token stops, suppressed stop logprobs, bias, nested function
schemas, strict canonical calls, multiple choices and aggregate SSE usage,
retention quotas/TTL, metadata filters, stored history, automatic truncation,
live/replayed/resumed response streams and idempotent cancellation. The OpenAI
HTTP campaign runs both AR and a synthetic MTP13 provider; background streams
continue after the creating client disconnects, including credit handover when
a write finishes after that disconnect.

The official Gufo pin was fetched independently and rebuilt with the exact
`sampling-edits.json` state variant. HIP server and bench compile/link; host-only
sampler/grammar and template checks pass **2/2**. Constraint compilation/masking
remain delegated C++ through neutral C controls; this is not an autonomous C
model executor. No inference thread was added. Explicit stop/bias/logprob requests
use target AR steps; ordinary requests preserve MTP and bias-free sampler/wire
fast paths. No measured performance gain or parity is claimed.

The [source-bound receipt](development/validation/openai-completion-2026-10-03.json)
preserves command exits, failures, source/provider identities and local thermal
telemetry. The observed CPU peak is **93.375 C** under a 95 C owned-child guard;
there was no shutdown, deterioration or fan/clock/power tuning. No original-weight
model load/hash/conversion, GPU execution, remote build or performance campaign
occurred. Original-weight controls, strict-output/MTP numerical behavior and
resource/performance qualification on `.157` remain pending under coordination.
Audio/video/embedding executors, hosted tools, named Conversations and compaction
are outside the implemented serving surface; unknown fields fail explicitly.

## Shared core semantic events — 2026-10-03

`feature/core-semantic-events` imports MTP/vision checkpoint `01ff720` into a
persistent Git Flow worktree from `develop`. Text, confirmed-token progress,
validated complete tool calls and typed turn completion now use the shared
C17 [event contract](reference/EVENTS.md). HTTP, Responses and the direct core
benchmark consume it; model-output grammar and UTF-8 decoding belong to the
core. Request ABI 4 owns parallel-tool policy. No inference thread was added.

Native ASan/UBSan/LeakSanitizer tests pass **39/39**, including AR/two MTP
geometries, byte-split UTF-8, complete/invalid/truncated tool turns, forbidden
parallel calls, credit starvation with peer progress, retained loans, cancellation
before pending calls and terminal retirement during prefill. Native Chat and
Responses JSON/SSE fixtures verify calls, failure terminals and full-size burst
pieces. The protocol-independent build with MTP/vision OFF passes **16/16**;
it discovers/links no libuv, llhttp or json-c. Existing raw clients remain usable
but a job refuses mixed raw/semantic consumption.

The official pinned Gufo provider was fetched and rebuilt independently in this
worktree. HIP server and benchmark compile/link, and metadata-only `--build-info`
passes with GPU visibility masked. These are **NOT-INFERENCE** checks. The
[source-bound receipt](development/validation/core-events-2026-10-03.json)
preserves actual failures/exits and thermal evidence. No shutdown/deterioration,
model load/hash/conversion, GPU run, remote build or performance campaign occurred.

Semantic parsing runs in the core consumer API. Confirmed-token demand and device
owner scheduling are preserved; this change makes no measured speedup claim.
Original-weight tool behavior and GPU qualification remain open, as do incremental
argument events, constrained generation, scoring/logits and chat/eval clients.

## MTP and vision integration — 2026-10-03

`feature/mtp-vision-integration` combines the complete MTP checkpoint `7d85b2f`
and semantic vision checkpoint `806a790` in a persistent worktree created from
`develop`. The shared C17 core admits target, predictor and projector together;
HTTP and the direct benchmark use that same lifecycle and reactive dispatcher.
A joint checkpoint includes the unchanged DS4 tensor payload, MTP controller,
residual/hidden rows and the prepared vision scope. Prepared positions, scope and
controller are checked before numerical restore; the destination sampler is fresh.
RAM remains default-on and SSD opt-in. No new inference worker was added.

Native ASan/UBSan/LeakSanitizer tests pass **36/36**. Coverage includes combined
burst demand/cancellation, two fixture geometries, equal-token/different-image
isolation, RAM reuse, SSD process restart and Chat/Responses JSON/SSE cache reuse.
The option combinations MTP-OFF, vision-OFF and both-OFF pass **30/30**,
**29/29** and **26/26** tests. Five focused changed identity/cache tests also pass.
The combined synthetic core client exports native JSON/CSV/SVG/PNG.
The official pinned provider was fetched and rebuilt independently with the
combined source manifest; HIP server and benchmark compile and link. These are
host/fixture checks, **not original-weight inference or performance evidence**.
See [configuration](guides/USAGE.md#mtp-with-images) and the
[source-bound receipt](development/validation/mtp-vision-integration-2026-10-03.json).

Original-weight image/text MTP, numerical cache parity, sampled target behavior,
rejection/rollback, resource fit and GPU measurements remain open. No GPU run,
model hash/conversion/load, remote build, deployment or publication occurred.

## Earlier feature checkpoints

The entries below describe their dated branches before integration.

## Complete MTP RAM/SSD binding — 2026-10-03

The C17 codec and shared cache now connect to live predictor transfers, residual
and kept hidden rows, and the adaptive controller. Missing hidden catch-up rows
refuse in both the C codec and device admission. The independently rebuilt Gufo
variant materializes completed MTP pooled keys in scalar/batch paths. SSD identity
pins the actual admitted target/predictor readers and includes the draft policy;
RAM-only startup performs no weight hash. Default RAM retention is preserved.
Unsupported models refuse readiness unless caches are explicitly disabled.

CPU ASan/UBSan/LeakSanitizer checks pass **29/29**, including two synthetic model
families, prompt/verified-frontier clones, budgets, cancellation, SSD process
restart, predictor/draft identity changes and Chat/Responses JSON/SSE cache reuse.
The MTP-OFF lifecycle/cache checks pass **3/3**. HIP libraries and server/bench
compile/link; the synthetic core client also checks default RAM hits and native
CSV/SVG/PNG export. These are **NOT-INFERENCE** results. The source/evidence-bound
[cache receipt](development/validation/mtp-cache-2026-10-03.json) preserves the
initial stale HTTP assertion and every thermal interruption/refusal.

No original-weight model load, GPU execution, heavy model hash, conversion or
`.157` performance run occurred. The CPU build peak was 94.625 C under a 95 C
child-only guard; GPU functional preparation retains its separate 85 C guard.
Original-weight MTP/cache continuation and sampled correctness remain required.
Vision semantic cache identity and device binding are the next separate branch
integration task; the current vision checkpoint remains `3434504`.

## Shared auxiliary KV state and MTP codec — 2026-10-03

The C17 RAM/SSD store now retains typed auxiliary state with complete budget
accounting and SHA-256 admission, preserving original DS4 payload offsets and
version-1 AR files. Two unrelated fixture schemas exercise the same storage path.
The Qwen codec adds predictor K/V, index/pooled keys, residual/kept hidden
rows and adaptive-controller state. Device binding, complete predictor pooling
and stable predictor identity remain pending; live MTP KV reuse stays refused.

Local CPU ASan/UBSan/LeakSanitizer checks pass **28/28**; HIP provider linking
also passes. No model load, GPU run or performance campaign is claimed. Current
functional-GPU authorization and metadata-only USB findings are recorded in
[coordination](COORDINATION.md). Raw failures and actual exits remain under local
`evidence/`; see the [source-bound state receipt](development/validation/mtp-state-2026-10-03.json).


## MTP model-neutral development slice — 2026-10-03

Verified output bursts, per-row credits, explicit predictor admission and draft/acceptance metrics now run through the shared C17 core, HTTP and core benchmark client. The Qwen limit stays inside its provider; fixtures admit both 8- and 13-token bursts.

Native CPU ASan/UBSan/LeakSanitizer checks pass **27/27**, including both APIs,
JSON/SSE, exact output budgets and early EOS. Final focused feature/dispatcher
checks and the feature-OFF headless lifecycle also pass. The HIP adapter and
clients compile/link against the independently verified Gufo pin. No model
was loaded; .157 and GPU performance campaigns were not used. Direct synthetic
core-client runs also produce JSON/CSV/SVG/PNG successfully. These are
NOT-INFERENCE checks, not performance results.

The feature is compiled ON by default but requires explicit model admission.
Its complete extra state is not yet serializable: the development configuration
requires both KV caches explicitly off, with unsupported state advertised as
such. AR's RAM default is unchanged. Original-weight correctness, extended
state/identity and combined MTP+vision integration remain open. Benchmarks are
postponed while these separate feature branches advance. See
[usage and remaining gates](development/MTP.md) and the
[validation receipt](development/validation/mtp-2026-10-03.json).


## Vision semantic RAM/SSD cache binding — 2026-10-03

The shared C17 cache now keys images separately from tokens. RAM lookup,
deduplication, retention/protection and SSD filenames/index/restart use a typed
semantic scope; equal tokens with different images produce a pre-upload miss.
The Qwen binding validates prepared MRoPE positions and the actual loaded
model/projector files. DS4 tensor payload and old AR framing remain unchanged.
RAM keeps its normal default; SSD is opt-in. Clients resupply images after
restart; full-prompt scope conservatively limits earlier-prefix reuse.

Native ASan/UBSan/LeakSanitizer passes **30/30**. Tests cover two fixtures,
KVC/aligned process restart and both HTTP APIs in JSON/SSE. The independently
materialized provider and HIP server/bench compile/link. No model load, GPU
run, weight hash or performance result is claimed. Earlier compiler errors and
fixture assertions remain in local evidence with their actual exits. See
[usage and limits](development/VISION.md) and the
[source-bound receipt](development/validation/vision-cache-2026-10-03.json).


## Shared auxiliary KV state and vision positions — 2026-10-03

The C17 RAM/SSD store now retains typed auxiliary state with complete budget
accounting and SHA-256 admission, preserving original DS4 payload offsets and
version-1 AR files. Two unrelated fixture schemas exercise the same storage path.
The Qwen codec adds MRoPE delta/physical rows and compares them against prepared
input positions. Live vision KV reuse stays refused until image identity also
covers lookup, deduplication, device layout and restart ownership.

Local CPU ASan/UBSan/LeakSanitizer checks pass **28/28**; HIP provider linking
also passes. No model load, GPU run or performance campaign is claimed. Current
functional-GPU authorization and metadata-only USB findings are recorded in
[coordination](COORDINATION.md). Raw failures and actual exits remain under local
`evidence/`; see the [source-bound state receipt](development/validation/vision-state-2026-10-03.json).


## Vision model-neutral development slice — 2026-10-03

Owned PNG/JPEG inputs, model-specific physical token expansion and encoder admission now run through the shared C17 core, Chat/Responses and core benchmark client. Fixtures use distinct image limits and expansion geometry; no Qwen positions or tensor types enter the public C contract.

Native CPU ASan/UBSan/LeakSanitizer checks pass **27/27**, including both APIs,
JSON/SSE, exact output budgets and early EOS. Final focused feature/dispatcher
checks and the feature-OFF headless lifecycle also pass. The HIP adapter and
clients compile/link against the independently verified Gufo pin. No model
was loaded; .157 and GPU performance campaigns were not used. Direct synthetic
core-client runs also produce JSON/CSV/SVG/PNG successfully. These are
NOT-INFERENCE checks, not performance results.

The feature is compiled ON by default but requires explicit model admission.
Its complete extra state is not yet serializable: the development configuration
requires both KV caches explicitly off, with unsupported state advertised as
such. AR's RAM default is unchanged. Original-weight correctness, extended
state/identity and combined MTP+vision integration remain open. Benchmarks are
postponed while these separate feature branches advance. See
[usage and remaining gates](development/VISION.md) and the
[validation receipt](development/validation/vision-2026-10-03.json).


## Shared core semantic events checkpoint — 2026-10-03

Commit **`a399052`**, branch `feature/core-semantic-events`, imports the completed
MTP/vision integration `01ff720` into persistent `worktrees/core-semantic-events`.
HTTP, Responses and the direct benchmark consume shared C17 text/progress/tool/
turn events. Qwen output grammar and UTF-8 decoding belong to the core; request
ABI 4 preserves owned parallel-tool policy. Credits, cancellation and device
owner scheduling remain shared, with no added inference thread.

Native ASan/UBSan/LeakSanitizer checks pass **39/39**, including both native HTTP
tool projections and full-size MTP pieces; the protocol-independent MTP/vision
OFF build passes **16/16**. Official pinned provider and HIP server/bench rebuild
and link, with no original weights or GPU execution. Exact contract/receipt are
`docs/reference/EVENTS.md` and
`docs/development/validation/core-events-2026-10-03.json` on that source branch.
Original-weight tool behavior, GPU qualification, incremental argument streaming,
constrained output and scoring/chat/eval clients remain open. This control branch
records status only; no source integration, publication or deployment occurred.

## Combined MTP/vision checkpoint — 2026-10-03

Merge **`01ff720`**, branch `feature/mtp-vision-integration`, combines complete
MTP `7d85b2f` and vision `806a790`. The dedicated persistent worktree was created
from `develop`. Joint target/predictor/projector admission uses the shared C17
core, reactive dispatcher, HTTP and direct benchmark client. One complete KV
checkpoint preserves the unchanged DS4 base plus predictor/controller, prepared
MRoPE and semantic image scope; restore starts with a fresh destination sampler.
RAM keeps its default; SSD is explicit opt-in. Feature code is retained on that
integration branch; this branch updates documentation/control only.

Native ASan/UBSan/LeakSanitizer passes **36/36**, with **30/30** MTP-OFF,
**29/29** vision-OFF and **26/26** both-OFF suites. Five focused changed checks
pass. The combined synthetic client covers two users, default RAM hits and native
JSON/CSV/SVG/PNG exports. Official Gufo was independently fetched and rebuilt;
HIP server/bench compile and link. Changed documentation passes 261 local-link
checks. The source-bound receipt is
`docs/development/validation/mtp-vision-integration-2026-10-03.json` on the integration branch;
failed attempts and actual exits remain in local `evidence/integration-*`.
The recorded CPU peak is 90.375 C under the 95 C child-only guard.

No original-weight model load/hash/conversion, GPU execution, remote build or
performance measurement occurred. Original-weight mixed image/text MTP,
cache-on/off continuation, sampled target/rejection/rollback, memory/resource
fit and GPU cancellation/fault qualification remain open. Earlier entries below
describe their dated independent feature branches.

## MTP and vision branches — 2026-10-03

At the owner's request, new performance campaigns remain deferred. Development
continues in persistent `worktrees/mtp` (`feature/mtp`) and `worktrees/vision`
(`feature/vision`), both based on the shared-core/native-tools checkpoint
`a262902`. Feature code is not merged into this documentation/control branch.

The MTP checkpoint is now **`7d85b2f`**. Its complete C predictor/hidden/controller
codec connects to device transfers, scalar/batch pooled history and stable
identity from the actual admitted target/predictor readers. Preload/postload
witnesses reject changing files; only explicit SSD admission hashes weights.
RAM retains its default budget; unsupported per-model state refuses readiness
unless caches are explicitly disabled. Native CPU ASan/UBSan/LeakSanitizer tests
pass **29/29**, including two synthetic model families, cache clones, SSD process
restart, changed predictor/draft identity and Chat/Responses JSON/SSE reuse.
MTP-OFF checks pass 3/3; server/bench HIP linking and native core-client
CSV/SVG/PNG exports pass. The source-bound receipt is
`docs/development/validation/mtp-cache-2026-10-03.json` on `feature/mtp`.

Vision is now **`806a790`**. Semantic image identity covers the shared RAM/SSD
lookup, deduplication, retention/protection and process restart. The model-neutral
scope component stays outside the unchanged DS4 tensor payload; the Qwen adapter
validates prepared MRoPE positions and actual admitted target/projector file
witnesses. RAM retains its normal default and SSD remains opt-in. Full-prompt
scope conservatively prevents earlier-prefix reuse when future images change;
clients resupply matching images after restart. No pixels/embeddings are persisted.
Native CPU ASan/UBSan/LeakSanitizer passes **30/30**, including equal-token image
isolation, two fixture families, KVC/aligned process restart and Chat/Responses
JSON/SSE cache reuse. Vision-OFF checks pass 3/3, HIP server/bench linking passes,
and the native core-client smoke exports JSON/CSV/SVG/PNG. The receipt is
`docs/development/validation/vision-cache-2026-10-03.json` on `feature/vision`.
CPU-only guards remain at 95 C; the new provider build peaks at CPU92.125 C and
the final full suite at CPU71.25 C. Raw failed compiler/fixture exits are preserved.

No original-weight model load, GPU execution, heavy model hash or feature merge
occurred in this slice. USB metadata showed that usable inputs still require
the active compatibility work; the incomplete PLE-free artifact is not used.
CPU-only completion used one job with a 95 C guard (within the owner's 98 C
allowance), peaking at 94.625 C; all prior thermal refusals/interruption exits
remain preserved. Local functional-GPU preparation retains its separate 85 C
ceiling while fans are unconfigured. Original-weight MTP/cache/vision correctness,
combined operation and performance remain open. The
[implemented capabilities](BACKEND.md#implemented-capabilities-and-recorded-qualification-limits) records these gates.


## Native build, benchmark clients and reports — 2026-10-03

Python is no longer required for the normal build, provider verification,
benchmark clients, graph exports or default tests. CMake fetches and verifies
the independently pinned provider and builds its existing state variant.
The HTTP and KV disk benchmark clients, JSON/CSV reports and SVG/PNG renderer
now run in C17; libpng is a documented full-build dependency. Historical Python
oracles remain optional through `LIE_LEGACY_PYTHON_TESTS=ON` (default OFF).

The native tests cover KVC bytes and state mapping, malformed evidence,
request replay, Chat/Responses JSON/SSE, disk restart, C2 consumers and owned
I/O-barrier cancellation/peer witnesses. Report comparisons align physical
workloads even when reference files reorder them. Separate zero-based axes
preserve prefill/generation scale; absent metrics are not plotted as zero.

Local ASan/UBSan/LeakSanitizer checks pass **25/25** with Python discovery
disabled and **44/44** with historical oracles enabled; the final graph fix
passes **3/3** focused checks. Official source fetch, complete provider build
and final HIP link also pass without Python helpers. All are CPU checks or
compilation: no model execution, GPU performance claim or change to inference
scheduling. Initial HTTP failure-marker and relative KVC fixture-path failures
are retained with their exit codes and corrected. [Validation receipt](development/validation/native-tools-2026-10-03.json).

## KV option names and future weight storage — 2026-10-03

Server and shared-core/state benchmark CLIs now use `--kv-*` for inference
checkpoints: `--kv-cache-ram-mb`, `--kv-disk-dir`, `--kv-disk-space-mb` and
`--kv-disk-staging-mb`. Disk and boundary names follow the official DS4 server
CLI. Old names remain aliases in a shared C normalizer, preserving existing
qualified recipes. The HTTP benchmark uses `--server-kv-cache` for its remote
configuration declaration, distinct from `--kv-cache-policy ds4|legacy`.
Future weight persistence/streaming belongs to `--model-*`; it is not implemented
by these cache controls. RAM remains enabled and disk persistence opt-in.

Local CPU ASan/UBSan/LeakSanitizer checks pass **5/5**, including RAM reuse,
KV disk restart across new/old spellings, core/state clients and HTTP benchmark
declarations. Build exit 0, tests exit 0; observed peaks 76.625 C and 72.875 C.
The initial sandboxed test attempt exited 8 because private sockets and
LeakSanitizer were restricted; the failure is retained. Receipts are under
`evidence/kv-cli-names-{build,test,test-unsandboxed}-20261003/`. No GPU run or
performance claim. The separate Python dependency removal remains in progress.

## Complete prompt retention — 2026-10-02

The owner authorizes publication to `https://github.com/synapse-linux/synapse-lie`.
Configured `origin` and pushed only `feature/openai-reactive-api` at `89b1620`;
no other branch, merge, release or deployment was published.

The shared C17 core now captures the complete prompt before generation. Under
RAM/SSD pressure, generated captures preserve the longest prefix reusable by
that input; sufficient budgets still retain conversation continuations. The
guard follows original visibility-key flags separately from generated metadata,
and is local to a capture, not a permanent pin. SSD refusal precedes eviction
and counts as a skip. Numerical kernels, KVC representation, thread count and
reactive credit/cancellation remain unchanged. [Contract and GPU protocol](development/CACHE-PROMPT-RETENTION.md).

Full ASan/UBSan/LeakSanitizer suite **39/39**; headless utility/compression/
interchange-OFF suite **10/10**. Tiny native/KVC fixtures qualify one-record
pressure, unaligned complete prompts, oversized fallback, continuation, key
isolation, independent SSD process restart and RAM promotion. Existing held-I/O
peer/cancellation tests pass. Local receipts retain four failed focused attempts:
fixture chunk misuse and stale BPE expectations, fixture EOS count, the original
visibility-key guard omission, and an SSD quota below the retained-state staging
admission. Corrections pass without disabling sanitizers. No new original-weight
performance claim is made until the separately coordinated GPU comparison.

## DS4 runtime GPU qualification and cost — 2026-10-02

Frozen `a4008b9` completes 15/15 original-weight GPU arms on .157, all child/helper
exits 0. There are 24 exact full-logit/token replay/restore pairs and 12 exact pairs
across the legacy/KVC provider variants, including generated frontiers and SSD
restart at 131072 tokens with context 139264→262144. Core C1/C4 outputs and cache
accounting match. [Full report, values and plots](archive/KVC-GPU-RESULT.md).

At 128K, retained state grows 3.205→3.957 GiB (+23.46%); median RAM-hit TTFT grows
224.815→267.929 ms (+19.18%) and restore 42.195→52.149 ms (+23.59%). Those exceed
the predeclared 5% latency gate. PP/TG and complete-window throughput remain
approximately unchanged in these samples. The requested DS4 format stays ON by
default and its compile-time OFF control remains available. No overall performance
promotion, high-ratio codec or improvement attributable to reactive scheduling is
claimed. The existing default capture-policy retention regression is separate.

Fresh closure 19:18:19.131870 UTC verifies 30 owned identities, controller and
observer absent, KFD empty and four original leases free; 152 artifacts SHA-verify.
Q2 and Point received explicit release. Independent 1747-sample thermal evidence
records CPU 98.25 C / GPU 100 C peaks and their durations, without crash or disconnect.
No model/DS4 mutation, remote build, tuning, deployment or publication. Foreign
DS4-produced import/export and other real model families still need their own
bindings and independent qualification.

## DS4 runtime payload replacement — 2026-10-02

Default-ON `LIE_DS4_RUNTIME_CACHE` now selects exact DS4 Qwen AR payloads in RAM
and optional SSD, through state ABI 2 and the shared C17 core. The model binding
captures directly into wire offsets; the generic store writes KVC `.kv` files
with an opaque trailing LIE stable-identity/integrity extension. Foreign files
without an authenticated binding remain offline. Qwen geometry stays in its
model codec; an additional synthetic family exercises the generic lifecycle.

The independently materialized Gufo variant keeps complete raw index history
and pools completed keys before sparse selection, with full device allocation
included in session admission. Existing kernels are reused; changed scheduling
and memory cost require GPU qualification. Legacy runtime remains compile-time
selectable. SSD remains default-off; KVC bypasses additional Zstandard packing.
Reactive ownership stays one device worker and one optional bounded I/O worker.

ASan/UBSan/LeakSanitizer: full **37/37**, headless interchange/compression OFF
**8/8**, final report/supervisor contract **1/1**. Independent tiny wire fixtures
cover 1/3/4/2048/2049/131072 tokens, exact payload, restart, client trailers,
identity/integrity refusal and budget/cancellation boundaries. These are
NOT-INFERENCE. Both DS4 and legacy HIP compositions compile and link locally.
Retained failures: store-name compiler warning (exit2), old report ABI/event
expectations (35/36, exit8), and invoking the Release all-target build on assert-
based test fixtures (exit2); corrected focused builds/tests pass. Peak local
CPU was95.125 C during provider compilation and93.375 C during the full suite.
Source/binary-bound [CPU receipt](benchmarks/2026-10-02/kvc-runtime/cpu-receipt.json).

Next is the [paired GPU campaign](development/protocols/KVC-GPU-PROTOCOL.md) on .157 after Q2's verified
release. No GPU numerical/performance result is yet claimed for this variant.
DS4-produced import/export, cross-quantization reuse and other real model families
remain separate gates. [Runtime format and precise boundaries](reference/KVC.md).

## Multi-model cache requirement — 2026-10-02

The owner confirms that KV/prefix caching must also serve other model families.
Recorded an explicit [multi-model contract](reference/STATE.md#multi-model-requirement):
shared C17 RAM/SSD policy, resource and reactive lifecycle; model-specific
component geometry, complete frontier capture and exact KVC payload codecs.
The loaded-model binding must select and authenticate a codec before restore;
Qwen-specific history must not enter generic cache/storage policy. Second-family
RAM/SSD lifecycle and numerical qualification are acceptance gates, not existing
support. Different models do not share otherwise incompatible checkpoints.

Source review confirms separate generic state/store/envelope and Qwen model
modules. This checkpoint changes documentation only; no runtime, ABI, model or
GPU work, and no new test execution is needed.

## C17 Qwen KVC/native component mapping — 2026-10-02

Added shared `lie_qwen_kvc`: allocation-free projection of validated text AR
KVC records into native QF1 components, plus exact reverse serialization when
the caller supplies missing index/pool history. It preserves GPU GDN orientation,
PLE order and tensor bits, translates EOS/unset n-gram history and handles both
sides of the index-pooling threshold. Generic layout helpers were extracted
unchanged from device capture/restore, so this library links without a provider.

Independent Python wire and native byte oracles pass thirteen complete
wire→native→wire pairs, including 2047/2048/2049 and 131072 tokens with tiny
synthetic geometry. These are NOT-INFERENCE checks, not full-model memory or
performance measurements. The suite also checks cancellation, budgets, aliasing,
malformed state and refusal of incomplete auxiliary history. Initial headless
suite: 9/9; final full composition: 35/35; interchange-OFF: 7/7. All use ASan/UBSan
with LeakSanitizer enabled; all nine configuration/build/test commands exit 0.
Persistent receipts: `evidence/kvc-map-*`. Local sampled CPU peak 84.625 C
during the OFF build; full-suite peak 78.875 C. No GPU/model work or window request.

Projected layouts deliberately have domain zero and cannot be restored into a
live model. Provider capture of discarded history, model/tokenizer identity
binding and bilateral GPU qualification using a DS4-produced checkpoint remain
open. Runtime RAM/SSD formats, reactive scheduling and inference work are
unchanged. The mapper is built by default under optional `LIE_KVC_INTERCHANGE`;
SSD remains opt-in. [Contracts, source audit and next gates](reference/KVC.md).

## C17 KVC envelope and Qwen payload codecs — 2026-10-02

Added default-ON, independently optional `LIE_KVC_INTERCHANGE`: a shared C17
wire library and `synapse-lie-kvc inspect/copy`, also available without HTTP.
Owned RAM records and file I/O retain KVC v1/ABI2 bytes, bounded text/extensions
and interoperable text filenames. The typed Qwen codec validates and serializes
complete payload components, including full index history, MTP rows and position
metadata, without inventing missing data or changing numerical precision.

An independent Python wire oracle checks C decode/re-encode byte equality.
The suite covers truncation at every byte, size/geometry/token corruption,
4,000 deterministic mutations, cancellation, short I/O/EINTR/ENOSPC, source
mutation, budgets and exclusive output publication. Headless ON: 8/8; complete
HTTP/core composition: 34/34; headless interchange OFF: 7/7, all ASan/UBSan with
LeakSanitizer enabled. All build/configuration/test child exits are 0. Persistent
receipts: `evidence/kvc-*`; local CPU peak 74.875 C. No GPU or model work.

This is wire-format support, not a qualified live-state converter. Native RAM
and `LIEPFX1` SSD serving remain unchanged; there is no new inference thread or
prefill work. Gufo's discarded index history and differing state layout still
require a provider bridge, an independently produced DS4 checkpoint and a
coordinated numerical GPU test. Cross-quant reuse and frontend-specific history
serialization remain open. High-ratio compression beyond reviewed upstream
capability stays deferred. [API, tool, provenance and next gates](reference/KVC.md).

## High-ratio compression deferred to upstream capability — 2026-10-02

The owner explicitly permits skipping high-ratio compression for now when it
is absent from antirez's implementation. The reviewed DS4 Qwen path uses F16/F32
state without an additional high-ratio codec; developing a new one is removed
from the active parity scope. The requirement for DS4-compatible RAM/SSD state
and KVC files remains. KVC conversion, cross-quant reuse and frontend history
serialization retain their separate implementation/qualification gates.

Existing optional packing and the measured raw fallback remain available.
This is a documentation/scope checkpoint; no runtime changes or new GPU tests.

## DS4 policy GPU qualification and retention regression — 2026-10-02

Frozen `f11ab7f` completes 15 GPU child arms across R9/R10/R11 on `.157`:
six exact full-logit/token state pairs, five matched legacy/DS4 core comparisons,
and automatic SSD producer/restarted-reader output equality. Capture after
128 generated tokens and restoring a checkpoint from capacity 131072 into 262144
pass. The later `fffaabb` cache-disabled shortcut retains its separate CPU check.

At 128K/4 GiB, DS4 scheduling keeps only 28672 reusable tokens and recomputes 102400;
warm TTFT is 79.195 s versus legacy 0.227 s. At 8 GiB it keeps 122880 tokens, with TTFT
6.738 s versus matched legacy 0.231 s, retaining 7.524 GB. No high compression or
reactive speedup is claimed. Default-ON features remain independently optional;
runtime `--cache-policy legacy` is available. [Tables, graphs and limits](archive/CACHE-DS4-GPU.md).

R9 retains FAILED controller status for the mistaken 122880-token expectation
under 4 GiB pressure; all nine device children exit 0 and offline outputs match.
R10 retains its mistaken 8231-token expectation for a legacy aligned 8192-token
checkpoint, child exit 0. R11 runs only missing arms and completes successfully.
R8's original adapter refusal and every actual exit remain in the archive.

Final R11 closure 14:56:30.025088 UTC confirms ten owned identities absent,
empty KFD and four unchanged/free leases. Controller is absent; observer exits 0
at 14:56:45.219419 UTC; all 58 collected files verify. Root returns the window
to Q2 and notifies Point, with no GPU job or waiter remaining. Whole-process
inference observations are 36 threads for RAM and 37 with SSD, including provider
threads. `.157` supervisor peaks CPU 98.25/GPU 100 C; no observed crash/reboot.
Independent sampled thermal durations are preserved separately. DS4 binary KVC
conversion, cross-quant reuse and DS4-specific frontend history serializers
remain unimplemented; this is shared policy parity, not full format parity.

## DS4 policy GPU refusal and repair — 2026-10-02

R8 passes native-v3 SSD producer and context131072→262144 reader, with three
exact full-logit/token pairs, then the 8K legacy core control. The first DS4
core arm fails at end-of-generation capture: the adapter still rejected
`sampling_started` sources. Its exit 1 and empty surfaced job error are retained.
The repair allows completed capture after decode while restore still requires
an empty unstarted destination, and publishes capture failure before waking a
flow consumer. A zero-frontier shutdown edge is also corrected. The state bench
adds `--capture-decode` to qualify exact live generated frontiers independently.

R8 closes at 14:06:00.539460 UTC with eight owned identities absent, empty KFD,
four unchanged/free leases. Observer retires at 14:06:16.094468, exit 0; all 49 collected
files verify. Root retains the coordinated window for a freshly admitted R9
following local CPU qualification. The incomplete R8 is not a policy pass.

## Shared DS4 cache policy — 2026-10-02

Implemented persistent six-hour utility, bounded dynamic indices, startup quota
eviction, text-prefix/suffix retokenization, owned opaque extensions and
progressive cold/continued/retirement/shutdown captures in the shared C17 core.
One busy SSD operation parks the affected row; peers remain schedulable.
The server and core bench expose matching options and accounting. Request ABI
is now 2. The adapter admits smaller saved contexts after shape validation.

Complete CPU sanitizer suite: 33/33, including failed-write preservation and
shutdown captures; optional-feature OFF checks also pass. Peak CPU in the full
run was 75.25 C on .155, no GPU work in those tests. Retained failed attempts
and successful receipts live in `evidence/ds4-policy-*`. GPU qualification is
prepared after Q2 release at 13:37:03.673156 UTC, with fresh per-arm leases.
**DS4 KVC import/export and cross-quant reuse remain pending.** Native v3 files
persist policy metadata but are not DS4-compatible files.
[Implementation, controls and remaining gates](reference/CACHE-DS4-POLICY.md).

## DS4 format constraint for RAM and SSD — 2026-10-02

The owner requires DS4's compression representation in both memory and SSD,
with higher savings and restore latency close to raw state. The earlier idea
of a separate lossy Q4/Q8 format is therefore not pursued as an equivalent.
Read-only upstream tracing confirms RAM snapshots share the Qwen persistence
serializer; the inspected path retains F16 KV/F32 recurrent tensors without an
extra high-ratio stream. The exact alternative DS4 function/version remains
unidentified. [Source trace and constraint](reference/STATE.md#requested-ds4-representation-parity--clarification-2026-10-02).
No runtime code or numerical precision changes, model reads, new GPU jobs or
DS4 mutations in this clarification. Q2 still owns its separately admitted work.


## Compression cost measured; strict admission qualified — 2026-10-02

R6 passes all six GPU arms, including restarted compressed SSD state at 128K
with three exact full-logit/token pairs. The codec saves 15.35% at 8K and 15.71%
at 128K, but 128K warm restore rises 42.46 to 1228.78 ms and output/wall falls 24.38
to 19.87 tok/s. The owner rejects that tradeoff; this is retained negative evidence.

R7 source `71a4599` passes 4/4 matched ON/OFF arms. Both tested Qwen states fail
the stricter benefit gate and remain raw. At 128K, warm restore 42.41 ms and
output/wall 24.36 tok/s match the OFF control closely; no high compression is
claimed. One cold capture 129.15 versus 118.00 ms remains visible. All 16 jobs
reach 128 identical tokens across matched builds. [Full tables and graphs](archive/CACHE-COMPRESSION-GPU.md).

R6 CPU/GPU peaks 97.875/99 C; R7 peaks 98/100 C, with the 100 C GPU reading confined
to one sampled point bracketed within 2.018 s. No observed crash/reboot/device
failure. R7 closure 12:37:26.556477 UTC confirms eight owned identities absent,
KFD empty, four unchanged/free leases; controller and observer retire, all 50
collected files verify. Root releases the coordinated window to Q2 and informs
Point. Sources, evidence, CSV and graph artifacts remain persistent and local.


## Reject low-benefit checkpoint compression — 2026-10-02

The owner rejects the measured 15–16% checkpoint saving as insufficient for its
capture/restore cost. New default admission requires at least 50% saving of the
complete retained allocation, including its descriptor. A deterministic probe
of at most 48 KiB rejects likely low-benefit data before candidate allocation;
the full result still has to meet the strict size gate. The probe may skip useful
packing but never changes the state or permits lossy conversion. Existing v1/v2
readers remain compatible. Both cache build options remain ON; SSD remains opt-in.

Thirteen focused ON suites and six OFF suites pass ASan/UBSan; local Release
variants link against the unchanged numerical engine. Tests include modest
savings rejected and misleadingly compressible samples that fail final admission.
[CPU source-bound receipt](benchmarks/2026-10-02/cache-benefit-cpu/receipt.json).
The new GPU comparison is pending a fresh per-arm admission after R6 closes.

The upstream Qwen payload audit corrects the earlier architectural generalization:
DS4 supports Qwen, but its reviewed Qwen path writes live F16 KV and F32 recurrent
state without a generic high-compression stream. LIE's independent host codec is
not the same algorithm. High-ratio compression of real Qwen state and low-bit
active KV are not achieved by raising the admission threshold. See the precise
[model/policy boundary](reference/STATE.md#retention-policy-and-compression-boundary).


## Numeric-byte codec follow-up after R5 — 2026-10-02

R5 closes 9/9 original-weight arms at 11:57:08 UTC: six ON/OFF core comparisons,
three exact 8K state pairs, and HTTP SSD producer/restarted reader with 30
samples, three C2 cohorts, natural read cancellation and slow-client isolation.
All states remain raw: LZ4 does not provide an admitted 12.5% payload saving.
At 128K, capture increases 119.638 to 205.906 ms without memory savings; warm
aggregate throughput stays near 24.04 tok/s. [Full R5 result](archive/CACHE-FEATURES-GPU.md).

The follow-up groups numeric byte positions before Zstandard level-1 compression,
using fixed static contexts inside the workspace budget. It preserves every bit,
keeps legacy LZ4 decoding, names the selected codec in metrics/reports and remains
behind default-ON `LIE_CHECKPOINT_COMPRESSION`. Thirteen focused ON suites, six
OFF headless suites and the final report check pass ASan/UBSan; Release variants
link locally. [CPU receipt](benchmarks/2026-10-02/cache-features-zstd-cpu/receipt.json).
Original-model compression benefit is pending a distinct R6 admission. This is
checkpoint storage, not an active KV precision/kernel change. R6 declares 8 GiB
workspace for the 128K packing comparison and lower context capacity 133120 to
bound active-session allocation; matched ON/OFF settings and exact SSD restart
will be checked separately from R5's default-budget result.


## Default-on utility and lossless checkpoint compression — 2026-10-02

Implemented independent CMake switches `LIE_CACHE_UTILITY` and
`LIE_CHECKPOINT_COMPRESSION`, both ON by default. Shared C17 RAM/SSD utility
retention ages reuse and scores saved tokens per stored byte, distinguishes
anchors/continuations and deterministically breaks ties. OFF selects LRU.
The C-owned checkpoint codec preserves every byte with bounded 1 MiB LZ4/raw
blocks, a 12.5% minimum saving, raw fallback and explicit working-memory
admission. Tokens remain directly readable. Raw v1 persists; compressed SSD
files use separately validated v2 framing. SSD alone remains runtime opt-in.

Metrics and benchmark JSON/CSV distinguish expanded/retained memory and build
features. An explicit `--compare-cache-build` enables matched ON/OFF reports;
ordinary comparisons reject those differences. State qualification applies the
same codec before full-logit/token checks. No kernel, active KV format, thread
count or HTTP-owned engine policy was introduced. Host packing/expansion can
add owner latency; active Qwen KV remains F16 and DS4's learned architectural
compression is not claimed.

Thirteen focused ASan/UBSan CPU suites pass with features ON; all six headless
suites pass with both OFF and without LZ4. The first reporting attempt selected
Python without matplotlib and failed two suites; that evidence is preserved.
Using the already installed system interpreter fixes both. Release ON/OFF
executables link the unchanged pinned numerical engine locally; no local GPU
inference. The next `.157` campaign follows Point's verified 11:11:58 UTC
handover, fresh root checks and independent four-lease admission per arm.
GPU performance of these new defaults is not yet claimed at this checkpoint.


## SSD HTTP consumer suite and explicit cache boundary — 2026-10-02

Added `synapse-lie-bench --suite http-ssd`: producer/restarted-reader output
comparison, Chat/Responses JSON/SSE, repeated C2 cohorts, cache-aware PP/TG,
first-text latency and text-event gap distributions, CSV/JSON and SVG/PNG.
Natural disk-wait cancellation and slow-client checks require observed states;
missed windows are INCONCLUSIVE. A test-only held pread proves peer progress
and cancellation deterministically through the real C core and HTTP stack.
The production core/model/ABI are unchanged.

The existing four-lease supervisor now owns the HTTP server and retires its
checker, binds corpus and restarted producer/store/summary identities, and
retains resource/thermal admission. Four focused ASan/UBSan CTest suites pass
(including 16 core-bench, six HTTP-client and two thermal-guard checks), followed
by a passing expanded supervisor/client fixture. R3 tests peak at CPU80.25/GPU57 C;
R4 at CPU71.75/GPU55 C. Commands exit 0. [Protocol and receipt](development/protocols/SSD-HTTP-PROTOCOL.md).
The final R5 source repeats the four focused suites with leak detection and
halt-on-error sanitizer settings: 4/4 pass, CPU75.625/GPU54 C, exit 0.
No original-model HTTP SSD result is claimed; `.157` is coordinated for the
owner's direct model copy to `.161` following Q2, with no core interleaving.

The owner clarified `antirez/ds4` as the cache reference. LIE's current LRU
retention and F16 KV checkpoints do not implement DS4's disk utility priorities
or a generic high-compression active KV codec. These are explicitly separate
remaining core/model/provider work in [STATE.md](reference/STATE.md#retention-policy-and-compression-boundary).

## Completed SSD GPU continuation and thermal timeline — 2026-10-02

R4 completes 10/10 arms, closing 128K exact SSD restart and core C1 off/RAM/SSD
at 8K/128K. All 24 core jobs (four warmups) emit 128 identical tokens across
policies; three state pairs each match every logit frontier and 16 output tokens.
R2's exact 8K and 4K-to-8K extension passes remain separate from its failed
128K reader. R1/R2/R3 failures and actual exits are retained without rewriting.

At 128K, median core TTFT is 98.583 s off, 0.226 s RAM, 2.186 s restarted SSD;
fresh PP is 1332.098 tok/s and native C1 TG about 25 tok/s. Full hits execute no
PP; startup hashing and write durability have separate measurements. The bench
graphs/CSV expose complete samples and min/max, not just headline rates.

The 1 Hz observer retains 1743 samples: CPU peak 98.125 C, GPU peak 100 C in three
isolated samples. GPU episodes at/above 98 C are bracketed within 3.036 s, while
95 C plateaus last longer. No crash/reboot/device error was observed. Matched
128K fresh PP falls about 2.08% across three samples; there is no controlled
thermal A/B to attribute that variation solely to temperature. No hardware
settings changed. The core adds one optional I/O worker; C1 does not establish
reactive concurrency speedup. [Full result and reproducible evidence](archive/SSD-GPU-COMPLETION.md).

Closure at 09:39:08.072 UTC confirms twenty owned helper/child identities absent,
KFD empty and four unchanged/free leases. Controller and observer retired;
all 106 collected files SHA-verify. The window was returned to Q2 and Point was
notified after collection. HTTP/concurrent SSD GPU tests, fault injection,
256K checkpoint fit, 1M, MTP and vision remain separate roadmap items.

## Owner requested transient-temperature observation — 2026-10-02

R2 closes with five successful SSD state arms and a software thermal stop at
GPU99 C on the 128K reader. R3 stops its first 8K core arm at GPU98 C; neither
is a hardware crash, and its chunk512 alternative never launches. The owner
clarified the dynamic-fan behavior and explicitly requested recording transient
peaks and any performance deterioration/shutdown. An opt-in supervisor policy
now observes CPU/GPU temperatures without the earlier software ceiling, retains
reported hardware bounds and SSD guards, and leaves hardware settings untouched.
Both focused CTest suites pass (15 core-bench and 2 thermal checks), all exits 0,
with ASan/UBSan fixture binaries. [Receipt](benchmarks/2026-10-02/ssd-qualification/thermal-observation.json).
The resumed R4 protocol uses the original chunk2048 and a 1 Hz observer that
persists received samples on the editing host. No R4 result is claimed yet.

## Documentation navigation and benchmark scope — 2026-10-02

Added a documentation index and benchmark navigation by model, platform and
weight format. Current UD Strix Halo campaigns link their original reports and
artifacts; other platform/format work is explicitly not integrated evidence.
Corrected stale current-contract statements about RAM/SSD, shared-core ownership,
actual-model tools, Crypto dependencies and local non-performance checks. Dated
result files and hash-bound assets retain their original scope and contents.
The Gufo-style multiuser result remains a simplified direct-executor measurement;
it does not reproduce the published HTTP corpus and per-request-rate aggregation.

## User-authorized Strix Halo temperature revision — 2026-10-02

The 85 C R1 ceiling was an assistant-selected precaution. Following the user's
98 C clarification and AMD's 100 C CPU Tjmax specification, helpers now support
an explicit 98 C CPU/GPU ceiling on the verified 395 host. Lower hardware limits
remain enforced, NVMe stays at 85 C or lower and defaults remain 85 C elsewhere.
No numerical/core source or hardware policy changes. Both focused ASan/UBSan
CTest suites pass, including 14 bench checks and two guard tests, at CPU91.875 /
GPU65 C. The preceding sandbox attempt retains its LeakSanitizer/loopback
restrictions and exit 8. [Thermal revision receipt](benchmarks/2026-10-02/ssd-qualification/thermal-revision.json).

The remaining 14 SSD arms are prepared for a separate continuation; Q2 owns
`.157`, so no new GPU run or heavyweight hash starts before its release.

## First original-weight SSD restart — 2026-10-02

`ssd-gpu-r1` records two successful arms: 512-token durable write and a separate
restart reader with three exact fresh/restored logit/token pairs. Early EOS
limits each pair to two decode calls and one emitted token. File read takes
61.517 ms, median owner upload 4.388 ms; median fresh PP 627.892 ms. Startup model
load and 52.770–60.059 s full-content hashing remain separate, not request latency.

The next 8K producer stops during PP at GPU86/CPU84 C under the initial 85 C
policy, child/supervisor exits 1/1, without forced kill. The campaign remains
FAILED/INCOMPLETE; 13 arms never launched, so there is no long-prefix SSD or core
performance result. All 39 collected files verify. Closure 07:39:00.622 UTC:
six owned identities/controller retired, KFD empty, four unchanged/free leases.
The window was returned to Q2. [Complete timings, failure and scope](archive/SSD-GPU-RESULT.md).

## SSD restart qualification harness — 2026-10-02

`synapse-lie-bench --suite state` now has explicit `--state-ssd-mode write|read`
with independent directory/quota/staging options. Write requires a new empty
store and a durable commit; a separate read process requires the exact frontier
and compares all logits/tokens with fresh recomputation in three pairs. Missing,
shorter and corrupted checkpoints cannot pass through a fallback. The shared
store implementation is unchanged. Reporting separates hashing/write/read/upload.

The leased benchmark supervisor binds new stores or sealed preceding producers,
checks explicit full-content hashing and RAM/staging/disk admission, and records
thermal telemetry with an 85 C or lower sensor ceiling. Q2's persistent release
at 07:13:11.718 UTC was verified read-only: no KFD clients, CPU48.125/GPU46 C;
the next GPU run still needs fresh leases. The [predeclared protocol](development/protocols/SSD-GPU-PROTOCOL.md)
covers exact restart/extension through 128K followed by core off/RAM/SSD timings.

Local [CPU receipts](benchmarks/2026-10-02/ssd-qualification/cpu-receipt.json):
14/14 focused checks, full ASan/UBSan 30/30 (CPU77.75/GPU58 C), HIP server/bench
compile/link exit 0 (CPU73/GPU58 C). All commands exit 0. No original-model SSD
result is claimed by this preparation checkpoint.

## Strix Point fork — 2026-10-02

The ROCm 10 Distrobox `multi` comparison on `.161` now passes LIE reactive,
direct Gufo and LIE serial at C1/2/4/6/8: 60/60 full-output samples, with
child/supervisor exit 0 in each arm. At C8, aggregate decode medians are
32.837, 32.872 and 10.425 token/s, respectively; LIE reactive is 3.15× its
serial control. All C2–C8 LIE measurements show 128 GPU batch calls and zero
single-row decode calls. Same-stack inputs, outputs and frontiers match all
three arms; ROCm 10 and ROCm 7.2 inputs match, but their outputs and frontiers
differ. The [full multi-user report](benchmarks/2026-10-02/strix-point/rocm10-distrobox-multi/README.md)
has prefill/decode values and graphs. All 63 remote files were verified by
SHA-256; router active, no LIE Distrobox, lease free. This is direct engine
concurrency, not served HTTP clients.

The Docker-managed Distrobox ROCm 10 `single` benchmark on `.161` now passes
all eight occupied-prefix depths 0–128K with 16/16 full 128-token outputs.
At 128K, LIE measures 357.117 prefill and 9.227 decode tokens/s for a 2,048
new-token tail. CPU/GPU peaks were 91.125/90 C; supervisor and child exited 0,
model files stayed unchanged, and final postflight found `llama-router.service`
active and the private lease free. A failed Distrobox network-entry attempt is
retained separately. The [raw report and graphs](benchmarks/2026-10-02/strix-point/rocm10-distrobox-single/README.md)
include all eight points and 27 remote-file hashes. Physical inputs match the
earlier ROCm 7.2 run, but output IDs and numerical frontiers differ at every
depth; the kernel and container mode also changed. `fresh-128k` and
`fresh-256k` remain pending for ROCm 10; the later `multi` comparison above
has now completed.

The operator-requested `.161` Pop!_OS kernel update installed
`7.1.5-76070105-generic` and kept `6.16.3-76061603-generic` in GRUB. With
the same pinned ROCm 10 images and binaries, AlmaLinux native and Python HIP
diagnostics and the Fedora 43 LIE HIP/rocBLAS probe now pass. A bounded original
UD model run also passes. Matched ROCm 10 LIE and direct Gufo tests at 0/4K
return identical 128-token outputs and prefill/decode frontier hashes; these
frontiers differ from the earlier ROCm 7.2 results, and output IDs diverge at
both depths. Those bounded tests qualified the runtime gate and same-stack
parity, not cross-stack numerical equivalence or full performance. The
[updated report](STRIX-POINT-ROCM10.md) records the six clean passes, one
preserved supervisor race failure, 80 verified files and restored .161 state.

The official AlmaLinux 10.2 minimal image plus AMD's signed ROCm 10.0.0-4
`gfx1150` RPMs built on `.161` with exit 0. Its in-image `hipcc` compiled a
native HIP probe, which fails on the same 48-byte memset and host/device copy
operations as a separate Python diagnostic in the same image and the Fedora
variants. Both failed campaigns retained all HIP codes, restored the named
service, released their fresh leases and passed remote/local source-result hash
checks. The [ROCm 10 report](STRIX-POINT-ROCM10.md) has image ID, binary hash,
thermal and closure evidence from the original 6.16.3-kernel tests.

The ROCm 10 follow-up found the `.157` Strix Halo image originates from Kyuz0's
Docker Hub repository: its local digest is recorded, with Fedora Minimal 44 and
AMD's signed RHEL 10 `gfx1151` RPMs. A separate LIE Fedora Minimal 44 image
using AMD `gfx1150` RPMs built on `.161` with exit 0. Primitive HIP memset and
copies fail in that image under three container profiles, and also fail with the
Fedora 43 ROCm 10 tarball; a byte-identical ROCm 7.2 control passes on the same
host. All one-shot runs release their lease and restore the named service.
The [ROCm 10 report](STRIX-POINT-ROCM10.md) records exact image IDs, HIP codes,
temperatures and evidence from those original 6.16.3-kernel tests. The Fedora 43 `gfx1150` LIE probe
was compiled and linked with ROCm 10 before execution; Fedora 44 has only a
runtime diagnostic so far. Upstream gfx1150 issues #6191 and amdgpu #213 cover
similar first-use failures, but neither matches our ROCm 10 errors and kernel.

The fresh operator-approved 100 C `single` campaigns on .161 now pass **8/8
occupied depths each** for LIE reactive C1 and direct Gufo C1, PP2048/TG128,
one warmup and one measured sample per depth. All 16 samples in each arm
complete 128 output tokens; physical inputs, outputs and PP/TG frontiers match
at every depth. At 128K, LIE measures 389.786 PP / 9.862 TG token/s and Gufo
388.395 PP / 9.869 TG token/s. Sampled CPU/GPU maxima are 91.5/90 C for LIE
and 92/92 C for Gufo, below the authorized limit. Both child and supervisor
exit0 with unchanged model files, restored service, released lease and fresh
collection proving owned processes absent. The [complete direct report](STRIX-POINT-BENCHMARK-RESULT.md)
and [portable raw/graph bundle](benchmarks/2026-10-02/strix-point/full-single/README.md)
retain all values and receipts. These are direct C1 occupied-prefix tests;
fresh full-prompt and multi-user suites use separate methods. The earlier
85 C failure is preserved unchanged.

The subsequent `.161` C1/2/4/6/8 `multi` suites each passed for LIE reactive,
direct Gufo and LIE serial control with one warmup and three measured samples
per point. All 60 samples returned the complete 128-token output per user;
physical prompts, generated outputs and PP/TG frontier hashes match among all
three arms. At C8, aggregate decode medians are 32.184/32.146/10.316 token/s.
Every measured reactive C2–C8 sample records zero scalar decode calls and 128
native batch calls, with 128 × users rows. The direct reactive path therefore
gains 3.12× over serial at C8 and closely matches direct Gufo; C1 and PP
speedups are not established. All arms retire their child and supervisor,
preserve model stats and restore the service. Exact raw data, counters,
telemetry, CSV/JSON and reproducible plots are in the
[three-arm bundle](benchmarks/2026-10-02/strix-point/multi/README.md).

The later `.161` paired `fresh` campaigns also pass for 1500, 8000, 8192,
32768 and 131072 **entirely new physical prompt tokens** at capacity 262144,
with no warmup and two measured repetitions per point. All 20 samples finish
the 128-token output budget; LIE and Gufo physical IDs, output IDs and PP/TG
frontier hashes match at all five points. At 128K, fresh PP medians are
413.264/412.584 token/s and TG medians 9.894/9.875 token/s; this is a
different metric from a 2048-token tail after a live 128K prefix. Both runs
retire cleanly with sampled CPU/GPU peaks below 92 C. Raw receipts, exact
min/max and reproducible graphs are in the
[fresh-128K bundle](benchmarks/2026-10-02/strix-point/fresh-128k/README.md).

The further `.161` `fresh-256k` direct pair passes **258794 actual physical
prompt tokens** at capacity262144, two measured repetitions per arm and 128
generated tokens in all four samples. LIE/Gufo PP medians are 384.647/384.154
token/s and TG medians 9.4485/9.4192 token/s; full inputs, outputs and PP/TG
frontiers match exactly. Each original-weight campaign exits0 without OOM,
preserves model stats, restores `llama-router.service` and frees the .161
lease. Sampled CPU/GPU peaks stay under 92/92 C. The
[fresh-256K bundle](benchmarks/2026-10-02/strix-point/fresh-256k/README.md)
retains raw receipts, observed min/max, temperature/GTT plots and process
thread snapshots. This qualifies direct inference with a near-256K prompt;
HTTP, MTP, vision and 1M remain different gates.

The operator now authorizes a fresh 100 C ceiling for the complete .161 run.
The campaign supervisor requires that explicit override in the manifest and
still applies lower published sensor limits, including NVMe max 89.85 C.
AMD publishes 100 C Tjmax for the target HX 370 CPU; the previous run stopped
on CPU Tctl at the conservative 85 C setting. Focused CPU campaign controls
pass 11/11, including refusal of an unquoted or above-100 C override. The
two full GPU campaigns subsequently obtained fresh admission and evidence.

`synapse-lie-bench` now has supervised fixed .161 profiles for the same direct
`single`, `fresh`, `multi`, `memory` and `loading` workload families used on
.157; a separate direct Gufo reference arm is supported. The first full
eight-depth `single` run exited1 at CPU85 C during the 8K warmup. Completed
0/4K samples and 114 telemetry records are retained as failed-campaign
diagnostics, not promoted to a passing sweep. Its owned child/supervisor and
lease retired; the named service was restored, model stats unchanged.
Subsequent short, cooled **matched** LIE/Gufo runs at depths0/4096 each exit0
and agree exactly on physical prompts, generated output IDs and complete
prefill/decode frontier hashes. PP and TG values, resource peaks and graphics
are in [the direct-benchmark result](STRIX-POINT-BENCHMARK-RESULT.md).
Both LIE and direct Gufo `--suite loading` arms at capacity262144 exit0 with
13.750589557/13.695302901 s under uncontrolled OS file-cache conditions,
without a 256K prompt prefill. No
additional long-context or concurrency claim was made from that thermal stop;
later, separately admitted passing campaigns are reported above.

The [full Strix Point report](STRIX-POINT-RESULT.md) now consolidates the completed
build/runtime/tuning/copy qualification and original-weight C1 smoke. All four
samples, exact nanoseconds, RAM counters, decode versus complete-wall throughput,
27 resource observations and individual temperature sensors are exported as
portable CSV/JSON with SVG/PNG plots. An offline reproducer validates the
previously committed receipt hashes, complete benchmark accounting, repeated
output IDs, successful exits and retirement before deriving metrics. Mean decode
is 10.555678 token/s; mean output/complete-wall is 10.495151 token/s. Fresh PP is
only the first 9-token warmup; three measured samples reuse all nine tokens.
The report keeps missing long-context, concurrency, numerical-reference and HTTP
qualification explicit. Report generation is local CPU work only; no new model
run, remote access or runtime implementation change is implied.

The latest operator instruction replaces WAN download with a **copy** of the
existing official .157 UD shards, keeping the source intact. WAN R3 retired at
10:27:42 UTC; its verified first shard and 31.584 GB second-shard partial are
retained. After Q2's release and core's handover, the direct .157-to-.161 copy
started at 10:36:05 under both hosts' admitted leases. The source controller
streams to the destination directly, using a temporary destination-constrained
SSH agent; model bytes do not pass through the editing host, and no remote SSH
account configuration changes. **Copy complete:** all 111334654784 bytes and
four official SHA-256 digests are verified, with all source file identities
unchanged. R1 delivered the data but exposed an EOF/ACK deadlock; its failed
control exit is retained. The corrected helper has a real-pipe regression test;
R2 reverified existing destination files without recopying payload and passed
at 11:11:58 UTC. Processes and temporary agents are retired, leases free; core
and Q2 received the .157 handover. No WAN fallback is scheduled.

**First original-weight GPU smoke passes** on .161 at 11:14:40 UTC: shared
reactive core, context capacity4096, actual prompt9 tokens, AR32 output tokens,
one warmup and three measured repetitions. Load-to-ready13.440 s, first fresh
prefill377.705 ms, measured warm decode mean10.556 token/s, warm TTFT112.853 ms.
All four output ID sequences match. The warm samples restore all9 prompt tokens
from RAM cache and do no prefill; do not interpret them as long-context PP.
CPU/GPU/NVMe peaks74.25/58.00/63.85 C, below85 C; process threads observed
1/28/44 include runtime threads, not configured inference-worker counts.
Child/supervisor exit0, model stats unchanged, owned container removed, llama
restored and private lease free. Independent numerical parity, long contexts,
HTTP and comparative reactive benefit remain separate gates.

Operator-authorized TTM tuning **passes** on .161: after reboot, actual HIP
reports 103079215104 bytes (96 GiB), up from 61.72 GiB. HIP allocation/copies
and rocBLAS SGEMM pass, child/supervisor exit 0, owned container retired and
llama restored. Initramfs backup and scoped rollback are retained. Post-boot
COSMIC reports no display output; greeter and gpu-manager reached their start
limits, while compute is operational. The initial KFD-retirement refusal is
retained and its bounded wait is fixture-tested.
The read-only .157 LAN attempt held all four established leases but was
deliberately stopped after the Wi-Fi relay proved slow; its partial data and
failure exits are retained. The temporary WAN R3 phase is superseded by the
completed direct copy above. The transfer's seven tiny CPU integrity/pipe
fixtures pass; focused CTest 4/4 includes
the existing core contract under ASan/UBSan. Core bench now
preserves model-load errors; focused ASan/UBSan tests pass and the new R3
candidate passes no-device startup. See [the evolving target report](STRIX-POINT.md).

Follow-up: added a C17 HIP/rocBLAS diagnostic with explicit actual-device
execution, separate from automatic tests. Its twenty synthetic error/lifetime
cases pass ASan/UBSan locally and on .161; focused local CTest passes 2/2.
The HIP-linked diagnostic loads with `--help` on .161, without device access.
The first local LeakSanitizer sandbox failure is retained. Four official shard
identities are independently verified via small upstream metadata and recorded
in `config/models-161.plan.json`; no payload download/hash has run. The router
is still active at the 08:36:57 UTC check; explicit temporary-stop/restore
handover remains pending. No GPU SGEMM, model inference or fit claim follows.

`feature/strix-point-ud` starts from the qualified shared-core checkpoint
`02a9464`. Explicit gfx1150 selection, archive/cache target binding and runtime
architecture/wave validation are implemented without numerical source changes.
The C17 core and reactive scheduling remain shared. On `pop@192.168.5.161`,
host target/admission fixtures pass ASan/UBSan and four Python receipt checks;
headless core CTest passes 6/6 under ASan/UBSan, CPU peak47.625 C. The initial
container sensor failure and local thermal preflight refusals are retained.
The complete local ASan/UBSan suite passes 34/34. All 38 gfx1150 numerical build
steps and server/bench/reference links pass; ten device ELF headers confirm
gfx1150. No-model startup on .161 works with the existing runtime and isolated
DSOs, without installing the missing target SDK. Loader failures are retained.

At initial checkpoint `123ea23`, GPU qualification had not run: the foreign
`llama-router.service` held KFD, and the requested Flash Next UD shards were not found in known model directories,
and no model was substituted. The target's native SDK is incomplete, but the
prepared cross-host/container path passes its no-model checks. No foreign process stop,
package install, weight download, tuning or
publication occurred. [Port boundary and staged device gates](STRIX-POINT.md).

## Optional SSD prefix persistence — 2026-10-02

Implemented the version 1 component codec, conservative full-file identity,
private quota-limited store, immutable reference pins, bounded staging and one
asynchronous I/O worker in C17. The shared core integrates disk waits through its
existing event loop while runnable inference peers retain their flow credits.
RAM remains default-on; SSD is opt-in with explicit directory, quota and staging
limits. Server and direct core bench expose the same facility and separate disk /
owner transfer timings. See [SSD-PREFIX.md](reference/SSD-PREFIX.md).

Local non-performance tests are now explicitly user-authorized. Headless R5
passes 5/5 and full Debug R9 passes 29/29, including actual synthetic-process
restart, HTTP/Responses and bench graphs. Raw commands, actual exits and
per-second temperature samples are retained under `evidence/ssd-local-r*/`.
R1 keeps its strict-compiler indentation error; R7 keeps 12 failed suites caused
by the loopback sandbox and a selected Python without Matplotlib. R9 uses the
already installed system Python and permitted private loopback sockets; no
packages were installed. Thermal R4/R10/R11 refused before spawning a build at CPU
89/89.625/91.625 C. The successful full suite's observed peak was CPU84.375/GPU61 C.
Subsequent passive readings reached CPU92.625 C with no owned test running.

Runtime checkpoint `9b6c937` includes the final file-length/timer arithmetic and
Release reference-count checks, expanded identity environment inputs and the
thermal guard fixture. On that source, R12 rebuild and focused Debug checks pass
4/4; R13 ASan/UBSan passes **30/30**, with leak detection and halt-on-error enabled.
All five configure/build/test commands exit 0; the sanitizer suite's observed
peak is CPU79.75/GPU57 C. The HIP adapter and both executables compile/link in
`ssd-linked-r2`, exit 0, CPU74.625/GPU53 C, against the existing qualified numerical
archives. The preceding linked build remains a recorded thermal stop at CPU86.5 C
(owned child SIGTERM, child exit -15, guard exit 125). No numerical archive was
rebuilt. [Source and command receipts](benchmarks/2026-10-02/ssd-prefix-cpu/receipt.json)
bind these completed checks to the committed source; earlier fixtures remain
historical evidence rather than final-source acceptance.

Original-weight SSD restart, fit and performance remain unqualified; no new
model run or heavyweight hash occurred. The Q2 thread retains the coordinated
`.157` window. This completes the local contract/build checks, not the SSD device
acceptance gate. No push, deployment or DS4 mutation.

A separately requested fork, **Synapse LIE — DGX Spark**, was initialized in
`worktrees/dgx-spark`, branch `feature/dgx-spark`, at qualified checkpoint
`07427b1`. That thread owns platform/TensorFold investigation and `.158` read-only
inventory; this thread owns the shared SSD core. Active KV paging and PLE/weight
streaming remain distinct from persisted hybrid prefix checkpoints.


## C17 component state and default RAM retention — 2026-10-02

The user's clarification is implemented: RAM retention defaults on (4 GiB,
lazy allocation), SSD remains off and pending. State layout/allocation and
prefix lookup/budgets/LRU are extracted into C17; Qwen AR component geometry
is a C model module. HTTP and `--suite core` share the same engine cache.
No opaque Gufo serializer is used. The explicit friend-access variant changes
three declarations in two pinned headers, rebuilt separately; active numerical
execution remains delegated. Exact-generation resume, SSD, MTP and vision remain
pending. [State contract](reference/STATE.md), [ABI](reference/ABI.md) and [provenance](../third_party/README.md)
record this boundary.

New coverage includes headless capture/restore, domain/layout rejection,
independent clones, budget eviction, cancellation, fail-closed mutating faults,
cache-aware Chat/Responses and default-on/off bench graphs. `.157`
`reactive-cpu-r12` passes headless 3/3, Debug 26/26 and ASan/UBSan 26/26; all nine
configure/build/CTest commands exit 0. R11 also passed. R10 retains two failed
HTTP assertions that assumed cold/warm usage equality or selected usage from
the timing SSE frame; both expectations were corrected, without hiding failure.
Local compile failures R1/R3/R4 are retained alongside corrected R2/R5/R6 and
the successful HIP link receipts; no test or model ran on the editing host.

`--suite state` adds paired full-logit qualification (greedy, seeded sampling,
independent clone) with completed capture/restore/tail timings. GPU campaign
`state-gpu-r1` now passes **16/16 arms** under the [predeclared protocol](development/protocols/STATE-GPU-PROTOCOL.md).
Exact logits/output pass at 512/8192/131072 tokens and 4096-to-8192 extension;
cache-off frontiers match the pristine historical provider. Core warm-cache
TTFT falls from 98384.31 to 224.93 ms at 128K; whole-request throughput rises
from 1.24 to 24.08 tok/s. C8 aggregate complete-wall throughput rises from 51.14
to 106.02 tok/s, with effectively unchanged per-job TG and no added threads.
These are repeated identical-prefix savings, not faster fresh PP. Default-on
HTTP passes on port 8000. [Full values, cold samples, graphs and limits](archive/STATE-GPU-RESULT.md)
are retained; SSD/MTP/vision remain pending.

Runtime checkpoint `4fe6231`; 153 GPU evidence files SHA-verified. Final postflight
at 04:06:08.842 UTC records 32 owned child/supervisor identities absent, KFD empty,
and four unchanged/free leases. Controller retirement was observed separately;
the window was returned to Q2 before offline analysis. No permanent listener,
publication or DS4 mutation.

## First core GPU regression passed — 2026-10-02

`core-gpu-r2` completes all 13 declared arms on `.157`, all exits 0, with the
successful baseline HTTP arm explicitly retained from failed R1. Baseline
`2ba01ed` and candidate engine `81c2f60` use identical official Gufo archives;
helpers are at `04a0642`. Tokens and executor PP/TG frontier hashes match;
core physical replay and HTTP request/output/usage/finish comparisons also pass.

Matched executor median changes stay within 1%. At 131072 fresh tokens, PP is
1347.00 -> 1342.70 tok/s; C8 pure TG is 106.98 -> 107.09 tok/s. The largest HTTP
first-text median increase is 0.35%. Direct C8 core records 128 eight-row batches
and 51.09 output tok/s over total wall, including prefill. These timing scopes
remain distinct; extraction does not introduce a new numerical/reactive gain.
Actual inference thread samples are 35 executor / 36 core-or-HTTP, with loader
totals 51/52. C8 adds no per-request owner threads.

CPU headless/Debug/ASan checks already pass on `.157` (`reactive-cpu-r9`). All
121 collected GPU files verify against their hashes. Closure at 02:13:52 UTC:
owned identities retired, empty KFD, four unchanged/free leases; the controller
and port 8000 are also retired. The window was returned to the Q2 thread.
Full tables, ranges, thread census, retained preflight failure and graphs:
[GPU result](archive/CORE-GPU-RESULT.md). Pi itself was not rerun; numerical ownership,
RAM/SSD reuse, MTP/vision and 1M remain open. Earlier entries below are historical.

## First core GPU regression campaign prepared — 2026-10-02

The operator authorized the first extraction's original-weight GPU test. New
Release builds compare baseline `2ba01ed` and core `81c2f60`, with identical
verified official Gufo archives. `run-bench.py` now binds core input basename,
size and hash to the staged manifest; `smoke-model.py` accepts explicit private
ports and both supervisors record process thread/RSS observations. New fixture
checks cover malformed, ambiguous, changed and symlinked input declarations.

`.157` receipt `reactive-cpu-r8` passes headless 1/1, Debug 23/23 and ASan/UBSan
23/23; all nine configure/build/test exits are 0. The core benchmark suite now
has seven checks. No new engine/provider code changed after `81c2f60`.
The predeclared [GPU protocol](development/protocols/CORE-GPU-PROTOCOL.md) covers HTTP lifecycle and
latency, C1/2/4/8 and fresh 8192/131072-token prefill with exact physical replay.
GPU results are pending; source-bound CPU evidence is not GPU qualification.

`core-gpu-r1` completed the baseline HTTP performance/lifecycle arm, then the
candidate preflight refused port 8000 before model load. Both owned processes
retired, KFD was empty and all four locks were free. The preflight socket lacked
address reuse after server-side TCP close; a new private-port regression fixture
checks both active-listener refusal and retired TIME_WAIT reuse. The corrected
helper uses SO_REUSEADDR (not SO_REUSEPORT). R1 remains FAILED; its successful
baseline arm is retained with explicit hashes for the continuation.
`reactive-cpu-r9` passes headless 1/1, Debug 23/23 and ASan/UBSan 23/23,
including eight core-benchmark checks and the TCP regression. All exits are 0.

## Shared C17 core and direct benchmark implemented — 2026-10-02

`lie_core` now owns the existing reactive worker independently of the HTTP parser:
neutral deep-copied messages/tools, raw text/physical-token inputs, model/job
lifecycle, bounded admission, ready-row batching, demand, cancellation, snapshots
and retirement. The protocol library translates/frees parsed requests; no JSON
object or SSE state owns a core job. `lie/core.h` is experimental client API 1;
executor ABI 2 and the numerical Gufo pin remain unchanged.

`synapse-lie-bench --suite core` directly consumes those jobs and exports physical
input/output witnesses, per-job PP/decode call times, client first-token/total
latency and cohort throughput over total wall time, with optional plots. Historical
executor and HTTP modes retain their separate timing meanings. No new GPU rate is
claimed. Input copy and retained token witnesses add host cost that still needs
measurement. Tool-output semantic events, cache/MTP/vision and evaluation logits
remain open; the library extraction does not complete those engine features.

Coordinated `.157` receipt `reactive-cpu-r7`: headless build 1/1, full Debug 23/23,
ASan/UBSan 23/23; all nine commands exit 0. The six core benchmark tests include
actual graph export. Original-weight execution did not run; Pi/node were not
available to the private CPU runner. Full logs, exact source SHA-256 inventory
and runner remain under local `evidence/reactive-cpu-r7/`. See
[scope, limitations and next gates](development/CORE-EXTRACTION.md).

Next: bind the core input manifest in the coordinated supervisor, qualify the
refactor with the GPU, then implement RAM prefix reuse and complete hybrid state,
optional SSD, MTP/vision and measured model/numerical extraction. No deployment,
push, merge or dependency installation occurred. The earlier design-only entries
below describe their historical checkpoints, before this implementation.

## Reactive core invariant and historical thread audit — 2026-10-02

The shared-core extraction must retain reactive inference: bounded demand/output
credit, immediate ready-row scalar/native-batch dispatch, one device owner,
bounded prefill, cooperative cancellation and completed-work retirement for
every client. Synchronous provider calls remain a separate internal boundary;
moving ownership out of HTTP must not turn generation into an unbounded blocking
loop or duplicate scheduling in clients.

Source and archived harness inspection confirms one direct-benchmark model
caller, or one server device worker plus its HTTP main loop. C1/2/4/6/8 count
sequences, not CPU model threads. The earlier `performance-http-r1` process
observer contains 693 samples, all with 36 OS threads after warm-up. Gufo has
a separate PLE reader pool capped at 32; exact per-TID attribution was not
recorded. Later reactive/full-prefill campaigns did not record process thread
totals, so their application roles and measured older OS count stay distinct.
[Thread scope and receipt](INFERENCE-REACTIVE.md#thread-topology-of-the-retained-tests).
This is a read-only evidence audit and documentation update, with no new GPU
run, runtime change or performance result.

## Shared engine core required before cache implementation — 2026-10-02

The owner clarified that HTTP is a client/protocol layer; engine features must
live in one C17 core reusable by `synapse-lie-bench` and future `lie-chat` and
`lie-eval`. Corrected the architecture diagram, ownership contract and next-step
order accordingly. The core owns lifecycle, scheduling, state/cache, MTP/vision,
model semantics and typed execution observability. HTTP owns parsing and wire
projection. Direct physical-token input preserves benchmark/evaluation semantics.

Source audit confirms partial sharing today: `lie_inference` and `lie_flow` are
common, while `lie_runtime` combines worker and protocol files. The worker owns
`lie_chat_request`, including `json_owner` and transport options; the direct
benchmark independently manages sequences. A shared dispatcher does not yet
establish shared engine lifecycle/cache. The first implementation step is now
the extraction plus an actual direct-core benchmark consumer, before RAM/SSD
features. The executor diagnostic path remains a separately labelled scope.

This checkpoint updates requirements and documented boundaries only. No new
`lie_core` library, client, runtime API or cache implementation is claimed.
Validation: local documentation links/anchors and Git whitespace checks; no
runtime tests or GPU run in this increment. The ensuing ownership refactor
requires direct and HTTP tests plus ASan/UBSan on `.157`.

## C17 separation and cache/MTP/vision assessment — 2026-10-02

Documentation-only assessment: start separating engine policy, model-family
semantics and device/numerical capabilities now, before adding more session-state
features. The present C boundary still delegates model loading/binding,
tokenization, sampling, hybrid state and forward to Gufo C++ classes. Target
C17 ownership of these responsibilities in measured slices; complete removal
of retained C++/HIP kernels and runtime dependencies is a separate explicit gate.
No replacement, ABI symbol, cache flag, MTP or vision capability is implemented
by this assessment.

The first runtime deliverable is C-owned RAM prefix lifecycle/budgets and complete
version-qualified hybrid capture/restore, then optional default-off SSD storage
with explicit directory/quota and bounded staging/I/O. Contracts now include
verified MTP output bursts, rollback/RNG/predictor identity, image identity and
multimodal restart inputs. Existing Gufo snapshot support alone does not include
the external sampler or serialize image pixels. Model-family, weight packing
and platform support remain independent qualification axes; the parallel format
audit does not require a simultaneous engine rewrite.

Updated [backend assessment](BACKEND.md#separation-assessment--2026-10-02),
[architecture](reference/ARCHITECTURE.md), [planned ABI](reference/ABI.md#planned-state-mtp-vision-and-owned-execution-contracts),
[state design](reference/STATE.md), metrics and README. Corrected stale one-row/no-batching
and pending-Pi statements against existing evidence. Validation is documentation
consistency and Git whitespace/link checks only; no source/build/model/GPU work,
new CPU fixture result or numerical/performance claim in this increment.

## Extended-context benchmark client and closure audit — 2026-10-02

The new HTTP `long-context` preset supplies varied deterministic numeric records
at 258794/524288/786432/1004581 prompt targets, output64, physical-count checks,
corpus export/replay, graphs and an hour socket timeout. Capacity and RoPE are
recorded operator declarations; they do not enable backend support. Comparisons
reject different declarations. Current LIE inference remains native 262144;
the pinned provider lacks YaRN and rejects greater capacities in two layers.
No new GPU run, model access, provider change or host tuning occurred.

Fresh `.157` fixtures in `reactive-cpu-r6` pass **21/21 debug and 21/21 ASan/UBSan**,
all six commands exit 0. The client contract includes a synthetic million-token
usage case, exact corpus replay, output-room rejection and scaling mismatch.
[CPU receipt](benchmarks/2026-10-02/long-context-cpu-receipt.json).
These are wire/accounting fixtures, not real million-token inference.

The [closure matrix](development/TEST-COVERAGE-LONG-CONTEXT.md) lists missing repetitions,
HTTP/cache protocols, MTP/quality/vision/loading/memory tests and the real 1M
implementation gates. It also explicitly distinguishes the measured 4.11x gain
over scalar interleaving from the unproven benefit over existing native batching.

## Full-prefill and HTTP campaign completed

`reactive-suite-r5` on `.157` passed 21:57:54–22:19:05 UTC, 2026-10-01.
Twelve direct samples (six sizes, n=2, no discarded warm-up) reach 258794
physical prompt tokens with TG128; each point preserves exact repeat output
and full PP/TG frontiers. Median full PP is 1531.83 at 8192, 1457.88 at 32768,
1354.82 at 131072 and 1270.51 at 258794 tok/s; corresponding TG at the last two
points is 24.73/23.89 tok/s. All actual outputs have 128 tokens.
HTTP adds six full-prefill observations, ten 256-token shape observations
(mean 25.88 output/complete-wall tok/s) and a two-turn 100K conversation.
The latter takes 69.76/71.79s, confirming full-history re-prefill without cache.
Three calibration requests per applicable HTTP preset stay outside averages.
All helper/model/client exits 0; controller/children absent, KFD empty, four
unchanged leases free. Thirty-three collected files match their hashes.
[Full values, times, plots and limits](archive/FULL-PREFILL-HTTP-RESULT.md).


## HTTP 256K and direct Pi acceptance — completed with retained harness failures

Server and worker now admit context through 262144 total tokens, with a dedicated
context CLI parser rather than the 16-bit port parser. HTTP/parser body bounds
are 8 MiB, history bounds 1024 messages, default request deadline 600 seconds;
physical prompt plus requested output must fit, without truncation. The isolated
Pi profile advertises the same limits and a 630-second provider timeout.
`reactive-cpu-r4` on `.157` passed 20/20 debug and 20/20 ASan/UBSan, all six
command exits 0. New fixtures cover >1MiB Chat/Responses, exact byte/message
bounds, 256K chunk accounting and rejection before forward. These are CPU fixtures.
The HIP-linked `http256-r1` server now passes original-weight Chat/Responses at
262075 prompt tokens. Pi 0.87.1 on `.155` passed real read/edit/read over direct
HTTP `.157:8000` in 24.02 s, without a tunnel. Pi/Node remain absent on `.157`.
The firewall-blocked 19879 attempt and a later SCP-marker collection race are
retained as failed campaigns despite their separately passed capacity/Pi checks.
Both servers retired with exit 0, empty KFD and four unchanged free leases.
See [HTTP-256K-PI.md](archive/HTTP-256K-PI.md) for exact evidence and limits.


## Reactive inference GPU comparison passed and persistent checkpoint

The source now lives at
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/openai-reactive-api`.
The old `/tmp/synapse-lie-pi-tools` copy was removed only after all 1608 files
matched and Git worktree registration was repaired across the filesystem move.
The prior benchmark/report/graph checkpoint is `ad02a01`.

The shared C17 `lie_inference` dispatcher now reserves output credit for ready
sequences and calls scalar or native batch decode immediately. It is used by
both the production worker and `synapse-lie-bench`; `--execution serial` keeps
the previous direct path for A/B. Server admission supports up to eight active
sequences, while one remains the default. ABI-2 layouts remain unchanged;
explicit additive admission and per-row completed-outcome entry points carry
no upstream types. New counters distinguish batch calls and selected rows.

Final `reactive-cpu-r3` passed 19/19 debug and 19/19 ASan/UBSan on `.157`,
including error-terminal metadata ordering; fixtures remain NOT-INFERENCE.
After the operator renewed the free GPU window, `reactive-suite-r2` passed
19:24:01–19:59:02 UTC on 2026-10-01 using code checkpoint `0e2bd45`.
Original-weight HTTP lifecycle, Responses, native tools and the seeded
heterogeneous serial/concurrent pair pass; the pair observes 32 native batches.
Direct serial/reactive comparisons use one warm-up and three measured samples
per point at C1/2/4/6/8 and occupied context 0/16K/128K. All physical/output IDs
and full PP/TG frontier hashes match. C8 decode is 107.15 versus 26.08 token/s
(4.11×); all C1 decode medians differ by at most 0.35%. Prefill remains sequential,
and no PP gain or new HTTP speedup is claimed.

All five helpers and GPU children exit 0; final postflight observes unchanged/free
leases, absent owned processes and empty KFD. All 43 archived files and 67 bound
source files verify. The earlier `reactive-suite-r1` refusal at 18:51:29 UTC
(occupied pipeline lease, exit 1, no model attempt) remains preserved.
See [REACTIVE-INFERENCE-RESULT.md](archive/REACTIVE-INFERENCE-RESULT.md).

## Earlier simplified 128K and concurrency comparison

The reusable C17 `synapse-lie-bench` implements AR depth, concurrency, loading
and memory-estimate suites, JSONL evidence and optional SVG/PNG/CSV/JSON exports.
On `.157`, matched original-weight direct-executor single runs passed all eight
depths through physical prefix 131072 (133120 total prompt tokens). At that depth
LIE TG is 24.67 token/s versus direct Gufo 24.71; all physical/output IDs and full
frontier hashes match. Matched concurrency 1/2/4/6/8 passed: at eight users LIE
aggregates 26.07 versus native Gufo batch 107.03 token/s. That measured adapter
used single-row decode; the shared-dispatcher increment above addresses this gap.

Fresh CPU fixtures passed 18/18 debug and 18/18 ASan/UBSan, including the
small-context calibration regression and graph exports. The initial suite retains
its FAILED root and actual exit 1 before any multi sample; the corrected follow-up
ran only missing arms and completed PASS (all six helper/child exits 0).
Final owned PIDs are absent and no known lease holder is observed. These are
simplified direct AR measurements, not HTTP
128K/cache support, MTP or independent numerical qualification. See
[BENCHMARK-RESULTS.md](archive/BENCHMARK-RESULTS.md) and
[CONTEXT-COMPARISON.md](archive/CONTEXT-COMPARISON.md).

## Earlier serial-runtime performance and DS4 coverage

The `.157` GPU performance matrix passed on 2026-10-01: nine direct C1
measurements, 110 measured HTTP requests plus 22 warm-ups across 16 configurations,
24-client admission burst (8 completed, 16 capacity refusals), and the real-model
cancellation/backpressure/isolation suite. CPU fixtures passed 17/17 in debug
and 17/17 with ASan/UBSan on `.157`. Runtime binary remains the earlier API-qualified
`213c91e` build; harness changes add measured clients and prompt metadata.
All four leases were free/unchanged and owned processes absent at final postflight;
KFD was empty. No deployment or publication.

Direct PP medians are 999.65 / 1648.11 / 1608.97 token/s for physical prompt
counts 502 / 2042 / 8191; TG medians 26.87 / 26.07 / 25.98 token/s. C2 serving
roughly doubles request latency with similar aggregate throughput: no reactive
inference speedup is demonstrated. Full timings, sampled resources and limitations
are in [PERFORMANCE-RESULT.md](archive/PERFORMANCE-RESULT.md).

[DS4-COVERAGE.md](development/DS4-COVERAGE.md) records the read-only comparison. Coverage is
not equivalent: vision, MTP, native batching, prefix/snapshot state, extended
sampling and long-context qualification remain among LIE's missing capabilities.
Neither API completeness nor DS4 historical numerical qualification is inherited.

## API implementation

Worktree `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/openai-reactive-api`, branch `feature/openai-reactive-api`, created
from `develop`, then fast-forwarded to the existing native-tools base `e3d0c7a`.
The original worktree remains untouched; no merge, push or deployment.
On 2026-10-01 the linked worktree moved out of `/tmp` at the operator request;
all 1608 transferred files matched before removing the old copy. Benchmark
checkpoint: `ad02a01`. Historical evidence retains its original paths.

User direction: general OpenAI functionality, compatible clients through their
ordinary protocol; C reactive execution, tests on `.157` with GPU. New Responses
normalization/wire and sequence sampling build on the typed native tool API and
existing bounded flow. General API coverage remains incomplete; see
[the exact capability matrix](reference/OPENAI-REACTIVE.md).

Remote `openai-reactive-cpu-r3`: all 16 CTest suites pass in debug and with
ASan/UBSan. Local HIP link succeeds against the pinned LIE-owned upstream build.
The earlier compile type mismatch (`int32` prompt versus upstream unsigned
sampler history) and its actual exit code are retained under
`evidence/openai-reactive-build-r2`; the adapter now explicitly copies the typed
history. Original-weight GPU runs `openai-reactive-gpu-r2/r3` passed lifecycle, Responses
JSON/SSE, seeded sampling and a native function round trip. Final server/helper
exits are 0; all four unchanged leases are free and KFD empty at postflight.
See [the precise result and limits](archive/OPENAI-GPU.md).
These statements do not qualify independent numerics, performance or deployment.

# Resumption — original-weight serving smoke and C1 baseline, numerical gate open

Owner: synapse-lie fork; DS4 remains the other agent's project.
Repository: `/home/paperboy/workspace/projects/synapse-linux/synapse-lie` on `.155`.
Branch: `feature/initial-runtime`, from `develop` seed `ce3ce59`.
The runtime increment starts at `79625ce`; the resumed smoke/runner fix starts
at `b7de609`. No workflow or independent review is claimed.

## Current direction — Q2 withdrawn; operate Unsloth with Pi

The owner requested cancellation/replanning of the Q2 work, then prioritized
making the current Unsloth-backed runtime usable from Pi. Active implementation
was restored to **`4307486`**, removing Q2 overlays, fixtures and build helpers.
C17 runtime/server and the original UD adapter are retained unchanged. Historical
reports/evidence and qualified builds are preserved, not active Q2 support.
The [replacement plan](archive/REPLAN.md) puts Pi tool operation first and any future Q2
reference measurement before another port. No new GPU result is implied by rollback.

Rollback is committed as **`ffca17e`**. A proportional baseline check passed 13
CPU suites with ASan/UBSan. A deferred Q2-restart task is in the Synapse backlog;
that capture does not authorize another port or GPU run.

## Server tools — implemented; native Pi CPU round trip passed

The owner rejected a Pi-specific bridge and required completion of the server.
The unexecuted client draft was withdrawn into `pi-client-bridge-rejected-r1`;
no global Pi configuration was changed. New C17 input/output parsing supports
OpenAI tool declarations, structured calls, correlated results, tool choices,
JSON/SSE results and bounded complete-turn validation. The original native Qwen
template is used through an additive C ABI entry point. No numerical kernels,
weights, source dependency or DS4 artifact changed.

`server-tools-final-cpu-r1`: **15 CPU suites pass with ASan/UBSan**, including
nested nonfinite-value rejection and buffered-tool cancellation/error accounting.
The new production candidate `build/server-tools-linked-r2/synapse-lie-server` links unchanged pinned
provider archives; **16 CPU suites pass**, including the actual Qwen formatter.
All compilation/tests are serial/local and GPU-masked. `server-tools-pi-cpu-r4`
proves the installed Pi's **standard OpenAI provider** consumed a structured call,
executed its real `read`, returned the file content and received a final reply
from the synthetic server. It is not model inference. The earlier Pi fixture
failed because 4096 context equaled Pi's fixed safety margin, reducing the output
budget to one token; raw trace/exit and diagnosis remain. The normal profile now
uses matching server/client context 32768, without changing Pi itself.

The actual Unsloth tool session, 32768-context memory/correctness and updated
serving/PP/TG behavior remain untested. No model/GPU run, remote staging, permanent
listener or new lease was started. Current coordination is required before that
next gate. [Exact scope and setup](archive/SERVER-TOOLS.md).

The Q2 sections below are dated records of the now-withdrawn experiment.

## Historical first real Q2 model test — matched performance never established

`q2-model-first-gpu-r1` completed at **2026-10-01 10:15:04 UTC** on `.157`.
The actual antirez Q2 loaded in **11.638 s**, answered exactly `4`, and generated
128 tokens counting from 1 through 46, with finite checked frontier logits.
The second fresh session had **458 physical prompt tokens**, **368.18 PP tok/s**
and **19.79 TG tok/s**. No benchmark warmup/repetitions or matched comparison:
these results do not prove preserved performance versus the historical UD ~26.

Only an isolated test overlay/executable was enabled. Production upload/link
refusals are unchanged. After the operator dedicated the machine to the model,
the proposed 53.5 GB cumulative allocation cap and 32 GiB reserve were removed
before execution. PLE stays disk-addressed with direct-I/O-only test readers;
reported/cumulative bytes are not an independent resident peak. No CPU forward.

Actual binary: `q2-model-first-relink-r1`, using unchanged HIP archives from
`q2-model-first-build-r2`. Both retain Git base `c0d6c6d` plus their source diffs;
no source-SHA inventory was added. All four leases, current preflight and start/end
registration were used; child/supervisor exited 0 and model stat/artifacts stayed
unchanged. At **10:18:10 UTC** both identities were retired, KFD empty and the four
unchanged leases free. No pending GPU job or standing authorization remains.
See [scope, timings and evidence](archive/Q2-FIRST-MODEL.md). Next is matched UD/Q2
performance and independent quality, not another synthetic-only model verdict.

## Earlier Q2 preflight change closed — local build/tests only

The private `Executor::Create` now validates the entire Q2 descriptor profile
before construction or HIP calls. All gate/up/down expert counts and nonempty
storage must match, alongside geometry, layer count and workspace capacity;
up-only mixed formats are also detected. The C17 planner has 720 single-field
rejection fixtures. No kernel arithmetic, `RowScratch`, upload refusal or
production provider change is included.

`q2-admission-linked-r1`: serial masked HIP build/link and host checks pass.
`q2-admission-close-r1`: all 17 CTest suites pass under GCC, Clang and ASan/UBSan;
source identity uses base commit `82df5dd` plus `source.patch`. Earlier RED logs
remain in `q2-admission-dev-r1`. Closure is deliberately limited to the existing
change: no additional memory subsystem or qualification campaign was started.

At that preflight closure, Q2 model loading and PP/TG were **NOT RUN**;
executor/model integration and necessary memory admission remained unfinished. The previous 24+64 GPU results
belong to their recorded binaries, not this newly compiled candidate. No remote
work, GPU run, model access, DS4 change or publication occurred in this closure.
Details: [Q2-HIP.md](archive/Q2-HIP.md#latest-source-closure--executor-profile-preflight).

## Q2 extended operators — two fixes, 24 + 64 controls pass

The renewed GPU window exposed two genuine arithmetic losses: IQ2 vector
integer division discarded fractional eighths; Q2 MMA rounded scale/minimum
products back to half. Both RED failures and raw outputs are retained. The
private, hash-guarded fixes preserve the original tolerance, bounds, workspace
allocation and production refusal.

`q2-operator-extended-green-r3` passes **24/24** (15 IQ2, 9 Q2), including all IQ2
grid entries, varied weight half mantissas, 640/2560 output widths, last expert
511, requested tile widths 16–80, capacity extremes and workspace reuse.
The offline audit checks **1,725,239 raw outputs**, zero mismatches, maximum
absolute error **3.0517578125e-5**. `q2-operator-legacy-green-r1` additionally
passes the **64 original grid-zero controls** on the corrected candidate.
These are operator fixtures, not original-UD model regression or model inference.

A stale source-receipt SHA field in three cloned manifests is explicitly retained
and documented, with additive verified build/source bindings; the audit is not
an unqualified manifest-consistency PASS. See [Q2-EXTENDED.md](archive/Q2-EXTENDED.md).
At 08:14:28 UTC the four GPU attempts' process identities were retired, KFD empty
and all four unchanged leases free. No model payload, benchmark, deployment,
remote build, tuning or DS4 change occurred. Executor integration, arbitrary
activations, memory admission and independent full-model numerics still block
Q2 model loading; antirez and updated-server PP/TG remain NOT RUN.

## Earlier Q2 initial GPU operators — 64/64 pass, model admission still closed

After the fresh `hai la finestra libera` handover, `.157` passed the fixed
`q2-operator-gpu-r1` synthetic suite at **2026-10-01 07:03:42–07:03:46 UTC**
(supervisor scope, not timing/throughput). All four existing leases were held
nonblockingly. The unchanged r5 probe from `dc5ef28` completed 36 IQ2 and 28 Q2
cases with maximum reported absolute errors 4.76837158e-7 and 0 respectively,
within the predeclared tolerance. Padding/output guards pass; no retries.

Raw case records, empty stderr, nine telemetry samples and start/end registration
are retained and pass offline audit. Child/supervisor exit 0, binary/DSOs/power
settings unchanged; owned PIDs absent/KFD empty at 07:04:44, known leases free at
07:07:03 UTC. Desktop clients/denied FD observations remain visibility limits,
not proof of universal exclusivity. No model access, remote build, deployment,
install, tuning or DS4 changes. Full GPU output arrays were not emitted.

**Scope is limited:** grid-zero IQ2, synthetic power-of-two scales/activations,
small ragged output shapes and tiled width 16. Full codebook/shape qualification,
Executor/RowScratch integration, matched UD regression, role-aware memory
admission and independent full-model parity remain. Model upload/runtime gates
stay closed; antirez and new-server PP/TG remain not run. See [Q2-HIP.md](archive/Q2-HIP.md).

## Earlier Q2 HIP implementation — compiled, before the GPU run

The private candidate now routes IQ2_XXS gate/up (vector, paired/grouped and
prefill tiled) and Q2_K down (vector/tiled). Logical 640-float rows are read with
stride 640 directly into zero-padded quantized storage, while weight stride
remains physical 768. No additional FP32 padded copy/kernel is introduced.
C17 planning reserves one executor-owned workspace for quantization, ID maps,
rank/count and grouped-vector scratch; the new projections do not grow a pool
or global ID-map allocation during forward. Shape/format choices stay on the
host, with specialized dot-product kernels and necessary GPU tail guards.

`q2-route-linked-r5` passes HIP compile/link, the shared upstream formatting
script and masked host refusal/scalar-golden checks. The MMQ TU retains the
upstream C++17/gfx1151/NO_VMM flags. The host recipe received formatting-only
changes; eight host cases still pass all compiler/sanitizer variants.
Seventeen default CPU suites pass in `q2-route-cpu-r2`. Delivery audit r2 checks
all final hashes, production refusal and saved-header GCC/Clang binding again.
Its earlier diff-rendering error on an unchanged binary fixture is retained.
All original sources/builds remain intact.

At this implementation receipt, GPU work was still **not run**. The later
64-case run above advances only the initial operator gate; its scalar expression
covers Q2 affine blocks and IQ2 grid-zero sign/scale cases, not the full codebook.
Runtime admission remains disabled pending broader format/shape checks,
full-model memory admission/reference qualification and PP/TG. See
[Q2-HIP.md](archive/Q2-HIP.md). No reactive speedup or cache capability is claimed.

## Q2 compatibility started — private host path passes, GPU path remains closed

The requested Q2-first implementation now has a private, hash-guarded
transitional provider variant: IQ2_XXS/Q2_K storage and binding, F16 HC inject,
physical 768/logical 640 down-input separation, and MXFP4 descriptor recognition
for the unused stored predictor. No `.deps`, model or qualified build was changed.
This extends delegated Gufo; it is not an autonomous LIE C17 model executor.

A full actual-header-derived binder test uncovered another concrete blocker:
missing `rope.dimension_sections`. The failure is preserved. A narrowly identified
text-AR Q2 rule uses canonical [11,11,10,0] sections from the independently fetched
official pinned Qwen config, without replacing malformed explicit metadata or
editing weights. Source/configuration licenses and identities remain separate.

The same actual **11025350 header bytes / 1256 descriptors** now bind all **48 AR
layers** through `ModelWeights::Bind` with GCC and Clang. Declared payload regions
are PROT_NONE in an anonymous virtual view: no weight values or model forward.
Eight synthetic host contract cases also pass GCC/Clang/ASan/UBSan; the source
materializer has seven contract tests. The original source remains pristine.

**This is not yet GPU Q2 compatibility, full-model loading, numerical
qualification or a benchmark.** Runtime linkage is expressly forbidden for this
host variant and device upload has a pre-allocation Q2 refusal. The subsequent
HIP candidate above implements the routing/padding; GPU qualification,
role-aware memory admission and numerical/model/performance gates remain. See
[Q2-COMPATIBILITY.md](archive/Q2-COMPATIBILITY.md). Cache work stays behind this path.

## Antirez prefill/decode benchmark — format admission work

The operator explicitly requires **full prefill and decode benchmarks for the
antirez model**, not substituted UD-Q4_K_XL numbers. Both protected Q2/Q4 files
were inspected read-only at 2026-10-01 03:35/03:42 UTC, bounded to 24 MiB of
metadata/descriptors per file. All inherited stat identities match; no tensor
payload, model load, GPU execution, weight hash/conversion or DS4 modification.

Concrete layout: Q2 has 96 IQ2_XXS AR gate/up tensors and 48 Q2_K down tensors
with physical input 768 versus logical 640. Q4 has Q4_K gate/up and MXFP4 down,
not uniform Q4_0. Both carry one predictor layer and a 102400491520-byte BF16
PLE table; file size is not a measured all-resident GPU budget. MXFP4 geometry was
identified from independently fetched official upstream source, not a sibling
project import. Initial unknown-type observations are preserved.

The pristine pinned Gufo reader rejects MXFP4 in a CPU in-memory fixture probe;
it occurs in both actual files. Binder restrictions (including F16 HC inject),
padded geometry and routed PP/TG dispatch need additional implementation and
qualification. **Antirez LIE PP/TG remains NOT RUN / blocked**, not zero and not
inherited from a DS4 run. No GPU attempt was made against a known parser blocker.
The [per-format benchmark gate](archive/ANTIREZ-BENCHMARKS.md) specifies full fresh PP
512/2048/8192 targets and TG128, C1 direct-ABI and separate HTTP/server lanes,
matched references, numerical/admission gates and all-sample retention.

The formerly untested `tools/gguf-layout.py` draft now has fifteen synthetic
storage/parser tests and a registered CTest suite. RED reproduced invalid bool/
alignment acceptance and FIFO blocking; the corrected reader is bounded,
regular-file-only, identity checked and explicit about incomplete unknown-type
geometry. `antirez-layout-green-r1/r2`: fourteen suites pass GCC/Clang/ASan/UBSan
and Gufo header checks. These are not inference. Native provider/server numerics
and the C17 executor benchmark were not changed by this discovery increment.
RAM prefix reuse and optional/default-off SSD persistence remain unimplemented.

## Latest GPU result — original-weight lifecycle passed

`t0-model-lifecycle-r1`, **23:01:13–23:01:44 UTC**, used source `efcb7fb` and the
HIP-linked `t0-lifecycle-linked-r1` server. All four actual leases, DSO/model/
binary preflight, start/end registration and owned shutdown passed. It is
`MODEL_HTTP_LIFECYCLE_PASS_NOT_NUMERICAL_QUALIFICATION`.

Six JSON/SSE cases preserve READY/4/caffè 🙂, usage and EOS, with valid per-request
PP/TG timings and one timing finish per SSE. Additional cases observed first
cancellation in prefill/decode dispatch, clean retirement, an unread TCP client
stalled at 65 generated tokens for at least 0.511 s, an unaffected arithmetic peer
and matching post-cancellation recovery. Final: **9 completed, 3 cancelled,
0 failed, 79 generated**, no queued/active/blocked jobs; 12 prefill and 89 decode
calls all returned. Server/helper exit 0; binary and five model stat identities
unchanged; no full weight hash. No foreign client observed, KFD empty after exit.
At 23:05:36 UTC, owned processes were absent and all known leases had no holders.

All 228 lifecycle events, raw responses and 29 telemetry samples are retained;
offline audit exit 0. This is a scoped real-model server result, **not** kernel
preemption, native batching, independent numerical equivalence, capacity testing
or a fresh performance baseline. Neither RAM prefix reuse nor SSD is implemented.
Details/identities: [T0-LIFECYCLE.md](archive/T0-LIFECYCLE.md). No deployment or retry left.

## Source increment — executor guards and lifecycle protocol

A fresh read-only target check at **22:09 UTC** observed an active DS4 Q4 benchmark
campaign, KFD activity and all four leases occupied, including the enclosing
pipeline lease. No formal ACK was present. Receipt: `t0-lifecycle-activity-r1`.
No LIE GPU attempt, staging, lock acquisition, heavyweight I/O or foreign process
intervention followed; no background wait/retry. This is a dated observation,
not permission to enter gaps in that campaign.

The C worker now validates returned positions, token/count/stop ranges and text
sizes before publication. Unexpected provider errors or malformed successful
returns fail the runtime and its peers without retry, rather than allowing
uncertain state to remain ready. Controlled CPU fixtures expose the old invalid-
position bug (RED runtime exit -6, `t0-worker-frontier-red-r1`), then test thirteen
fault modes and prefill/decode cancellation with consumer release before return.
Dispatch counters/phase and output-credit stalls are now visible via management;
these are owner intervals, not proof of GPU-kernel preemption.

`tools/serving_checks.py` is intermediate Python qualification tooling, not the
planned C17 benchmark. The explicit `http-lifecycle-v1` suite in the existing
lease-gated supervisor validates JSON/SSE timings, disconnects during observed
prefill/decode dispatch, sustained TCP backpressure, matching fresh/interleaved
peer responses and clean recovery/accounting. Missed windows are INCONCLUSIVE;
all observations and failures are retained. Hash/settings gates precede model
launch. CPU synthetic coverage passes; the subsequent real-model result is
recorded separately above. Protocol and exact boundaries: [T0-LIFECYCLE.md](archive/T0-LIFECYCLE.md).

The default-off optional SSD requirement is retained in commit `7f6a32`, with
RAM reuse independent of persistence. Neither prefix reuse nor SSD is implemented
by this server-hardening increment. Antirez Q2/Q4 and the independent pristine
numerical comparator remain open. The GGUF inspector was an untested draft at
this lifecycle source commit; its later validation is recorded above.

Initial local receipts: `t0-worker-frontier-green-r1` (twelve suites) and
`t0-lifecycle-helper-r1` (initial thirteen suites), GCC/Clang/ASan/UBSan/header only.
Final CPU closures `t0-lifecycle-closure-r1/r2` pass all thirteen suites;
`t0-lifecycle-linked-r1` links HIP and passes masked/no-model/synthetic checks.
Server SHA256: `f71dbe74f95415bbfe1880a2de1804b73adc3ea24eaab371a6308eaaf8b5db0a`.
The second CPU closure additionally covers exact-verified-byte helper loading.
All of these remain separate from GPU qualification.

At **22:42 UTC**, the operator supplied a new GPU window (`hai a disposizione
gpu`). A fresh read-only probe `t0-lifecycle-activity-r2` observed empty KFD,
GPU busy 0%, no inference/model handles and no holders of the four known leases.
No formal ACK was present. This permits preparing a one-shot attempt, not bypassing
nonblocking lease acquisition/admission or claiming global exclusivity.

## Previous source increment — request timing, no new GPU run

User direction: definitive `synapse-lie-bench` in C17; Python may serve intermediate
development/graphs while server functionality takes priority. Pinned Gufo method
review: `fd1710b5fd090880722e0681a868df2006595c73`, separate from the unchanged
provider pin. [BENCHMARKING.md](archive/BENCHMARKING.md) records exact experiment semantics
and current gaps. No upstream benchmark script was run; the complete named tool
is not implemented. Antirez Q2/Q4 discovery remains unqualified and separate;
the previously written `tools/gguf-layout.py` is still an untested draft.

C worker snapshots and JSON/SSE now expose versioned per-request PP/TG executor-
call timing. Physical input deltas are counted once; EOS detection consumes time
but not an output token. Queue, other-session and credit stalls are not phase
compute time. Invalid clocks latch null duration/rates without retrying inference.
Timing/accounting precedes terminal publication; failure/cancellation cannot
produce a successful timing record. No numerical/adapter/executor ABI changes,
new GPU barriers, prefix reuse, MTP, native batching or aggregate latency metrics.

The HTTP regression failed against the prior qualified CPU fixture binary with
`KeyError: 'lie_timings'` (`t0-request-timings-red-r1`, exit 1). Initial eleven-suite
GCC/Clang/ASan/UBSan/header verification passed (`t0-request-timings-green-r1`).
Final eleven-suite GCC/Clang/ASan/UBSan/header closure passed, additionally checking
partial prefill failure and zero-output rates (`t0-request-timings-closure-r1`).
The new private `t0-request-timings-linked-r1` also passed HIP adapter linking,
build-info, no-model and all synthetic tests, with GPU visibility masked.
Server SHA256: `cf6da02e33b6f8c840bbd5693daf9ec74d8cbb2b287e9cead4f9857f194a16f5`.
Test-only link-time clock wrapping
covers completed counts, queue/credit exclusion, in-flight cancellation, EOS,
clock failure/regression/overflow and zero-resolution division. No model access
or GPU execution; previous measured binaries/baselines remain unchanged. This
source-only increment had no new GPU run at its commit. The later lifecycle
run above exercises these timings on the GPU; a new performance baseline remains
unmeasured.

## Latest target result — C1 baseline, 2026-09-30 20:52 UTC

The user's explicit prefill/decode request produced a new C17 direct-executor
harness and leased supervisor, without changing the adapter or numerical sources.
`t0-c1-perf-r2` completed one warmup and three measured fresh-session runs for each
actual prompt size 502/2042/8191, all TG128, common context9216/chunk2048. Median
PP: **988.68 / 1642.65 / 1607.13 tok/s**. Median TG: **26.851 / 26.049 / 25.965 tok/s**.
Full finite PP/TG frontier logits and outputs matched warmup exactly. All nine
measured samples are retained; no profile/tuning/HTTP or outlier removal.

Child/helper exit 0, original stats and artifact hashes unchanged, no foreign GPU
client observed, KFD empty after retirement. Existing governor `powersave`, EPP
`balance_performance`, GPU DPM `auto` were retained. This is a C1 embedded-provider
baseline, not independent numerical qualification or a reactive speedup. Exact
scope, ranges and all conditions: [C1-BASELINE.md](archive/C1-BASELINE.md).

`t0-c1-perf-r1` had failed before model launch on an absent optional sysfs power
attribute, not a GPU/model error. Its failure and the focused CPU RED/GREEN are
preserved; unavailable telemetry is now explicit null/error. No workload or
admission control was weakened. Code commits `cbb06fc` (harness) and `7f85ef8`
(supervisor fix); ten CPU suites pass, including eleven benchmark contract cases,
with GCC/Clang/ASan/UBSan (`t0-perf-cpu-r3`). HIP/no-model receipt:
`t0-perf-linked-r1`; final documentation/source CPU closure: `t0-perf-closure-r1`.

## Previous target result — serving smoke, 2026-09-30 20:07 UTC

A fresh operator handover (machines free, resume LIE) and read-only observation
preceded successful acquisition of all four existing leases. `t0-model-smoke-r3`
passed target binary/DSO preflight but hit a Python runner name collision directly
after server launch; no inference was observed, helper exit 1/child exit -15.
That failure is retained. `http_client` now avoids the collision, with four
CPU-only HTTP regression cases added as the ninth CTest suite. Focused RED/GREEN
and GCC/Clang/ASan/UBSan/header checks passed (`t0-smoke-runner-fix-r1`).

`t0-model-smoke-r4` then passed **all six original-weight requests**: READY, 4 and
`caffè 🙂`, each nonstream and SSE with identical content/usage/stop, one DONE,
clean retirement and server/helper exit 0. Totals: six completed requests, ten
emitted tokens, zero failed/cancelled. No foreign GPU clients were observed;
KFD was empty after shutdown, and binary/model identities were unchanged.
Executed build remains `t0-linked-r4`; no C/C++ runtime source changed.
See [T0-SMOKE.md](archive/T0-SMOKE.md) and its exact receipts. No pristine numerical,
broad quality, concurrency, cancellation-in-flight or performance qualification follows.

## Previous target admissions — 2026-09-30 18:53 UTC

Following the operator's explicit go-ahead after the idle-node inspection,
`tools/smoke-model.py` and the unchanged `t0-linked-r4` binary were staged under
private LIE run directories on `.157`. Two attempts at 18:49 and 18:51 refused
admission on a busy DS4 download lock, exit 1, **before any LIE model open**.
No target model/DSO smoke or inference was performed. At 18:53 a DS4 `native-perf`
warm-up was using the GPU at 98%, with download/qualification/shared locks held.
Do not enter between its benchmark phases. No background retry is scheduled.

See [T0-SMOKE.md](archive/T0-SMOKE.md) for the exact operator-window scope, predeclared
requests, observations and preserved `t0-model-smoke-r1/r2` receipts. Staging a
private test binary is not a service installation or a working-model result.

## Policy and actual status

The user permits embedded Gufo for T0, followed by requirement-driven T1/T2
refactoring toward an autonomous C backend. The older reference-only prohibition
is superseded, not the autonomy goal. See BACKEND.md and INFERENCE-REACTIVE.md.

**The HIP-linked executable has now performed bounded original-weight GPU
inference through C HTTP/SSE, worker, flow and provider binding.** The first real
serving smoke passed, while the complete T0 acceptance gate (including pristine
numerical comparison and real cancellation/backpressure) remains open. Separate
synthetic tests are still distinct from this actual-model evidence.

## Implemented in this increment

- `src/worker.c`: one pthread device owner, eight bounded admissions, one active
  sequence by default or two explicitly configured interleaved single-row
  sequences. Round-based chunk/step scheduling; never native batching by claim.
- Independent worker and consumer references keep jobs alive after disconnect.
  Short metadata gates protect publication and cancellation-latch versus
  sequence detachment. No GPU wait is held under these gates or on the HTTP loop.
- Eight token slots per job, 256 bytes each. Decode reserves/begins before work;
  SSE releases/replenishes credits only after uv_write completion. Nonstream
  reserves a bounded aggregate sink. Active admission is not a measured RAM fit.
- Text request validation and copied ownership; pinned Qwen renderer, thinking
  disabled, context admission before session creation/forward, greedy AR only.
  Streaming UTF-8 replacement decoding is independent of token boundaries.
- Real nonstream JSON and SSE formatting, usage/finish/error terminals, queue
  refusal, disconnect, request deadline and shutdown lifetime handling.
- ABI 2 adds chat preparation and provider metadata/selection. Gufo types remain
  inside the adapter. The neutral worker opens the selected composition binding;
  `lie_gufo_open` remains explicitly Gufo, not renamed into an ownership claim.
- For loaded-runtime backend failure, adapter drains device work before returning
  failure/allowing retirement. Undrainable device failure exits 70 without retry
  or core dump. This exceptional hardware path is compile/link checked, not GPU
  fault-tested. Successful calls have no added device-wide barrier.
- Diagnostics disclose engine, source pin, build label, delegated/synthetic/none
  ownership and unsupported capabilities. `--build-info` opens no model.
  Hardware qualification is false. Worker counters are not remote-delivery ACKs.
- Opt-in `LIE_GUFO_RUNTIME`; real libraries from independently fetched upstream.
  A LIE-owned Qwen-only CMake scope uses the upstream model target and unchanged
  source. It is not the full upstream release build. No numerical port exists.

No tools, native batching, MTP, vision, prefix reuse, RAM/SSD restore or CUDA is
exposed. Unknown memory/latency/throughput/cache metrics remain null. Default
no-model startup still has readiness 503, empty models and chat 503. The synthetic
provider is only in test executables and reports `NOT-INFERENCE`.

## Preserved build/verification evidence

All paths below are local `evidence/` directories; labels are occupied. Receipts
record actual process exit codes, logs and source/binary identities.

| Label | Observed result / scope |
|---|---|
| `gufo-host-r1` | Full upstream configure failed, exit 1: missing rocWMMA header. No install or fake header. |
| `gufo-qwen-host-r1` | Qwen subset archives built, no execution. |
| `t0-runtime-r1` | Eight CPU/synthetic suites passed with GCC, Clang, ASan/UBSan; Gufo header object passed. Before final cancellation/error refinements. |
| `t0-linked-r1` | Link failed, exit 1: omitted upstream sample/argmax translation unit and curl link dependency. Failure preserved. |
| `gufo-qwen-host-r2` | New private subset build includes real upstream sampling unit and curl dependency; original source unchanged. |
| `t0-linked-r2` | Real HIP adapter linked; eight CPU/synthetic suites and no-model smoke passed. No weight/model/GPU execution. Before final refinements. |

`t0-runtime-r2` passed all eight suites in GCC/Clang/ASan/UBSan at
18:11:53–18:12:10 UTC, including the final binding/error/lifetime refinements.
`t0-linked-r3` passed real linking, `--build-info`, no-model and synthetic tests at
18:12:19–18:12:26 UTC, with no model access/GPU execution. Its binary SHA256 is
`b7b42150d070bf91915d2859ce66b71fed2d386f4a7f12682d5e1736309fd1d6`.

The runtime closure labels are **`t0-runtime-r3`** and **`t0-linked-r4`**.
The resumed runner/documentation closure is **`t0-smoke-closure-r1`** (CPU only).
Their `result.json` and delivery receipts, not a label or build target, establish
success and exact source identity. Label-owned build directories preserve earlier artifacts. Local link verification
masks GPU visibility, isolates HOME/cache/temp, records ELF dependencies and
never supplies `--model` to the real server.

Seventeen current default CPU suites: `chat-parser-wire`, `worker-synthetic`, `worker-timing-contract`,
`worker-executor-contract`, `reactive-flow`, `metrics`, `monitor-parser`,
`executor-c-layout`, `http-monitor`, `http-synthetic`, `model-smoke-helper`,
`serving-lifecycle-helper`, `executor-bench-contract`, `gguf-layout-contract`,
`q2-source-contract`, `q2-route-plan`, `q2-hip-source-contract`.
The eight Q2 host C++ cases are a separate optional suite,
not part of the linked production provider. All contract/helper checks
use CPU clock/HTTP/executor fixtures only, never GPU/model execution.
The synthetic suites exercise in-flight cancellation with a barrier, owner-thread
checks, context refusal, queue saturation, a stalled peer, real TCP backpressure,
UTF-8 split/invalid bytes, JSON/SSE equivalence, deadline, poison, error terminal,
FD cleanup and shutdown. They are not GPU/numerical/quality evidence. ASan/UBSan
covers first-party CPU paths and the fixture, not the GPU kernels.
No TSan, independent review or promtool pass is claimed.

Earlier `cpu-closure-r1/r2`, `reactive-closure-r1`, `backend-scope-r1`,
`backend-evolution-r1`, guard refusals and their delivery receipts remain historical
and unchanged. The old policy/guard result is not reinterpreted retrospectively.

## Coordination: resumed window

The 20:01 UTC observation (`t0-node-activity-r2`) followed the operator's fresh
handover. No DS4 ACK was present; none was written for its owner. Both r3 and r4
held pipeline/download/qualification/shared leases, with actual start/end records.
The successful serving r4 exited at 20:07:42 UTC and released its leases.
A later explicit measurement request admitted `t0-c1-perf-r2`, with its own
start/end records and clean exit at 20:52:07 UTC. No foreign process, DS4
source/build/cache/service/profile, model or qualified artifact was modified.
No deployment or background retry is left running.

This operator window is not permanent shared-runner adoption. Further GPU work
requires a current handover/lease, fresh preflight and register entries; idle
hardware or SSH alone is not authorization. See COORDINATION.md.

## Next work under a fresh admitted run

1. Fresh identity/memory/storage preflight; stat the original five read-only files
   against inventory, without assuming old values are live or rehashing weights.
2. Build a private independently pinned pristine comparator; retain compiler,
   flags, source, binary and target DSO identities. Prefer local serial compilation;
   remote GPU compilation needs separate coordination. Full upstream configure's
   missing rocWMMA dependency remains a blocker, not permission to install it.
   Local workspace visibility on `.157` must not be assumed.
3. Original-weight C1 short-context AR: validate physical prompt IDs, completed
   frontiers and output against the independent reference. Bounded HTTP/SSE,
   UTF-8, cancellation, pressure/isolation and retirement now pass in the lifecycle
   run above; this does not replace the numerical comparator or GPU failure gates.
   Define any extended protocol and oracle before execution. No rollout.
4. Only with a correct baseline, collect separate pure-inference traces and test
   a falsifiable internal-reactive change. Completed PP/TG, concurrency and serving
   improvements remain separate; no benefit has been measured yet.
5. T1/T2 refactoring, native C2/4/8, tool continuity, complete RAM/SSD state and
   MTP remain separate gates; CUDA follows qualified AMD work. SSD save/restore is
   a required **optional, default-off** feature with explicit enable, private
   directory and quota controls; RAM prefix reuse must work independently. The
   clarified [state contract](reference/STATE.md) is design only, not a working CLI flag.

Do not reintroduce the historical assistant-imposed 32 GiB reserve as a user
requirement, call the DS4 300K stop an OOM, or import DS4's benchmarks/quality into
LIE. The monitor/UI is still development en_US; v0.1 is not release-ready.

## Full-prompt and served benchmark increment — 2026-10-01

Added C17 `fresh` suite at capacity 262144, all-new PP sizes through 258794 and
actual TG128; report comparison keys/graphs now distinguish full prompt sizes.
Added `synapse-lie-bench --suite http`, an explicitly separate Python client
harness with calibrated full-prefill, ten original prompt shapes, actual
multi-turn history, exact corpus export/replay, usage/TTFT/wall timings and plots.
No server/cache/MTP configuration or tool execution is performed by this client.
`.157` `reactive-cpu-r5`: 21/21 debug and 21/21 ASan/UBSan; six command exits 0.
Raw source hashes/receipts: `evidence/bench-comparable-cpu-r1/`. The subsequent Pi
profile port-only edit selects 8000 at the user's request. The full-prefill and
HTTP benchmark GPU qualification follows these CPU checks, not implied by them.
Detailed reactive attribution is in `docs/INFERENCE-REACTIVE.md`.

## Reactive and long-prefill audit

`docs/INFERENCE-REACTIVE.md` maps reactor, flow credits, worker, shared inference
dispatcher and synchronous adapter boundaries to code and actual evidence.
The C8 4.11x result is attributed to ready-row dispatch plus native batching;
C1 stays within 0.35%, PP remains sequential and no matched HTTP tail-latency
improvement is claimed. `docs/PREFILL-ANALYSIS.md` records actual pinned-source
candidates, including causal block scoring and repeated host prefix scans,
without claiming a profile or implementing speculative optimizations. The
user-requested external comparison research is retained privately in
`evidence/prefill-research-r1/`; public product documentation stays independent.

## 2026-10-02 — Documentation, published charts and bundled libuv

The README now introduces the project, dependencies, build and first request.
Separate [build](guides/BUILD.md), [usage](guides/USAGE.md) and
[benchmark](guides/BENCHMARKS.md) guides replace the previous scattered setup
instructions. [CHANGELOG.md](../CHANGELOG.md) records user-visible changes.
Contracts live under `reference/`, development protocols under `development/`,
and historical implementation reports under `archive/`. Ten small legacy-path
pointers preserve links from immutable dated measurement records.

The [Qwen/Strix Halo page](benchmarks/models/qwen3.8-flash-next/strix-halo/README.md)
contains the eight-depth AR table, concurrent PP/TG and full fresh prefill through
258,794 tokens, with embedded figures and full-precision CSV. Throughput axes
start at zero. The LIE serial control, later reactive result and earlier Gufo
reference are explicitly identified; 4.11× refers to LIE batching versus its
serial control. No new GPU measurement or matched-current-Gufo claim is made.
`tools/render-published-benchmarks.py` regenerates the page and figures from
hash-bound retained summaries. Dated evidence files remain byte-identical.

Official libuv 1.52.1 is bundled at commit
`1cfa32ff59c076ffb6ed735bbc8c18361558661f`, with 127 unmodified files, full retained
license notices and a SHA-256 acquisition inventory. The default static link
removes the server's `libuv.so` dependency. `LIE_SYSTEM_LIBUV=ON` selects system
libuv. The shared headless core still does not link libuv. No package was
installed, no service deployed, and the Gufo provider and model files were not
changed. Python remains a build/test/HTTP-benchmark/plot helper, with no server
runtime dependency; `libsynapse-core` is not linked by this branch.

The pending core-benchmark accounting work is complete: skipped RAM captures,
SSD evictions/skips/errors and final drained allocation/entry counters are now
exported. CPU fixtures reject negative admission counters and check drained
store values. Existing graph-dependent fixtures now skip only their plot checks
when Matplotlib is absent.

Validation: 39/39 CTests pass with ASan, UBSan and LeakSanitizer against bundled
libuv; six focused HTTP tests pass with system libuv. The release server and
benchmark link successfully against the existing verified HIP provider, with
GPU visibility masked for help-only checks. No model is opened. Documentation
checks cover all local Markdown links/fragments and 19 shell examples; source
hashes, CSV rows and graph axes were verified. Local peak CPU temperature was
92.625 °C, below the configured 98 °C ceiling.

Preserved failed attempts: the first vendor configure omitted `configure.ac`,
which upstream CMake reads for its version; two initial CTests found accidental
mandatory Matplotlib use; the first fixture correction missed a dependent CSV
assertion. All were corrected and rechecked. The earlier wrong-target bench
build failure is retained as well. The [CPU receipt](development/validation/docs-libuv-2026-10-02.json)
records commands, actual exits and artifact hashes; raw logs remain under local
`evidence/docs-*`. GPU prompt-retention performance qualification remains pending;
the `.157` preparation window was released before this documentation work.

## 2026-10-09: corpus-walk v2 feature branch (CPU fixture only)

`feature/bench-corpus-walk` changes the direct benchmark default from `single`
to `corpus-walk`. It accepts DS4-style context flags and `--concurrency 1..8`,
uses serial prefill with independent sequences, and submits their decode rows
through the shared C17 reactive inference path. A bounded immutable prefix
snapshot can restore each user outside the PP/TG intervals; otherwise the
prefix is replayed. `corpus-walk-v2` uses fixed greedy ignore-EOS output, exact
additive or multiplicative frontiers, and native JSONL/CSV/graph validation.
The prior C1/natural-EOS `ds4-walk-v1` alias and its receipts remain distinct.
`fresh`, `http-curve`, and `http-multi` are marked legacy diagnostics.

A local synthetic ASan/UBSan fixture passed the focused walk contract including
C1/C2/C4 batch counters, v1 compatibility, EOS-ignore output, variable
frontiers and report rejection of corrupted evidence. This is no GPU or
original-weight performance result. LeakSanitizer initialization failed under
the local ptrace sandbox (CTest exit 8); the re-run with
`ASAN_OPTIONS=detect_leaks=0` passed (exit 0). Raw local evidence is under
`evidence/corpus-walk-cpu-20261009/`. Provider snapshot reuse and performance
at long context await a coordinated GPU window. The branch has not been merged
or published.

## 2026-10-09: corpus-walk review and local integration gate passed

The user authorizes reviewing and integrating `1e5fef5d` into local `develop`.
Reviewed source `33a34237` corrects raw-only v2 completion: an early provider
stop is terminal, with no accepted partial sample. Report geometry factors must
be numeric and within the CLI range. Small valid frontiers reserve at least
128 context tokens. The Gufo reference CLI defaults to its supported C1,
natural-EOS v1 contract and explicitly refuses v2 before opening output/model.

Four focused Debug host CTests pass. The same four contracts pass with ASan,
UBSan and unsuppressed LeakSanitizer outside the ptrace sandbox. Final corpus
tests include default/explicit equivalence, C1/C2/C4 batch rows, fractional
spacing/clamping, raw-only early-stop refusals and v1/v2 comparison rejection.
Native benchmark, live/cache prefill and state-component regressions pass.
A native C4 export confirms identical direct and graph CSV. The
[receipt](development/validation/corpus-walk-host-2026-10-09.json) binds actual
exits, including the reproduced early-stop bug and missing fixture build,
source hashes and a 188-member local evidence archive. CPU peak is 68.625 C;
no guard trips. These are synthetic accounting fixtures, **NOT-INFERENCE**.

The local source integration includes the default corpus walk, its review
fixes and documentation. No remote build, GPU run, active runtime replacement,
push or gh-pages publication is performed. The direct Gufo v2 EOS contract and
matched original-weight GPU qualification remain open. The separately
published gh-pages snapshot `13b78db2` is unchanged by this source integration.

Follow-up `7262b380` also removes the reference v1 runtime warning that suggested
the unimplemented v2 default. Its corpus contract passes both host and strict
ASan/UBSan/LeakSanitizer runs. The receipt appends the follow-up's source hashes,
commands and exits while retaining the original source/archive bindings.

## 2026-10-09: corpus benchmark combined with the reactive feature

Local `develop` integrates the reviewed corpus feature through `ee11c97c`.
`feature/reactive-core-inference` incorporates that base through `0bd90586`;
its engine changes remain separate from `develop`. Eight combined contracts
pass in both Debug and unsuppressed ASan/UBSan/LeakSanitizer builds. After the
final reference-warning correction, the corpus contract passes again in both.
The [integration receipt](development/validation/corpus-reactive-host-2026-10-09.json)
records the exact revisions, source hashes, commands and exits. Core/adapter
sources are unchanged from `d22265e9`; CPU peak is 71.875 C with no guard trip.
These checks use synthetic fixtures and private loopback children only. No
GPU window, runtime replacement, push or gh-pages publication is performed.

## 2026-10-10: DGX Spark build entry

Added `make spark` for a local ARM64/CUDA build at SM 12.1. It retains the
recorded build receipt and artifacts under `evidence/spark-build` and `build/spark`;
`make strix-halo` and `make strix-point` keep their HIP provider path. The Spark
target compiles the headless CUDA inference client, a bounded C17 GGUF reader,
and a Q2 profile catalogue. The catalogue describes the 48 autoregressive
layers, validates the IQ2_XXS gate/up and physically padded Q2_K down tensors,
preserves F16 hyper-connection injects and binds the BF16 PLE by file range;
the MTP predictor remains outside the AR profile. GGUF tensor ranges now enter
the shared pinned source and two-slot O_DIRECT/fallback upload owner. A model
owner now preflights the AR resident-byte budget, uploads unique original
tensor encodings and exposes device views carrying their GGUF type and
dimensions; the profile also validates the 256K context, RMS epsilon and RoPE
base. The BF16 PLE remains file-backed. Q2 numerical operators, model
graph/forward and HTTP integration remain. Dense F32/F16/BF16/Q8_0 payloads
remain encoded as stored; only routed experts use IQ2_XXS/Q2_K. No build, test
or model run was started while algorithmic conversion is frozen.

## 2026-10-11: recurrent GDN numerical status reaches the full forward

Each recurrent layer now carries its caller-owned sticky U32 status word. The
full-forward composer clears all 36 words in stream order before model work;
standalone GDN callers remain responsible for clearing their word. The wrapper
passes that word through the existing guarded chain and queues a
CUDA check of candidate F32 recurrent state, candidate BF16 convolution state,
and the final BF16 output row; nonfinite values set the forward-fault bit. The
full-forward OR now includes both GDN and MoE status for each of the 36
recurrent layers and MoE status for each of the 12 QSA layers, plus embedding
and PLE. The CPU composition fixture verifies this exact 86-source order and
the state binder preserves each GDN status descriptor.

Focused host tests pass 7/7 in normal and ASan/UBSan configurations; a further
reset-order fixture passes 3/3 in both. Strict C17 syntax and `git diff --check`
pass. These checks validate descriptor routing, not CUDA arithmetic or device
compilation. The status kernel, full model forward, and PP/TG performance
benchmark have not run on Spark. The finite check samples the final output row
while scanning full candidate recurrent/convolution state; CUDA numerical
validation and complete-model performance remain open.
# 2026-10-11: Antirez Qwen4Exp graph descriptor bootstrap

Added a C17 static graph initializer for the validated Antirez Q2 profile. It
builds descriptors for the 36 recurrent and 12 QSA layers, PLE, completion
status, and persistent row storage. The decoder workspace now gives PLE's PSS
scratch its own interval-colored slot instead of aliasing the global PSS.
Focused host contracts pass 19/19; the new graph-init and workspace-binding
contracts also pass 2/2 under ASan/UBSan. Strict C17 syntax and `git diff --check`
pass. No CUDA translation unit was compiled (`nvcc` is unavailable on
this host), and no model inference or performance benchmark was run. A complete
runtime owner/generation loop and output-token path still need integration
before PP/TG measurements; GPU build and execution remain subject to the
`.158` coordination lease.

## 2026-10-11: persistent storage owner for the Antirez graph

Added a C17 owner for the graph's persistent H, PSS, logits, RoPE, tile-control
and status buffers. It allocates one 256-byte-aligned device arena through the
shared CUDA memory owner, pins PLE gather rows in host memory, and initializes
the original 32 RoPE frequencies with F64 power followed by F32 conversion.
Its pure layout contract rejects budget overruns, aliasing and malformed
offsets. The Qwen host-contract suite passes 20/20; graph bootstrap, storage
layout and workspace binding pass 3/3 under ASan/UBSan; strict C17 syntax and
`git diff --check` pass. CUDA compilation and model execution remain unverified
here; the storage owner is not yet wired into a full runtime/token-generation
loop, so there is still no PP/TG performance result.

The first lease-guarded Spark build attempt for the headless benchmark target
reached 43% after the grammar-spec header fix, then failed compiling the draft
chain because its public header did not include the executor status ABI. The
host grammar-request contract passes 1/1; after adding the missing include, the
host draft target advances to the next unresolved legacy `lie_sampler_plan`
reference in `draft_sampling.c`. Configure on `.158` exits 0, build exits 2;
no checkpoint load, inference or PP/TG measurement occurred. The GPU stayed
idle, the lease was released, and the complete failed-run receipt/logs are
retained under `evidence/qwen38-antirez-dgxspark/`.

## 2026-10-11: Spark Qwen4Exp runtime CUDA build

The lease-guarded `lie_cuda_qwen4exp_runtime` build on `.158` compiled and
linked its complete CUDA dependency closure, reaching 100% with the target
artifact present. The build command exited 0. Its runner then hit an
unconditional `exit 79` left after the target step, so the run receipt records
`run_exit=79`; that orchestration failure is retained rather than rewritten.
The GPU remained idle and the lease was released. No checkpoint was opened,
model forward executed, or PP/TG measurement taken. The Spark
`synapse-lie-bench` target is now isolated to the Antirez Q2 physical-token
runner, removing unrelated generic grammar/draft link dependencies; its
executable link still needs a Spark build before the benchmark can start.

The first isolated-client build attempt configured successfully and compiled
the runtime plus all required model kernels through 100%, but its executable
link failed (build exit 2) because the CMake dependency list named a nonexistent
CUDA PLE-table target. The correct dependency is the shared CPU table owner
`lie_qwen4exp_ple_table`; the target reference is corrected for the next build.
No model load or forward ran. The runner released the lease and the postflight
observed 0% GPU utilization with the fan controller at 0/12. The run receipt
and full linker log are retained in `evidence/qwen38-antirez-dgxspark/`.

The next isolated build also compiled the complete model runtime and both
benchmark source files, then failed at link (build exit 2):
`cuda_qwen4exp_state_bind.c` calls `lie_cuda_qwen4exp_compute_enqueue`, but the
static target graph did not order the compute archive after the state binder.
The `lie_cuda_qwen4exp_state -> lie_cuda_qwen4exp_compute` usage dependency is
now explicit after both CMake targets are declared. No inference ran; the
lease was released and the recorded postflight shows 0% GPU utilization. The
full log and receipt remain in the run evidence directory.

## 2026-10-11: isolated Spark Qwen benchmark client linked

After correcting the PLE table target and declaring the state-submit-to-compute
archive dependency, `.158` built and linked `synapse-lie-bench` from commit
`2bc81f7d`. Configure, build, `--help`, binary inspection and postflight all
exited 0. The completed run receipt, command exit ledger, source archive and
hash manifest are under
`evidence/qwen38-antirez-dgxspark/qwen38-bench-build-20261011-r5/`. This
verifies the client link and CLI only: it did not open the model or execute
inference, so there are still no full-model prefill/decode performance
measurements.

## 2026-10-11: candidate GGUF metadata gate

The newly linked client performed a header-only Q2-profile check on
`Qwen3.8-Flash-Next-Q2.gguf`, with `/dev/null` as the intentionally empty token
input. It rejected the checkpoint because `output_hc_norm.weight` dimensions
do not match the current profile. The command exited 2 and the runner exited
73 before memory planning or weight loading; GPU inference remained at 0% and
the lease was released. Full logs and model file stats are in
`evidence/qwen38-antirez-dgxspark/qwen38-model-metadata-20261011-r1/`.

The second local Qwen GGUF candidate includes an IQ2/MTP variant, but its
header-only probe did not start: SSH timed out (exit 255) after the host had
passed preflight. The staged runner is retained in the r2 evidence folder; no
remote receipt, model access or inference exists for that attempt. Thus the
model-compatible profile and all PP/TG measurements remain open.

## 2026-10-11: Q2 profile gate and safe memory planning

Commit `ba30e514` corrects the HC norm shape contract: TensorFold stores these
scales as flat `[hidden*streams]` vectors, while the earlier GGUF binder only
accepted the equivalent two-dimensional view. The CUDA HC readout contract now
accepts both contiguous forms. Focused host CTests pass 2/2; the same tests pass
under ASan/UBSan with LeakSanitizer disabled. LSan itself exits 8 in this
container with its ptrace fatal error. Results and the failed LSan attempt are
retained in `evidence/qwen38-antirez-dgxspark/qwen38-hc-norm-flat-test-20261011-r1/`.

On `.158`, commit `ba30e514` builds and links the isolated CUDA benchmark client
(configure/build/help/binary inspection all exit 0). Its header-only check
accepts `Qwen3.8-Flash-Next-Q2.gguf` at context 262144/chunk 2048; the bench
exits 2 only because `/dev/null` contains no physical tokens. The runner exits
0, reports `Q2_PROFILE_ACCEPTED_HEADER_ONLY`, and records no weight-payload
read, model load or inference. Full receipt and logs are in
`evidence/qwen38-antirez-dgxspark/qwen38-bench-build-20261011-r6/`.

Commit `95b2a532` adds `--plan-only`, which exits after the client validates
the actual device/host, state, graph, weight and SSD PLE memory estimates, before
creating the weight loader or reading weight payloads. The `.158` r1 runner's
SSH session exited 0, so its build and plan-only check passed. Artifact
collection then timed out over both tried management addresses; the JSONL and
numeric plan are not yet locally available. The session identity and transport
failures are recorded in
`evidence/qwen38-antirez-dgxspark/qwen38-bench-plan-20261011-r1/`. No
full-model forward or PP/TG performance benchmark has run. The next GPU step
waits for a fresh `.158` preflight and artifact recovery; a performance result
cannot be inferred from the build or plan-only exit.

## 2026-10-11: integrated-memory admission for Qwen benchmark

The Qwen client previously checked device and host estimates independently even
on DGX Spark, where CUDA reports an integrated device and both allocations use
the same physical memory. Added a C17 admission contract that preserves separate
limits on discrete GPUs and also requires the combined known device-plus-host
plan to fit the shared budget on integrated GPUs. The plan reports combined
known bytes, computes workspace headroom after shared accounting, and passes
that remaining headroom as the runtime's actual CUDA scratch cap. Also fixed
the full-run path to carry auto-observed device and host budgets into runtime
creation; otherwise the default plan succeeded but runtime startup would reject
the still-zero option fields. The focused host CTest passes; no model payload
was read and no GPU or performance run was performed.

The first `.158` qualification attempt for this change used the full testing
profile and stopped at configure (exit 1) because the host lacks OpenSSL
development files; compilation and GPU tests did not start. Its archive hash,
command logs, observations and owned-process closure are retained in
`evidence/qwen38-antirez-dgxspark/qwen38-shared-memory-admission-20261011-r1/`.
Added `LIE_QWEN4EXP_GPU_TESTS` to build/register only the model-specific grouped
expert test with general `BUILD_TESTING` disabled, avoiding unrelated package
requirements without installing dependencies.

## 2026-10-11: shared C17 Qwen metadata admission

Moved the Qwen configuration value type into `include/lie/qwen4exp_config.h`
and added the borrowed, model-neutral metadata view plus the C17 geometry
parser. The GGUF adapter materializes each bounded integer array into separate
stack backing, so borrowed spans remain stable throughout admission. A new
pre-device API checks the pinned GGUF before and after parsing and leaves its
output unchanged on failure. The Antirez Q2 catalogue now consumes that
descriptor while retaining its exact 256K context, one predictor layer, DS4
640/768 storage, pinned missing-RoPE fallback, predictor compression, and PLE
table checks; tensor binding remains a separate later step.

The focused CTest passes 3/3, including the GGUF borrowed-name test and a
synthetic Qwen GGUF that exercises the real reader-to-metadata adapter and the
legacy Q2 RoPE fallback. The same tests pass with ASan/UBSan and LeakSanitizer
disabled; LSan itself fails in this container with its ptrace fatal error. The
CUDA catalog and shared parser also compile under strict C17 warnings. This is
host metadata evidence only: the
known candidate tensor-shape mismatch, CUDA weight binding, full-model
inference and PP/TG measurements remain open.

## 2026-10-11: Qwen full-forward span diagnosis

Commit `ce09bf05` corrected the grouped MoE router workspace from 12 to all
513 routed/shared logits and reconnected grouped writeback to its post-readout
state. The `.158` r5 run rebuilt the full CUDA client and accepted its 2K/32
plan at context 4096, then advanced past the earlier grouped-HC failure to the
QSA attention validator. The run exited 3 with `Invalid attention span` before
recording an inference trial. The source patch SHA256 is
`0b63e6a1f046eb173c63fcb2f79b2c8857ac399638559472f627284f11c40339`; the collected
remote archive SHA256 is
`3d8b01382a47a16f7308e7effd8bd6ecc3e7b9e915d37677b8340feda9db4435`. The
model's device/inode/size/mtime are unchanged, the supervisor retired all
owned process identities, and collection exited 0. Postflight reported 49.3 C
maximum observed temperature and fan step 3/12. There is no PP/TG result.

Because the shared contract hid which of its 18 spans failed, it now names the
offending attention/gate span and reports its pointer, capacity, required
bytes and alignment. The focused C17 CPU contract test passes with strict
warnings. This is diagnostic-only; the actual attention span defect, complete
forward, and PP/TG measurements remain open. r4's SSH timeout and r5's full
receipt are preserved under `evidence/qwen38-antirez-dgxspark/`.

## 2026-10-11: preserve full-row output across tiled QSA attention

The field-level r6 diagnostic found the precise mismatch: with a 2048-row
prefill split into 256-row attention tiles, `attention.out` held 3,145,728
bytes (one tile), but the following gate consumed 25,165,824 bytes (all rows).
The workspace plan and binder now size the shared attention/gate output slot
from `gate.input`, while each attention launch still receives only its tile
window. The CPU workspace fixture makes every QSA layer tiled and asserts that
the output loan spans the full gate batch, so allocating only one tile fails.

The focused decoder-workspace CTest passes 1/1 in Debug and 1/1 under
ASan/UBSan. r6 itself rebuilt and passed planning, then exited 3 on the old
span mismatch before any trial. Collection exited 0 on retry after an initial
SSH timeout; the supervisor confirms its child and owned process identities
are gone, the model file stats are unchanged, and postflight was 49.9 C with
fans at step 3/12. The archive and actual command exits are retained in
`evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r6/`. The fixed
full forward and PP/TG measurements are still pending.

## 2026-10-11: bind per-tile QSA positions through tile control

r7 advanced past the attention-buffer extent check and then rejected the QSA
stage loans. Source comparison identified that the state binder left score,
selection and attention positions attached to the static state cursor, while
the tiled path requires those three stage descriptors to read the first U32
of the mutable tile-control word. Preparation and whole-cache pooling must
keep the real state cursor. The workspace binder now reconnects only the three
per-tile positions to tile control and leaves preparation position intact.

The workspace-binding CTest passes 1/1 in Debug and under ASan/UBSan, with the
fixture starting from a stale state-position alias and verifying the retarget.
r7 built and passed its memory plan but exited 3 during stage-loan validation,
before any inference trial. Its supervisor reports no remaining owned process;
the model file stats are unchanged, and postflight was 50.1 C with fans at
step 3/12. The r7 receipt and logs are under
`evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r7/`. Full
forward and PP/TG measurements remain open.

## 2026-10-11: overlap Qwen4Exp prefix compute with SSD PLE gather

The full-window runtime previously waited for the asynchronous PLE SSD gather
before submitting any GPU work. The decoder and compute composers now expose a
validated split at the metadata-declared PLE layer. Runtime begin queues GDN
status resets, token embedding and preceding layers immediately after submitting
the gather; once the pinned row buffer is ready, it queues H2D, PLE, remaining
layers, the vocabulary head and completion status on the same stream. Gather or
prefix failures still cancel and fence the active state window before releasing
borrowed buffers. This hides part of PLE read latency behind model work without
changing TensorFold layer order or claiming a measured speedup. Single-window
SSD/compute overlap is implemented; multi-window staging slots and overlapped
H2D remain open.

The focused decoder-schedule and compute-composition C tests pass with strict
warnings under the local thermal supervisor. The matching ASan/UBSan run is
recorded with its actual exit in
`evidence/qwen38-antirez-dgxspark/ple-prefetch-overlap-local-r1/`. The first
model run on the pre-fix build exited 3 before a trial: after workspace setup,
the vocabulary head still borrowed an empty HC normed span. A second
`lie_cuda_qwen4exp_compute_bind_state` after workspace binding refreshes those
head aliases. The focused state-bind, compute-composition and decoder-schedule
tests pass 3/3 after this fix.

Corrected Spark build r3 (binary SHA256
`db63cf059be2522d2b4f466cabf399a5d6f79b14b65b01f235498e1653ded50b`)
completed a matched 2K/32 smoke at context capacity 4096 and a physical 64K
prefill at capacity 262144, chunk 2048, output 1, KV bits 0. The 2K sample
measured 34.237 s prefill (59.82 token/s) and 2.871 s decode (10.80 token/s),
effectively unchanged prefill and no established decode gain versus r18's
single sample. The 64K run exited 0 in 1060.723 s (61.78 token/s), compared
with r20's 1120.382 s (58.49 token/s); this is an apparent 5.3% lower latency
from one cold sample per build, not a stable or causal speedup. Inputs match by
SHA256, but full-model quality/numerical validation remains open. Raw logs,
timestamps, model-stat checks and supervisor telemetry are archived at
`evidence/qwen38-antirez-dgxspark/ple-prefetch-overlap-model-r1/remote-64k-r1.tar.gz`
(SHA256 `48e3c4d60aff5f317bcca517c0628adede0a4593afe92afc55c76fe7607cc6f0`).
The run recorded no thermal violations and retired all owned processes; model
file stats were unchanged, the reference container stayed stopped, and port
8000 remained free. Postflight found no GPU clients and the exclusive lease
was free.

After collecting the run, the unused faulty r2 compiled build was removed from
the dedicated `.158` worktree (65,112,121 bytes). The validated r18 reference
and corrected r3 build remain, both with their binary hashes rechecked. The
guarded cleanup script and its output are
`evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r2.sh` and
`evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r2.log`.

## 2026-10-11: Qwen PLE H2D overlap experiment (reverted)

An experimental runtime enqueued gathered PLE rows on a dedicated nonblocking
CUDA transfer stream, then ordered the compute stream after its event. Focused
CTests passed 3/3 normally and under ASan/UBSan (LeakSanitizer disabled for the
known local ptrace failure); the Spark runtime build passed with binary SHA256
`dbb7cc4c5cea9b29c306ddde1d580009385b358ec510a15607d7b3c2fdc844a5`.

On `.158`, the exact build completed a 2K/32 smoke and a 64K physical prefill
at 256K context capacity with 2K chunks and KV bits 0. The 2K trial measured
34.219922 s prefill (59.85 token/s), 34.231725 s TTFT, 2.870299 s decode
(10.80027 token/s). The 64K trial measured 1059.976774 s prefill (61.83
token/s) and 1059.987620 s TTFT; its one-token decode has no meaningful
throughput. Its same-stream r3 comparison was 1060.722816 s (61.78 token/s),
so the separate H2D stream changed this single sample by 0.746 s (0.0703%).
That shows no measurable additional gain over prefix/SSD overlap, so the
experimental runtime change was reverted. The existing 8K/32 trial measured
58.49 prefill and 10.60 decode token/s. These are single cold samples using
deterministic valid physical token IDs, not tokenizer-produced prose, and do not
establish numerical quality or stable performance.

Against the owner's target figures of about 2,600 prefill and 53 decode
token/s, the current 8K/32 smoke is roughly 44.5x slower in prefill and 5x in
decode. The [official TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/main/README.md)
reports 2,606 prefill token/s at 8K and 62.4 decode token/s for its earlier
Python path at one stream; its current Zig path reports 64.4 at one stream.
Those published sparkDash trials use tokenizer prompts and a warm server,
unlike this cold synthetic-ID smoke, so the ratios identify a severe gap rather
than a matched performance comparison.

The filtered source capsule SHA256 is
`2cb61b2859443dbb095120f4e0eacdfb1ebb8042f217369c6124c33bde0f2a7f`; the
patch SHA256 is `021ba4a84bc39f2901b3db0637a10555426fe655b2248ccdcd7c6be6b3dc3edc`.
The matched inputs hash to `072c0d3cf1d405dac2799a1396c6cb8915eb9a72db2658f68bee958f84bb97d8`
at 2K and `a8d9547a5ce6fcdbb6733fa83a352ad3fd44c0b5f116889404af74531c42b517`
at 64K. Model device/inode/size/mtime stats matched before and after. The
supervisor and child exited 0, all four plan/inference commands exited 0, there
were no thermal violations (peak fan sensor 71.9 C), no owned process
identities remained, the GPU was empty, the lease and ports were free, the
reference TensorFold container remained stopped, and the fans returned to
0/12. The full receipt, raw JSONL, process/thermal observations and closure
report are archived in
`evidence/qwen38-antirez-dgxspark/ple-h2d-overlap-r1/collected-model-r1.tar.gz`
(SHA256 `01149a1e153ced7d0e9584943add473ea495f62958358816308f21da408231b9`).

After archiving the comparison, the old r18, r3 and experimental H2D binaries
were removed from the dedicated `.158` build tree; no build directories remain
there. The removals reclaimed 198,093,053 bytes, with run evidence and hashes
preserved in
`evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r3.log`. Current code
keeps same-stream upload and the existing prefix/SSD overlap. Multi-window PLE
staging, stable repeated performance comparisons, numerical quality checks,
and production tokenizer/HTTP integration remain open.

## 2026-10-11: Q8_0 cross-CTA split-K port for Qwen projections

Extended the direct original-Q8_0 CUDA path with an optional caller-owned F32
partial buffer. The Spark shape policy selects up to 32 contiguous K slices
from both output-row and output-column tile occupancy;
each CTA writes its slice, then one ordered reduction kernel sums slices in
ascending order and writes F32 or BF16 output. The existing 2/4 warp-local
split-K path remains the standalone fallback when no partial buffer is supplied.
The decoder workspace now plans one maximum-sized Q8 partial span and binds it
through HC readout, attention, GDN, router/MoE, PLE and the final HC mixer. ABI
versions were advanced for the affected descriptor chain.

The follow-up corrects split selection to include output-row tiles as well as
output-column tiles in Spark's 160-CTA occupancy target, for both cross-CTA and
warp-local split-K. This avoids allocating/launching excess K partitions when
prefill already exposes enough row parallelism. The focused Q8 host contract
passes; CUDA compilation and GPU execution remain pending, and no benchmark was
run. The exact command and exit status are appended to the local evidence file.

Host Q8 shape/loan tests and the decoder workspace-binding test pass 2/2,
including undersized/overlapping scratch rejection and reuse across the nested
Qwen operators. The HC-readout and final-head host contracts also pass 2/2.
Changed C translation units pass strict C17 syntax checks. CUDA compilation is
still pending in a CUDA-equipped build environment; no GPU run or benchmark was
performed. See `evidence/qwen38-antirez-dgxspark/q8-cross-cta-splitk-local-20261011-r1/results.txt`.

The source audit confirms that `feature/qwen38-antirez-dgxspark` descends from
the Spark checkpoint `89eb38d9`. At committed Qwen HEAD `c468d2f`, 670 of the
696 production headers/C/CUDA files changed on Spark are byte-identical to that
Spark branch; the 26 later divergences are subsequent shared-core evolution and
Antirez GGUF/Qwen adaptations, not missing Spark CUDA files. The model-specific
port therefore concentrates on the original IQ2_XXS/Q2_K expert path and the
Q8_0 Tensor Core path, with their scratch and dispatch connected to the full
Qwen forward. This source comparison does not qualify CUDA compilation or
runtime behavior.

## 2026-10-12: Remove unreachable scalar grouped expert kernels

The Qwen CUDA dispatcher launches the grouped register-MMA IQ2_XXS/Q2_K
prefill kernels for both asynchronous and synchronous staging. Two older scalar
grouped kernels had no call sites and duplicated the direct-weight path; they
and one exclusive helper were removed. Source search confirms no remaining
references and `git diff --check` passes. This environment has neither NVCC nor
CUDA headers, so the changed CUDA translation unit still needs a CUDA-equipped
compile; no GPU run or benchmark was attempted.

## Q2 shared sampling adapter — October 12, 2026

The Qwen4Exp runtime now offers an optional single-request sampling lifecycle
over the existing GPU `sampling_streams` owner. It borrows the runtime CUDA
queue and completion status, admits dedicated device/pinned/metadata budgets,
accepts committed BF16 logits, and exposes nonblocking observe/take plus the
sampler notification FDs for the caller's reactor. Taking a physical token
consumes the committed logits window; greedy argmax and logits copy/discard
refuse while sampling owns those operands. Runtime close aborts and retires the
sampler before its borrowed completion bridge and model resources.

This integration exposed a shared-owner defect in the positive-temperature
nucleus path: its CUDA SDK plan array was never allocated, so admission ended
with a null dereference. The owner now counts nucleus streams, includes the
per-row plan array in its bounded metadata calculation, and assigns it before
planning kernels. The existing stream-sampler lifecycle fixture covers this
path.

Focused GDN, QSA and sampling owner fixtures pass 3/3 normally and 3/3 under
ASan/UBSan; strict C17 syntax for the Q2 runtime also passes. This is a source
adapter only. MultiDecoder cohort sampling, per-request token
history and penalties, grammar masking, and logprob capture remain unbound;
the fixed DGX-Spark inventory keeps Complete sampling unchecked. No GPU build,
original-weight run or performance claim was made in this environment.

## Q2 per-request State slots — October 12, 2026

Runtime ABI7 can own up to16 independently growing Q2 States on the shared
CUDA memory/compute owner. Callers select a State for each ordinary prefill or
decode window, inspect its frontier/cache accounting, and recycle it at IDLE;
weights, graph storage, decoder workspace and the numerical queue are shared.
The total State device/pinned budgets are divided across the selected slot
count before each State admission, and the slot-pointer table is included in
runtime metadata. Legacy entry points still select slot0.

This only establishes per-request state ownership and serial scheduling. It
does not batch rows from different slots, implement LIFO/wait/termination
policy, provide prefix snapshots, or complete MultiDecoder. Those stay open in
the fixed inventory. Strict C17 runtime syntax passes; CUDA runtime build and
multi-State execution remain unverified without NVCC/GPU access.
The CUDA-State lifecycle fixture passes 1/1 normally and 1/1 under ASan/UBSan;
it validates the underlying dynamic-State/recycle owner, not the new runtime
slot orchestration.

The Q2 recurrent-layer cohort binding now rejects any GDN parameter set whose
convolution, A-log, dt-bias, norm span, or epsilon differs from the layer's
original tensor views. This prevents a caller from silently changing numerical
weights while selecting the retained cycle. Focused QSA, recurrent-layer and
retained-cycle CPU contract fixtures pass 3/3. This closes a binding-integrity
gap only; it does not implement cohort scheduling or a joined multi-slot
forward, and no CUDA build or GPU inference was run.

The CUDA benchmark clients had drifted from the current shared grammar API:
their serial and collective paths still named removed compiler/constraint
types. They now use `lie_grammar_constraint_*`, matching the request and
sampling owners, and both collective-client compile and benchmark-option test
targets build. The CPU fixture linked with `--wrap=calloc` despite defining no
wrapper; removing that stale linker option lets the fixture build. A full
repository CPU build advances beyond those failures but still stops in separate
store/checkpoint fixture links (`lie_reasoning_format_init` and
`lie_penalty_options_valid`). No GPU build or model inference was run.

The 48-layer Q2 decoder now verifies every selected QSA multi-storage binding
against that layer's attention ordinal in the validated model schedule. A
cross-wired but individually valid table can no longer direct an attention
layer into another layer's KV/index cache. The decoder schedule CPU contract
passes with both the correctly ordered cohort tables and an intentionally
misbound second table. This closes binding identity validation; construction
and execution of a joined multi-slot forward remain unimplemented.

The Q2 decoder now also accepts a PLE row cohort. Its table embedding, original
Q8 key/value projections and gate run once over the joined row workspace, then
the original convolution and accepted-prefix kernels run separately for each
slot with independent tail, candidate and sticky status. Validation enforces
contiguous full-row coverage and disjoint per-slot state loans; compute
completion includes each slot's PLE status, while the single-slot state binder
refuses to bind a cohort implicitly. Focused PLE cohort, decoder routing and
forward-completion contracts pass 3/3 normally and under ASan/UBSan. An ASan
run caught and fixed an undersized trace buffer in the decoder test fixture.
The runtime still does not construct or commit the joined per-slot state, so
this is a composable kernel stage, not a completed MultiDecoder path. CUDA
build, GPU execution and performance acceptance remain pending.

The state-binding layer can now construct those PLE segments from multiple
active Qwen State tickets. It verifies model/state geometry, generation,
accepted-prefix bounds, common CUDA stream and both PLE tail banks, then runs
the PLE cohort's complete preflight before publishing any descriptor changes.
The state-binding contract passes normally and under ASan/UBSan, including a
two-slot case with different row counts/parities and transactional refusal of
a stale ticket. This binds PLE state only; it does not yet join token IDs,
QSA/GDN cache/state tables, forward completion or per-slot commit in the
runtime.

The same layer now preflights QSA cohort tables against every active State:
the table segment's absolute position and row count, per-slot position loan and
actual cache capacity must match, and each QSA ordinal's six pointer loans
must identify that slot's original K/V/scales/index/pooled planes. It also
checks all 36 recurrent layers share one correctly ordered GDN-cycle ticket,
and that all 48 layers have enough joined-row scratch on the same stream.
After full preflight it specializes QSA to the cohort row count and maximum
per-slot cache capacity, so subsequent workspace planning sees the actual
joined shape. The two-slot fixture uses different positions and cache
capacities, verifies binding, and rejects both a stale ticket and a swapped
cache pointer without partially changing descriptors. This is still a binder:
the runtime does not yet stage joined IDs/PLE rows, start/settle the GDN cycle,
enqueue the shared forward or commit individual States.

The Qwen state binder now also assembles a complete joined decode descriptor
from the active slot tickets, per-slot QSA tables and PLE loans. It stages
copies of all 48 layer descriptors, binds the joined embedding IDs and PLE host
rows, selects the full joined HC/head rows, then calls the normal full-compute
preflight; compute, layer descriptors and PLE segments are published together
only on success. The host fixture checks row/ID/head wiring and verifies that a
late preflight refusal leaves all caller descriptors unchanged. That fixture
stubs the final compute preflight, so it proves transactional assembly and
handoff only; it is not a successful full cohort graph validation or runtime
execution. Four focused contracts pass normally and under ASan/UBSan. The
runtime still must gather joined input buffers, begin/settle the GDN cycle,
submit the graph, distribute acceptance/completion and commit each State.

The state-binding layer now constructs stable `lie_cuda_gdn_pending_state`
HOST descriptors for a joined cohort from explicit per-layer recurrent-bank
parity, independent of State/cache/PLE parity. It checks model geometry, owner
and generation tickets, common queue, unique stable stream IDs, exact bank
extents and cross-slot/layer aliasing before publishing any descriptor. The
focused CPU contract passes normally and under ASan/UBSan, including States
whose general parity differs from GDN's selected bank, plus duplicate-ID,
stale-ticket and alias refusal with byte-identical output. This closes
descriptor construction; the following entry adds the shared core/cycle begin
transition. Runtime admission, owner construction, token/PLE gathering,
submission, completion and per-State commit are still open.

The cohort binding stage now also starts the shared `lie_pending_rows`
generation and calls `lie_cuda_gdn_cycle_begin` with the stable per-slot GDN
bank descriptors. It verifies the core's aggregate row limit and recurrent
layer count before admission, returns the pending ticket for retirement, and
on a partial CUDA-cycle begin calls `lie_cuda_gdn_cycle_abort` while preserving
that ticket; the caller must retire both owners. The CPU contract stubs the
core/cycle boundary to verify admitted IDs/rows, begin ordering and abort
handling; it does not execute the device table uploads or GDN kernels. Runtime
cohort admission/gather, joined QSA table upload/consumption, forward submission,
completion and per-State acceptance remain unimplemented.

Multi-slot runtime creation now plans and constructs the shared pending-row/GDN
cycle owner, registers stable IDs for all admitted State slots, allocates its
device arena on LIE's existing CUDA memory queue, and retires the cycle, core
and arena in dependency order during checked close. The cycle's device and
pinned allocations are charged against the workspace and host-scratch budgets;
its full metadata plan is included in runtime metadata admission. This owner is
idle infrastructure today: `begin_slot_window` still selects one State, and
the runtime does not yet call `lie_cuda_qwen4exp_gdn_cohort_begin` or enqueue a
joined forward. The modified runtime passes strict C17 syntax checking against
a minimal CUDA API declaration stub; a native CUDA build remains required.

The C17 state binder now builds the HOST AttnStep tables from active Qwen
States: model-order QSA cache loans, per-slot positions and actual cache
capacities. It uses the production `lie_row_tables_layout` and `pack` routines,
then creates the per-attention-layer multi-storage bindings and upload spans.
The two-slot fixture checks different positions/capacities, packed row/stream
indices, packed KV pointers and generated bindings. It rejects duplicate State
owners and mismatched CUDA queues; the latter failure is checked to leave all
output descriptors and HOST table bytes unchanged. The focused fixture passes
normally and under ASan/UBSan. Runtime upload, GDN admission, and joined forward
submission are still not wired; this source adapter alone does not run the
collective path.

The state binder also joins active slot token windows and plans each slot's
physical Qwen PLE row IDs using the pinned Antirez hash options and the same C
planner used by the serial runtime. Slot order is preserved for both arrays.
The builder stages all per-slot hash plans before publishing joined tokens,
PLE IDs and row counts; an invalid later slot leaves those outputs untouched.
The two-slot CPU contract compares each joined PLE segment with the individual
planner result and checks invalid-token rollback, normally and under ASan/UBSan.
The new PLE cohort stage calls this builder and submits the joined physical IDs
as one request to the existing bounded SSD gather. Its ticket retains each
State generation, the joined-token and PLE-ID buffers, row counts and gather
identity until H2D retirement. CPU tests verify the submitted request and that
queue backpressure leaves the ticket untouched while preserving the valid plan.
The result binder checks the I/O ticket and request witness, exact buffer
identity and each original State generation before handing joined inputs to
the existing transactional compute-cohort preflight. Its fixture verifies
success and stale ticket, failed/cancelled result, buffer mismatch and changed
State rejection. Three related CPU contracts pass normally and under ASan/UBSan.
Runtime still needs to call the stage, enqueue PLE H2D, start shared GDN, submit
the joined forward and commit every State after completion.

The bound-cohort submit primitive now enqueues the joined compute once, seals
the shared GDN numerical frontier with the same completion status, then seals
each active State on that CUDA queue. Failed enqueue or GDN sealing aborts the
cycle and tries to seal every State cancelled; partial per-State seal failure
still attempts the remaining States and returns the first error. Four focused
CPU contracts pass normally and under ASan/UBSan. The runtime has not yet
called this primitive. A separate nonblocking poll now queries the GDN event
and every State event even after one error; `ready` is true only once all
frontiers retire, while each State remains READY for caller inspection and
acceptance. Its fixture covers partial readiness and a completed GDN error
while still draining all State events. Runtime integration, accepted-prefix
selection, convolution/KV/PLE/history publication and per-State commit remain.

The cohort lifecycle now has the next two primitives: `accept_cohort` validates
the completed GDN cycle and every READY State, accepts full State windows,
commits the shared GDN convolution state, resolves each State and seals the GDN
acceptance frontier. `poll_accept_cohort` retires that frontier and all
asynchronous State commits without blocking. This State owner only supports
whole-window accept/reject; partial MTP prefix acceptance remains outside this
layer. CPU fixtures cover acceptance order, refusal of partial windows,
convolution/resolve/seal errors and asynchronous retirement. All four focused
cohort CPU contracts pass in the normal build and ASan/UBSan (`detect_leaks=0`,
because this environment's LeakSanitizer fails under ptrace). These helpers are
still not called by runtime orchestration: QSA table upload/consumption,
convolution/KV/PLE/history publication, coordinated rollback and per-State
commit integration remain open. No GPU execution or performance claim follows.

The QSA cohort binder's packed host integer/pointer arrays and per-slot
capacities now have a dedicated upload primitive. It validates exact extents,
separation and CUDA HOST/DEVICE pointer types before queuing three ordered H2D
copies on the common stream; it stops on the first CUDA error. A simulated-CUDA
CPU test verifies copy order/size/stream, insufficient-buffer and alias refusal,
and partial queue failure. Five focused cohort CPU contracts pass. Runtime still
does not call this uploader or retain the associated table loans through
collective forward completion; after any partial H2D enqueue failure, the
caller must drain before releasing or reusing those loans. No GPU upload or
execution was tested.

The forward-completion and acceptance-completion polls now preserve the
first validation/error result while continuing to drain the shared GDN event
and every State with a structurally usable ticket. A stale generation or
unexpected phase forces `ready=0`; it no longer prevents observation of other
in-flight members. Regression tests cover both forward and acceptance polls
with a stale generation while all other events complete. All five focused CPU
contracts pass normally and under ASan/UBSan (`detect_leaks=0`).

The shared GDN owner now has a transactional model-layer binder. It checks the
48-layer metadata schedule, all36 original recurrent weight views, common
stream and epsilon, then maps cycle ordinals/ticket/owner onto the matching
recurrent descriptors. A fixture verifies every binding and confirms that a
missing final-layer norm leaves both output bindings and descriptor pointers
unchanged. The five focused CPU contracts pass in the normal build and under
ASan/UBSan (`detect_leaks=0`). Runtime still must call this binder as part of
joined admission.

The QSA table binder now also has a transactional graph attachment step. It
checks the 48-layer schedule, all12 storage ordinals, row-table layout and
device integer/pointer/capacity extents before assigning any attention-layer
`multi_storage` pointer. The fixture attaches every layer, then injects a wrong
final ordinal and verifies no pointer changes. Two directly affected CPU tests
pass normally and under ASan/UBSan (`detect_leaks=0`). Runtime still must queue
the H2D uploader and invoke this attachment before collective compute preflight.

The multi-slot runtime now also admits one independent device completion-status
word per State. Cohort PLE binding requires these separate words so a slot's
numerical failure cannot be hidden by another slot's status; their aggregate
device allocation is charged to the existing cohort device budget and retired
with the QSA/token resources. This closes the resource-allocation prerequisite
only. The shared forward submit now clears every joined PLE status word on the
model stream before embedding/layer work, and the compute composition fixture
checks reset order and each slot's exact status loan. Runtime orchestration
still does not yet initialize or consume the cohort status resources. Strict
C17 runtime syntax and `git diff --check` pass; the six focused cohort contracts
and compute composition pass normally and under ASan/UBSan. LeakSanitizer needs
`ASAN_OPTIONS=detect_leaks=0` in this environment; no GPU execution was
performed.

The runtime now also keeps a separate 36-layer GDN bank selector for each
request slot, advances it only after a committed serial window, and resets it
when that slot is recycled. This preserves GDN parity as an independent state
variable for the pending joined admission path. The runtime syntax check passes;
the selector is not yet consumed by collective orchestration.

## 2026-10-12: Q8_0 staging for the W8A8 E4M3 prompt kernel

Added a source-layout adapter that reads original GGUF Q8_0 K32 blocks,
dequantizes each pair only during staging, computes one BF16 E4M3 scale per
output-column/K64 group, and writes the fragment order consumed by
`qmm_prefill8w`. The original resident Q8_0 bytes remain unchanged. The C
contract checks padded geometry, overflow, alignment, span lengths and aliasing.
An explicit dense-projection bridge now reuses those staged weights, quantizes
each BF16 activation chunk and enqueues the imported W8 MMA after it on the same
stream. A host-owner fixture verifies lazy single staging, cache reuse, same-
stream enforcement, budget accounting and retryable retirement; it passes with
GCC, Clang and ASan/UBSan. The dense bridge contract verifies validation and
enqueue ordering. This makes the FP8 prompt algorithm an explicit
prefill candidate instead of rejecting it because the checkpoint is Q8_0.
The original-weight owner now lazily retains per-tensor sidecars under a
separately admitted byte budget, returns cached spans only on their staging
stream, and retires them with the owner. The dense runtime now selects W8A8
only for eligible unguarded Q8 prefill calls when that budget is nonzero and
the shared phase workspace has enough space for int8 activations and F32 row
scales; otherwise it retains native Q8. Decode and guarded calls are unchanged.
The direct benchmark exposes `--fp8-prefill-budget-mib` and includes the full
sidecar ceiling in device admission. A host contract verifies opt-in routing
and quantize-before-MMA order; strict Clang syntax and that contract pass.
No benchmark or GPU test was run; `nvcc` is unavailable in this local
environment.

The dedicated `.158` comparison then completed on the same original Q2 GGUF,
binary, prompts, 256K capacity and 2K chunk. With one warmup and three measured
trials per arm, the W8A8 sidecar raised median prefill from 653.511 to 688.616
tok/s at 8K (+5.37%) and from 694.833 to 732.962 tok/s at 64K (+5.49%).
Median decode was slightly lower: 7.773 to 7.687 tok/s at 8K (−1.11%) and
7.728 to 7.679 tok/s at 64K (−0.62%). All four arms produced repeatable
outputs within the arm, while native-Q8 and W8A8 output IDs diverged at token
0. This establishes a steady-state prefill gain, not quality equivalence; the
route therefore remains opt-in and decode remains native Q8 pending quality
acceptance. The full CUDA build and comparative run exited 0. The build also
required an explicit CMake dependency from the recurrent-layer target to the
GDN-cycle target. R1 and R2 build/harness failures remain preserved alongside
the successful R3 evidence; the lease was released and postflight found no
owned GPU work. See the [R3 collected evidence](../evidence/q2-q8-fp8-prefill-perf-20261012-r3/analysis.json)
and [thermal summary](../evidence/q2-q8-fp8-prefill-perf-20261012-r3/thermal-summary.json).

## 2026-10-12: Spark/Q2 source-gap diagnosis and fixed performance roadmap

Completed an offline comparison against `feature/dgx-spark@89eb38d9`, including
current uncommitted candidate code and retained Nsight traces. All110 shared
CUDA files are byte-identical; Q2 adds24 files. The selected weight/dispatch
path differs: the reference packs lane-oriented affine4/expert operands,
while the Q2 adapter largely consumes original row-major GGUF blocks and
repeats decoding work. Existing Tensor Core use does not close that layout gap.
Historical8K Q2 trace extraction puts63.06% of GPU prefill in IQ2 gate/up plus
Q2 down. Decode expert kernels take40.65ms/token and Q8 dense28.49ms/token;
these old-source values prioritize work but are not the current FP8-r3 profile.
The r3 build also leaves the K64 candidate OFF and selects direct experts,
separate shared/GDN/QSA projections and BF16 KV; Spark r7 used affine4/group32,
collective flow and KV8. Present/imported and actually selected paths are now
explicitly distinguished.

FP8 is already prefill-only. Its changed output/state can change MoE routes and
observed TG with the same decode kernels; the earlier small TG decrease is
not an isolated decode-kernel regression. The2,600 PP/53 TG owner target is
preserved separately from retained Spark r7's2,597 PP/32.2 AR TG at8K.
`docs/DGX-SPARK.md` now contains the source/evidence comparison and fixed
SP01–SP18 implementation roadmap, with lossless original-format packing and
expert kernels first. Worktree `AGENTS.md` records the owner's anti-drift
guidelines, phase-specific default selection, stable roadmap and milestone
validation. No implementation checkbox was closed by this analysis. No new
GPU run, SSH operation, build, benchmark or model conversion was performed.

### SP16 fixed-continuation scoring — October 14, 2026

`tools/score-bench.inc`, reached by the public `synapse-lie-bench --suite score`,
now scores a supplied continuation through the existing shared executor. The
input file contains physical prefix IDs followed by expected continuation IDs:

```sh
synapse-lie-bench --suite score -m MODEL --prompt-ids prefix-and-continuation.ids \
  --output NEW-SCORE.jsonl --pp 2048 --tg 256 --prefill-chunk 2048 --ctx-alloc 4096
```

The path reads raw logits before forcing the expected token, then calls ordinary
executor decode. CUDA remains responsible for model forward; host double-precision
log-sum-exp computes only the metric. EOS is scored and consumed as an ordinary
expected token. Every successful row records its position, expected ID, argmax
and NLL. The summary reports continuation-only conditional perplexity and argmax
hits. Input hashes, physical IDs, model policy, synthetic status and completion
exit status are retained. Nonfinite logits, wrong forced output/position, invalid
input, cancellation and context overflow refuse success. Output creation is
exclusive. This is neither a throughput run nor a broad quality certificate;
reference-generated continuations must be labelled as such because they bias a
quality comparison. Fixed independent text is needed for model-quality assessment.

The deterministic executor fixture passes the independent softmax oracle, forced
non-argmax IDs, EOS continuation, NaN refusal, input/capacity/option refusal and
exclusive-output checks in normal and ASan/UBSan builds (LSan disabled). The
existing corpus-walk CTest also passes in both builds. The Python score fixture
is registered only when the existing LIE_LEGACY_PYTHON_TESTS switch is enabled;
it was executed directly in these builds. This is host protocol/metric evidence,
not CUDA qualification. No GPU run or default promotion was performed, and SP16
remains open. HC-Q8 remains a retained faster candidate pending quality assessment.

### SP16 HC-Q8 fixed-continuation result — October 14, 2026

R46 builds source6080d770 twice, changing only the HC-Q8 decode phase mask.
All six public-core score executions complete: original-model prefix2048,
chunk2048, continuation512, context4096, C1, no MTP. The three input texts are
independently authored pinned upstream documentation, C and Python source;
none is a continuation generated by the compared models. The input manifest
records source/tokenizer hashes and exact selected IDs. Same physical inputs
and all other admitted policy fields are verified equal between arms.

| Independent continuation | HC F16 conditional PPL | HC Q8 conditional PPL | Change |
| --- | ---: | ---: | ---: |
| Upstream documentation | 4.714255 | 4.720967 | +0.1424% |
| C n-gram implementation | 1.499868 | 1.502651 | +0.1855% |
| Python dense converter | 1.689084 | 1.685066 | -0.2379% |

Equal-token aggregate over1536 scored tokens per arm gives mean NLL delta
+0.000298032 and conditional PPL change+0.0298077%. Argmax changes are28/7/8;
individual NLL changes reach2.677 nats despite the small average. This supports
retaining the faster R44 HC-Q8 decode path for completion; it neither proves
algorithmic identity of lossy weights nor resolves the specific R44 SPSC response
concern or broad quality. No automatic default promotion and no SP checkbox
closure. No new throughput measurement: R44 remains the speed evidence
(TG27.779→29.201, PP unchanged). The three short source excerpts are a bounded
quality diagnostic, not a representative language/code evaluation corpus.

Runner0, postflight0 and local analysis0. Two scans confirm owned processes and
containers absent, no compute clients, original lease released and model stat
unchanged. `.156` and `.157` untouched. Evidence:
`evidence/qwen38-ds4-hc-score-20261014-r46/analysis.json`, with raw score JSONL,
input manifest, source manifest, build settings and hashes. Scoring is now
CUDA/original-model exercised in addition to its R45 synthetic metric checks.

### DS4 recipe versus stock-Q2 source audit R47 — October 14, 2026

The upstream49/62 result uses MTP, a healed top5 checkpoint, HC Q8 and a
GPTQ-derived Q4_0 head. Three implementation gaps remain beyond HC retyping:

| Reference feature | Current actual LIE boundary | Consequence |
| --- | --- | --- |
| Five routed experts, trained shared width1280 | `src/models/qwen4exp_config.c` rejects anything other than ten/640; `cuda_qwen4exp_moe.c` binds11 slots and shared640 | The healed checkpoint cannot currently be admitted. Changing router count alone would not import this model. |
| Q4_0 head, `matvec_q4` | Source kernel is retained in `ds4_qwen4_cuda.cuh`; `dense_type_supported` accepts F32/F16/BF16/Q8_0 only | Head Q4 needs loader/owner/dispatch support and the actual GPTQ head weights. Requantizing the current head is not the same conversion. |
| CUDA MTP depth3 / draft rows65536 | Linked `cuda_qwen4exp_executor_optional.c` returns unsupported for MTP open/decode/info | Shared-core MTP interfaces do not establish this CUDA binding. Preserve the other fork's ownership. |

These are verified source gaps, not inferred from throughput. They do not
invalidate the selected stock-Q2 imports, nor imply that49 native AR tok/s is
impossible. They prevent claiming that the current runtime reproduces the49
recipe. Adding a different checkpoint and MTP is a scope decision; no original
model was modified, downloaded or converted by this audit. The original SP
identifiers and the stock-Q2 performance target remain unchanged.

R46 subsequently exercises HC retyping through the public CUDA scorer: paired
independent continuations yield aggregate conditional PPL+0.0298% over1536 tokens
per arm. That small average does not repair R44's specific SPSC fullness error:
with N8/read0/write8, the written `write+1 == read` is false despite occupancy8,
and the next modulo store overwrites slot0. The candidate remains retained,
without claiming exact quality equivalence or promoting a default.

### SP18 cohort I/O completion binding — October 14, 2026

`cuda_qwen4exp_executor.c::drive` now recognizes COHORT_PLE_ADMISSION and
COHORT_PLE_IO as I/O waits, using the runtime's existing direct-queue completion
FD alongside the optional read-ahead wake FD. Previously those phases fell
through to the200-us GPU-progression sleep, despite having an I/O notification.
No stream, thread or queue is added; the completed-call core ABI remains
synchronous, so this is not a claim of an end-to-end asynchronous core.

The executor fixture exercises all four serial/cohort I/O phases and a GPU
phase with intercepted wait calls. It also now links both recent HC-Q8 and
paired-stage policy queries and checks their cache-identity separation; the
old fixture lacked these symbols. Normal and ASan/UBSan focused lifecycle
CTest pass (LSan disabled). Initial fixture compile/link failures are recorded
in `evidence/qwen38-cohort-io-wait-20261014-r48/verification.json`. No CUDA run,
performance claim, default kernel change or SP18 closure.

### SP07 DS4 Q4_0 head decode primitive — October 14, 2026

The previously reference-only `ds4_qwen4_cuda.cuh::matvec_q4` is now imported
into `kernels/cuda/ds4_spark_q4_decode.cuh`, with C17 span admission and a CUDA
entry in `cuda_ds4_q4_decode.h` / `ds4_q4_decode.cu`. It preserves four output
warps, four code bytes per lane, paired low/high nibbles, eight-value dot order,
F16 block scales, K traversal, XOR reduction and row1/2/4/8 specialization.
BF16 input/stride, optional BF16 output and an immutable guard adapt LIE loans.
It requires original Q4_0 weights; it does not requantize the stock Q8 head.

Host geometry, bounds, alias, alignment, stride, output type and guard checks
pass normally and under ASan/UBSan. Evidence R49 records source function and
candidate hashes. The CUDA target is present but has not yet been compiled or
numerically qualified. It is not yet linked into the model dispatcher: Q4
prefill and complete loader/owner admission remain necessary before selecting
an actual Q4 head. Existing dense type refusal is deliberately retained until
those consumers exist. No new model support, speedup or checklist closure is
claimed; stock-Q2 inference and .156 remain unchanged.

### SP07 Q4_0 prefill consumer primitive — October 14, 2026

`cuda_ds4_dense_prefill_contract.c` and `ds4_spark_dense_prefill.cu` now accept
Q4_0 original rows for the donor `dense_blas` fallback: low/high nibble decode,
signed F16 scale, bounded64-MiB F32 weight tiles and pedantic F32 GEMM. Both
precision modes use this source fallback; no Q8 component decomposition or
permanent requantization is substituted. Existing Q8/F16 dispatch is unchanged.

The Q4 decode loader also now handles BF16 input/stride with only2-byte
alignment: aligned rows retain vector loads, other rows load four BF16 values
individually without changing dot/reduction order. This closes a mismatch
between R49's permitted spans and its initial8-byte vector load.

Both host admission fixtures pass normally and under ASan/UBSan. The existing
CUDA dense oracle is extended for signed Q4 scales, weight-tile crossing,
2048-row prefill and decode rows1/2/3/4/5/8 with odd strides, BF16/F32 output,
guards and input immutability. Those CUDA cases are prepared, not executed.
Evidence `evidence/qwen38-ds4-q4-prefill-import-20261014-r50/verification.json`.
Model owner/loader/common-dispatch integration and CUDA qualification remain
open; the Q4 model-admission refusal and stock-Q2 defaults remain unchanged.

### Merge handoff — October 14, 2026

Owner requested a development freeze until this branch is merged into develop.
The pending Q4 patch connects original Q4 decode (rows 1–8) and bounded dense
prefill (rows >=32) to the common linear dispatcher, reserves scratch and owns
the cuBLAS handle with retryable retirement. Operand admission is separate from
bound-resource admission; profile labels distinguish both Q4 paths. Model loader
Q4 refusal remains: this checkpoint does not enable Q4 models. CUDA compilation
and numerical qualification of these new paths remain outstanding.

Eight focused CPU contract/lifecycle fixtures pass normally and with ASan/UBSan
(LSan disabled). The historical packing fixture needed explicit packing-kind
initialization; the handle retirement fixture needed a synthetic source owner.
The initial failed test and final passing logs are retained under
`evidence/qwen38-merge-preparation-20261014/`. These are not GPU evidence.

The accepted historical stock default remains PP 1124.2585 / TG 27.7786 tok/s;
retained HC-Q8 decode candidate PP 1124.9277 / TG 29.2011 remains default-off.
The paired 1536-token continuation result (+0.0298077% conditional PPL) does not
close the observed free-generation SPSC correctness issue. The donor 49 tok/s
recipe uses different healed top5 weights and MTP; no performance parity claimed.
SP12/SP16/SP17/SP18 remain open in the existing roadmap. No deployment or model
benchmark was performed for this handoff; .156 remains frozen.

A merge-tree probe against develop at
`606d78996e6638e5f45b489cab25cddef5aeddcc` finds 17 conflicted files.
The branch must undergo conflict resolution and integration validation before
merge acceptance. No branch was merged, rebased, pushed or published.
