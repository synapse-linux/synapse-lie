<!-- SPDX-License-Identifier: MIT -->
# Q2 activation-fragment LDS liveness — R171–R174

The store-only specialization is numerically qualified. Its small positive
skew-routing means remain retained for actual-model confirmation; it is not
selected by the model or normal product yet. Complete-operator measurements
remain sensitive to position within each balanced pair. No minimum percentage
is used to discard a small improvement, and no model throughput gain is inferred.

|Calls/arm|Routing|Native ms|Live-store ms|Latency difference|Favorable pairs|
|---|---|---:|---:|---:|---:|
|8|Uniform40/expert|2.858260|2.860156|+0.0663%|3/6|
|8|Sparse/skewed|2.827711|2.822834|-0.1724%|3/6|
|64|Uniform40/expert|2.881468|2.882312|+0.0293%|3/6|
|64|Sparse/skewed|2.880826|2.878880|-0.0676%|3/6|

Both protocols use the same immutable kernels, synthetic encoded Q2_K weights,
input/map distributions and two conditioning calls per arm. Each has two warmup
and six measured alternating A/B and B/A pairs per distribution. R174 changes
only complete calls per timing arm from 8 to 64; it does not change any
`synapse-lie-bench` option or measurement contract. Every sample remains retained.

## Source liveness and numerical contract

The selected original Q2-down shape is M2560, logical K640 with physical K768,
BM128/BN48/BK2 and 256 threads. The native compute loop already skips wholly
dead 16-token fragments, while activation stores were still written for the
whole 48-token tile. The candidate changes only the once-computed store slot:

```
store the activation quarter if token_in_tile < live_token_fragments * 16
```

This is deliberately a fragment bound. A `token < bucket_rows` shortcut would
omit zero values still read by the last live WMMA fragment on non-padded bounds.
The CPU index proof covers 2,993 bucket/tile configurations through 512 rows,
rejects that shortcut in 480 configurations and preserves 30,720 required
zero-padding slots. Every source-level compute reader has exactly one retained
writer. In the actual scaled-half API, the epilogue uses at most the first
4 KiB LDS; the activation plane starts at byte 12,288, so it cannot read the
omitted activation region later. The wrappers keep the literal null alternate
output pointer that binds this reached epilogue. No cross-wave barrier is removed.

|Source activation stores per CTA/K64 stage|Native bytes|Candidate bytes|
|---|---:|---:|
|One live16-token fragment|6144|2048|
|Two live fragments|6144|4096|
|Three live fragments|6144|6144|

The static LDS allocation remains 18,560 bytes. These are source-store counts,
not measured memory bandwidth. Original code loading, affine/palette evaluation,
F16 rounding, K16 WMMA order, input masks and output slot ownership remain exact.
No rejected paired raw-code transport is combined with this change.

C17 owns the common exact-down diagnostic eligibility and unchanged binding/grid
plan. The older paired-code eligibility entry delegates to the common gate for
compatibility. The new HIP entry is compiled only by the standalone gfx1151
qualifier under `LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC=1`. The private numerical-template
parameter is false by default and mutually exclusive with paired-code delivery.
There is no shared-executor or model selector yet.

## Loaded code and complete-output qualification

The physically retained selected parent object supplies all 42 identical GPU
function bodies and kernel metadata dictionaries. One candidate is added.
Native and candidate both use 96 VGPR, 38 SGPR, 18,560 bytes LDS and zero private
bytes. All 43 device bodies and complete kernel ABI metadata are identical
between the 8-call and 64-call qualification binaries. Static resources do not
establish achieved occupancy or a cause for the timing differences.

Four normal/ASan/UBSan tests check common C17 eligibility, the compatibility
entry and unchanged original host dispatch. The CPU liveness and protocol
fixtures are visibly separate from GPU execution and original-weight inference.
The complete reviewer has a positive CPU protocol fixture plus 17 primitive
and three whole-protocol deliberate failures, including bad non-padded bounds,
missing cases, wrong unaligned offsets, equal poison/NaN and a nonzero zero-case.

Each actual GPU run verifies 33 complete native/candidate output-array pairs,
1,056 independently decoded synthetic-weight FP64 witnesses, three changed-input
graph replays, 112 invalid refusals, input/map immutability and guarded required
stores. The three explicit non-padded descriptors are:

|Counts|Bounds|Purpose|
|---|---|---|
|1,17,33|0,1,18,51|Partial live16-fragments with zero padding|
|47,49|0,47,96|Non-padded boundary and unaligned output|
|15,31|0,15,46|Independent complete zero-input output check|

All required outputs must be finite and written. Zero-input output is checked
over the entire active array, allowing the original signed zero. A matching
unwritten buffer in both arms cannot pass.

## Timing order and remaining admission

The candidate wins only when first in the pair in both distributions/cohorts:

|Calls/arm|Routing|Candidate second, A/B|Candidate first, B/A|
|---|---|---:|---:|
|8|Uniform40/expert|+0.8307%|-0.6922%|
|8|Sparse/skewed|+0.5132%|-0.8500%|
|64|Uniform40/expert|+0.2653%|-0.2062%|
|64|Sparse/skewed|+0.2469%|-0.3830%|

The balanced means preserve the small skew-routing signal; pair-position
correlation is larger than that signal. A descriptive two-factor log-latency
estimate and its residual standard error are retained in the portable record.
This does not identify clocks, caches, bandwidth or any other causal mechanism.
The results do not yet establish an original-model throughput improvement or
universal no-regression. The next gate is an opt-in ordinary non-MTP prefill
caller in the shared executor, followed by matched original-model PP2048/TG128
corpus walks and actual launch/exclusion traces. MTP optimization stays paused.
The selected R165 product remains unchanged during that investigation.

## Collection and closure

Both fixture/reviewer/launcher sequences exit 0, with 20 verified artifacts per
run and identical fresh local full reviews. Each local replay reads all
1,903,382,658 compared bytes per arm, all 33 pairs and all 1,056 witnesses.
R172's complete 2,038,240,371-byte compressed archive was collected locally.
R174's fresh archive SHA is identical, so its local path reuses those immutable
complete bytes by hardlink after full SHA verification. No output was inferred
or regenerated. CPU replay peaks are 93.125 C and 93.375 C under the 98 C margin.
Two independent owned PID/start/group scans per window are empty, KFD is empty,
model metadata is unchanged and each registry release matches. Standing
original-FD/GLM-off waivers apply without a held-five-FD claim. No original model
inference/payload/hash/conversion, remote build/install/tuning, foreign cleanup
or future grant. Model quality, HTTP, 256K/concurrency admission and the overall
2300 PP / 37 AR objectives remain open.

8-call plan `6bd8d590c522f40ca875b51d0d50bb72df12d1cded06d787629225d87dc0edae`; strong
`f87c833af00a9ef20a26c50858313331a6fbbe4ad584fe733111a6f368c8d0e5`; release
`018e0ce45894bab3607ed048b26da8e43c25ca41fcb3b85d376b0a615e7ef048`.

64-call plan `6471521ff6c2741ce9cf5ffdb21c155e041cc815e1a74ff0e2dc6d86af17a7c2`; strong
`2dc4ad3ae828fb73216b9daa16381f59b78f184e88794e4c6b3632dcab5437a7`; release
`401b08d9f97bc8a4fe31a6d9995e4a4e2edaec685a62c161139d63313ed13ac2`.

[Portable qualification](../../../../../development/validation/qwen-q2-live-act-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r171-q2-live-act/`,
`r172-q2-live-act/`, `r173-q2-live-act-confirm/`, `r174-q2-live-act-confirm/`.


## Later shared-caller build: R175

The opt-in diagnostic is now wired through the same bench/server executor.
Explicit ordinary non-MTP session semantics reach a common C17 gate for exactly
2048rows and the qualified original Q2-down shape. All other callers retain
native defaults. The diagnostic compile option and runtime override both default
off; the normal R165 product is unchanged. All four signature compositions and
normal/ASan/UBSan host gates pass. All1234parent GPU functions remain identical;
one exact R173-qualified body is added, and both frontends share its HIP fatbin.
This closes source/build binding only. Actual-model launch, unchanged MTP route
and matched model throughput remain unverified before normal admission.
[Integration record](../../../../../development/validation/qwen-q2-live-act-model-integration-2026-10-21.json).


## Later original-model gate: R176

[The completed matched model comparison](Q2-LIVE-ACT-MODEL.md) verifies39jobs,
48actual ordinary-prefill candidate launches and48native/0candidate MTP calls,
exact outputs,126hashes,local replay and external closure. PP means are negative
at2K/4K/8K and+0.029%at6K. The smallpositive cell and every sample stay retained;
the candidate remains diagnostic-only and normal R165 is unchanged. No artificial
benchmark-context selector is introduced; broader P04 work remains open.
