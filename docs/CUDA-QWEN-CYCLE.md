<!-- SPDX-License-Identifier: MIT -->
# Original pending cycle in the native Qwen model

The following984-field result is numerical qualification for the stated fixture.
Whole-path algorithm and execution parity remain open. The owner requires the
[algorithm parity gate](ALGORITHM-PARITY.md) before another performance
comparison; matching outputs cannot promote that gate.

## Subsequent original prompt pool/window restoration — 2026-10-05

Runtime checkpoint1f4cbe1 passes all1944 numerical fields/2,825,683,824 bytes
without changing their preceding values, and the complete19200-record prompt
dispatch trace matches original byte for byte. All64 pieces/12 attention layers
perform768 whole-piece pool calls and6144 windows each of score/select/attention,
same order, actual device positions, rows and context ends. All256 complete
logits/device samples/IDs and final pending metadata agree at128K/C1/KV8/no MTP.
This addresses prompt pooling/window bounds for the stated fixture. Decode
attention multi tables, PLE read-ahead and wider stage/shape reviews remain;
whole algorithm/performance gates stay open. Captures exclude throughput.
[Complete original dispatch and numerical receipt](ALGORITHM-PARITY.md).

## Subsequent original QSA selector integration — 2026-10-05

Runtime checkpoint2df8c5b passes the complete SDK/actual-model campaign.
All1944 whole fields/2,825,683,824 bytes match unchanged TensorFold at physical
prompt131072/output256/cap262144/chunk2048/KV8/C1/I/O16/no MTP. All1848
preceding fields retain their values;96 new fields capture QSA scores, IDs,
counts and sparse flags at first/final decode in all12 attention layers.
Every3060 decode selection uses original TB8192/16warp dispatch. All256 full
logits/device samples/output IDs and final pending metadata agree. Both arms'
prefill bounds are retained explicitly: native whole-piece-end, original
window-end. Pool placement and the other whole-path algorithm reviews remain
open. Diagnostic waits exclude timing; older timings below are not measurements
of this new SDK. [Complete evidence and remaining work](ALGORITHM-PARITY.md).

## Subsequent output-slice boundary restoration — 2026-10-05

Runtime checkpoint32a5209 restores FP32 output slices to the original HC
consumer and passes a new actual-model numerical campaign: all1848 complete
fields/2,822,338,080 bytes match unchanged TensorFold. The previous984 fields
retain identical values;864 new fields cover projection inputs, all eight slices
and HC inputs/outputs for every48 layers in first/final decode rounds. Every
12240 handoff is checked; all256 full logits/device samples/IDs and final pending
metadata agree. Physical prompt131072/output256/cap262144/chunk2048/KV8/C1,
no MTP. Capture waits exclude throughput, so the older timings below describe
the preceding SDK. Whole-path algorithm parity and model GPU fault/replay remain
open. [Restoration, complete evidence and remaining gates](ALGORITHM-PARITY.md).

## Completed uninstrumented performance controls — 2026-10-05

R2/capsuled8c2b3ede4e98399 completes0. The unchanged native SDK's full four
R1 trials are explicitly retained by SHA; fresh original R2 has one warmup and
three measured trials from cold admission, with30000ms idle between requests.
Every one of the eight complete256-ID sequences matches the exact model gate;
all original requests report cached0. Callback timings and summaries are
independently recomputed by `tools/tensorfold-cycle-report.py` before export.

| Backend | Median PP token/s | Median AR TG token/s | Median TTFT s | Resident load s |
|---|---:|---:|---:|---:|
| Native C, original-pending | 1873.720794 | 27.487963 | 69.952791 | 139.679341 |
| Original TensorFold v0.6.1 | 2351.545737 | 32.313073 | 55.738656 | 23.657396 |

Physical prompt131072/output256/cap262144, chunk2048/KV8, C1, temperature0,
seed1234, no MTP; native one inference owner and16 fixed I/O workers, with no
new inference thread/compute stream. PP uses time to first sample, TG the255
first-to-last intervals; load is outside TTFT. Warmups are excluded from medians.
Native/original median ratios are0.796804 PP and0.850676 TG: numerical parity
passes, observed performance parity does not. This pairing cannot establish
stable or causal differences: native R1 is retained, original R2 has cooling
pauses, arm order is fixed and filesystem/thermal history is uncontrolled.

[Every trial and methodology](benchmarks/2026-10-05/model-cycle/performance/README.md),
[CSV](benchmarks/2026-10-05/model-cycle/performance/trials.csv),
[SVG](benchmarks/2026-10-05/model-cycle/performance/comparison.svg),
[PNG](benchmarks/2026-10-05/model-cycle/performance/comparison.png),
[immutable terminal receipt](benchmarks/2026-10-05/model-cycle/performance-qualified.json).

Reproduce the local report from transported terminal metadata, without GPU work:

```sh
python3 -B tools/tensorfold-cycle-report.py \
  --model evidence/dgx-qwen-cycle-model-parity-read-r2-terminal-01/raw \
  --performance evidence/dgx-qwen-cycle-performance-read-r2-terminal-01/raw \
  --output evidence/qwen-cycle-performance-report
```

The output must be a new directory. The exporter checks the exact model/source/
prompt binding, all eight256-output witnesses, original cached0 and recomputed
callback timings before producing CSV, Markdown, JSON and SVG/PNG plots.

Supervisor102911/start90306805 is absent; actual launcher reaped0. All retained
source/artifact/failure/reference STOP/configuration and free-GPU postflight
checks pass. Native/original successful controls have no thermal violations;
minimum firmware margins6/10C and peak GPU79/78C. R1 stop remains125/owned137.
The opt-in `--gdn-flow original` path is numerically qualified for this fixture;
the eager default stays while performance acceptance and model-level GPU fault/
replay remain open. This result supplies no MTP, vision, multi-request batch,
other-context or complete-conversion qualification.

## Actual model numerical result — 2026-10-05

The numerical gate below passes. Performance R1 subsequently retains125:
native four trials0; original warmup/two measured trials complete, then the
existing monitor retires its owned container137 at firmware margin5C/GPU80C,
fan12/12. Supervisor80546/start90207135 is absent; all postflight checks pass.
R2/capsuled8c2b3ede4e98399 preserves that failure and the complete immutable
native control, reruns all four original trials from cold admission and adds
30000ms idle between requests. It changes no engine, numerical parameter,
fan, clock or power/thermal limit. The unmatched thermal history is explicit;
these measurements cannot establish a stable performance or reactive gain.
[Retained stop/retry receipt](benchmarks/2026-10-05/model-cycle/thermal-preparation.json).
R2 subsequently completes0; every full timing value is recorded above.

R2/capsule12932e54437d80dd completes0 for observer build, native and unchanged
original model. At physical prompt131072/output256/cap262144/chunk2048/KV8,
C1/I/O16/temperature0/seed1234/no MTP, all984 complete fields match exactly:
2,808,749,856 bytes including436 pending fields, 256 complete BF16 vocabulary
rows of248320 values, all256 output IDs and actual8-byte device token/status
samples (every status0). Final pending metadata also agrees at accepted255,
position131327, selected recurrent bank0 and request-relative scratch parity1.
Original actual physical parity starts1 after warmup and ends0; all255 original
kept frontiers are checked, and no original state is reset for diagnostics.
[Immutable model receipt](benchmarks/2026-10-05/model-cycle/model-qualified.json),
[complete field inventory](benchmarks/2026-10-05/model-cycle/model-fields.json).

Supervisor69856/start90161854 is absent, actual launcher reaped0. Source,
SDK/artifact, retained failure and reference STOP/configuration checks all pass;
GPU is free at postflight. The original numerical source and native SDK remain
unchanged. This qualifies the explicitly selected C1 pending model path for
this exact fixture, not model-level GPU fault/replay, all context lengths,
MTP/vision, concurrency or complete conversion. Capture timings are invalid.
The subsequent uninstrumented R1 thermal stop and complete cooled R2 controls
are reported above, retaining one warmup/three measured128K trials per backend.

The complete standalone cycle gate now passes ordinary and all four CUDA
sanitizers, each covering eight geometries/72 rounds/1,032 whole fields and
11,305,173,984 exact bytes. All46 R8 arms finish0, its supervisor has retired,
and every preservation/reference STOP/free-GPU postflight check passes.
[Immutable receipt](benchmarks/2026-10-05/model-cycle/cycle-qualified.json).
Selected-model R1 retains125: observer-build/native arms0, original diagnostic
assertion1 because its absolute scratch-parity assumption ignored upstream's
synthetic warmup. Its supervisor retired and all postflight checks passed.
R2/capsule12932e54437d80dd preserves the failed result, sources and native
diagnostic. Only the original read-only observer changes: it records actual
initial/final physical bank labels, checks every255 acceptance and compares
request-relative parity, without resetting or modifying the original engine.
All984 field bytes and both live banks remain in the comparison. Host controls
exercise both initial labels and refuse eight malformed observer admissions;
these are diagnostic checks, not model evidence.
[Immutable preparation/failure receipt](benchmarks/2026-10-05/model-cycle/warm-bank-preparation.json).
That R2 preparation checkpoint is superseded by the complete numerical and
timing-control results above. Broader performance acceptance remains open.

The additive `lie_cuda_qwen_cycle_create/plan`, session cycle constructor and
execution cycle constructor select the original C1 pending-fold decode path.
`cuda_qwen_graph` binds actual per-layer model weights and state to the complete
HC1 → input QMM → front/tree/back → output QMM → HC2 → MoE composition.
The old eager constructors remain unchanged; `synapse-lie-bench --gdn-flow
original` explicitly selects the new path and records `original-pending` in
its plan/run JSONL. The default stays eager pending complete model qualification.

The state owner allocates/pins the cycle, both per-layer pending K/V/G/B banks,
all-layer projections P, host metadata/tables and its completion storage before
inference. Device/pinned/metadata plans charge those separate allocations.
Capacity currently follows `max_rows`, including prompt chunk capacity; no
working-set or throughput improvement is claimed. There is no per-round
allocation, new compute stream, HTTP dependency or inference worker.

Prompt chunks keep the previously qualified original chain and candidate-bank
acceptance. The first decode freezes the selected recurrent/convolution bank
from the last prompt. Each subsequent tree folds preceding accepted rows into
that same selected recurrent state. Acceptance shifts convolution with frozen
counts, retains the current rows in the pending scratch bank, and flips only
scratch parity and PLE candidate parity. Recurrent/convolution selection stays
independent of the alternating PLE view. Full re-prefill after pending decode
is refused before numerical submission; original mixed-round continuation and
cross-sequence batching are not supplied by this C1 constructor.

Decode acceptance enters state `COMMITTING`, preserving the old position/history.
The shared session arms its existing completion bridge and reports `WAIT_GPU`;
advance observes actual completion before publishing `IDLE` and the accepted
frontier. Shared generation samples/resolves once and retains its token/output
credit through that wait. Cancellation after commit admission suppresses token
delivery but completes the actual accepted input; it never rolls back an
in-place fold/commit. Uncertain work poisons the owner and retains resources
until actual drain. A rejected bind before device-ticket adoption also retires
its orphaned core cohort after drain.

The nine focused CPU fixtures pass in GCC Debug, Clang Release and
ASan/UBSan/LSan: complete linear-cycle binding/order, stale/canonical/alias
refusals, nine partial submissions, state lifecycle, session/execution and
shared generator/benchmark. These fixtures never execute CPU model arithmetic.
The sanitizer's first sandboxed invocation failed because LeakSanitizer cannot
operate under ptrace; the identical suite outside that monitor passes with leak
checking enabled. Preparation failures and actual exit codes remain under
`evidence/qwen-cycle-integration-host-r1` through `host-r5`.

Private `.158` model build R1 retains exit125 for omitted pre-existing tree
source files. R2 includes those unchanged, qualified sources and completes
the full SM121 model/client build and nine ARM64 CPU tests with exit0 in its own
persistent directory. It binds 89 artifacts, including native bench SHA256
382a2105212e9d2b4d6255286eaf4a20e0d50eaa38ffea813803d54b4a1fbf8e.
Its source manifest is
f5e67c148dcb45649cfe33c0f8a266aae1da84a533c329ac3649e325330e3c8a.
The additional current-fixture ARM64 campaign, capsule14ac115ea593ad01,
passes nine Release and nine ASan/UBSan/LSan tests, with CUDA devices hidden.
Only a private graph fixture differs in its copied test source; every numerical
SDK artifact remains read-only and unchanged. Both supervisors have retired.
No old source,
artifact, reference service or other worktree is modified. Existing numerical
kernels are identical to the selected prefill baseline; new composition and
observation code remain unqualified until the new model gate passes.

The prepared full-model diagnostic retains all preceding 548 witnesses and adds
selected/other recurrent state, convolution, retained P, live rows of both K/V/G/B
banks and shared Q/Y/OUT/XS at the final accepted pending frontier. The intended
comparison is 984 complete fields, all 256 full BF16 vocabulary rows and device
sample IDs, at physical prompt131072/output256/cap262144, chunk2048, KV8,
I/O16, temperature0/seed1234 and no MTP. Diagnostic waits invalidate performance
measurements. Actual model, CUDA sanitizer/capture/fault and stable PP/TG gates
remain open; preceding performance values do not qualify this new source.

The initial full-model controller was prepared as capsule `32ceed6370e0db04`;
its original observer failure and corrected R2 are described above.
It checks that the SDK's cycle sources match the independently qualified cycle,
then compares all 984 fields, pending metadata, 256 output IDs and all 256 actual
8-byte device token/status records. It uses a separately linked diagnostic and
leaves the SDK and its uninstrumented client read-only. It cannot run before the
SDK/current ARM64 fixtures and all five complete R8 numerical controls pass and their supervisors
retire. These are admission requirements, not completed model evidence.
R5 retained125 before any numerical kernel: the diagnostic ABI Python sibling
was omitted from its capsule. The upload entry now refuses omitted explicit
`__file__` sibling imports before network/archive creation. R6 includes both
diagnostic siblings, retains the failed attempt and every artifact, and changes
no C17/kernel/input/field bytes. R6 completes ordinary/memcheck/initcheck, then retains125 after racecheck
exhausts diagnostic process memory (arm9, OOMKilled true, no controller signals).
R7 capsule83fee4510f9f62a1 retains those three complete controls and runs all
eight racecheck and eight synccheck geometries in fresh processes. Every
nine-round case body, event gate, numerical kernel, original input and full
field inventory remains unchanged. The worst 36-layer/NV48 case runs first.
Whole-field aggregation requires all eight unique partitions and matching
original compiler/source identities; ten malformed metadata controls refuse.
R7 also retains125 after its single large racecheck process is OOM-killed.
R8 capsule6f9713bd203cc65f changes only diagnostic GPU validation: a fixed-grid
opaque byte comparator replaces the PyTorch reduction temporary. The complete
case body excluding that validator matches by AST; C17 runtime/model kernels,
inputs and every numerical field remain unchanged. The comparator first passes
ordinary/memcheck/initcheck/racecheck/synccheck positives, boundary corruption
and OR-retention controls. R8 then reruns all five complete modes in eight
fresh-process geometries each. The large36-layer/NV48 racecheck now finishes0,
matching all129 fields. Remaining modes/model/performance gates remain open.

The subsequent performance controller, capsule `0f9cd2d7e0926838`, is prepared
for the retired successful R2 gate, with the same 131072-token prompt and
256 AR outputs. Each backend loads its
weights once, runs one warmup and three measured fresh-session trials at C1,
with chunk2048/KV8/temperature0/seed1234 and no MTP. Native selects
`--gdn-flow original`, device sampling and 16 I/O workers. Every full output
sequence must still match the numerical gate. PP is 131072 divided by time to
the first sample; TG is 255 divided by the first-to-last output interval.
The report preserves each timing and min/median/max/standard deviation, plus
native/original median ratios. Its separate parser validates the recorded token
callback timestamps and derives TTFT from the actual first timestamp; the
original record has no separate `ttft_ns` key. Both preceding real record schemas
pass, and six corrupted count/order/frontier controls refuse. This parser check
adds no model or performance measurement. Fixed native-first arm order and uncontrolled
filesystem/thermal history remain limitations. Neither this planned C1 pair
nor CPU lifetime tests establish a reactive speedup or complete conversion.
[Previous source-bound preparation](benchmarks/2026-10-05/model-cycle/qualification-preparation.json),
[completed SDK/ARM64 and current capsule bindings](benchmarks/2026-10-05/model-cycle/sdk-arm64.json).

Numerical provenance remains the pinned TensorFold v0.6.1 path
17c73e189f5e6a5304cda7ea37f086f9c49b4788 and its MIT/Apache notices.
This increment adds C17 ownership/composition and observation-only CUDA finite
checks. MTP/vision belong to the separate fork.
