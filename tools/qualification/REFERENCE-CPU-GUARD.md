<!-- SPDX-License-Identifier: MIT -->
# Independent reference: refuse CPU graph execution

`reference_cpu_guard.c` is a standalone C17 diagnostic helper, not a LIE engine
or production dependency. It is qualified against the independently fetched
MIT [compatibility fork](https://github.com/holden093/llama.cpp-qwen3.8-flash-next)
at `3691444dfbfe3e18c3e483ef8188068c30f905a0`, GGML backend API 2.
The helper includes that pinned source's internal backend interface. A new
source version needs a new compatibility review; the API number alone is not
proof of source compatibility.

Call `lie_reference_cpu_guard_install()` after registering all backends and
before creating any backend, model or context. Installation requires exactly
one CPU device and refuses a second installation. In this one-shot process,
do not register further devices, create unguarded CPU streams directly, or
call CPU compute entrypoints outside the reference's qualified factory routes.
There is no uninstall operation. `lie_reference_cpu_guard_intact()` verifies
the registered CPU device and its initialization hook remain unchanged.

Every factory-created CPU stream receives refusing callbacks for direct and
planned graph execution. They return `GGML_STATUS_FAILED` before calling any
original compute function. The scheduler propagates this failure. No operation
is relabeled as a view, skipped with success, or replaced with dummy outputs.
Host allocations and tensor transfers are retained. This is stronger than the
CPU abort callback, which the inspected reference invokes after computation.
It changes no upstream arithmetic.

The synthetic fixture exercises both device/type factory routes, synchronous,
asynchronous, planned and scheduled execution, and repeated installation.
Output sentinels remain unchanged after all refused add/matrix graphs; tensor
set/get still works. Neither the fixture nor the helper opens model weights or
performs a model forward. Normal and ASan/UBSan runs pass with default
LeakSanitizer. The new C17 sources are instrumented; the separately verified
third-party shared libraries are not.

The initial sandbox run compiled successfully but default LeakSanitizer
refused its ptrace environment. That actual failure remains retained. The same
fixture then passes outside ptrace, without disabling leak detection.
[Executed checks and exact source bindings](../../docs/development/validation/mini-reference-cpu-guard-r1010-2026-11-13.json).

To rebuild against the retained, source-verified **CPU-only** metadata build,
run from the worktree root. Keep the upstream source/library paths at the
qualified pin; this does not download or build a new reference:

```sh
ref=evidence/mini-independent-reference-admission-20261113-r1009
out=evidence/reference-cpu-guard-recheck
mkdir -m 700 "$out"
cc -std=c17 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -O2 \
  -I "$ref/full-source/ggml/include" -I "$ref/full-source/ggml/src" \
  tools/qualification/reference_cpu_guard.c \
  tools/qualification/test-reference-cpu-guard.c \
  "$ref/build-metadata/bin/libggml.so" \
  "$ref/build-metadata/bin/libggml-base.so" \
  -Wl,-rpath,"$PWD/$ref/build-metadata/bin" -o "$out/test"
python3 tools/thermal-run.py --output "$out/thermal" --timeout 120 \
  --limit-c 98 -- "$PWD/$out/test"
```

For the instrumented build, replace `-O2` with
`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`, use a fresh output
directory and retain default LeakSanitizer. A ptrace-related LSan refusal is a
failed execution, not a pass and not a reason to disable leak detection.

This does not qualify HIP support, actual graph placement, weight loading,
memory fit, numerical equivalence, MTP or task quality. An independent GPU
comparison must bind the unchanged original weights/input and fail on any CPU
graph refusal; it must not fall back to CPU or treat metadata admission as
inference. No such GPU admission is created by these checks.

## Same-case target-logit client

`reference-prefix-logits.c` consumes the existing private frontier-case JSON and
its exact SHA256. Its input-only mode is `--check-input CASE SHA256`; the normal
form is `MODEL CASE SHA256 OUTPUT_DIRECTORY`. CLI output contains status,
counts and hashes, never prompt text, token IDs or generated text.

The intended GPU execution fixes native RoPE, context262144, chunk2048 and F16
K/V. It processes the prompt in chunks, then teacher-forces each accepted prefix
token with one target forward, matching the existing LIE capture's state
construction. It does not sample, call an MTP predictor, restore an HTTP cache
or claim to replay the old request's entropy. The independent loader uses the
unchanged original GGUF via read-only mmap and lazy PLE row reads; it does not
convert or replace the model. The input embedding's buffer placement is
explicitly GPU. All CPU graph execution still refuses.

The private output directory is newly created with mode0700. A successful run
writes only the final finite `target-logits.f32` row and status metadata, not a
generated answer. Partial/error artifacts remain failures; consumers must check
the actual process exit and final metadata before reading a row as evidence.

Normal and ASan/UBSan builds pass17synthetic input checks, the actual saved
4633+963case input check, and a CPU-only capability refusal before opening the
model path. Two focused CTests pass with default LeakSanitizer. These are
compiled parser/capability checks against CPU-only reference libraries, not an
independent model or GPU result. The later R1016/R1017 target execution below
records HIP runtime binding and actual logits separately; these CPU checks alone
do not establish them.
[Executed client checks](../../docs/development/validation/mini-independent-reference-client-r1012-2026-11-13.json).

## Full-capacity compute reservation

The first actual independent model attempt loads the original weights but fails
to create its context: worst-case compute PP reservation requests81933.35MiB.
No target logits are produced. The native SDK7.2.4 build, portable ROCm10 loader
binding and clean retirement are qualified separately; this does not make the
numerical comparison pass.
[Actual failed attempt](../../docs/development/validation/mini-independent-prefix-context-r1014-2026-11-13.json).

`reference-demand-compute.patch` is a prepared, explicit diagnostic-only change
for that pinned reference. With `LIE_REFERENCE_DEMAND_COMPUTE_RESERVATION=1`,
it preserves full KV setup and fusion probes, then defers worst-case scratch
reservation to the original actual-batch graph allocator. Context, chunk,
numerical graph, weights and precision are retained. The default build does
not enable the branch. Removing the insertion restores the original source
exactly. R1015 qualifies host syntax only. R1016 then applies the patch to a
separate diagnostic HIP library; all seven build/link/refusal/input commands,
source review and 3,913 collected hashes pass. This is not LIE production.

R1017 completes the three unchanged original-weight target-prefix cases with
that library under ROCm10. All input checks, model processes, independent
review, 45 collected hashes and external retirement pass; CPU neural graphs
remain zero. Context262144, chunk2048, native RoPE and F16 KV are retained.
The numerical comparison corroborates selected conditional EOS behavior but
finds raw-logit differences; it does not establish complete arithmetic
equivalence, the original HTTP/cache/entropy trajectory or a quality fix.
Default-LSan/ASan/UBSan qualification remains scoped to the C17 parser/guard
fixtures, not instrumentation of all third-party HIP libraries.
[Executed build](../../docs/development/validation/mini-independent-demand-build-r1016-2026-11-13.json),
[actual target comparisons and limits](../../docs/development/validation/mini-independent-prefix-logits-r1017-2026-11-13.json).
[Preparation evidence and remaining gates](../../docs/development/validation/mini-reference-demand-compute-r1015-2026-11-13.json).

## Matched activation-frontier observation

`LIE_QUAL_ACTIVATION_TRACE=1` is a compile-time diagnostic opt-in for the two
existing qualification clients. It adds no production CLI, backend dependency
or numerical kernel variant. The LIE client uses the existing borrowed-row
activation observer; the independent client uses the pinned GGML evaluation
callback. Both use `activation_frontier_trace.c` to validate row geometry,
position, finite values, uniqueness, byte budget and completion. The writer
consumes each borrowed row synchronously. Writer refusal or reentry leaves the
capture failed; partial rows cannot become a complete capture.

The observed position is 2047, the last token of the first 2048-token prompt
batch. The entire original case still completes: 4633 prompt tokens followed
by 963 teacher-forced tokens at context262144/native RoPE/F16 KV. Each of the
48 layers contributes one projected attention row and four completed HC FFN
residual branches. These are raw private F32 rows, not branch averages, output
text or a performance measurement. Subsequent LIE diagnostic MTP arms retain
their original behavior; they do not contribute activation rows.

The GGML selector is specific to the recorded source and original model. Its
`attn_output` name also appears on the internal GDN result `[128,48,T,1]` in
`delta-net-base.cpp`. That is not the projected `[hidden,T]` endpoint in
`qwen4exp.cpp`. Exact source-generated view aliases and that internal GDN node
are not selected for observation; their computations still execute normally.
The selector never flattens an internal tensor into a purported projected row.
Unexpected endpoint types/shapes and incomplete or duplicate layer rows fail.
Closed failure metadata records only endpoint enums, dtype, shape and strides.

R1019/R1020 preserve the initial selector refusals and actual exit codes. The
valid LIE capture is retained, without rerunning it. R1021 completes the corrected
reference and all 96 paired observations. Both complete-case final logits remain
bit identical to their own unobserved baseline. This qualifies the observation
method for this case, not numerical equivalence between engines, the entire
original HTTP/cache/entropy trajectory, MTP quality or a repaired Mini task.
[Executed method, source bindings, failures and paired metrics](../../docs/development/validation/mini-activation-frontier-r1018-r1021-2026-11-13.json).

The standalone synthetic test requires only the pinned GGML metadata library;
it never opens a model, registers a GPU or executes a neural graph:

```sh
ref_source=evidence/mini-independent-reference-admission-20261113-r1009/full-source
ref_library=evidence/mini-independent-reference-admission-20261113-r1009/build-metadata/bin
out=evidence/activation-frontier-recheck
mkdir -m 700 "$out"
cc -std=c17 -O2 -Wall -Wextra -Werror \
  -I tools/qualification -I "$ref_source/ggml/include" \
  tools/qualification/activation_frontier_trace.c \
  tools/qualification/reference_activation_trace.c \
  tools/qualification/test-activation-frontier-trace.c \
  "$ref_library/libggml-base.so" -lstdc++ -lm \
  -Wl,-rpath,"$PWD/$ref_library" -o "$out/test"
python3 tools/thermal-run.py --output "$out/thermal" --timeout 120 \
  --limit-c 98 -- "$PWD/$out/test"
```

Use a fresh output directory and the sanitizer flags documented above for the
ASan/UBSan run, retaining default LeakSanitizer. Both focused CTests pass; the
third-party GGML library itself is not sanitizer-instrumented. The positive
device read is qualified separately by the actual GPU capture and its final
logit-invariance checks, rather than inferred from these synthetic tests.

## Accepted-prefix target support

`LIE_QUAL_PREFIX_SUPPORT=1` is an independent compile-time diagnostic opt-in for
`mtp-frontier-capture.c`. Before each teacher-forced accepted token, it reads the
existing target logits and evaluates the **dense full-vocabulary** sampling law:
T1/top-k20/top-p.95, neutral repeat/frequency/presence penalties, and
the resolved DRY multiplier, base, allowed length, history window and sequence
breakers from the private case. The reported generation controls identify the
profile. For the selected Mini profile the multiplier is 5.359375 and the
allowed length is 11. The bracket comparison adds one sequence breaker, `[`.
A disabled DRY penalty skips breaker compilation.
`prefix_support_trace.c` owns only CPU sampling/history bookkeeping. It never
runs a CPU neural graph, draws RNG, changes logits, masks EOS or selects a new
answer. The supplied token updates its private DRY history after evaluation.

Each private record contains the raw row SHA256, raw/DRY-adjusted rank, support
size, accepted-token probability and the declared EOS probability. It omits
physical token IDs and full per-transition vocabulary rows. The existing final
logits and post-frontier MTP diagnostic artifacts remain retained separately;
they are not removed by this trace. Support membership is necessary for a draw
from that reconstructed target distribution, but does not reproduce the original
HTTP/cache/MTP/entropy state or prove a quality repair.

The original Qwen tokenizer recognizes both the declared `im_end` EOS and
`endoftext` as stops. The diagnostic must not infer the declared EOS from the
number or ordering of stop tokens. A source-bound metadata check establishes
that the original GGUF's declared EOS encodes `im_end`; the client checks that
encoding and stop classification through the model API. Reported EOS mass is
for that declared EOS, not the sum of all stop-token probabilities. The initial
single-stop assumption is retained as a failed diagnostic, not a model failure.

The synthetic support test covers causal DRY updates, excluded tokens, EOS mass,
ties, breaker exemptions, incomplete/duplicate transitions, nonfinite rows and
sticky refusal with unchanged output. The separate client fixture invokes the
actual initialization code with synthetic metadata callbacks, including two
stop tokens, invalid encodings, callback failure and unsupported controls. No
model file or GPU is opened. Compile each normally and with ASan/UBSan, retaining
default LeakSanitizer:

```sh
out=evidence/prefix-support-recheck
mkdir -m 700 "$out"
cc -std=c17 -O2 -Wall -Wextra -Werror -I include -I tools/qualification \
  tools/qualification/prefix_support_trace.c \
  tools/qualification/test-prefix-support-trace.c \
  src/dry.c src/sampling.c src/sampling_distribution.c -lm -o "$out/test"
cc -std=c17 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
  -I include -I tools/qualification \
  tools/qualification/prefix_support_trace.c \
  tools/qualification/test-prefix-support-client.c \
  src/dry.c src/sampling.c src/sampling_distribution.c src/penalties.c \
  -Wl,--gc-sections -ljson-c -lcrypto -lm -o "$out/test-client"
```

Run under the thermal wrapper documented above. The client fixture discards the
unused diagnostic CLI sections; its only model API definitions are synthetic
metadata callbacks. These tests qualify that boundary and probability/history
handling, not original-weight inference or throughput. Actual GPU capture and
unchanged-final-logit checks require their separate frozen scope.

## First-HC operand boundary

`LIE_QUAL_LAYER0_TRACE=1` is a separate diagnostic opt-in for the same two clients.
It observes four first-HC rows at physical2047: embedding repeated over four HC
streams, grouped normalized residual, activated low-rank output and mixed stream.
The complete4633+963case still finishes. Other trace modes are compile-time
incompatible; default LIE diagnostic C tokens remain unchanged.

`layer0_wrap.c` is linked only into the private LIE client using `--wrap` for the
existing embedding, RMS, SiLU-scale, HC-down and HC-mix entries. It calls the
original numerical entry exactly once with unchanged arguments. When the first
prompt observation is active, it reads the completed last row on that entry's
own stream and records the reached source. Other calls and later layers retain
normal execution without another copy. A copy failure still attempts a drain;
a failed drain retains scratch and the stream loan for explicit retirement.
Destroy refuses to free pending scratch or a live writer. Unbind occurs even
when the prefill fails, before sequence/model retirement.

The private C17 bridge is limited to the qualified Linux LP64 HIP ABI. The actual
SDK declares `hipMemcpyDtoHAsync(void *,hipDeviceptr_t,size_t,hipStream_t)` and
`hipStreamSynchronize(hipStream_t)`; device pointers are `void *`, streams are
opaque pointers and status is four bytes. Only success0 is interpreted. These
declarations and sizes are independently checked using masked CPU syntax; the
actual readback and unchanged numerical results are qualified on GPU separately.
This is not a universal SDK binding or a new product transfer API.

`layer0_reference.c` selects canonical `hc_init`, `hc_norm-0`, `hc_mixed-0`, and
the actual completed `SiLU(scale(matmul,1/4))` node of shape320x2048 between norm
and mix. It does not read the low-rank buffer after its last consumer, when a
backend allocator might already reuse it. Strict F32 shape/stride/producer and
GPU-buffer checks remain. Later FFN/layer nodes do not become extra first-HC
rows. The CPU neural-graph refusal guard stays unconditional.

The shared C17 sink requires the four stages in order and finite exact-width
rows. Writers borrow each row only for their synchronous call. Duplicate,
incomplete, reordered, reentered or failed writes stay failed. The synthetic
fixture uses only sentinel-producing callbacks and host copies. It tests all
wrapped routes, writer/read/drain failures, pending lifetime retention and GGML
source slices; it performs no model forward:

```sh
ref_source=evidence/mini-independent-reference-admission-20261113-r1009/full-source
ref_library=evidence/mini-independent-reference-admission-20261113-r1009/build-metadata/bin
out=evidence/layer0-observer-recheck
mkdir -m 700 "$out"
cc -std=c17 -O2 -Wall -Wextra -Werror \
  -I include -I tools/qualification -I "$ref_source/ggml/include" \
  tools/qualification/layer0_trace.c tools/qualification/layer0_reference.c \
  tools/qualification/test-layer0-trace.c \
  "$ref_library/libggml-base.so" -lstdc++ -lm \
  -Wl,-rpath,"$PWD/$ref_library" -o "$out/test"
```

Run under the thermal wrapper above; repeat with ASan/UBSan and default LSan.
The test includes the wrapper source with synthetic HIP/numerical definitions;
it must not also link the actual numerical wrappers or model library. R1026's
positive device capture retains all numerical archives and each final-logit
vector bit for bit. Embedding/normalization match exactly between engines,
while the activated low-rank and mixed endpoints differ. This narrows the
interval, not the accuracy verdict or the cause of original task failures.
[Executed method and numerical limits](../../docs/development/validation/mini-layer0-operands-r1025-r1026-2026-11-13.json).

## Private first-HC precision probe

`hc_precision_probe.{h,c}` is opt-in with `LIE_QUAL_HC_PRECISION` and
`LIE_QUAL_LAYER0_TRACE`. It reuses the existing GPU F16 widening, C17 F32 matrix
runtime and GPU SiLU entry; no CPU neural arithmetic or new GPU numerical unit.
Link the three extra wrappers for `lie_hip_qwen_unquantized_f16`,
`lie_hip_qwen_hc_down_bk256_f16` and `lie_matrix_runtime_execute`. The probe owns
separate buffers via the unchanged C17 GPU resource/transfer owners and binds
only during the first full prefill. It drains the still-live model stream before
releasing transfers, matrix handles or device allocations. Failed retirement
retains unresolved owners; sticky failure never becomes a passing capture.

Before interpretation, require the asymmetric3x5 full-output GPU fixture,
corrupted-output rejection, all-bit native activation replay and unchanged
complete-case final logits. `test-hc-precision-probe.c` uses literal synthetic
callbacks, not real model arithmetic. Run it normally and with ASan/UBSan/default
LSan, linking `hc_precision_probe.c`, `src/gpu_resources.c`,
`src/gpu_transfers.c` and `src/models/qwen_blas.c`. Its stubs must not be linked
into the real GPU client. R1029 qualifies the actual GPU positive path and
captures native BK256 source31. The reference row is retained from R1026,
without a new reference execution; it is not a mathematical accuracy oracle.
[Executed method and limits](../../docs/development/validation/mini-hc-precision-r1027-r1029-2026-11-13.json).

## Observe the reference HC-down BLAS contract

With `LIE_QUAL_LAYER0_TRACE` and `LIE_QUAL_REFERENCE_HC_PRECISION`,
`reference_hc_precision.{c,h}` selects the exact first-HC MUL_MAT/SCALE producer
chain and reads each completed row before storage reuse. Both copies require
GPU storage and finite320-element rows. The original four endpoints and full
final logits must stay bit invariant. The graph/source geometry is fixed to
F16[10240,320] weights and normalized F32[10240,2048] input; no generic selector
or numerical modification is implied.

Link `hc_blas_note.c` into the private reference executable and export only
`hipblasGemmEx` and `hipblasSgemm` using `--export-dynamic-symbol`. The scoped C17
observer resolves the real function with `RTLD_NEXT`,forwards every argument
once,retains the exact status,and records types/dimensions without reading or
exporting operand addresses. The Linux LP64 enum/signature binding is qualified
against pinned SDK headers and the actual imported symbols. Other calls pass
through. Wrong-shape calls cannot satisfy the armed HC observation.

`test-reference-hc-precision.c` builds a fake provider with
`LIE_HC_FAKE_PROVIDER`,a shared consumer with `LIE_HC_FAKE_CONSUMER`,and a driver
without either macro. It tests real ELF executable/DSO interposition plus
synthetic GGML metadata/writer contracts. Every numerical callback is synthetic;
run normal and ASan/UBSan/default-LSan modes. These tests are not inference.
R1031 qualifies the real GPU binding with unchanged outputs. Its actual API
request is F16 inputs/output and at least16-bit compute;this does not establish
exclusively F16 accumulation. The raw F32 graph row is widened from the F16
output and every value is F16-representable. Treat it as a behavioral comparison,
not a mathematical accuracy oracle.
[Actual binding,results and limits](../../docs/development/validation/mini-reference-hc-precision-r1030-r1031-2026-11-13.json).
