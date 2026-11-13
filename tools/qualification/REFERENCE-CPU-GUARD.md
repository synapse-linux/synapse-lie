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
