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
