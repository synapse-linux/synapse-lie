<!-- SPDX-License-Identifier: MIT -->
# First GLM5.3 generation

The first original-weight response is now working on .155. All45 trunk layers
run on GPU through the owned C17 session. The retained prompt is "What is 2 + 2?
Reply in English." and the model outputs `Simple: 4</think>2 + 2 = **4**`, then an original stop token.
This proves one correct short response and termination, not broad task quality,
HTTP readiness or long-context/performance qualification. Next come additional
functional cases and a separately coordinated .157 benchmark.

## Implemented and checked

| Part | Current evidence |
|---|---|
| Original GGUF admission | All1412 tensor roles/types/geometries bound; USB catalog matches recorded .157 catalog. No full payload identity claim. |
| C17 glm4 tokenizer |96 original-vocabulary cases match an independent serial merge reference and reproduce original bytes, with special recognition both enabled and disabled. |
| Parser/tokenizer/state host checks | Debug3/3 and native ASan/UBSan/LSan3/3 on .155;96 original-vocabulary comparisons also pass with sanitizers, no suppressions. |
| HIP KDA single-token operator |51 causal updates at1/2/64 heads; output, convolution history and recurrent state checked against independent double equations. Max errors7.24365e-7/0/1.06299e-7 respectively. |
| Original-format GPU projections and mHC/FFN/router |56137 independent scalar/double checks pass, GPU exit0. Recovered closure preserves outer runner1 from brief KFD teardown lag. |
| DSA operators |274387 checks pass:64 head banks, pool4, causal top512 pools plus tail through2052, original F16 latent storage and attention. GPU/runner0, release and strong closure verified. |
| C17 session lifecycle |32 synthetic checks in Debug and ASan/UBSan/LSan; every numerical mock operation returns unsupported. Cleanup, wrong owner, cancellation and poisoned session are checked without a CPU model forward. |
| Full model generation | Original USB GLM all45 trunk layers,24 prompt tokens/13 generated, correct2+2 answer and genuine stop. GPU/runner0; release/strong closure/model stats verified. No performance or HTTP qualification. |

The tokenizer stores byte strings and token-pair merge ranks in owned tables.
A linked sequence plus priority queue preserves lowest rank and leftmost ties.
Invalid UTF-8, missing byte coverage, malformed/duplicate merges and unsupported
vocabularies fail explicitly. Small output buffers return the full requirement
without partial output. Calls keep private scratch; the catalog may be closed
before tokenization. Raw token bytes can contain NUL or incomplete UTF-8.
Special-token recognition is opt-in for an already rendered prompt; user text
does not receive that privilege implicitly. No BOS/EOS or chat template is
silently added. The CLI single-user renderer uses the real template with Low reasoning effort;
its exact output is checked against existing Jinja2 and the USB template.
Tools, multi-turn templates and general HTTP rendering remain separate work.

Unicode splitting uses the existing PCRE2 library (observed10.49), with glm4's
llama3-style expression described by the pinned antirez tokenizer. The independent
qualification uses existing Python `regex`2026.9.29 and serial adjacent-pair
merging, not the C heap implementation. This proves agreement for the recorded
corpus, not exhaustive Unicode or third-party runtime equivalence. No dependency
was installed. Production code is C17; Python is only the qualification helper.

The KDA kernel is a selected numerical port from the independently downloaded
antirez revision b1b4ea03. Its kernel body is preserved; LIE supplies the private
C ABI, GPU stream/buffer ownership, bounds, thread ownership, completion and
failure handling. Persistent state is FP32; gate bound−5, normalization eps1e−5,
64×128 geometry, convolution history3. Each call processes one causal token;
this is not parallel prefill. No CPU model executor is provided. The independent
CPU calculation exists only in the synthetic operator fixture.
[Source and license](../THIRD_PARTY_GLM.md), [extraction receipt](../config/glm53-kda-port.json).

## Reproduce the host checks

```sh
cmake -S cmake/glm53 -B .deps/glm53-build -DCMAKE_BUILD_TYPE=Debug
cmake --build .deps/glm53-build -j2
ctest --test-dir .deps/glm53-build --output-on-failure
```

A second build with `-DLIE_SANITIZERS=ON` requires a native process environment:
LeakSanitizer rejects execution under ptrace. The failed sandbox attempt remains
in `evidence/glm53-functional-r1`; it is not reclassified as a code pass. Native
CTest uses `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and
`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`.

`tools/check-glm53-tokenizer.py` compares a chosen compiled tokenizer against
the pinned USB catalog, verifies the bounded header hash and all six model stat
fields, and records actual command exits. It reads no tensor payload.

## GPU component build and admission

```sh
cmake -S cmake/glm53 -B .deps/glm53-hip -DCMAKE_BUILD_TYPE=Debug \
  -DLIE_GLM53_HIP=ON -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build .deps/glm53-hip -j2
```

HIP is opt-in. The component executable is deliberately absent from CTest;
it must only run after [fresh coordination](COORDINATION.md). Building it does
not run or query a GPU. The retained r1 runner and plan describe one exact,
already released .155 window; they refuse to overwrite its evidence. They are
not a standing admission or a generic arbitrary-command launcher.

The r1 GPU exit is0. Its independent FP64 comparisons include warm history and
all recurrent cells over17 steps. Outputs fit `3e-5 + 3e-5*abs(reference)`;
actual maxima are recorded above. Full state is read back after every update.
Global KFD state comes from `/sys/class/kfd/kfd/proc`; ordinary fd scans alone
cannot see all other users' processes. All evidence was hashed before release;
supervisor retirement and unchanged lease availability were checked afterward.
Raw evidence: `evidence/glm53-kda-functional-r1`. No model tensor was accessed.

## Owned execution and remaining acceptance

`include/lie/glm53_session.h` exposes the opt-in owned C17 causal session. The
model catalog is borrowed and must outlive it. Original file payload is mapped
read-only with its own O_NOATIME descriptor, registered explicitly with HIP,
and unregistered before unmapping. No extra weight representation or CPU
forward is introduced. Views and scratch/state handles are created at open;
repeating embeddings across4 HC streams allocates no per-token handles.

The graph covers all45 trunk layers:34 KDA,11 no-RoPE DSA, the3 initial dense
FFNs, routed top8/288 experts and shared experts, mHC and the output head.
Original Q4/Q8/IQ2/Q2/BF16/F32 weights are decoded on GPU with F32 AR
activations. BF16 weight storage does not imply narrowing F32 activations;
batch BF16 activation paths are separate future choices. DSA retains original
F16 latent/key precision. SwiGLU clamp10 applies to dense/shared/routed FFNs.
Routing IDs/weights and greedy logits sampling are control operations on host;
all matrix/vector model computation stays on GPU.

Step validates token, capacity, owner and frontier before mutation. Errors
after graph mutation poison the session rather than retry a partially updated
token. Cross-thread cancellation is atomic; cancellation observed during the
graph also poisons state. Position advances only after a complete finite logit
vector. State transfer/rollback, MTP, vision, reactive scheduling and HTTP are
not supplied by this initial session. Static catalog `ar_ready` remains0: catalog
admission alone is never an execution qualification.

`tools/glm53_generate.c` provides `synapse-lie-glm53 --model GGUF --prompt TEXT
--context 256 --max-new-tokens 96`.
It greedily selects tokens, emits original raw token bytes and stops at original
stop IDs. `--rendered` is an explicit already-rendered prompt alternative.
Its load/PP/TG durations are functional diagnostics on .155, not performance
qualification. Performance work remains on .157 after working generation.

The first original-weight launch exits1 before main: HIP Clang's linker adds
compiler-rt ASan while GCC's implicit libraries add libasan/libubsan. Preserve
that result in `evidence/glm53-first-generation-r1`; it is neither an inference
numerical failure nor a sanitizer pass. Native HIP composition subsequently
generates the recorded answer. Matching C/HIP Clang resolves runtime mixing;
host C17 lifetime/ABI fixtures pass separately. GPU device sanitizer coverage
is not claimed on gfx1151.

Original-weight answer and termination are recorded in
[first generation](../config/glm53-first-generation-qualification.json). GPU
command and runner exit0; CPU peak93.5°C stays below inclusive98°C guard.
Release19:58:29.795827UTC/SHA
caa3a4397053ac480f918f7ba3f3e637f3ade03b3517b26f39e6a796de56bc3d,
strong closure19:59:03.308219 verifies all owned process/group identities absent,
empty global KFD, original lease free, artifact hashes and unchanged model stats.
One answer does not close general model quality or long-context acceptance.
The observed .155 load/PP/TG durations are deliberately not promoted to a .157
benchmark or compared with unrelated Qwen/Gufo rates. No component result is promoted to a token
rate or HTTP-ready capability. Numerical receipts are in
[qualification](../config/glm53-numerical-qualification.json).

The additional matched-Clang Debug generation (`glm53-generation-clang-asan-r1`)
loads the model in31.637s but times out at1200s without completing prefill or
writing output. Actual child exit-15/runner1 is preserved, with no sanitizer
report. Release20:31:26.646631UTC/SHAba762638, strong20:42:44.463350 confirms
all processes/groups retired, empty KFD and original lease free. It is not
another successful answer or a numerical-error result. That build used
unoptimized GPU instructions; the next optimized-device/host-sanitized path
must be qualified, not inferred correct from a successful compile.

The [existing synapse-lie-bench binding](GLM53-LIE-BENCH.md) now exposes this
owned GLM graph through the common C17 executor ABI. No GLM-specific benchmark
tool is kept, and no .155 duration is promoted to .157 performance evidence.
