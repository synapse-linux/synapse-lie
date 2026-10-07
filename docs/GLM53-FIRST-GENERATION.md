<!-- SPDX-License-Identifier: MIT -->
# First GLM5.3 generation

The active acceptance target is a correct text response from the original GLM
GGUF on .155. **That target is not complete.** Optimization, reuse experiments,
throughput comparisons and .157 performance work follow working generation.

## Implemented and checked

| Part | Current evidence |
|---|---|
| Original GGUF admission | All1412 tensor roles/types/geometries bound; USB catalog matches recorded .157 catalog. No full payload identity claim. |
| C17 glm4 tokenizer |96 original-vocabulary cases match an independent serial merge reference and reproduce original bytes, with special recognition both enabled and disabled. |
| Parser/tokenizer/state host checks | Debug3/3 and native ASan/UBSan/LSan3/3 on .155;96 original-vocabulary comparisons also pass with sanitizers, no suppressions. |
| HIP KDA single-token operator |51 causal updates at1/2/64 heads; output, convolution history and recurrent state checked against independent double equations. Max errors7.24365e-7/0/1.06299e-7 respectively. |
| Full model generation | Not connected. No generated answer, model quality, HTTP compatibility or token-rate result yet. |

The tokenizer stores byte strings and token-pair merge ranks in owned tables.
A linked sequence plus priority queue preserves lowest rank and leftmost ties.
Invalid UTF-8, missing byte coverage, malformed/duplicate merges and unsupported
vocabularies fail explicitly. Small output buffers return the full requirement
without partial output. Calls keep private scratch; the catalog may be closed
before tokenization. Raw token bytes can contain NUL or incomplete UTF-8.
Special-token recognition is opt-in for an already rendered prompt; user text
does not receive that privilege implicitly. No BOS/EOS or chat template is
silently added. Rendering the real GLM chat template remains separate work.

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

## Remaining path to a response

Connect the actual Q8/Q4/IQ2/Q2/BF16 projections, mHC, no-RoPE DSA/latent attention
and routed/shared experts through the C17 layer graph. Preserve original formats,
BF16 activation semantics, routed top8 normalization×2.5 and SwiGLU clamp10. Then
connect state allocation, token frontier, logits and generation termination,
and test short text generation from the original USB weights under a new .155
admission. A successful component test cannot set `ar_ready` or bypass these
missing operations. Full model state transfer, HTTP and performance remain
separate acceptance steps after a correct first response.
