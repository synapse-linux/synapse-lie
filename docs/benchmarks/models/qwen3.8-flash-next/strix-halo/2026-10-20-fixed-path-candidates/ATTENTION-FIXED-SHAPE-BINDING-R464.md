<!-- SPDX-License-Identifier: MIT -->
# R464 attention qualifier: borrowed-buffer and graph contract

This is the first CPU preparation block for the existing R459 private
attention projection. It adds no numerical kernel, model selector or GPU
execution. The normal shared R420 product remains selected; R463 HC runs
independently with all47frozen source/analysis pins unchanged. MTP stays paused.

The private C17 header `tools/qualification/attention-fixed-shape-binding.h`
reuses the actual production projection planner for M13312/K2560 and adds
fixture-only borrowed-span checks. Original Q8_0 weights use34bytes/K32 block;
inputs areF16, query/gate outputsF32, KV outputsF16. These are the retained
native numerical formats, not new conversions. The actual head layout is
24query/gate heads and2KV heads of256elements; rotary dimension is64.

The binding validates capacities, alignment, pointer-range overflow and
pairwise disjoint spans, physical KV offset/capacity, finite theta/epsilon,
and base/structured RoPE views. It never dereferences a device pointer.
The rows1024..8192/physical-position<=262144 bounds constrain this synthetic
fixture; they do not change the production context or planner envelope.
Four structural modes cover null RoPE, shifted scalar positions, custom
frequencies/mRoPE positions and the frequency-fallback metadata branch.
Array contents and their numerical behavior are not yet qualified.

Native/private R459 kernels share the twelve-argument160-byte launch ABI.
The host graph checker validates HIP grid(ceil(rows/128),52,1), block(256,1,1),
zero dynamicLDS, all argument bytes, null unused outputs and the72-byte
attention descriptor. Actual module/function identity and device graph
inspection remain the separate GPU observer's responsibility.

Four focused CTest cases pass: C17 andC++20, each normal and
ASan/UBSan/LSan. Each exercises28916valid bindings,204binding refusals and
784graph refusals, including640individual argument-byte corruptions.
All rows1024..8192, ragged token tiles, five physical offsets, capacity/alias/
overflow failures and the literal descriptor offsets are exercised. These
are CPU contract tests, not complete numerical-array or GPU fault tests.

The first build exits2 because the C++ host rejects memset on a type with
default member initializers. Standard value initialization resolves it;
the warning and-Werror remain enabled. Original source/logs/exit2 are retained.
Final four tests exit0. GPU visibility stays masked, builds use at most2jobs;
the block CPU peak is81.125C and final-pass peak62.25C, below98C.

Standalone CPU reproduction:

```sh
cmake -S tools/qualification/attention_fixed_shape_binding -B build/attention-fixed-shape-binding
cmake --build build/attention-fixed-shape-binding --parallel 2
ctest --test-dir build/attention-fixed-shape-binding --output-on-failure
```

## Synthetic original-format payload and exact raw-dot reference

The C17 data helper now generates three complete original-Q8_0 weight banks
and deterministic F16 input banks from indices only. It cannot accept a model
file or arbitrary model tensors. Each bank includes all256signed code values,
eight signed power-of-two scale classes, zero scales and11input values.
Gamma values differ between Q/K and include both signs/zero; custom rotary
frequencies form independently checked32-value permutations.

For this synthetic family, scale=signed2^(-13+s),s=0..3 and input=a/64,a=-5..5.
Raw projection values are integer/2^19. The sum of absolute integer products
is bounded by2560*128*5*8=13107200<2^24; operands, products and every rawF32
partial sum are exact. This does not qualify normalization/RoPE/KV rounding
or arbitrary real-model arithmetic.

Four additional C17/C++20 normal/sanitizer tests pass. Each checks486raw dots
against an independent decoder of the actual little-endian Q8/half arrays,
including head-role boundaries and token-tile edges; all486changed-input
witnesses differ. Full generator capacities/guards, invalid no-write paths,
gamma asymmetry and frequency/large-position exactness also pass. CPU peak79C,
GPU masked. The previous four binding tests and all47activeR463pins remain
unchanged. [Data receipt](../../../../../development/validation/qwen-attention-fixed-shape-data-preparation-2026-10-27.json).

The remaining R464 block connects these inputs/references to the complete GPU
array fixture, normalization/RoPE witnesses, changed-input graph replay and
actual whole-module binding. Full QKV/gamma/RoPE/KV/tail outputs and operator timing
must pass a separate frozen scope after R463 closure before model integration.
No GPU admission, throughput, occupancy or quality claim follows this block.

[Receipt](../../../../../development/validation/qwen-attention-fixed-shape-binding-preparation-2026-10-27.json).
[Existing exact-body numerical preparation](ATTENTION-FIXED-SHAPE-R459.md).
