<!-- SPDX-License-Identifier: MIT -->
# Shared rotary numerical source

Following `30153086`, the selected preparation and QSA pooling kernels use
one private CUDA numerical helper, `kernels/cuda/rope_math.cuh`. It retains
the existing native sequence: convert the position to F32, multiply by the
frequency with RN rounding, multiply the partner by sine, then FMA the cosine
term with the signed partner term. The callers retain the BF16 conversion.
The upper rotary half adds the partner term; the lower half subtracts it.

Original references are frozen TensorFold v0.6.1
`families/qwen4_exp/cuda/glue.py::_prep_row` and
`families/qwen4_exp/cuda/attention.py::_pool_block`. The previous native numerical port already used
this arithmetic, separately in both kernels. This source increment gives
both actual preparation/pooling paths the same implementation; it does not
establish new instruction identity or performance parity.

At that checkpoint, position/text/offset/axis selection, partner shuffles, frequency lookup,
normalization, store/quantization boundaries and numerical guards stay in
the callers. Existing serial, storage and multi entry points reach the same
helper. Kernel launches, GPU/HOST thread counts, C17 reactive submission and
completion ownership, allocations, streams, barriers, public ABI and persisted
State are unchanged. No new configuration or public math-mode option is added.

The subsequent [complete producer conversion](CUDA-ROTARY-PRODUCERS-SOURCE.md)
replaces those partner shuffles with original projected/cache partner loads and
independent normalization/BF16 boundaries. The shared rotation helper itself
remains unchanged. Generated correspondence and performance remain unaccepted.

## Compiler source boundary

The independently retained Triton reference at
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad` maps `tl.sin/tl.cos` through its
Python math functions, IR builder and elementwise/math lowering. Its declared
LLVM source pin is `1f126a6dea50d185c0781743a667390037ae88bd`.

That LLVM reference preserves math fast-math attributes during MathToLLVM;
Math float unary operations default to no fast-math flags. The NVPTX direct
`sin.approx/cos.approx` patterns require the approximate-function flag.
Therefore, the high-level Triton names alone do not establish that replacing
the current native library calls by those instructions would reproduce the
original generated algorithm. The installed NVIDIA wheel and its generated
artifacts remain authoritative for that deferred comparison.

The source helper preserves the existing `sinf/cosf` binding. It does not
introduce a different range reduction, FTZ policy, polynomial or SFU shortcut.
The retained compiler references are text only, with their original licenses;
no compiler or LLVM implementation body is included in the engine build.

## Cached original compiler output — 2026-10-09

A read-only inspection of the dedicated `.158` TensorFold cache found two
SM121 `_attn_prep` and several `_pool` PTX specializations from the retained
original baseline. Each inspected preparation and pool PTX contains inlined
`__nv_cosf`/`__nv_sinf` exit labels and argument-reduction/polynomial instructions;
none contains a direct `sin.approx` or `cos.approx` instruction. The compiler
metadata identifies Triton 3.7.1, enabled FP fusion and reflected FTZ, and its
libdevice bitcode path. This is actual **original generated** evidence for
those cached specializations, stronger than the source-name inference above.

The native helper's `sinf/cosf` calls retain the corresponding libdevice
algorithm family in source. Their current NVCC output, exact FTZ behavior,
input range and resulting values have not been compared with these original
specializations. The cache read performed no build, model access or GPU work;
it does not qualify current native execution or performance. Do not replace
the helper with approximate SFU instructions based on the Python API names.
[Read-only artifact hashes and observations](benchmarks/2026-10-09/rope-original-ptx-readonly.json).

## Selected current native PTX — 2026-10-09

The compiled `464292c4` object contains the actual `prep<8,0,true>` text AR
specialization. Its PTX and the retained original `_attn_prep` PTX both use
libdevice trigonometric reduction/polynomial coefficients; neither emits
direct `sin.approx` or `cos.approx`. Their six inspected coefficient counts
agree. Both show two `div.full.f32` instructions and one
`sqrt.approx.ftz.f32` for preparation normalization. The original expresses
the final rotary multiply/FMA in packed F32x2 PTX and the native object uses
scalar F32 PTX with the same source operand order and BF16 boundary.

This resolves the earlier uncertainty about the native **PTX math family**
for this one specialization. It does not establish exact SASS dataflow,
range/FTZ behavior, equal outputs or speed. The original cached artifact's
`glue.py` is the `qwen4_exp` family source, not the similarly named
`qwen3_5` file. [Source, object and output hashes](benchmarks/2026-10-09/attn-prep-native-ptx-464292c4.json).

## Paired final arithmetic source — 2026-10-09

The current source now pairs adjacent rotary channels in attention preparation
and QSA pooling. On SM100+ it keeps each channel's position/frequency and
libdevice sine/cosine, then executes packed `mul.f32x2` and
`fma.rn.f32x2`. Both callers use the existing `lie_bf16_vector::pack_pair`
for the rotary result's `cvt.rn.bf16x2.f32` boundary. The selected original
attention-preparation PTX contains this instruction sequence. The original
pooling source has the same RoPE expression, but its selected generated-code
sequence has not been verified here. Earlier CUDA targets retain scalar FP32
arithmetic, while the BF16 boundary remains paired. The later `a7a3a844`
linked tree contains the current source hashes and its selected
`prep<8,0,true>` PTX has packed `mul.f32x2`, `fma.rn.f32x2` and
`cvt.rn.bf16x2.f32`, with no direct `sin.approx` or `cos.approx`.
All six recorded libdevice trigonometric coefficient counts match the
selected original PTX.
This verifies the packed instruction family for this preparation
specialization. [Read-only generated receipt](benchmarks/2026-10-09/mlx-generated-hc-rope-a7a3a844-r1.json).
SASS dataflow, values and performance are not yet qualified.

## Selected QSA pooling PTX and final BF16 store — 2026-10-09

The later [MODE0 source/PTX receipt](benchmarks/2026-10-09/qsa-pool-final-bf16-source-r1.json)
compares the hash-verified cached original `_pool` PTX with the current-source
native QSA object built before the terminal-store correction. Both have
`mul.f32x2`, `fma.rn.f32x2`, a packed final BF16 conversion, libdevice
sine/cosine and no direct approximate sine/cosine instruction. The original
computes both RoPE half expressions and selects the live one; native computes
only the selected expression. The original's final two packed BF16 words are
stored directly. Native previously converted those words back to FP32 for its
fault check, then rounded the same four values again before storing. Current
source keeps the packed words for the store, preserving one terminal BF16
rounding. The subsequent [grouped CUDA build](benchmarks/2026-10-09/mlx-bf16-publication-build-r1.json)
links this source; its selected PTX has four fewer scalar BF16 conversions and
stores the final packed words directly. SASS, values, faults and throughput
remain unverified.

A later source edit keeps the same two packed words and replaces the final
LIE-only `BF16 -> FP32 -> isfinite` guard with an exponent-bit test. BF16 to
FP32 conversion preserves whether the eight exponent bits are all ones, so
the guard decision is identical for all 65,536 BF16 encodings. The source
retains the same output words and single BF16 rounding. The later
[grouped CUDA build](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json)
compiles and links this edit; it has no fault-injection, model-value or
performance evidence.

## Deferred acceptance

The selected helper has compiled in the dedicated `.158` build above; no GPU
kernel or model test ran in the generated-code inspection. Historical
RoPE/operator/model results retain their original source scope. Final
acceptance must compare original/native SASS trig dataflow, range/FTZ
behavior, full rotary values and model outputs,
followed by matched performance measurements. This source work proves no gain.

[Source derivation](../third_party/tensorfold-rope-source-audit.json),
[source checkpoint](benchmarks/2026-10-08/rope-source/checkpoint.json),
[compiler reference](../third_party/triton-f797708c-pipeline/README.md),
[LLVM reference](../third_party/llvm-1f126a6d-nvptx/README.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
