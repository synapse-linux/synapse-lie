<!-- SPDX-License-Identifier: MIT -->
# Original group32 prefill tile source completion

Following `d4d50d28`, the selected group32 native QMM source now implements all
twelve prefill launch variants exposed by the frozen TensorFold v0.6.1
extension at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`. The preceding numerical
port admitted only tile0 through tile4 from its older source basis. This
increment adds original tile5 through tile11 without replacing their geometry
or tuning the model's default. No configuration, build, preparation, HOST,
sanitizer, SDK, GPU, model or remote command was run. Tests remain postponed.

## Original launch choices

Rows/columns are the block tile; row/column warps partition it. The stage count
controls the existing asynchronous shared-memory pipeline. Both output types
and guarded/unguarded entry points use the same selected geometry.

| Tile | Rows | Columns | Row warps | Column warps | Stages |
| --- | --- | --- | --- | --- | --- |
| 0 | 128 | 128 | 2 | 4 | 3 |
| 1 | 64 | 128 | 1 | 4 | 4 |
| 2 | 128 | 64 | 2 | 2 | 4 |
| 3 | 64 | 64 | 1 | 4 | 4 |
| 4 | 128 | 128 | 2 | 4 | 4 |
| 5 | 128 | 128 | 2 | 2 | 3 |
| 6 | 128 | 128 | 2 | 2 | 4 |
| 7 | 128 | 256 | 2 | 4 | 3 |
| 8 | 64 | 256 | 1 | 4 | 4 |
| 9 | 128 | 128 | 2 | 2 | 2 |
| 10 | 64 | 128 | 1 | 2 | 2 |
| 11 | 128 | 256 | 2 | 4 | 2 |

The source-only C17 contract admits prefill tile0..11 using additive
`LIE_CUDA_QMM_PREFILL_TILE_COUNT`; decode still requires tile0. This range
increment left ABI1 layouts unchanged. The subsequent shared setup increment
appends a registry pointer and requires all consumers to rebuild together.
Neither increment adds tensor scratch, worker, stream, completion or HOST
frontier. [Current setup ownership](KERNEL-SETUP.md).

The original kernel's final-block bounds now guard weight64-column copies and
scale/bias8-column copies against `npad`. A 256-column block can extend past
128-padded columns; skipping these original out-of-range copies is necessary
when enabling the wider variants. The original BF16 dequantization, FP32 MMA
chain, final rounding and twelve-megabyte input-band formula are retained.
Existing immutable numerical guards remain LIE additions.

## Selected model path and remaining source differences

Frozen `families/qwen4_exp/cuda/qmm.py` calls shared `prefill_matmul` for fragment
weights. Shared `cuda/kernels/qmm.py` defaults `tile=0`, and `qmm.cpp` passes that
value unchanged. The separate `prompt_tile` function returns9 but is not called
by that selected function. Native serial/collective projection arguments also
default to0. This increment therefore completes explicit variants and their
bounds; it does not switch the original model to9 or explain the earlier
measured prefill gap.

Manual whole-file comparison against retained `qmm_prefill.cu` shows the kernel
body differs in its LIE immutable guard parameter/check and provenance/header;
the original final-block predicates and all tile tuples are present. Raw C ABI
launches replace ATen tensor/stream/exception wrappers. Following `683e314c`,
native model bindings reuse dynamic shared-memory setup per kernel within their
shared memory-parent lifetime. Matching calls omit the SDK setter. Standalone
NULL bindings still configure every call. Checked failure and parent-scoped
ownership differ from upstream static state; installed equivalence and cost
remain unqualified. The selected native contract remains group32; original
group64/FP8 paths are separate work. [Setup source contract](KERNEL-SETUP.md).

The existing HOST contract control's first invalid tile changes from5 to12;
the existing synthetic GPU case loop is extended to all twelve variants. These
are source changes only. Neither control was compiled or executed, and earlier
five-variant qualification does not cover the new variants. Deferred grouped
acceptance must cover ragged/padded columns, both output types, guarded operands,
row identity, launch/shared-memory failures and original intermediate identity.
Full installed numerical/launch and matched model performance acceptance remain.

## Provenance

The independently retained original source is
`third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/qmm_prefill.cu`,
SHA256 `be112df7a73c47530f998caaf44fd75a8490e59ec1152f89d170d72f10c13f9b`.
Its Apache-2.0 license and NOTICE, plus the retained MIT notices for earlier
code, remain under that vendor directory. The numerical port now declares
`MIT AND Apache-2.0`; first-party C17 controls/wrappers remain MIT.
[Current derivation receipt](../third_party/tensorfold-qmm-prefill-v061-audit.json).
[Whole selected serial audit](ORIGINAL-SERIAL-SOURCE-AUDIT.md).
