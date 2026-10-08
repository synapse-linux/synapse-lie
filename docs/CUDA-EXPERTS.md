<!-- SPDX-License-Identifier: MIT -->
# CUDA grouped MoE operators

## Current source increment — 2026-10-08

After `02b961bd`, grouped decode also retains the original occupancy-based
capacity in the shared C17 registry. Each of its two exact kernel symbols uses
128 block threads, zero dynamic shared bytes and
`max(1,active blocks per SM) * SM count`; launch still takes the minimum of need
and that capacity. Repeated preparations on one parent now skip occupancy and
SM queries. The device check remains; NULL standalone preparations still query
each time. The numerical templates and grid arithmetic are unchanged.

The backend-neutral query core stores immutable parameters and results,
preserves outputs on refusal and shares the existing failure/drain policy.
Two additional keys bring the setup envelope to 81/128. One additional private
U64 field per entry increases admitted HOST metadata; public layouts stay.
No occupancy query is added to enqueue/replay. Original lazy/process-static
initialization still differs from native eager/per-parent initialization.
[Capacity source provenance](../third_party/tensorfold-expert-capacity-source-audit.json).

Following `6a81cbd8`, grouped preparation, checked route/enqueue admission,
current-device refusal and numerical dispatch live in `src/cuda_experts.c`
as C17. Private pointer-based C bridges replace C++ reference entry points;
the existing numerical kernels, launch geometry, planning order, operands and
BF16/FP32 boundaries stay. The old `experts_api.cu` control file is removed.

`lie_cuda_experts_prepare_shared` accepts the memory parent's existing setup
loan; actual collective/serial and pinned graph constructors use it. The three
prefill symbols use the same C17 shared-memory setter as QMM and the router,
reusing successful configuration within that parent's context/module lifetime.
Legacy preparation and NULL loans retain per-call setup. Eager preparation
stays; shared preparations now reuse decode capacity as described above.
Public structure layouts are unchanged.

This source is uncompiled/unrun. No build, test, sanitizer, SDK or GPU process
has been executed; tests remain postponed. Fixture stubs are adjusted only for
the added symbol and do not qualify registry reuse. The older results below
describe their recorded source, not this increment. No throughput gain or
whole-engine parity is claimed. [Lifetime, envelope and deferred gates](KERNEL-SETUP.md),
[preceding setter/control provenance](../third_party/tensorfold-expert-setup-source-audit.json).

The opt-in `lie_cuda_experts` library provides group32 affine4 gate/up SwiGLU
and down projections over a GPU-grouped expert plan. Model orchestration and
checked geometry are C17; the selected TensorFold numerical kernels are CUDA
C++17, without ATen, PyTorch or the upstream serving runtime. The original MIT
notice and exact source ancestry are in `third_party/tensorfold-audit.json`.

This is an operator library, not a complete MoE layer or Qwen model executor.
Top-k selection, router probabilities, shared-expert gating and weighted output
reduction are not implemented here. The caller supplies already selected expert
IDs, including a shared expert when appropriate. No CPU model forward exists.

## Weight input

`lie_affine4_bind_plane` and `lie_weight_index_affine4_plane` explicitly select
a plane from rank-three `[E,N,K/8]` U32 words and `[E,N,K/32]` BF16 scales/biases.
They also accept plane zero of a rank-two matrix. The earlier rank-two APIs
continue to reject rank-three tensors. Bindings borrow pinned shard/index
handles, read no payload at bind and retain the earlier mutation/range checks.

`lie_expert4_pack` transforms one matrix slot at a time into
`[N/32,K/32,M,160]` little-endian U32, with `M=2` for gate/up and `M=1` for down.
Each matrix/group block contains 512 bytes of permuted quantized words and 128
bytes of interleaved BF16 scale/bias bits. N and K must be multiples of 32.
Packing preserves every nibble/parameter bit; it does not requantize or compute
a floating-point projection. Every slot must be filled before upload.

## C ABI and asynchronous lifetime

`lie/cuda_experts.h` defines operator ABI 1 separately from executor ABI 2.
The single device owner prepares for its current device/context before graph
capture. `lie_cuda_experts_prepare_shared` borrows a registry for that call;
`lie_cuda_experts_prepare` is the legacy NULL-registry equivalent. Both obtain
decode occupancy and prepare the same prefill dynamic shared-memory attributes.
No process-global launch cache is introduced. A prepared descriptor cannot be
reused after a context reset or on a different device.

The owner supplies a non-default stream and all device allocations. The C17
contract validates ABI tags, bounded dimensions, alignment, capacities, span
overlap and signed kernel-index limits before enqueue. Up to 1024 experts are
representable, including the model's 512 routed experts plus a shared expert.
`rows * slots` is the number of selected token/expert pairs, not model tokens.

`lie_cuda_experts_route_enqueue` groups pairs in stable expert/pair order. Calls
through 1024 pairs use one GPU planning block; larger calls use rank, prefix
offset and scatter kernels. Decode items hold at most 16 pairs, prefill items
64. `lie_cuda_expert_plan_layout` reports every scratch capacity before allocation.
Gate/up and down reuse the same private plan on the same stream.

The three `counts` integers contain item count, distinct expert count and an
asynchronous invalid-ID flag. Negative or out-of-range expert IDs set the flag;
the numerical kernels then leave output untouched. **The owner must inspect
the completed fault flag before publishing results.** Host `LIE_OK` only means
enqueue succeeded. Members/items/counts/rank/hist are private device scratch,
not externally supplied unvalidated plans.

Inputs, packed weights, output, picks and scratch stay pinned through stream or
event completion, including after a partial enqueue failure. Cancellation does
not authorize early free or imply kernel preemption. Calls allocate no memory,
wait for no stream, create no thread and own no HTTP object. Device completion,
resource credits, cancellation/drain and model-state integration remain work
for the C inference owner; this boundary alone is not a reactive speed result.

Gate/up consumes BF16 token rows and produces one BF16 SwiGLU row per pair.
Down consumes those pair rows and produces FP32, or BF16 in prefill mode.
Decode preserves ordered per-group affine accumulation; prefill uses BF16
dequantized matrix operands. The two modes are separately validated and are
not asserted bit-identical to each other. Positive finite SwiGLU clipping is
part of the API; zero disables clipping.

## Qualification method

`expert4-synthetic` checks 30 packing geometries through independent inverse
coordinates, unaligned host output, capacities and scalar launch bounds.
The shard fixtures separately check rank-three plane selection and refusal.
They remain CPU fixtures, not numerical inference.

`test-cuda-experts` is explicitly invoked under the `.158` lease, never an
automatic CTest. Six geometries cover one and multiple rows, ragged expert
groups, small and wide plans, 513/1024 experts, both PP/TG modes, FP32/BF16 down,
exact selected-row batch/C1 invariance, output guards and invalid-pick refusal.
A separate scalar GPU oracle reads raw MLX row-major bytes, without shared
fragment helpers or tensor-core arithmetic. FP32 scalar-reference tolerance is
`5e-5 + 3e-5 * abs(reference)`; BF16 gate/up permits at most one ULP with the same
sign (equal signed zeros are accepted). Prefill down additionally compares every
FP32 result with a separate FP64 GPU dot product, within the per-dot bound
`gamma_K * sum(abs(products))`, where `gamma_K = K*2^-24 / (1-K*2^-24)`.
Its BF16 output must be the exact round-to-nearest-even conversion of that
validated native FP32 output. All comparisons require finite results.

The initial original-weight attempt retained an overly strict one-output-ULP
check on BF16 down near cancellation: `-5.50062396e-9` versus `-5.96628524e-9`
at output 20236. The correction is in the test oracle only: independent FP64
accumulation and an input-dependent FP32 error bound, followed by exact BF16
conversion. The production arithmetic and fixed scalar FP32 tolerance are
unchanged. The failed command and original source capsule remain preserved.

The explicit `--model DIRECTORY` arm selects layer-zero routed experts 0 and
511 plus the shared expert, each with gate/up/down matrices. Shapes are
2560/640; nine matrices contain 9216000 raw payload bytes. The test uses synthetic
BF16 activations and supplied routing. It is original-weight operator evidence,
not model-generated activations, all-expert coverage, full inference, quality,
memory fit or performance parity. Reference-service coexistence also excludes
clean performance claims.

## Native result — 2026-10-02

Final GB10 execution passes 12 synthetic and two original-weight PP/TG cases.
For the selected original weights:

| Mode | Gate/up maximum absolute difference | Down FP32 maximum absolute difference | Batch/C1 selected row |
|---|---:|---:|---|
| Decode | 0 | 1.86264515e-9 | Bit-identical |
| Prefill | 0 | 1.3038516e-8 | Bit-identical |

The largest prefill FP64 error/bound ratio is 0.0104992361 (acceptance at most
1). BF16 down conversion is exact. Memcheck reports zero errors and racecheck
zero errors/warnings, separately for synthetic and original-weight runs.
Positive clipping is not exercised by this campaign; Qwen's tested limit is 0.
CPU fixtures pass 8/8 Debug and ASan/UBSan on x86 and ARM64, with leak detection.
The final C17 contract also rejects an extreme prepared launch count that could
overflow a signed decode-loop increment. This change affects admission only;
the numerical kernels are unchanged through all three source capsules.

The [receipt](benchmarks/2026-10-02/dgx-experts/verification.json) records every
command, source/binary identity, the retained failure, sensor observations and
99 hash-verified collected files. At 09:50:06 UTC all 48 recorded supervisor/
child identities are absent and the unchanged own lease is free. TensorFold
remains loaded. No foreign service mutation or deployment occurred.
