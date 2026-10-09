<!-- SPDX-License-Identifier: MIT -->
# CUDA affine32 operator slice

Current source following `74de8835` retains the complete original v0.6.1 fragment
helper body and selected group32 decode sequence. Numerical arithmetic on SM121
stays; native guards, contracts and the shared setup registry remain. Original
architecture branches are restored without claiming older-platform support.
Builds and tests remain postponed. [Current decode/provenance and limits](CUDA-QMM-DECODE-V061.md).

QMM/HC ABI1 argument layouts were extended by the preceding setup checkpoint;
every consumer needs a coherent rebuild. The original twelve prefill variants
and source-only parent-scoped setup supersede the historical five-variant,
per-call descriptions below. [Current setup contract](KERNEL-SETUP.md).

Current source restores the original family target160 ordinary decode policy
through32 slices. Shapes selecting16/32 borrow a distinct F32 partial buffer,
launch the retained non-cluster numerical body, then use the original ordered
256-thread reduction. ABI1 arguments and sizes append this optional loan and
its required extent; all C/CUDA consumers must rebuild together. Explicit HC
partials still write their own output and do not need that loan. This new path
is unbuilt/unrun; earlier native receipts apply only to their recorded source.

Current source following `d4d50d28` admits original v0.6.1 prefill tile0..11,
including the original padded-column copy bounds for 256-wide blocks. The model
default remains tile0. New variants and adapted existing control sources are
uncompiled/unrun; earlier five-variant evidence below keeps its original scope.
No configuration, build or tests ran. [Current source/provenance and remaining
wrapper difference](CUDA-QMM-PREFILL-V061.md).

Earlier checkpoint descriptions below retain their historical evidence scope.

The earlier C17 decode plan used the original target160 heuristic only through
8 cluster slices, preserving PLE key/value split-K1/4 and the explicit
`(2560,6144)` split-K8 override. HC down used its explicit32-slice path. The
current source extends ordinary shapes to the original 16/32 buffered branch;
historical receipts below retain their original source identity and scope.

The first selected CUDA port is callable from C17 and passes **30/30 synthetic
operator cases on native GB10**. It is not a CUDA model executor or performance
qualification. No original model payload was read by this campaign.

## Boundary and arithmetic

`include/lie/cuda_qmm.h` defines operator ABI 1. `lie_cuda_qmm_contract` is C17
and validates shape, ABI/struct size, stride, alignment, capacities, pointer
overflow and writable overlap before any launch. It computes bounded allocation
sizes without a device dependency. `row_tile` describes the decode row bucket;
prefill selects one of five explicit `tile` variants. Group size is fixed at 32.
Decode has at most 65535 rows, matching its group-sum grid's y bound.

The caller owns the current device, non-default stream and all buffers. It must
retain them through completion, including after a partially failed enqueue.
`LIE_OK` means enqueued; a CUDA event or stream drain establishes completion.
There is no allocation, hidden synchronization, CPU fallback, ATen, PyTorch or
Triton runtime inside the operator. Launch and asynchronous errors are separate;
the caller checks the drain/event result as well as enqueue status.

The port retains TensorFold's native numerical kernels at
`191188075bca56a7c71074a79375eb4c1cb22e1c`, replacing ATen launch wrappers with
bounded raw-pointer launches. The full MIT notice and source hashes are in
`third_party/TensorFold-LICENSE` and `third_party/tensorfold-audit.json`.
The selected numerical implementation still uses CUDA C++ templates; core
ownership/orchestration remain C17. There is no claim of complete C++ removal.

- **Decode:** BF16 inputs, unchanged affine4 fragments, FP32 group32 sums,
  shape-only split-K (1/2/4/8), ordered per-group fused arithmetic and cluster
  shared-memory reduction. A native warp reduction replaces the small Triton
  input-sum kernel. General bitwise parity with that Triton reduction is pending.
- **Prefill:** BF16-rounded dequantized weights, tensor-core accumulation and
  five preserved tile variants. Its arithmetic is intentionally distinct from
  decode. No silent substitution of a different quantization scheme occurs.
- **Outputs:** FP32 or one final BF16 rounding. Each enqueue sets dynamic shared
  memory attributes on the selected function, avoiding a process-global static
  initialization race; the per-call overhead still needs measurement.

The existing executor ABI remains synchronous/completed-call. These numerical
submissions do not yet implement a model graph, I/O scheduling or an inference
reactive gain. Future model integration belongs below `lie_core`, shared by
HTTP, benchmark and future clients; HTTP must not become the CUDA owner.

## Native verification, 2026-10-02

Source capsule `0c3e1cc3a9345954`, 90 verified files, was compiled with existing
CUDA 13.0.88 for SM 12.1 on `.158` (GB10, driver 580.178.04). The persistent
remote root is `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark`.
The source capsule, build and raw `evidence/cuda-r1` remain there. Local collected
evidence is `evidence/dgx-cuda-r2/remote`; all 41 collected files verify by hash.
The compact tracked [verification receipt](benchmarks/2026-10-02/dgx-cuda/verification.json)
binds sources, binaries, actual exits and retained logs.

| Check | Result and scope |
| --- | --- |
| GB10 numerical fixture | 30/30: five shapes × decode plus five PP variants |
| Tested shapes `(M,N,K)` | `(1,1,32)`, `(7,65,512)`, `(17,129,2048)`, `(33,63,64)`, `(129,128,256)` |
| Synthetic scalar oracle | Maximum observed FP32 error 0 on these inputs |
| Batch row vs C1 | Exact FP32 bits for the selected row in all cases |
| BF16 result | Exact final rounding of the corresponding FP32 GPU output |
| Output boundary | 64-byte sentinel intact; invalid capacity refused |
| Compute Sanitizer memcheck | 0 errors, actual exit 0 |
| Compute Sanitizer racecheck | 0 errors, 0 warnings, actual exit 0 |
| Native ARM64 core CTest | 5/5 Debug; 5/5 ASan/UBSan with leak detection |
| Editing host core CTest | 5/5 Debug; 5/5 ASan/UBSan with leak detection |
| Supervisor CPU fixtures | 8/8 on both hosts; mocked hardware observations |

The small synthetic values make the scalar reference useful for packing,
padding, indexing and operator arithmetic; this is not full-distribution,
original-weight, tokenizer, model-quality or Triton-parity evidence.
Tests use an explicit nonblocking stream, ragged output columns, padded input
strides, multiple row buckets, split-K 1/2/8 and both output dtypes. No CUDA graph
capture or performance claim follows from these tests.

Each remote arm independently acquired the own host-local nonblocking lease,
recorded process identities, fresh GPU/memory/thermal admission, telemetry and
actual child/supervisor exits. All ten arms exited 0. Postflight verifies all
20 recorded supervisor/child identities absent and the same lease free. Maximum
observed GPU temperature was 45 C; maximum observed platform/storage sensor was
54.8 C. ACPI observations are platform sensors, not proven per-core temperatures.

The existing TensorFold reference remained loaded throughout. Only its pinned
identity and this run's own GPU group were admitted; no unknown GPU client was
observed. This coexistence excludes clean performance evidence. No service
restart, package installation, tuning, deployment or foreign termination ran.
Declared memory budgets are admission estimates, not enforced memory limits or
model-fit proof. The first local runner test was refused at 87.125 C before
spawning; its exit 125 and thermal observations remain in `evidence/dgx-cuda-r1`.

## Next acceptance gates

The full checkpoint's index/config can now be opened in C with
[native metadata verification](QWEN-MLX-CONFIG.md). Next validate small original-weight
operators against the pinned reference, then construct the owned Qwen graph.
DeltaNet, MoE, PLE, QSA, int8 KV, MTP, vision and the matched long-context campaign
remain required for the full requested model/performance target. This checkpoint
does not satisfy those later gates.

## Borrowed group sums

The additive `lie_cuda_qmm_partials_enqueue` entry point likewise borrows those
sums, but exposes decode F32 `[parts,m,n]` without combining the K slices. The
explicit part count is a power of two up to 32 dividing K/32; output capacity,
overflow and overlap validation cover every slice. This path uses separate
blocks for the slices, without requesting a 32-block hardware cluster. The
downstream consumer owns ordered reduction and BF16 rounding. The ordinary
enqueue policy is unchanged. [HC qualification](CUDA-HC.md) verifies this path
with independent FP64 bounds per slice and exact chunk/graph invariants.

The additive `lie_cuda_qmm_enqueue_summed` entry point uses already computed
F32 group32 sums in decode without rewriting that span. Prefill continues to
ignore sums. Shapes, split-K policy and numerical kernels are unchanged; the
caller must provide sums for exactly the supplied input rows and keep them
pinned through completion. The original enqueue entry point still computes its
own sums. [The projected DeltaNet branch](CUDA-GDN-BLOCK.md) qualifies reuse
against exact recomputation on original weights and reruns all 30 synthetic
qmm cases. No full-model speedup is inferred from the removed kernel.

## Guarded producer-sum entry

`lie_cuda_qmm_guarded_enqueue_summed` adds an immutable device U32 guard,
aligned to four bytes and disjoint from all used operand/output spans. It
preserves the ordinary summed entry's producer-sum contract and does not reset
the guard. A nonzero value suppresses every operand read and output write,
including all CTAs of a decode cluster, before any cluster barrier. The caller
retains the guard and every other allocation through completion. Enqueue success
is not completion or permission to consume an output skipped by the guard.

Separate compile-time instantiations preserve the existing unguarded entry.
The [attention-branch campaign](CUDA-ATTN-BLOCK.md) checks exact zero-guard output,
unchanged nonzero-guard output and no reads from uninitialized guarded operands
under memcheck, racecheck and initcheck, across the 30 existing shape/tile cases
and both BF16/F32 outputs. No guard overhead or full-model throughput claim is
made from those correctness results.

The additive explicit-partial guard extends this rule to the complete
`[parts,rows,columns]` output, including slices beyond the ordinary split-K
plan. It is used by guarded HC decode in the [complete attention layer](CUDA-ATTN-LAYER.md).
The C guard validator rejects aliases in the last output slice as well as the
first. Existing unguarded partial and summed APIs are unchanged.
