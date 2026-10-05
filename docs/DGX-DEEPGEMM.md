<!-- SPDX-License-Identifier: MIT -->
# DeepGEMM assessment for DGX Spark

Assessment date: 2026-10-05 Europe/Rome. **Source inspection only:** no library
installation, remote build, GPU execution, model conversion or performance
measurement. DeepGEMM remains an optional optimization candidate after the
original TensorFold execution path is preserved and qualified. It is not
selected by the current model executor.

## Architecture and frozen upstream identities

NVIDIA identifies DGX Spark's GB10 as compute capability **12.1 / SM121**.
SM100 and SM121 cannot be treated as interchangeable because both are called
Blackwell. [NVIDIA capability table](https://developer.nvidia.com/cuda/gpus).

Direct public GitHub API reads resolved these branch heads. The retained complete
Git trees bind each captured source to its Git blob identity, independently of
web search caches. The compact [inspection receipt](benchmarks/2026-10-05/dgx-deepgemm/assessment.json)
records the pins, source hashes, source checks and actual command exits.

| Branch | Commit | Source finding relevant to GB10 |
| --- | --- | --- |
| `main` | `057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7`, 2026-09-30 | No `sm120` paths in the complete tree. Dedicated dense/grouped GEMM dispatch selects major 9 or 10. Plain BF16 has a conditional cuBLASLt fallback; that is not a dedicated DeepGEMM SM121 kernel. |
| `nv_dev` | `b64107f2b9599ca76445b7f62eedf66bae1d095b`, 2026-09-24 | 41 `sm120` paths, including numerical kernels, heuristics and regression fixtures. Dense and M-grouped BF16/FP8/FP4 entry points contain major-12 dispatch. |

[Pinned main GEMM dispatch](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/csrc/apis/gemm.hpp),
[pinned development GEMM dispatch](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/apis/gemm.hpp).
These establish source eligibility, not successful SM121 compilation, execution
or correctness on the dedicated `.158` machine.

The frozen development README explicitly reports execution on **SM120 with
CUDA13.2**, using `compute_120f` / `sm_120f`, and excludes SM121 from that
validation. Its major-12 dispatch makes GB10 an evaluation candidate; the
published SM120 results do not qualify the Spark.
[Development coverage](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/README.md#sm120-coverage).
A fresh public reference check confirms both branch pins unchanged and the
three reported issues still open. All32 previously captured files and23 Git
blobs verify again; no numerical source is executed.
[Read-only recheck receipt](benchmarks/2026-10-05/dgx-deepgemm/recheck.json).

## Fit with the current Qwen checkpoint

LIE currently reads **MLX affine INT4/group32** weights, with scales and biases,
and preserves TensorFold's BF16 dequantization and reduction order.
[Checkpoint contract](QWEN-MLX-CONFIG.md), [numerical QMM contract](CUDA-QMM.md).
DeepGEMM's floating-point FP4 weights and block scales are a different
representation. Equal bit width or group size does not make the packed payloads
interchangeable. Requantizing activations/weights to FP8/FP4 would introduce a new
numerical path and cannot be called a one-to-one port.
[DeepGEMM layout interface](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/apis/layout.hpp).

| Candidate use | Assessment for this engine |
| --- | --- |
| BF16 dense/grouped GEMMs | First candidate for an isolated comparison, using the exact existing BF16-rounded operands. Tile/reduction changes still require full output and state comparison. |
| FP8/FP4 dense/grouped GEMMs | Relevant to future compatible checkpoints or a separately qualified precision option. Current affine INT4 requires a conversion/dequantization path. |
| MoE grouping and device masks | Useful techniques to study for prefill/batching and graph replay. Packing, padding, routing, unpadding and reduction costs must be included. |
| SM12x heuristics and pipeline | Useful implementation research for TMA loading, warp specialization, shared-memory staging and small-M/split-K choices. Hardware-specific constants are not GB10 measurements. |

The development BF16 kernel separates loading and matrix work across warps.
Its heuristic accounts for tile waves, stage capacity and split-K reduction
cost. These suggest experiments; they do not establish a speedup on our shapes.
[BF16 implementation](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/deep_gemm/include/deep_gemm/impls/sm120_bf16_gemm.cuh),
[SM12x heuristic](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/jit_kernels/heuristics/sm120.hpp).

Materializing every INT4 weight as BF16 would expand its packed data fourfold
before accounting for metadata. Whether temporary dequantization pays off
depends on reuse and memory traffic. That is especially uncertain at C1 decode.
Prefill or multiple routed rows may amortize the preparation; this is a
hypothesis to measure, not a throughput prediction.

## Features with different contracts

The same frozen development pin also contains an SM12x HyperConnection
prenorm GEMM. Six additional official files verify against the recorded Git
tree and blob identities. Its interface takes BF16 activations and F32 weights,
uses TF32 MMA, and restricts output columns to at most128, in multiples of8;
K must be a multiple of64. The current Qwen HC has low rank320 and affine
INT4 projections, with its own per-stream normalization and BF16 rounding.
This entry therefore cannot directly replace the existing HC projection.
Its TMA/split-K implementation may inform a later experiment, requiring a
separate numerical gate. The general upstream test uses a tolerance rather
than complete model-state/logit equality; those tests have not been run here.
[Frozen HC interface](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/apis/hyperconnection.hpp),
[SM12x implementation](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/deep_gemm/include/deep_gemm/impls/sm120_tf32_hc_prenorm_gemm.cuh),
[source receipt](benchmarks/2026-10-05/dgx-deepgemm/hc-assessment.json).

The fused Mega mHC entry explicitly requires architecture major10 at this pin,
so it is not a GB10/SM121 implementation. Its F32 mixing matrix and Sinkhorn
configuration also differ from the current Qwen factorized HC contract.
[Frozen Mega mHC interface](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/apis/mega_mhc.hpp).

Mega MoE overlaps expert-parallel NVLink communication and computation with
multi-process symmetric memory. That published configuration does not correspond
to our single-Spark owner. The MQA indexer computes weighted ReLU scoring;
it does not directly implement the current Qwen QSA attention semantics.
[Official interfaces](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/README.md).

Kernel pipelining does not itself establish the C17 inference reactive policy
or a reactive speedup. LIE must retain ownership, bounded admission, cancellation,
loans, stream/event completion and observability in the shared engine core.
Upstream Torch types stay behind any experimental numerical adapter. The public
GEMM entry points use Torch tensors and C++ wrappers; integrating them would
require a private CUDA boundary or a separate research harness.
[Development entry points](https://github.com/deepseek-ai/DeepGEMM/blob/b64107f2b9599ca76445b7f62eedf66bae1d095b/csrc/apis/gemm.hpp).

DeepGEMM is MIT licensed. Any later source import must retain its notices and
record the selected numerical dependencies and pins.
[Upstream license](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/LICENSE).

## Reported regressions and evidence limits

Direct API snapshots show all three reports open at inspection time:

- [#417](https://github.com/deepseek-ai/DeepGEMM/issues/417): numerical regression reported on GB10 for earlier `nv_dev` FP8 revisions.
- [#425](https://github.com/deepseek-ai/DeepGEMM/issues/425): SM121a variable-length paged indexer failure and long-context batching limitation.
- [#444](https://github.com/deepseek-ai/DeepGEMM/issues/444): SM120 grouped FP8 illegal access reported on CUDA Graph replay.

These are upstream reports, not failures reproduced by LIE. Their open status
does not prove the pinned head still has every reported defect. Conversely,
finding source dispatch and regression tests does not prove those defects are
resolved on GB10. No upstream benchmark value is presented as a LIE result.

## Evaluation order

1. Complete the original multi/tree/pending-state execution path and preserve
   the established model comparison. The earlier diagnostic traces identify
   scoring/attention and execution differences as substantial gaps;
   [that profile](DGX-EXECUTION-PATH.md) is historical, not an ablation of today's
   candidate. DeepGEMM does not implement the missing GDN tree/replay flow.
2. Capture representative actual GEMM operands and shapes from that baseline.
   Start an isolated BF16 experiment at the frozen development pin, retaining
   the same stored weights, activations, output dtype and accumulation contract.
3. On freshly admitted `.158`, verify outputs, guarded cancellation, graph
   capture/replay and CUDA sanitizers before model selection. Deterministic
   execution alone does not establish bitwise equality with TensorFold.
4. Measure warm steady-state kernels **and** full operator preparation/reduction,
   then full-model PP/TG, peak memory and concurrency. Separate JIT/build/cold
   preparation from steady-state timings and compare actual per-layer row counts,
   not the entire context length as if it were one GEMM.
5. Select a numerical backend only after the matching model state/logit and
   performance gates pass. Treat FP8/FP4 as a separate precision experiment.

The assessment is complete; installation, numerical qualification and integration
remain future work. Current porting performance and acceptance are unchanged.
