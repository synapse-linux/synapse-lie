# CUDA attention memory layout and original-model profile

The C17/CUDA base engine retains the TensorFold numerical algorithm at MIT pin
`191188075bca56a7c71074a79375eb4c1cb22e1c`. The attention kernel now permutes
its private shared-memory tiles to distribute QK and transposed PV accesses
across banks, with aligned 32-bit loads for adjacent BF16 pairs. Arithmetic,
cache encoding, C17 contracts, guards and reactive completion remain unchanged.
No inference thread, host synchronization or dependency is added. Required
TensorFold notices remain in `third_party/TensorFold-LICENSE`; this CUDA memory
mapping is LIE-owned.

## Why this path

The original 8K/C1 Nsight Systems trace excludes weight loading from the
following phases. Prefill begins at the first embedding GPU start and ends at
the first vocabulary readback; decode ends at the final vocabulary readback.
These profiler boundaries differ from request timing and include profiler cost.

| Baseline trace | Phase duration s | GPU kernel union s | Attention chunks s |
| --- | ---: | ---: | ---: |
| Prefill | 7.849658304 | 7.278886880 | 3.865600768 |
| Decode, 31 intervals | 1.674069536 | 1.241055104 | 0.399745152 |

The attention chunks are the largest kernel cost in both phases. They already
use BF16 Tensor Cores; this change addresses operand access in shared memory.
The trace supports prioritizing this kernel. It does not measure a reactive
versus non-reactive scheduler or attribute all GPU gaps to scheduling.

## Qualification

Native `.158` tests compare int8 attention partials, final output and gated
output byte-for-byte against the pinned TensorFold compiled oracle. All 12
int8 cases pass. Five BF16 cases pass the independent GPU FP64 oracle threshold.
Dense/sparse selection, 1/7/33 rows, 256K/1M operator capacity, row partitioning,
graph replay, fault suppression/recovery and immutable cache/query inputs are
covered. Operator capacity coverage is not original-model context quality.
Twelve full/tiled block cases also pass with exact outputs/cache bytes. CUDA
memcheck and initcheck report zero errors.

Only the changed attention object is recompiled for production; unchanged
Release libraries/objects come from verified capsule `31482bf8fc6e1531`.
Candidate source capsule is `83076cdd002689bb`. The fixture uses its corrected
previously qualified nonzero biases. Two build-controller failures are retained:
a source allowlist omitted two comment-only header changes, then a link found
missing fixture objects. The retry builds those unchanged fixtures and reuses
the successfully compiled kernel. No failed result is replaced.

Nsight launches inference in a different process group. The supervisor now
provides opt-in `--process-tree`: live ancestry proves ownership, PID start ticks
are checked and pidfds pin signal targets. Unknown/reparented processes are not
adopted by name or UID. Native CPU tests verify cross-session descendants,
retirement of a previously observed orphan, stale-identity rejection and an
unrelated process remaining untouched. All 11 runner tests and nine admission
tests pass. The initial profiler rejection is retained; the successful retry
uses the already qualified base engine and matches all 32 output IDs.

## Measurements

Original-model workload: 8192 repetitive physical prompt tokens, C1,
capacity262144, chunk2048, int8 KV, 32 greedy outputs,
top-k20/top-p0.95/seed1234. The two unprofiled arms are separate from the
candidate trace. Loading/setup are excluded from prefill/decode rates. This
workload is not a quality test. There is one observation per arm.

| Version | Load s | Setup s | Prefill-to-sample s | Prefill token/s | Decode s (31 intervals) | Decode token/s | Generation wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 130.806450 | 0.196642 | 7.733466 | 1059.292125 | 1.650838 | 18.778337 | 9.384305 |
| candidate | 128.157433 | 0.178486 | 7.461560 | 1097.893702 | 1.623881 | 19.090073 | 9.085441 |
| profile | 125.374007 | 0.200714 | 7.478969 | 1095.338116 | 1.644476 | 18.850990 | 9.123446 |

All three arms return the same 32 output IDs, also matching the earlier acquired
TensorFold 8K reference. Device session allocation remains 5709588232 bytes.

| CUDA trace | Attention prefill s | Attention decode s |
| --- | ---: | ---: |
| baseline | 3.865600768 | 0.399745152 |
| candidate | 3.689936576 | 0.394240192 |

Observed unprofiled rates rise by 3.64% for prefill and 1.66% for decode.
The change is modest; a single pair does not establish stable throughput gains
or their variance. The old exploratory TensorFold 8K measurement remains
2597.50 prefill token/s and 34.76 decode token/s (different timing boundaries,
allocated slots and resident features). The performance target is still unmet.
This change has not yet been measured with the original 128K prompt.

The successful window restores the pinned TensorFold container with unchanged
configuration, image and mounts. The receipt records all native exit codes,
retained failures, source/binary hashes, postflight identities and the free
lease. Raw traces/logs remain in persistent local `evidence/` and on `.158`.

![8K whole-model rates and attention kernel costs](benchmarks/2026-10-03/dgx-attention-layout/benchmark.svg)

- [Complete timing and allocation values](benchmarks/2026-10-03/dgx-attention-layout/measurements.csv)
- [Exact output IDs and per-output timestamps](benchmarks/2026-10-03/dgx-attention-layout/measurements.json)
- [Qualification and source/binary identities](benchmarks/2026-10-03/dgx-attention-layout/verification.json)
- [Baseline phase profile](benchmarks/2026-10-03/dgx-attention-layout/baseline-profile.json)
- [Candidate phase profile](benchmarks/2026-10-03/dgx-attention-layout/candidate-profile.json)

MTP and vision remain with the other fork. Base-engine work still includes the
remaining fast inference paths, native multisequence GPU batching, shared
prefill workspace, next-chunk PLE reads and production shared-client binding.
The existing C17 owner, bounded I/O worker and completion lifecycle are
preserved; these measurements do not establish a causal reactive speedup.
