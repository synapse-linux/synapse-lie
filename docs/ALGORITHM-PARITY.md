<!-- SPDX-License-Identifier: MIT -->
# Algorithm parity before performance comparison

## Output-slice restoration verified on the actual model

The subsequent native checkpoint `32a5209` restores the output-projection/HC boundary
for the opt-in original decode, in both linear and attention layers. Split-K
QMM emits all FP32 slices into preallocated graph storage; the following HC
sums them in slice order and rounds once before the original BF16 blend.
The standalone QMM contract is unchanged. Within these composed branches,
`output_f32=1` explicitly means retained `[split_k,rows,dims]` slices and is
refused for prefill or unsplit shapes. All slice extents participate in alias,
guard and budget checks. Attention's finite observer checks every FP32 slice.

The shared C17 state/session/generator, pending acceptance and borrowed stream
remain in use, without another worker, stream, per-round allocation or host
wait. The old reduced-BF16 path remains available. Seven focused metadata/
ownership tests pass in GCC Debug, Clang Release and ASan/UBSan/LSan, including
short buffers, last-slice alias/guard rejection, HC consumer binding and every
submission failure boundary. These tests do not execute model arithmetic.
The dedicated `.158` SDK delta and seven ARM64 fixtures in each of Release
and ASan/UBSan/LSan pass. Capsule `21556b627699f60a` rebuilds eight translation
units in seven private archives; 72 other archives remain byte-identical.
The build controller retains exit 125 because Docker returned identical mounts
in a different list order. Independent leased postflight
`native-output-slices-verify-r1` exits 0 after checking all mount fields,
source/artifact hashes and retired process identities. Both receipts remain in
the [preparation record](benchmarks/2026-10-05/model-cycle/output-slices-preparation.json).
The GPU is free and the reference remains stopped.

The subsequent `native-output-slices-model-r1` GPU campaign exits 0 for the
observer build, native model and unchanged original. All **1848 complete fields**
match byte for byte: 2,822,338,080 bytes. These include the preceding 984 fields
(unchanged values), every full-vocabulary logit/sample/output ID and 864 new
boundary fields across all 48 layers in first/final decode rounds. The new
fields capture BF16 input, FP32 input sums, all eight FP32 output slices,
incoming residual/injection, outgoing residual/PSS and HC mixed output/sums.
Every one of the request's 12,240 producer/consumer handoffs is checked.

This verifies the restored output-projection/HC boundary for C1 AR at physical
prompt 131072/output 256, capacity 262144, chunk 2048, KV8 and no MTP.
[Terminal receipt](benchmarks/2026-10-05/model-cycle/output-slices-qualified.json),
[all field hashes and sizes](benchmarks/2026-10-05/model-cycle/output-slices-fields.json).
The diagnostic program uses ASan/UBSan/LSan; its capture waits exclude throughput
interpretation. This is not full-model CUDA fault/replay qualification or batch/
mixed-shape coverage. The controller and owned children are retired, reference
STOP and free-GPU postflight pass. All previous failed receipts remain intact.

The output-boundary finding below is addressed for this new C1 model checkpoint;
the other reviewed differences and wider stage reviews remain open. This result
does not close the whole-path algorithm gate or provide a speed result. The frozen audit below describes its preceding model-qualified SDK;
rerunning that audit against this changed worktree correctly refuses stale
source attribution.

## Required comparison order

The native engine is **not yet an accepted one-to-one conversion** of the
frozen TensorFold path. The owner requires algorithm parity first, followed by
numerical verification and then a performance comparison of those same builds.
No new comparative throughput campaign is admitted while the known path
differences below remain unresolved. Diagnostic GPU runs needed to verify a
conversion are a separate step and retain the existing ownership protocol.

The previous actual-model comparison establishes exact values for 984 complete
named fields, all 256 full-vocabulary logits, device samples, output IDs and
final pending metadata at a physical 131072-token prompt. It does not prove
that the same intermediate operations produced those values. Previously
recorded timing controls remain observations of different implementations;
they cannot establish the cost of Python versus C or of reactive scheduling.

## Frozen source review

`tools/tensorfold-algorithm-audit.py` verifies all 815 imported original files
at source pin `17c73e189f5e6a5304cda7ea37f086f9c49b4788` and recipe pin
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`, plus 230 production/build sources
against the manifest of the actual tested native SDK. One header has exactly
two subsequent documentation edits; reversing only those exact edits must
reproduce the whole compiled header hash. No executable source exception is
permitted. The original import, numerical binaries and retained GPU evidence
are unchanged.

The [source-bound inventory](benchmarks/2026-10-05/model-cycle/algorithm-audit.json)
contains file hashes and line anchors for every finding. It is a reproducible
record of a manual source review, **not an automatic equivalence proof**.
Nine further stage reviews remain explicit; neither source hashes nor matching
final outputs automatically close them.

| Part of the active path | Frozen original | Model-qualified native SDK | Status |
|---|---|---|---|
| Decode output projection to HC | Returns ordered FP32 K slices; HC reduces and rounds the branch | QMM cluster reduces to BF16 before HC mode 1 | Fusion/dataflow differs |
| Decode attention at C1 | `attn_multi.Step`, per-row stream/cache tables | Single-state attention block | Selected path differs |
| Prompt QSA pooling | Once for the entire prompt piece | Combined pool/score call for each 256-row window | Operation placement differs |
| Prompt QSA/attention launch bounds | Each 256-row window's end | Whole prompt piece's end retained in each window | Dispatch bounds differ |
| Long QSA selection | Four radix passes; TB4096/8 warps for rows >=64, TB8192/16 warps otherwise | Four radix passes; TB4096/16 warps for both, listing in 512-entry pieces | Geometry/listing decomposition differs |
| Next prompt PLE reads | Reads the next piece while the current piece runs | Current admitted window's jobs | Read-ahead path differs |
| Fault checks and publication | Original engine's mechanisms | Additional finite/status checks, credits, completion and drain ownership | Intentional LIE work to inventory separately |

The QSA selector uses the same ordered keys, short-path 33-step cutoff search
and long-path four radix passes. Its differing work partition is not evidence
of a different top-k mathematical rule. Likewise, an unfused reduction can
compute the same arithmetic result while executing a different GPU dataflow.
Both distinctions matter for the requested one-to-one baseline.

The earlier restorations of pending GDN state, HC prompt fusions, shared HC
buffers, deferred MoE and QSA score tile BB64 retain their existing evidence.
They do not close the remaining differences in this table. MTP and vision
continue in their separate fork. Batched/mixed forward, dynamic cache growth
and single-slot CUDA graphs remain whole-engine obligations; the current C1
fixture cannot qualify them.

## Acceptance order

1. Map each original stage and active branch to its native implementation:
   inputs, state frontier, shapes, layouts, quantization, accumulator precision,
   rounding/FMA boundaries, reduction order and outputs. Review prompt,
   first decode and subsequent pending rounds separately.
2. Restore the selected algorithms and execution decisions, including fused
   consumers, scratch reuse, launch bounds, table dispatch and PLE read-ahead.
   Explicit LIE lifetime/fault/credit work must stay visible and preserve the
   shared reactive core; silently bypassing it is not parity.
3. Verify equal-input intermediate values and state transitions on `.158`,
   then the complete model sequence. Bind all evidence to the exact original
   and native sources/builds. A failure stays recorded and prevents promotion.
4. Once those gates pass, compare uninstrumented runs with identical workload,
   sampling, warmup, repetitions and symmetric cooling/admission. Measure
   prefill, decode and load separately. Profiling instrumentation is excluded
   from throughput acceptance.

Algorithm/sequence review, numerical equality and execution parity are separate
decisions. Algorithm parity does not logically guarantee performance parity:
the generated device code, memory traffic and explicit runtime work can still
have different costs. The final performance objective remains open until it is
measured. No language-based speedup is assumed.

## Reproduce this source audit

The SDK manifest is retained at
`evidence/algorithm-parity-audit-r1/compiled-source.json`; its SHA256 must be
`f5e67c148dcb45649cfe33c0f8a266aae1da84a533c329ac3649e325330e3c8a`.

```sh
python3 -B tools/tensorfold-algorithm-audit.py \
  --compiled-manifest evidence/algorithm-parity-audit-r1/compiled-source.json \
  --output evidence/algorithm-parity-audit-r1/new-audit.json
```

The output file must not exist. A valid audit exits 0 and explicitly records
`algorithmic_parity_accepted: false`, `execution_parity_accepted: false` and
`performance_comparison_acceptance_ready: false`. Adding `--require-parity`
returns 1 for this open gate. This is an expected refusal, not a failed GPU
test. Stale or unrecognized source changes refuse the audit; the frozen report
must not be applied to a subsequent implementation. Initial audit preparation
failures and actual command exit codes remain under the same evidence directory.
