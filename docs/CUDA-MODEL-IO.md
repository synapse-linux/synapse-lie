# Native token embedding and final vocabulary projection

The additive C17 contracts in `cuda_embedding.h` and `cuda_head.h` cover token
lookup and final HC mixer/vocabulary projection. They share the existing weight,
HC and affine4 projection libraries, independently of HTTP, benchmark clients
or an upstream serving runtime. These components do not yet form a complete
CUDA model executor.

## Quantized input and output

`lie_qwen_io_weights` binds two independent affine4/group32 matrices from the
pinned checkpoint: `language_model.model.embed_tokens` and
`language_model.lm_head`. Both shapes must match configuration vocabulary and
hidden dimensions. Missing head weights are rejected; there is no implicit
weight tying. Metadata-only binding borrows the complete index; bindings retire
before the index closes. Bounded row reads belong to the loading owner and
preserve checkpoint bytes. The head is packed separately into the existing
fragment format without requantization. The final HC mixer uses the separate
HC binding with `has_inject=0` and explicit calibrated scale/delta convention.

The GPU embedding reads I32 token IDs and raw row-major U32 words/BF16 scale and
bias planes. Each value is BF16-rounded F32 FMA of its nibble, scale and bias,
then copied into 1/2/4/8 residual streams. Only selected rows are dequantized;
the vocabulary table stays quantized. Dimensions are positive multiples of 32
through 65536, rows through 65535 and vocabulary through 1048576. These are
operator bounds, not qualified model context lengths.

The final head borrows residual streams and their matching PSS from a completed
producer, performs HC readout without injection, and projects the mixed BF16
activation to full-vocabulary BF16 logits. No additional output normalization
is inserted. The projection reuses HC group sums; prefill and decode retain
their existing distinct arithmetic. The caller explicitly selects rows:
normal prefill needs only the last row, whereas batched decode or verification
can use several. A selected residual and its PSS must describe the same row.
No sampling or accepted-token publication is performed here.

## Submission and faults

Descriptors contain C fields, bounded spans and one borrowed non-default CUDA
stream. Embedding validates seven canonical spans; the head validates 24 and
the exact HC-to-projection connections. All canonical used spans are disjoint.
Shape/alias validation precedes any submission. Head orchestration is C17;
only the selected numerical kernels use CUDA/C++.

Embedding optionally accepts an immutable U32 upstream status. Head requires
one. Nonzero status suppresses numerical input reads and output writes, including
uninitialized operands, and propagates an aggregate fault. Neither operation
waits on the CPU, creates a host thread, allocates buffers or changes state
frontiers. Graph capture pins the same descriptors' shapes and allocations.
Cancellation or a partially failed enqueue still requires retaining everything
until completion/drain. Enqueue success alone never authorizes consuming output.

| Embedding status bit | Meaning |
| --- | --- |
| 1 | Negative or out-of-vocabulary ID; that entire row stays untouched |
| 2 | Nonfinite selected scale/bias or BF16 result; that group32 stays untouched |
| 4 | Upstream fault; all output stays untouched |

Other groups/rows may have been written on an ID/numerical fault. Each call
resets its own status on the stream before the lookup; no kernel reads a flag
that peer lookup blocks are writing. The upstream status remains immutable.

| Head status bit | Meaning |
| --- | --- |
| 1 | Upstream fault; all numerical output is suppressed |
| 2 | Nonfinite final mixed activation |
| 4 | Nonfinite output logit |

The final checker resets/aggregates its own status after projection and skips
numerical reads on an upstream fault. A numerical failure can leave dirty
candidate logits. All output requires successful enqueue, successful device
completion and zero final status. Flags and logits are temporary execution
data, not KV cache or persisted prefix state.

## Qualification scope

The fixture tests lookup against an independent scalar GPU byte/nibble decoder
with FP64 arithmetic. Final head output is compared exactly with decomposed
HC plus projection, while every vocabulary logit's projection is checked
against an independent GPU FP64 accumulation envelope on the produced mixed
activation. Original HC arithmetic has its separate prior qualification. This
does not claim independent end-to-end TensorFold model parity.

Cases cover PP/TG, uneven chunks, CUDA graph replay, invalid I32 boundaries,
NaN and BF16 overflow, late poisoned mixed/logit values, recovery using the same
graph, and uninitialized operands behind nonzero guards. Original weights and
synthetic residuals are distinguished from wholly synthetic geometry. CPU
fixtures check metadata-only binding, independent matrix identity, boundary row
reads, truncated files/read errors, span rejection and submission-failure order.
No CPU original-weight forward is implemented.

Numerical and graph cases cover original 1/7/33-row PP/TG and all 248320
vocabulary outputs. Instrumentation is reported separately: original 33-row
memcheck, one-row full-vocabulary racecheck/initcheck, and synthetic 33-row
checks in both modes. Automatic racecheck worker selection caused two platform
thermal stops. A one-worker prefill attempt stayed cool but reached its time
budget; the final instrumented decode/prefill use one/two analysis workers.
These are sanitizer CPU workers, not inference owner threads. No numerical
code, thresholds, driver settings or service configuration was changed to
address instrumentation cost. Every stopped attempt is retained.

The native result is recorded in the
[verification receipt](benchmarks/2026-10-02/dgx-model-io/verification.json).
All six original cases, eight synthetic arms, 25/25 native Debug and sanitizer
CTests and the scoped GPU checks above pass. The receipt retains four stopped
attempts and 169 verified files; all 83 recorded owned identities are absent
and the lease is free at postflight. Maximum original projection error/bound
ratio is 0.00527743972; this is not a relative model error or quality score.

Full model/session/completion ownership, PLE, sampling, MTP, vision, model-state
RAM/optional SSD and matched quality/performance remain required. The reference's
fused small-row HC path is still a performance gate. Same-stream ordering and
device guards are not measurements of reactive throughput improvement.
