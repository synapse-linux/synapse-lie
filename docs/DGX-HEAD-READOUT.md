# Final HC readout preparation

The pinned TensorFold v0.6.1 `qwen4_exp/cuda/forward.py::finish` always performs
the final HC readout. With `logits=False`, it skips only vocabulary projection.
For a prefill chunk without requested end rows, it selects the last stream row
and its PSS before that readout. Both the original multi-slot and decode prompt
paths invoke this finish for intermediate chunks.

The current native graph instead seals `LIE_QWEN_HEAD_NONE` immediately after
the decoder layers. Its intermediate state-only chunks therefore omit this
readout. Enabling `--prefill-heads` would also execute vocabulary projection and
does not reproduce the original branch. This source-level difference is part
of the remaining finalization/buffer work; it has not been measured as a cause
of the throughput difference.

An additive C17 `lie_cuda_head_readout_enqueue` now prepares that branch. It
validates the existing complete head descriptor and optional prompt profile,
submits the guarded HC mixer, then validates the mixed candidate. It does not
submit vocabulary projection or consume its output. A local copied descriptor
zeros projection geometry for the existing private CUDA status checker, so the
checker never reads unused logits. The caller's descriptor, profile, canonical
weight loans and arena remain unchanged. Existing full-head APIs retain their
behavior and argument layouts. Submission adds no allocation, host wait, thread
or state publication; the caller still owns completion and drain.

Three focused CTests pass in Debug and three in ASan/UBSan. They cover nullable
and active prompt profiles, canonical capacity and tiled alias refusal before
submission, both operation failures, absence of projection submission and
unchanged borrowed descriptors. These are CPU contract/submission fixtures,
without CPU model arithmetic or GPU execution. Local leak detection is disabled
under the existing ptrace environment. The first build's missing test header
failure retains exit2 in `evidence/native-head-readout-local-r1`; corrected
build/test exits are all0 in `native-head-readout-local-r2`.
The first evidence-packaging summary assertion also retains exit1; corrected
packaging verifies the three named Passed records without rerunning inference.
[Source-bound records](benchmarks/2026-10-04/dgx-head-readout/local-tests.json).

This API is not connected to the graph yet and has no GPU/model/performance
qualification. The running write/norm qualification uses its frozen preceding
source capsule and does not include these head changes. Complete its numerical
and uninstrumented model controls before graph integration. That integration
must preserve the original last-row selection, fault/status propagation,
completion fence and state-only no-logits loan, then receive fresh CPU/GPU and
complete-model controls. Pending branches, in-place stream reuse and all other
remaining engine groups stay open. MTP and vision remain with their existing
forks.
