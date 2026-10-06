# CUDA sampling in the shared C17 engine

The owned 48-layer text path can sample its completed BF16 vocabulary row on
CUDA. The shared generator consumes an immutable sampled-token loan and retains
its existing demand, cancellation, input acceptance and output publication
frontiers. HTTP and benchmark clients own no sampling implementation.

The C17 session preallocates scratch and a device result, enqueues two CUDA
kernels after successful decoder validation, copies eight result bytes to pinned
memory, and exposes READY only after the existing completion bridge confirms
that copy. At vocabulary248320 the previous host row transfer was496640 bytes.
The generator validates the loan shape, alignment and token range before
accepting input; cancellation or a numerical error prevents publication.

`lie_execution` internal asynchronous ABI3 adds optional immutable sampling
configuration and the TOKEN result format. This is separate from the existing
completed-call executor ABI2. Providers without the callback retain BF16/F32
rows and the shared host sampler. CUDA selects the device path by default for
greedy or effective top-k1..64. Other valid settings, including unrestricted
sampling on a larger vocabulary, retain the full host rule. No vocabulary is
silently truncated to obtain a faster result. `synapse-lie-bench --sampling
host|device` provides a controlled comparison; JSONL records the selected
`sampling_backend` and the report parser refuses changes within resident trials.

The kernels validate the entire row, select ordered candidates using descending
BF16 value and increasing token ID for ties, then apply the position/seed/token
keyed uniform/Gumbel draw, temperature floor and nucleus rule. They retain the
host binary64 summation order through top-k64. CUDA and host transcendental
functions can differ near a decision boundary; measured token equality does
not establish universal floating-point identity or equality with upstream
`torch.topk` truncation for large boundary ties.

Numerical tile payload at vocabulary248320 is125388 bytes. Shared planning
now returns the padded125392-byte extent, plus an eight-byte result, so packed
requests retain an eight-byte-aligned125400-byte stride. This fixes the actual
C2 collective refusal at the second sampler; numerical tile offsets/kernels
and ABI layouts remain unchanged. Packed C1..C16 metadata and benchmark budget/
lifetime tests pass Debug and ASan/UBSan/LeakSanitizer. The original failed C2
run (exit3) is retained; corrected SDK/model qualification is still required.
Planning includes this
storage, pinned result and owner metadata before allocation. No thread, forward,
allocation or synchronization is added inside the normal enqueue path. Loans
remain live until stream/I/O retirement and explicit window resolution.

The sampler is first-party MIT CUDA/C++ numerical code; orchestration, lifetime,
contracts and generator remain C17. Its keyed draw follows the independently
pinned MIT TensorFold exact-sampling rule. The retained small pairwise reducer
has the NumPy BSD-3-Clause attribution and notice. This does not import code
from the separate AGPL vLLM recipe.

Qualification is performed on the dedicated .158 GPU. The seven focused CTests
pass in native Debug, Release and ASan/UBSan. Standalone CUDA host-rule vectors,
shared-generation and direct-session GPU checks pass, as do sampling memcheck
and initcheck. A bounded racecheck covers the two full-vocabulary top-k64 kernels, and
shared-generation memcheck passes. The exhaustive racecheck attempt is retained
with supervisor125/container137 after an owner-directed bounded stop. Original
model controls complete 26 requests through 128K: native host/device full output
IDs agree, with no stable short-context decode gain and an 11.04% difference in
one long pair. Sampled prose diverges from upstream at output 21; captured GPU
rows and replay with the unchanged original draw locate the difference in
forward logits. Full numerical/performance parity remains open. See
[complete rates, graph, native receipts and diagnostic](DGX-NATIVE-SAMPLING.md).
