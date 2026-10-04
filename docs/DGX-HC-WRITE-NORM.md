# HC writeback/normalization conversion candidate

This increment ports the complete five-mode original HC write/norm operator,
its private preparation and its prompt selection into C17-owned compositions.
It is a locally tested candidate, not an accepted numerical or performance
replacement. The latest qualified GPU checkpoint remains1fad07c and its
[activated128K evidence](DGX-HC-PROMPT.md). Those receipts are immutable and do
not qualify the changed CMake/runtime sources.

The source reference is TensorFold v0.6.1 at
17c73e189f5e6a5304cda7ea37f086f9c49b4788:
`families/qwen4_exp/cuda/hc_fused.py`, `hc_check.py` and the `hc_block` selection
in `forward.py`. Upstream Apache-2.0 attribution is retained alongside MIT
first-party contracts and ownership. No Python model forward is introduced.

The candidate preserves modes0..4, ordered branch accumulation/BF16 writeback,
per-stream256-column square partials, normalization and group32 sums in one
row/four-warp CUDA launch. CUDA instruction/layout equivalence must still be
proved against unchanged original outputs; source resemblance does not prove it.
Its additive ABI supports exact H/HOUT aliasing or disjoint buffers. Mode0
copies disjoint HOUT to satisfy the existing immutable-input C owner.

Private startup uses the original seed1927, rows7, D2560, four streams,
nine slots and three partials, drawing seven private inputs and checking all
five modes. The process-lifetime C17 decision is independent of the existing
upmix decision. Exact mismatch or a successfully drained exception selects the
released path; undrained failure stays fatal. Pending DMA storage is separate
from the published decision. The caller retains scratch and temporary startup
stream until successful completion/retirement.

After a successful check, actual prefill rows>16 selects the operator in both
HC compositions of linear/attention layers and consumes its ready normalized
outputs without another normalization launch. The head remains on the original
separate readout behavior. Inference adds no allocation, host wait, thread or
publication. Deferred MoE branch folding, in-place production stream reuse and
original full buffer lifetime/reuse are still a separate remaining group.

Thirteen focused CPU fixtures pass Debug and ASan/UBSan, covering120 shape/mode/
in-place cases,59 private-operation fault boundaries, all five preparation modes,
fallback/cache/delayed DMA/concurrent first callers, canonical layer validation
and model startup/retirement. They perform no CPU model arithmetic or GPU work.
Local leak detection is off under ptrace; dedicated leak-enabled qualification
is pending. [Source-bound local records](benchmarks/2026-10-04/dgx-hc-write-norm-local/local-tests.json).

Dedicated .158 also completes14 CPU fixtures each in Debug, Release and
ASan/UBSan with leak detection enabled. The full CUDA build is currently live
in `native-hc-write-norm-qualification-r1`; its numerical arms are pending.
The prepared unchanged-original oracle freezes seven inputs/20 outputs and
records five sets of compiler artifacts. C diagnostic wrappers will bind47
actual private inputs/released/fused outputs to those bytes, with60 nonzero-guard
cases and six execution/sanitizer variants. These are planned numerical gates,
not successful device results. [Completed CPU controls and source bindings](benchmarks/2026-10-04/dgx-hc-write-norm-preparation/preparation.json).

The separate full-model observer is prepared to require6144 write/norm enqueues
and6144 upmix enqueues before accepting548 observed128K state/logit fields and256
outputs. Neither model observation nor the subsequent uninstrumented controls
has run. The original shared demand/cancellation/completion/publication path is
unchanged by these diagnostic-only wrappers.

Failures are preserved in local `evidence/native-hc-write-norm-local-r1` through
`r5`: wrong-host DGX profile configuration, two fixture compilation errors,
then incorrect fixture expectations for legitimate H/HOUT aliasing and a tiny
aligned span that did not overflow. The corrected run is `local-r6`; sanitizer
configuration/build/test records are `native-hc-write-norm-asan-r1`. Validators
were not weakened to satisfy these fixtures.

Next gates: a coordinated .158 CUDA build; exact unchanged-original five-mode
output comparison and guard controls; host/CUDA sanitizer checks; activated
full-model state/full-logit/output capture; a separate uninstrumented matched
performance control. All five remaining engine groups and final requested
context/output/concurrency/quality coverage remain open. MTP and vision retain
their existing fork ownership.
