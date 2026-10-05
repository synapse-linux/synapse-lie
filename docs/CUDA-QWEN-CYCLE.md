<!-- SPDX-License-Identifier: MIT -->
# Original pending cycle in the native Qwen model

The additive `lie_cuda_qwen_cycle_create/plan`, session cycle constructor and
execution cycle constructor select the original C1 pending-fold decode path.
`cuda_qwen_graph` binds actual per-layer model weights and state to the complete
HC1 → input QMM → front/tree/back → output QMM → HC2 → MoE composition.
The old eager constructors remain unchanged; `synapse-lie-bench --gdn-flow
original` explicitly selects the new path and records `original-pending` in
its plan/run JSONL. The default stays eager pending complete model qualification.

The state owner allocates/pins the cycle, both per-layer pending K/V/G/B banks,
all-layer projections P, host metadata/tables and its completion storage before
inference. Device/pinned/metadata plans charge those separate allocations.
Capacity currently follows `max_rows`, including prompt chunk capacity; no
working-set or throughput improvement is claimed. There is no per-round
allocation, new compute stream, HTTP dependency or inference worker.

Prompt chunks keep the previously qualified original chain and candidate-bank
acceptance. The first decode freezes the selected recurrent/convolution bank
from the last prompt. Each subsequent tree folds preceding accepted rows into
that same selected recurrent state. Acceptance shifts convolution with frozen
counts, retains the current rows in the pending scratch bank, and flips only
scratch parity and PLE candidate parity. Recurrent/convolution selection stays
independent of the alternating PLE view. Full re-prefill after pending decode
is refused before numerical submission; original mixed-round continuation and
cross-sequence batching are not supplied by this C1 constructor.

Decode acceptance enters state `COMMITTING`, preserving the old position/history.
The shared session arms its existing completion bridge and reports `WAIT_GPU`;
advance observes actual completion before publishing `IDLE` and the accepted
frontier. Shared generation samples/resolves once and retains its token/output
credit through that wait. Cancellation after commit admission suppresses token
delivery but completes the actual accepted input; it never rolls back an
in-place fold/commit. Uncertain work poisons the owner and retains resources
until actual drain. A rejected bind before device-ticket adoption also retires
its orphaned core cohort after drain.

The nine focused CPU fixtures pass in GCC Debug, Clang Release and
ASan/UBSan/LSan: complete linear-cycle binding/order, stale/canonical/alias
refusals, nine partial submissions, state lifecycle, session/execution and
shared generator/benchmark. These fixtures never execute CPU model arithmetic.
The sanitizer's first sandboxed invocation failed because LeakSanitizer cannot
operate under ptrace; the identical suite outside that monitor passes with leak
checking enabled. Preparation failures and actual exit codes remain under
`evidence/qwen-cycle-integration-host-r1` through `host-r5`.

Private `.158` model build R1 retains exit125 for omitted pre-existing tree
source files. R2 includes those unchanged, qualified sources and is compiling
the full SM121 model/client in its own persistent directory. No old source,
artifact, reference service or other worktree is modified. Existing numerical
kernels are identical to the selected prefill baseline; new composition and
observation code remain unqualified until the new model gate passes.

The prepared full-model diagnostic retains all preceding 548 witnesses and adds
selected/other recurrent state, convolution, retained P, live rows of both K/V/G/B
banks and shared Q/Y/OUT/XS at the final accepted pending frontier. The intended
comparison is 984 complete fields, all 256 full BF16 vocabulary rows and device
sample IDs, at physical prompt131072/output256/cap262144, chunk2048, KV8,
I/O16, temperature0/seed1234 and no MTP. Diagnostic waits invalidate performance
measurements. Actual model, CUDA sanitizer/capture/fault and stable PP/TG gates
remain open; preceding performance values do not qualify this new source.

Numerical provenance remains the pinned TensorFold v0.6.1 path
17c73e189f5e6a5304cda7ea37f086f9c49b4788 and its MIT/Apache notices.
This increment adds C17 ownership/composition and observation-only CUDA finite
checks. MTP/vision belong to the separate fork.
