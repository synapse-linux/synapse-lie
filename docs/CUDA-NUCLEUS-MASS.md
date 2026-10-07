<!-- SPDX-License-Identifier: MIT -->
# Original one-rank nucleus mass composition in C17

`cuda_nucleus_mass.h` ABI1 now composes the actual original mass producer in
the shared C17 core. It queues existing numerical components on one borrowed
ordered stream. This component has not yet been selected by main request
sampling; existing bench remains AR. CUDA arithmetic, integrated model/State
and performance parity remain open.

The frozen TensorFold17c73e18 `cuda.sampling.nucleus_rows` prefix is preserved
in exactly this order:

1. Convert BF16 logits to F32.
2. Convert F32 to F64.
3. Clamp positive finite temperature with `max(T,1e-6)` on the HOST, then retain
   original HOST double reciprocal/GPU multiply.
4. Reduce each F64 row to its maximum, including the original discarded I64
   index output.
5. Preserve `_stacked(one_rank,row_top)` as views and execute its singleton
   world-axis maximum, also producing discarded I64 indices.
6. Subtract the per-row top using original ufunc add(alpha=-1).
7. Apply original F64 exp.
8. Multiply by the exact original `2**40` mass constant.
9. Apply original F64 floor.
10. Convert to I64 mass.

Operations stay separate; no fusion, identity shortcut or readback is added.
World-axis max of `[1,rows]` at dimension0 has the same original coalesced
TensorIterator metadata as the supplied `[rows,1]` last-axis reduction. This
is proved below against unchanged original iterator methods, rather than
assuming that singleton reduction can be omitted. Multi-rank gather is not
implemented by this one-rank composition.

Validation covers every pointwise/reduction stage before the first submission,
including current-pointer dispatch, shapes/dtype/stream/guard, consumed extent
and address bounds, alignment and cross-stage live-buffer protection. Unused
reduction scratch is empty. Scaled logits and I64 mass remain for `_shares`.
Original discarded indices and reduction scratch can be reused in queue order.
Two explicit temporal bindings also avoid unnecessary full-vocabulary planes:
the F32 cast can borrow the prefix of lane_b's exact full loan; the final I64
mass can borrow lane_a's exact full loan. These uses never overlap within any
operation. Other consumed regions remain disjoint. No input logits, immutable
guard or accepted State region is overwritten.

There is no hot allocation, SDK query, event, worker, wait, RNG or State
publication. All loans remain PRIVATE through caller completion or failed
drain. Submission failure stops at the failing component and leaves retirement
with the caller; private outputs are not atomic. The optional library must
later join a coherent SDK/provider/consumer build after remaining functional
implementation is complete.

One focused Debug and one ASan/UBSan/LeakSanitizer CTest pass, with sanitizers
outside ptrace. Actual C17 composition is exercised over inert endpoints for
singletons, whole-vocabulary cohorts, all four temporal-binding combinations,
invalid/overlapping loans and each of ten submission failure frontiers.
Unchanged original `nucleus_rows`, `_stacked` and `one_rank` AST functions run
over inert shape/dtype facades, stopping at `_shares`;240 cohorts match2400
operation traces, including clamp and MASS bits. Independently compiled
unchanged PyTorch9186a08b2c reorder/coalesce methods prove65535 singleton-world
axis layouts equal, including both value and index outputs. The initial oracle
negative-axis facade assertion1 is preserved; corrected oracle command exits0.
These are HOST control/metadata checks only: no CUDA/CPU tensor arithmetic,
neural forward, model fit, failure qualification or performance is evaluated.
[Source-bound receipt](benchmarks/2026-10-07/nucleus-mass/verification.json).

Next are original padded shares/cat/shard creation and packet readback,
whole-shard retry, main group producer selection and request/output integration.
Original warm/cut/prefix/pressure branches still precede current SDK/GPU
State/logit/token/stochastic/fault and matched repeated performance acceptance.
