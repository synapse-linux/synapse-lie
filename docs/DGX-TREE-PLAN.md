# Original host tree scheduling in C17

The new `lie/tree_plan.h` API prepares the original host-side tree schedule in
C17. It is independent of HTTP, CUDA, model weights and numerical execution.
The current model graph does not select or link it; full GDN/attention dispatch,
pending replay and model state acceptance remain open. The ongoing frozen
deferred-flow GPU source/build does not include this additive preparation.

## Exact original policy and checked loans

The reference is the unchanged TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788
`src/tensorfold/cuda/kernels/gdn.py`: `_order_slots`, `schedule` and `plan_host`.
Each sequence has one root and parents preceding children. It tries depth-first
and stable `(depth,node)` visiting orders; the smaller saved-state count wins,
with depth-first winning ties. Released slots are reused in ascending order.
Entries concatenate global node indices, source/destination slots and stream
starts exactly as the original; more than32 required slots is refused.

The C17 implementation uses bounded caller-owned scratch, with no allocation,
host wait, thread, device call or numerical arithmetic. It validates all parent
values and mutable/immutable loan ranges before producing outputs. Every tree's
slot requirement is proved before any output is written, so a late invalid or
over-budget sequence leaves the entire output and info untouched. Workspace
may change on a refusal. Inputs remain immutable for the complete call; plans,
GPU tables and their state operands will require completion-bound loans when
the numerical dispatcher consumes them.

The translated scheduling policy retains Apache-2.0 provenance; checked loans,
API, comparator and runner are first-party MIT. Existing upstream imports,
licenses, numerical kernels and qualified snapshots are unchanged.

## Actual CPU proof and remaining integration

The comparator executes only the three original host functions from their
verified AST, without importing Torch or initializing CUDA. Its deterministic
2356-case corpus includes every parent tree through seven nodes,1200 random
trees,240 multi-stream windows, continuation-first combs, invalid trees and
large chain metadata through1048576 rows. GCC/Clang/ASan/UBSan each match all
6293755 int32 fields in2348 valid cases and all eight original refusals. Three
focused private CTest suites also pass. Short, overlapping, wrapping and
unaligned loans and late invalid streams preserve sentinel outputs.

The large chain cases are host scheduling metadata. They do not establish1M
model admission, GPU memory fit, context quality, numerical parity or throughput.
Local LSan remains disabled for the existing ptrace environment. Sources,
oracle fixture, compiler artifacts and actual exit codes persist under
`evidence/native-tree-plan-local-r2/` outside `/tmp`.
[Source-bound CPU receipts](benchmarks/2026-10-04/dgx-tree-plan/preparation.json).

The original `gdn_multi.Tables` selects the shared tree kernel even when one
stream is live. Slot0 chains launch128 threads with eight value rows per warp;
the current native serial decoder launches1024 threads per value head. The
original has six slot-dependent launch variants, pointer-table and single-state
branches, deferred accepted-row folding, optional chain final state, and
multi-layer replay. These are source facts, not measured speedup explanations.
Current numerical/state/performance evidence still belongs to preceding frozen
sources; preparing this planner does not accept those different numerical paths.

Next integrate the complete original tree/front/back and attention multi-row
dispatch with the exact pending/convolution/cache tables and original borrowed
state boundaries. Preserve C17 credit, readiness, cancellation and drain-before-
retirement independently of HTTP. Actual CUDA guards and full-model state/logit/
output/performance controls remain required before selecting the new path.

```sh
python3 -B tools/tensorfold-v061/check-tree-plan.py \
  --output evidence/native-tree-plan-local-next
```
