<!-- SPDX-License-Identifier: MIT -->
# Changed-call Q8 interval closure: R850

CPU-only replay of the two closed R822 original-model 8K/TG4 profiles. The
unchanged frozen profile reader reproduces both saved results. Every one of
the 5901 ordinary-AR dispatches matches normalized function order and geometry
across arms. All 488 generic-Q8 calls also retain single-queue ordering.
No model, Mini, kernel, selector or benchmark configuration is changed.

R822 actually substitutes 228 calls with the private CU entry; 260 generic
calls stay native. Previously the signed ledger combined all 488 calls in one
row. Matching the complete order now separates those two subsets:

| Subset, four actual forwards | Calls | Candidate minus control duration |
| --- | ---: | ---: |
| Actually substituted CU calls | 228 | +9.054 us |
| Unchanged generic Q8 calls | 260 | +62.159 us |
| All generic Q8 | 488 | +71.213 us |
| All other AR kernels | — | -68.348 us |
| All AR kernels | 5901 | +2.865 us |
| Gap between device intervals | — | +62.352 us |
| Complete AR device span | — | +65.217 us |

Both kernel and span equations close with zero residual. These are differences
between two saved diagnostic profiles, not an explanation of the independent
unprofiled AR result or proof of a clock, cache, instruction or host cause.
In particular, the whole generic-Q8 delta is not the cost of the new CU calls.

| Changed shape and execution route | Calls | Delta, total | Latency delta |
| --- | ---: | ---: | ---: |
| M128/K2560, eager | 12 | +1.760 us | +3.1520% |
| M128/K2560, captured/replayed | 36 | -0.565 us | -0.3338% |
| M512/K2560, captured/replayed | 36 | +2.284 us | +0.7776% |
| M2560/K640, captured/replayed | 144 | +5.575 us | +0.3767% |

The shape/role association uses the already-qualified C17 eligibility and
source/queue order. It is not captured kernel-argument or operand-address
identity. All original rows remain in `paired-dispatches.csv`; no unfavorable
shape, eager interval, startup forward or unchanged call is dropped.

The R806 isolated-operator positives remain valid for their own banks and
conditioning. This model profile does not reproduce every positive route.
R822's canonical whole-curve AR result remains -0.133417%, negative in both
orders; no normal promotion or retrospectively fitted selector follows. A
single favorable captured M128 group does not authorize a graph-only default.

This closes the missing changed-call attribution, not Q8 optimization. The
largest ordinary-AR Q8 entry from R849, at 8.710 ms per forward, is a different
already-specialized two-wave CU path and is unchanged by the generic-CU screen.
Its scale/layout/row transport hypotheses have retained component negatives;
they must not be repeated unchanged or described as missing imports. The
prepared HC-down prefill candidate still needs its actual resource/numerical
qualification after the owner-requested Mini. Broader ordinary-AR work needs
a distinct priced operand-delivery/reuse mechanism, with measured device
traffic before any physical-bandwidth ceiling is asserted.

Ten deliberate matching faults are rejected: missing step/call, unknown name,
changed geometry, reordered distinct events, mixed target queue, nonpositive
interval, CU outside its qualified shape or execution route, and an omitted
substitution. The initial CPU comparison failure is retained: in-memory integer
shape-map keys needed the same JSON representation as the saved string keys.
The corrected replay compares every original data field, normalizing only that
serialization and the relocated trace path. Peak local temperature80C<98C.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r850-q8-changed-call-closure/`.
No new GPU scope, physical bandwidth claim, precision change, Mini restart or
future grant.
