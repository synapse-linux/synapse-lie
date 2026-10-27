<!-- SPDX-License-Identifier: MIT -->
# Four complete native-output SSM comparison frontends — R491

Four GPU-masked host frontends link the exact R490audited27-function numerical
object without rebuilding it. All24native full functions/metadata remain exact
to selected normal R482. No new GPU numerical/timing or model PP/TG claim.

| Mode | Parent | Candidate | Isolated comparison |
|---:|---|---|---|
| 1 | native decoded BK2 | compact/register-scale BK2 | complete layout versus native |
| 2 | native decoded BK2 | compact/register-scale BK4 | complete larger-K variant versus native |
| 3 | compact/register-scale BK2 | compact/register-scale BK4 | K-stage width only |
| 4 | compact/LDS-scale BK2 | compact/register-scale BK2 | scale residency only |

All kernels keep native256x128 WM8/WN1 output geometry and original160-byte
projection ABI. The graph reader checks all12arguments,including72zero
attention bytes,borrowed pointers,exact functions/grids,native convolution
boundary and all stream dependency edges. Diagnostic graphs carry38argument
values;each timing arm has three banks/114values across both timing graphs.
The complete original guarded-array/required-store/FP64/chunk/timing and equal
conditioning helpers are AST-identical to the retained baseline. The new schema
routes into that same complete numerical reader rather than an unused sibling.

Each future GPU comparison must retain11cases at seven row counts,22full
projection/convolution pairs,44case/sample FP64witness IDs spanning28distinct
encoded operand pairs,three changed-input graph replays and48timed full-array
checks. The four-part root requires88full pairs,176witness checks and192timed
outputs;all complete arrays and encoded witnesses must agree across processes.
No repeated case IDs are called distinct shapes or inputs.

Twelve focused CPU/reader/normal/sanitizer tests pass,including original schema
regressions. An added root-reader control rejects missing,added or different
encoded witness coverage. Every ABI byte,pointer,grid,attention field,wrong
symbol/mode,missing conditioning and shortened array set must be refused.
Leak detection remains enabled outside ptrace. Masked build peak77.375Cunder98C.
Four masked build-info identities and complete linked-image bindings pass.
The normal R482caller/default and paused MTP remain unchanged.

Next:one fresh bounded four-comparison synthetic GPU scope with original
retirement/review/strong/release/external checks. Only a favorable numerically
qualified operator may proceed to the shared model caller and canonical
PP2048/chunk2048/TG128C1 comparison.2300PP/37AR remain open.

[Source,commands,exact binary/image hashes and remaining gates](../../../../../development/validation/qwen-ssm-scale-register-qualifier-2026-10-27.json).

Actual four-comparison qualification is now retained in
[R492](SSM-SCALE-REGISTER-R492.md):all numerical/runtime gates pass,but every
private comparison regresses. Normal R482keeps native SSM.
