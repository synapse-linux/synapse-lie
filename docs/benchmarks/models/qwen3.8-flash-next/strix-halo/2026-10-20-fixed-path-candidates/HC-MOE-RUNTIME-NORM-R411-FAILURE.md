<!-- SPDX-License-Identifier: MIT -->
# Runtime-normalization HC failure and rounding diagnosis — R411/R412

R411 exits1 at the same first normalization-scale comparison as R409, before
timings or the complete graph/array gate. Restoring the runtime divisor alone
does not fix this discrepancy: both retained partial archives are byte-identical.
The34 invalid bindings are refused; the163840 residual F32 values in case0
match exactly. Of64 scales, row4/stream3 differs by one ULP:
native3.4482803344726562 (`405cb0a0`) versus candidate3.4482805728912354
(`405cb0a1`). No model inference or candidate performance result follows.

R412 inspects that saved synthetic archive and the exact R410 device image.
In the last two chunks, fast-math folds the squared-value sum into the running
accumulator, removing an intermediate F32 rounding that the native body retains.
CPU reconstruction of these operations reproduces the failing row:
sum215.29286193847656 (`43574af9`) versus215.2928466796875 (`43574af8`),
and the same two observed scale values. It matches58/64 GPU scales overall;
it is explanatory evidence, not complete emulation of the GPU reciprocal-square-root.
The next candidate must preserve rounding boundaries and still pass the full GPU gate.

The original workload failure, driver exit1 and strong/release passed=false
remain retained. All20 artifact hashes verify; independent external scans
confirm owned identities/groups absent, KFD empty, unchanged boot/model and
matching release registry tail. No port-availability claim for the empty port scope.
Strong `fa27915b74cf28c153a0e379313e021fd12de6daf67f5b7c253bd7ae3730ceef`;
release `05fbd81ad6e4516edd33663b3dc44df3f7ee83be1666d272ba000d610aa1711f`
at15:38:56.515848UTC. Leases=[]/owner-waived-five-fds; no waived-lock operation
is claimed. The frozen numerical reviewer was not edited or run to success.
R406 remains the selected normal model build; original quality and2300PP/37AR
remain open. MTP optimization remains paused.

[Failure and retirement receipt](../../../../../development/validation/qwen-hc-moe-runtime-norm-r411-failure-2026-10-26.json).
[Bounded CPU diagnosis](../../../../../development/validation/qwen-hc-moe-rounding-diagnosis-2026-10-26.json).
