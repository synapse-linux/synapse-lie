<!-- SPDX-License-Identifier: MIT -->
# HC fixed indexing with runtime normalization — R410

R409 failed the first normalization-scale comparison before timings. This
private correction retains constant hidden2560 for integer indexing, but
supplies the original runtime width to the normalization expression. The
shared numerical body is reused; native paths still supply their own hidden
argument. No storage, accumulation precision, tolerance, barrier, lane map,
normal model selector or original model file changes.

The current HC function and all eleven common functions remain byte- and
metadata-identical. Candidate static packets are2133 versus2945 native;
VGPR103 versus91, SGPR30 versus38, LDS20992 bytes and zero private scratch
in both. Four barriers and112-byte argument layout remain unchanged.
The candidate now converts the runtime width and evaluates its reciprocal;
the former0x39cccccd literal is absent. These are static facts, not measured
speed, occupancy, DRAM traffic or proof of numerical parity.

The retained stage attribution and unchanged logical operand budget are
recorded in the receipt. The source-backed hypothesis remains removal of
unnecessary runtime integer indexing in this reached HC family. All eight
CPU tests pass, including ASan/UBSan/LSan, and masked build-info exits0.
The initial sandbox CTest exit8 is retained: LSan refused ptrace. The exact
same tests passed unsandboxed with leak detection enabled, without rebuilding
or changing assertions. Local CPU peak95C; GPU visibility stayed masked.

The unchanged full-array/FP64/tail/alias/changed-input graph fixture must pass
before timings are eligible. R406 remains the selected model build. No GPU
window, performance result, quality claim or new precision reduction follows
from this preparation.

[Complete source, binary and resource pins](../../../../../development/validation/qwen-hc-moe-runtime-norm-preparation-2026-10-26.json).
