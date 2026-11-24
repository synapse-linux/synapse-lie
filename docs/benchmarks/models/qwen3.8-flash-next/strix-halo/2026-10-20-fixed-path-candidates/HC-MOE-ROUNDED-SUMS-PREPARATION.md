<!-- SPDX-License-Identifier: MIT -->
# Private HC fixed-width rounding anchors — R413

The saved R411 failure and R412 diagnosis identify a missing intermediate
F32 rounding in the private fixed-width candidate. Keep integer indexing at
hidden2560 and the original runtime normalization divisor. Add empty register
constraints after each quad-square sum and each per-stream accumulation.
These compiler constraints do not add a block barrier or narrow any value.
Only the private candidate defines the guard; normal model selection is unchanged.

The exact new ISA restores a separate rounded square sum followed by an add
to the stream accumulator in both previously fused tail chunks. All eleven
native functions and metadata remain identical to the selected R406 image.
The candidate has2107 static packets and11908 bytes, versus2945/15416 native;
VGPR109 versus91, SGPR30 versus38, LDS20992 bytes, zero private scratch, four
barriers and the same112-byte argument layout. Increased registers can affect
performance; fewer static packets are not a speed or occupancy measurement.

All eight CPU tests pass, including ASan/UBSan/LSan with leak detection enabled.
Masked build-info exits0 and the fixture's complete device image matches the
audited object. Builds use at most two jobs and GPU visibility remains masked;
local CPU peak90.625C. The full unchanged GPU numerical and graph gate remains
pending, followed by timing only if it passes. No normal default, model file,
new precision reduction or model-throughput claim changes. R406 stays selected.

[Source, binary, resource and test receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-preparation-2026-10-26.json).
[Previous failure and bounded diagnosis](HC-MOE-RUNTIME-NORM-R411-FAILURE.md).
