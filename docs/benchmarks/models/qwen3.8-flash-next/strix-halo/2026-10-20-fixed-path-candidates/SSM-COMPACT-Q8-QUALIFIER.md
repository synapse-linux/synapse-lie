<!-- SPDX-License-Identifier: MIT -->
# Compact original-Q8 SSM complete qualifier preparation — R359

The R358private operator is now bound to the shared full-output qualifier.
It is compiled with all24audited device functions/ABI/resources unchanged,
including the23native functions. The post-main capture wrapper preserves the
complete numerical fatbin. Exact whole-image and reached-function bindings
are checked before any GPU staging; actual runtime image capture remains open.
No model/production dispatch, numerical precision or normal default changes.

The host gate validates captured function identity and every explicit argument:
native projection12arguments/160bytes; compact8/64; original boundary7explicit
arguments/44semantic bytes. The boundary's ELF kernarg is304bytes because it
also describes HIP runtime-hidden launch parameters. Their exact parent metadata
stays retained. The first reader incorrectly counted hidden entries as explicit
kernelParams and exited1before compilation/stage; that failure remains.

The same C17checker covers both diagnostic and measured graphs. Four diagnostic
nodes bind34argument values and3dependency edges. Both three-bank timing graphs
bind another12nodes/102arguments/10edges, including each distinct weight/output
bank. Raw argument bytes, addresses and edges are emitted outside event intervals
for a separate Python reconstruction. Wrong functions, shifted/aliased buffers,
wrong shapes/widths, missing nodes and changed ordering are rejected. This is
source/CPU coverage; actual captured graphs have not run yet.

Four focused CTests pass:19Python unittest cases across dispatch/array/FP64/
reader regressions, plus435C17refusals in normal and ASan/UBSan/LSan modes.
Leak detection remains enabled. A deliberately slow timing pair remains in
the test oracle. Local GPU-masked build peak73.875Cunder98C; no GPU kernel is
loaded/launched. The existing exception-cleanup hipEventDestroy nodiscard
warning is retained, without hiding or changing cleanup behavior.

The executable is ready for a separately frozen full synthetic window after
R357closure:11cases/22full-array pairs/44FP64witnesses/3changed-input graphs,
then2declaredwarm+6measured alternating complete-operator pairs and48timed
full-array checks. Retain every slow sample and require exact frozen CPU replay
plus owned strong retirement/release/external checks. Compilation, smaller LDS
and ready oracles establish no numerical success, hardware performance, quality
or future GPU grant. Broader P01and2300PP/37AR remain open.

[Exact binary/source identities, CPU checks and remaining gates](../../../../../development/validation/qwen-ssm-compact-q8-qualifier-2026-10-25.json).
