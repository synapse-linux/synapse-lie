<!-- SPDX-License-Identifier: MIT -->
# R664: current-parent SSM K32 loop specialization

One source edit changes only the compiler K32 unroll policy. The private
body is generated reversibly from the sole canonical numerical body and
current fixed-grid composition. Original Q8_0,F16 reconstruction and K16/F32
order,lookahead,barriers,grid,LDS colouring,convolution and tail stores remain.
No persistent numerical copy,new precision narrowing or normal selector.
Original C17 shape/span/alias owner and160-byte/12-argument kernel frame remain.

| Static compiled property | Current normal parent | Private K32 loop |
|---|---:|---:|
| Instruction packets |3551|3415|
| Full function bytes |19936|19304|
| Used VGPR/SGPR |211/23|210/25|
| LDS bytes |49152|49152|
| Private bytes/spills |0/0|0/0|
| WMMA sites |64|32|
| CTA barrier sites |2|2|

The private uniform loop executes twice:32 sites do not mean half the dynamic
WMMA work. This is a compiled code-footprint hypothesis,not measured speed or
occupancy. Actual local HIP compilation,three CPU CTests(normal entry,
ASan/UBSan/LSan entry,composition suite) and the full ELF/function/metadata
audit pass. All28 current native functions and their complete metadata are
byte-identical to R654;only the private numerical entry is added.

The original canonical fixed-grid enqueue and host recorder are reused by
bounded generation,without copied numerical implementations. Invalid spans,
aliases,neighbor row counts and failure propagation are exercised. Normal
bench/server/captured binaries remain exactly hash-identical. The later
qualifier links the final immutable object without numerical recompilation
and passes17CPU/sanitizer/reviewer groups.

Preparation retains three refusals:the qualifier initially linked an unrelated
HC host lookup;isolating its numerical declaration first omitted its layout
helper;the native-inventory gate then caught an uninstantiated HC template.
The corrected boundary includes the existing numerical layout helper and a
real function-address query to retain the native kernel. All29 initial/final
GPU bodies remain exact. No stub,foreign dependency,model payload or GPU
execution was used to fix those local build issues.

The object itself supplies no numerical or performance qualification.
[R665 subsequently tests the actual complete operator](SSM-K32-LOOP-COMPONENT-R665.md)
and retains its negative result. No original-model PP/TG or normal admission
is inferred. MTP remains paused;the larger optimization goal remains open.
[Measured target and source bytes](CURRENT-PHASE-COSTS-R663.md).
