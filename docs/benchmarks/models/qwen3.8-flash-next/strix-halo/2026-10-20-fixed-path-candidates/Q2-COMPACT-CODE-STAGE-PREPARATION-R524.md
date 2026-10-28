<!-- SPDX-License-Identifier: MIT -->
# Q2-down compact raw-code stage — R524 private preparation

Status: implemented,built and CPU/static checked. No GPU numerical execution,
component timing,model run or default selection. Keep selected normal R509;
MTP remains paused and2300PP/37AR remain open.

## Paid work and distinct hypothesis

The retained R508 first2K diagnostic attributes151.127138ms/48calls to selected
Q2 down,12.364%of its1222.283691ms kernel sum. It is the largest individual
routed kernel in that phase,not a fresh R524 throughput/trace observation.
Shape is original Q2_K,M2560/logicalK640/storedK768,BM128/BN48/BK2,
256threads/eight wave32 groups,original scaled-half input and half output.

The native producer expands original two-bit code planes into byte lanes
before LDS. The private transport lets each adjacent producer publish its
own16raw bytes;the existing barrier delivers the pair to consumers. Integer
plane extraction occurs after the LDS read. F32 affine coefficients/palette,
K16 WMMA order,inverse-scale/half output,route/scatter,activation transport,
prefetch distance,barriers and all numerical formats remain unchanged.

This is not another adjacent-lane DPP exchange,temporal code cache,producer
palette,BM256 or fixed-parameter implementation. Their retained results remain:
BM256 helped the older64expert component but regressed512experts and its model;
R168 DPP loads,R333 half-fragments and R434 temporal code reuse regressed;
R445 sparse palette mean improved with an opposing order stratum and uniform
regression. R447/R455 fixed-surface model signs remain incoherent. None is
erased or treated as a permanent algorithm veto.

## Exact static comparison

| Property | Actual selected parent | Private candidate |
|---|---:|---:|
| VGPR |96|88|
| SGPR |38|38|
| Code-plane LDS bytes |8192|4096|
| Total LDS bytes |18560|14464|
| Private scratch/spills |0|0|
| Explicit args / kernarg bytes |12/96|12/96|
| ELF-bounded instruction packets |2641|2648|
| Static global_load_b128 sites |8|6|
| Static ds_store_b128 sites |4|3|
| Static WMMA sites |12|12|
| Static CTA-barrier sites |8|8|

Source-level code-load requests per stage fall8192to4096bytes and code-plane
stores halve. The four-byte affine and two-byte header requests are unchanged.
Consumer bit work and bank/resource behavior may offset these savings;the
packet count increases. These counts are not dynamic instruction totals,
physical DRAM traffic,measured occupancy,bandwidth or a speed prediction.

## CPU,source and linked-client evidence

All42native functions/full metadata match the selected R509 module exactly.
Full and template-only default preprocessing remains byte-exact. The private
capability rejects normal compilation and mixtures with palette/fixed-surface/
half-fragment axes. No root CMake option or model selector is introduced.

Eight distinct CTests pass,including two ASan/UBSan/LSan executables. Each
transport run checks20,971,520codes and rejects40,960changed bits. Each raw byte
position sees all256values,with asymmetric rows/banks,all ten stages and the
logical640/stored768tail. All4096LDSbytes have exactly one writer;guards stay.
The actual HIP entry is extracted verbatim for the CPU recorder,which verifies
all12arguments,grid/stream,18refusals and failed-enqueue behavior. Reader controls
retain mandatory real archives;their fabricated metadata is not GPU proof.

The built qualifier reuses the exact retained parent and new numerical object
without recompilation. Both complete linked images match. It retains33full
array pairs,1056encoded FP64 witnesses,three changed-input graph replays,
112invalid bindings,12actual arguments per function and one dependency edge.
Uniform/skew each have two declared warm pairs and six balanced AB/BA pairs,
with two equal conditioning calls/eight timed complete calls per arm. This
is the original operator protocol,not model PP/TG. Three old fixture modes
preprocess equivalently;new mode differs only in selected entry/operator names
and nonsemantic prototype spacing. Original array/FP64/log/timer/image readers
remain AST-identical;only explicit schema dispatch is extended.

## Retained preparation errors

The local source writer initially asserted five string occurrences instead of
eight and stopped before writing the reader. Initial qualifier compilation
passes,but CTest exits8because CMake selected an existing Python3.11without
NumPy. Pin the already installed /usr/bin/python3;resume passes,no installation.
Two source-check exits1preserve a blank include line and one prototype comma
space difference. The final comparison keeps nonblank lines/internal string
bytes exact,excludes raw literals and normalizes only that known declaration
space plus the explicit entry/operator names. No numerical assertion is relaxed.
Original sources,diffs and actual exits remain alongside the successful checks.

## Remaining gates

Freeze one bounded original-Q2 synthetic qualification window against the latest
released registry tail after fresh live checks. Require actual complete arrays,
FP64,graph args/edge/changed inputs,full loaded images,balanced complete timings,
hash-bound independent CPU replay and external retirement. Only a useful measured
component proceeds to shared C17 ordinary-prefill integration and the unchanged
PP2048/TG128 corpus-walk/AR guards. No new precision conversion,weight mirror,
remote build/install/tuning/model payload access or future grant is authorized
by this preparation record. No .157 stage/job/lease/waiter/reservation was made.
