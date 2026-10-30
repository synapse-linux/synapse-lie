<!-- SPDX-License-Identifier: MIT -->
# SSM F32 coefficient reuse in existing LDS — R609 preparation

One private candidate is implemented and compiled. Its global128bit load
instruction sites fall136to9;used/reserved registers,LDS,spills and matrix
geometry remain unchanged. Four normal/sanitizer CPU tests and four wrong-HIP
envelope refusals pass. **No GPU output or timing test has run for R609.**
R584 remains selected;MTP stays paused.

R610 subsequently completes the actual GPU gate and operator timing:
[full result and all samples](SSM-Q8-TAP-CACHE-COMPONENT-R610.md). The no-GPU
statement above describes this preparation checkpoint, not the later result.

## Motivation and one changed axis

R606actual selected profiles spend155.273/158.258ms per2048input chunk in
this SSM input projection at2K/8K. R608has now rejected the smaller feature
tile. Keep native BM256/BN128/BK2,WM8/WN1 and accepted Q8 buffer loads. Input
and weight payloads do not increase.

The vectorized convolution epilogue reloads original four-tap F32 coefficient
vectors across token groups. Each wave now loads its32vectors once into a
private512byte LDS slice beyond the original36KiB output transpose. Eight
slices use4KiB inside the existing48KiB allocation. The final GEMM CTA barrier
already retires the old panels;one wave-local fence publishes each slice.
No new block barrier or globally allocated cache is added.

The original F32 multiply/FMA/Silu functions,float4 output stores,history and
tail handling remain. This differs from the older sliding epilogue,which also
changed output ownership and carried prior output values. No storage format,
coefficient precision,weight bytes or matrix reduction order changes here.

## Compiled complete-function evidence

| Quantity | Selected buffer parent | Private coefficient reuse |
|---|---:|---:|
| Used VGPR | 211 | 211 |
| Descriptor-reserved VGPR | 248 | 248 |
| LDS bytes | 49152 | 49152 |
| Scratch/spills | 0 | 0 |
| Static instruction packets | 3868 | 3494 |
| global_load_b128 sites | 136 | 9 |
| ds_load_b128 sites | 232 | 360 |
| Static WMMA packets | 64 | 64 |
| Static CTA barrier sites | 2 | 2 |

The whole function,including every return,is decoded from ELF. All25native
functions/full metadata remain identical to the selected R606 image. The new
function retains the160byte argument frame and wave32/block256. These are
static facts,not dynamic instruction counts,hardware occupancy or a speedup.

## Charged instruction payload

At2048rows,weights remain44,564,480unique bytes and input10,485,760bytes.
Repeated source weight/input payloads remain713,031,680/671,088,640bytes.
Original coefficient storage remains163,840bytes.

Convolution computes29of32tokens per fused slice;the unchanged boundary
kernel supplies the other three. Accounting for this predicate,the original
coefficient lane-load payload is304,087,040bytes,versus2,621,440bytes for the
new cooperative coefficient loads. The unmasked upper bound is335,544,320bytes.
The new path replaces repeated global reads with LDS reads and adds4,194,304
bytes of LDS stores,including safe zero stores for Z-only feature tiles.
These are instruction payloads,**not measured DRAM traffic**;coalescing and
cache broadcast can reduce physical transactions. Complete-operator timing
must charge the new stores,reads and wave fence before deciding usefulness.

## Executed gates and remaining work

Four actual normal/ASan/UBSan/LSan tests pass. Both real entries check128valid
shape/alignment arms,6400pre-enqueue refusals and256sticky failures per mode.
Immutable coefficient and write spans cannot overlap. Every argument/grid,
boundary launch and zeroed attention frame is checked.

The integer-only layout test checks524,288producer words,67,108,864native
coordinate consumers,196,608safe zero coefficients and832corrupted/swapped-tap
controls. Raw32bit patterns include signed zeros,subnormals,extreme exponents,
infinities and NaN payloads as transport;this is not floating-point inference.
All wave slices are disjoint from the transpose and stay within allocated LDS.
Four incorrect HIP template configurations fail actual instantiation.

An initial CTest exit8 correctly rejects overlapping fake CPU spans at8K.
The fixture addresses are corrected;the same HIP object is retained without
recompilation. Corrected CTest exits0. All original failures remain. Local CPU
peak83.5C under98C;GPU visibility is masked throughout.

Next link this exact object to the complete SSM GPU qualifier. Refresh and
retain coefficient values as well as activations between graph replays;verify
all full arrays,FP64/history/tails,loaded image and native grid/ABI. Then time
complete projection plus boundary with alternating order,equal conditioning
and all samples. Model PP2048/TG128 and normal admission follow only useful
numerically qualified results. No model caller or default is admitted here.

[CPU/static receipt](../../../../../development/validation/qwen-ssm-q8-tap-cache-preparation-2026-10-30.json).
