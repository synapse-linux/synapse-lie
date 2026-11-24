<!-- SPDX-License-Identifier: MIT -->
# Lossless Q8 SSM operand trial

The synthetic complete operator is numerically exact, but the planar mirror
is2.455% slower. It is **not connected to the original-model runtime** and is
excluded from normal device compilation. The qualified HC prefill default,
native SSM, GDN4 and existing ordinary AR decode remain selected.

This tests a different mechanism from the earlier F16 prepared-weight trial:
code words and the original half-scale bits are separated without widening or
requantizing weights. Both original and mirrored tensors remain44,564,480bytes
per16384x2560 matrix. A hypothetical36-matrix model mirror would add
1,604,321,280bytes, not reduce total model weight traffic. No such allocation
or model conversion was implemented after this negative component result.

## Source and control identity

The existing dense numerical body is shared in `f16_projection_body.inc`.
The original wrappers keep their names, template parameters and argument ABI.
The candidate changes only immutable load addresses; Q8 reconstruction,
F16 rounding, K16 WMMA order, projection epilogue, four-tap F32 convolution,
history and tails remain unchanged. The existing planar packer is reused.
C17 validates shapes, spans, alignment and overlap; GPU memory/stream objects
are borrowed. No CPU model forward, additional thread or runtime allocation.

Same-flag compilation proves all22 preexisting device function bodies
byte-identical to the R104 numerical archive. The candidate alone uses222VGPR
versus220 for native,21SGPR versus19,49,152B LDS in both, and zero scratch or
spills. Instructions rise3877->3912. The skill's ISA extraction invariants pass;
these static resources do not establish achieved occupancy or bandwidth.

## Numerical and complete-operator qualification — R106

- All65,536 scale bit patterns and all256 signed codes are packed bit-exactly.
  NaNs/infinities participate in packing only; GEMM tests use finite operands.
- Eleven cases cover1024/1025/1055/1056/2047/2048/2049 rows and three graph
  replays with changed input activations. The22 complete projection/convolution
  array pairs include guards and inactive tails; required stores are checked.
- The independent CPU reviewer reconstructs44 FP64 dot witnesses from the
  retained input bytes and rejects22 one-bit output corruptions.
- Six measured timing pairs follow two marked warmups. Each arm rotates three
  distinct encoded-weight/mirror banks and writes three separate destinations.
  All48 complete timed outputs are compared to retained complete arrays from
  case10 before destination reuse. Identical arrays are explicitly deduplicated
  to that raw reference; there is no checksum-only numerical comparator.
- Sixteen invalid bindings refuse before enqueue and preserve poisoned outputs.
  Original input and all timing-bank weight/mirror bytes remain unchanged.

| Operator timing | Native | Planar | Change |
| --- | ---: | ---: | ---: |
| Mean per complete SSM call |4.432644ms|4.541472ms|+2.455% latency |

Measured graph pairs retain three calls each:

| Pair | First | Native ms | Planar ms |
| ---: | --- | ---: | ---: |
|0, warmup|native|13.322558|13.580032|
|1, warmup|planar|13.355157|13.173281|
|2|native|12.875049|13.784547|
|3|planar|13.424916|13.201201|
|4|native|13.052244|13.687829|
|5|planar|13.526713|13.465915|
|6|native|13.144562|14.014741|
|7|planar|13.764107|13.592272|

Three pairs improve and three regress, with a visible first-arm interaction.
All samples are retained. The balanced aggregate is negative; no speedup or
original-model PP/TG inference is made. Packing separately takes1.057574ms
for the exhaustive-bit input and0.485708ms for the finite numerical input.
Packing and host readback/archive work are outside the GPU event timers.

## Retention and delivery

All21 artifact hashes verify:20 artifacts collected locally and the exact
1,462,789,143-byte raw archive retained on `.157`. A fresh GPU-masked CPU replay
reads and verifies that entire archive after closure. It is not claimed local.
The [portable record](../../../../../development/validation/q2-ssm-planar-2026-10-20.json)
binds sources, object/resource checks, sample pairs, raw reference identities
and closure receipts.

One local draft failed compilation because a nontemplate specialization checked
otherwise discarded static-assert branches. Its exit1 is retained; the corrected
template passes with the same native control bytes. R105 then stopped before
GPU admission because the keeper still expected a model-benchmark stage
inventory. No fixture ran, no registry admission occurred. Its failed closure
is retained. R106 fixes the inventory/executable mode, passes CPU rejection
checks, and runs the unchanged numerical fixture. No failed scope is a speed
measurement.

R106 plan `b3eb96455bff7d094e514d7618fd031a52df640462ce06fe7ee0105801950db6`;
strong closure `968d931efd4932af9924200b8597d590645e599617e238565b3755492ea8efe5`;
release `f52551dbae94bf09ddf7123bf4aab2c31ae4cd4ef78f51b726be9d964516092a`.
External checks verify two empty owned PID/group scans, KFD empty, unchanged
model metadata and exact release registry tail. Standing original-FD/GLM-off
waivers apply, with no held-five-FD or future-grant claim.

The retained diagnostic compiles only with
`LIE_QWEN_SSM_PLANAR_DIAGNOSTIC=1`; it is absent from normal production, rather
than a dormant allocation/branch added to each request. The gated diagnostic
kernel is byte-identical to the measured R106 shader. The delivery's default
module contains only the22 unchanged parent functions. Focused CPU contracts
and ASan/UBSan pass. R107 separately runs the canonical original-model
delivery-end corpus-walk with PP2048/TG128 through8K and a separate default
launch trace; its receipt is recorded alongside this negative component result.
The broader optimization objective remains open.

## Final production delivery check — R107

The final binary is `build/q2-ssm-planar-native-r107/synapse-lie-bench`,
SHA256 `c7ee1b9cd1bd5bfd787edfc3173e57397aa37b59957363eea8ec199555d207ef`.
The saved reference is the qualified HC-default R104 binary, SHA256
`605b6b30252ccf10d488518c049902ff00bec43f8e36d0506ec1e679b69f8d81`.
Both use automatic HC selection, GDN4 and native SSM. The original benchmark
source is unchanged: `--suite corpus-walk-core`, PP2048/chunk2048/TG128/C1,
cache0, no MTP, capacity262273/YaRN2, exact temporary checkpoint and identical
physical token IDs. One observation per product is a delivery check, not a
new performance admission or an isolated explanation of frontier variability.

| Physical context | Saved PP t/s | Current PP t/s | Saved TG t/s | Current TG t/s |
| ---: | ---: | ---: | ---: | ---: |
| 2048 |1640.232|1636.463|28.041|27.976|
| 4096 |1543.112|1543.473|28.055|28.022|
| 6144 |1517.867|1518.231|28.057|28.029|
| 8192 |1430.946|1503.271|28.047|28.066|

All same-input output IDs match. A separate8K/TG1 kernel trace verifies192
HC next-injection fusions,0 eligible native HC combines,8 separate injections,
144 GDN4,0 GDN8 and0 planar SSM calls. The production symbol comparison also
proves that no planar device function is compiled; absence is not inferred
solely from an unmatched trace pattern. No profiled rate is used in the table.

All40 artifact hashes, frozen review and external closure checks pass.
R107 plan `7de07d0296a3102e50186e9c3b5d2904541023fd362dfb3f39fbc12addfc85f8`;
strong `a4a8e75d49acf7a99c813e7d9852bdb6c42b39717e06b7a2e6dbf68c9c867dff`;
release `69cb91a10e3d8aa9a00f11f866ca929846f48066cc745591c11b55caca9bb6ec`.
The two saved reference binaries retain their exact hashes. No active workload
or future grant remains from this delivery. Immutable run labels retain
October20; documentation closure is October21.
