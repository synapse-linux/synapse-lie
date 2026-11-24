<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 AR weight-address preparation — R603

The private source/host/ISA block closes. No GPU command, numerical acceptance,
operator or model timing, default promotion or MTP change is claimed. R584 stays
selected while the independent R601 full256K comparison continues.

## Reached operator and isolated axis

R602 binds the actual selected one-row Q8 K2560 consumer to 48 calls in each
saved 8K diagnostic step: 36 at M16384 and 12 at M13312. It costs 8.791658 ms,
25.664% of that control step's kernel sum. Native code already loads code words
in 64-bit pairs. This is a weight-address hypothesis, not a claim that native
uses byte loads or that these cold timings measure sustained AR throughput.

The common body retains original 34-byte Q8_0 blocks and Q8_1 inputs, two waves,
five groups per producer, DP4A, F32 product materialization, ten ordered group
updates, original butterfly and one CTA barrier. Only weight code/scale loads
use a buffer resource and bounded uint32 offsets. Input delivery is unchanged.
No extra format, quantization, mirror, host preparation or lossy conversion is
introduced. New capability code compiles out of all 96 existing native entries.

The private entry reuses the existing C17 shape/span/alignment/disjointness
validator and exact launch/error recorder. Original native admission and
ordinary-session selection are unchanged. A future actual-model caller must
explicitly exclude MTP, even if an MTP request submits one row.

The descriptor advertises the maximum admitted 44,564,480 bytes, without reading
`gridDim` and adding implicit kernargs. For the smaller 36,208,640-byte tensor,
the existing checked grid and exhaustive owner map keep every actual read within
its own borrowed span. Hardware descriptor bounds are not the smaller tensor's
logical bounds. The graph/geometry and span gates must remain mandatory.

## Completed local gates

Six normal/ASan/UBSan CTests pass. Each mode checks 9,502,720 block offsets and
19,005,440 code-word positions against independent original 64-bit coordinates,
with exact unique ownership of all 80 blocks/four code owners per output row.
The actual borrowed entry accepts both shapes, rejects 40 malformed bindings,
preserves sticky launch failures and passes the retained original vector policy.

All 96 original GPU functions retain exact full ELF instruction bytes and
complete ABI/resource metadata. The complete private module adds one function.
Both native and private remain three-pointer/24-byte ABI, wave32, block64,
2560-byte LDS, zero scratch/spills and one barrier.

| Static field | Selected native | Private buffer |
|---|---:|---:|
| Packets | 175 | 182 |
| VGPR | 36 | 36 |
| SGPR | 11 | 14 |
| LDS bytes | 2560 | 2560 |
| Scratch/spills | 0 | 0 |

Packet counts include both return blocks and exclude alignment padding.
VOPD counts as one packet but its two numerical slots are audited separately:
both bodies have ten DP4A, six F32 multiplies, nine FMAC and five reduction-add
operations. Static scheduling and resource counts do not establish dynamic cost,
occupancy, numerical parity or speed. Extra packets are retained honestly.

## Preserved corrections and next gate

The initial gridDim version failed the strict ABI gate before any device use.
The fixed-bound version retains the original ABI. Two independent reader errors
also remain: first-slot-only VOPD counting and expecting JSON from unchanged
human-readable policy tests. Corrected full operation/actual-test checks pass;
no numerical contract or benchmark gate was relaxed. CPU peak 90.875 C stays
below the local 98 C bound, with device visibility masked throughout.

After R601 closes, qualify this exact object/module using raw encoded weight
transport, complete arrays/FP64, negative/tail/alignment cases, changed-input
replays, actual graph arguments/edges and loaded-module identity. Measure full
operators at both reached shapes, retaining warmups and both orders; numerical
success or lower address cost alone cannot promote it. A useful qualified shape
then needs the shared ordinary-AR model caller and matched PP2048/TG128 result.

[Receipt](../../../../../development/validation/qwen-q8-ar-weight-address-preparation-2026-10-30.json).
