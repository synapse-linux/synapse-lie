<!-- SPDX-License-Identifier: MIT -->
# Complete attention specialization: exact-to-parent contract — R476/R477

R475 isolated the retained R473 discrepancy to native WMMA arithmetic:
all reconstructed original Q8 operands/scalar GPU controls are exact,while
all256isolated final WMMA values reproduce the native full operator bits.
The scalar-exact-grid requirement therefore does not describe that operator.
The original failed literal checks and all raw arrays remain retained.

The new full fixture explicitly qualifies **exact-to-parent**. Every saved
native/private Q/gate/K/V word must be identical. Both complete loaded images
must match the pinned R459 module. Independent literal/FP64 errors and gate/V
different-bit counts remain reported for every case/epoch,with no invented
accuracy threshold and no original-F32/model-quality claim. Non-finite/unwritten
Q/gate/K/V,guards,wrong shapes,stale changed-input payloads or stale graph
outputs still refuse. The complete reader refuses the incomplete failed R473
window even though it can now report that pair's native mathematical errors.

The source changes only qualification: the full-array equality gate is kept,
the false scalar bit assertions become explicit diagnostics,and gate/V finite
checks are added. The data-header update is comment-only. Actual launch/binding,
input/reference generation,archive layout,half converter and timing loop remain
exact. Host-only build reuses the R459 object and C17 normal-R467 archive;zero
new numerical GPU compilations. The same complete24-function image is
`0e36d3af7adf1975947e5f8580d5d66bade71aa376233080821a3f676ce55cd5`.
The original failed R472 executable is rehashed and preserved.

## Complete scope retained

| Rows | Physical position | Weight bank | RoPE case |
|---:|---:|---:|---:|
| 1024 | 0 | 0 | 0 |
| 1025 | 1 | 1 | 1 |
| 2048 | 0 | 2 | 2 |
| 2049 | 262144 | 0 | 1 |
| 4096 | 4096 | 1 | 0 |
| 6144 | 131072 | 2 | 2 |
| 8192 | 262144 | 0 | 2 |

Each case retains two input epochs at the same addresses,three periodic input
classes,both captured native/private graph nodes,all padded output rows and
the entire untouched KV prefix/tail. Four arrays per arm/epoch give112saved
arrays in14pairs;graph ABI remains12arguments/160bytes with72-byte descriptor.
Archive remains lossless`LIEAQF02`,10487355272uncompressed bytes. Every saved
word is independently read after collection. No shortened prefix/tail export.

Per case,the same six alternating-order rounds retain both warmup rounds and
four measured pairs. Each arm receives eight prewarm and eight timed graph
replays. All84timing samples remain saved,56measured. Timing is the complete
projection/norm/RoPE/KV operator,never model PP/TG. No timing is published until
the full seven-case exact-to-parent/module/graph/review gates actually pass.

## Preparation and pending actual evidence

R476 reader tests reject36wrong records/payloads,including common-mode guard/
non-finite faults and graph/input staleness. Common-mode finite raw differences
are explicitly counted as diagnostics,not accepted as scalar-exact outputs.
The actual saved R473 pair reproduces its754330gate and5462V differences,while
the incomplete original window still refuses as a complete qualification.
Build/check peaks65C/GPU visibility masked. These are preparation evidence.

R477 reuses the owned bounded runner,strict stage hashes,masked identity,
CPU100C ceiling,900sfixture/1800swhole limit,fresh boot/registry/KFD/model-stat/
storage/RAM gates,and two retirement scans/release/external verification.
Original five-FD policy remains explicitly owner-waived;no lock claim follows.
Its prepared method stages eight actual files and preserves20ownership helpers/
main flow,with refusing scope/archive/exit/fresh-state controls. Freeze must pin
the actual R475 strong/release and live registry;method readiness is not admission.
No build/install/tuning/model mutation/foreign cleanup or future grant.

Actual full GPU outputs,all14graphs/changed-input replays,loaded module,
complete timings,collection/independent replay/retirement remain pending.
Normal R467 and paused MTP stay unchanged;only a measured correct benefit can
advance to model integration. Larger ordinary-AR Q8/HC costs remain open.

Preparation evidence:
`evidence/q2-ar-prefill-recovery-20261019/r476-attention-native-contract-preparation/`
and`r477-attention-native-full-gpu/`.
