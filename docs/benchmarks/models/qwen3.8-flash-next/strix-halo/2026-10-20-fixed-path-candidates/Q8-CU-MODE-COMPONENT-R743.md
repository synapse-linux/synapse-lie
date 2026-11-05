<!-- SPDX-License-Identifier: MIT -->
# R743: unchanged Q8 CU-mode improves both complete operator shapes

All numerical GPU gates pass. The small benefit is retained:each shape improves
in all12measured pairs and both arm-order strata. This is complete isolated
Q8 operator latency,not model PP/TG. Normal R718 stays selected pending the
separate original-model gate;MTP optimization remains paused.

| Output rows M, K2560 | Native us/call | CU candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| 16384 | 191.692372 | 190.092302 | -0.834707% | 12/12 |
| 13312 | 156.555447 | 155.484401 | -0.684132% | 12/12 |

[All28 pairs,including four warmups and every slow sample](Q8-CU-MODE-COMPONENT-R743-SAMPLES.csv).
No gain floor,context-fitted selector or dropped sample is used.

## Measured target and one changed axis

The reused selected R720/R727 trace prices cooperative Q8 at8.849573ms/48calls,
23.7945% of one observed AR step. Actual reached shapes are36calls at
M16384/K2560 and12 atM13312/K2560. Unique logical weight bytes are2,038,824,960
per step and input2880bytes/call;these are not physical DRAM traffic or a
measured bandwidth ceiling. R741's slower two-row mapping is not retried.

This instance includes the exact native two-wave numerical body. Only the
compiler CU/WGP execution mode changes. LLVM documents that `-mcumode`
selects CU execution instead of WGP execution ([official backend guide](https://llvm.org/docs/AMDGPUUsage.html#target-features)).
No host setting,driver,clock,fan,power cap,weight format or arithmetic changes.

Actual descriptors report nativeWGP1 versus candidateCU0. Both functions use
36VGPR,11SGPR,2560LDS,zero spills/scratch,64threads,three pointer arguments
and175 instruction packets. At the barrier,the compiler changes
`s_barrier; buffer_gl0_inv` to `s_waitcnt_depctr; s_barrier`. Every other opcode
and encoded instruction word is identical. The native function is1036bytes,
candidate1032bytes;offsets after that sequence differ byfour. The first local
static reader wrongly required identical offsets;its failed assertion is
retained and the corrected full-packet reader accounts for instruction widths.
No measured occupancy or hardware-cause claim follows from this static delta.

## Actual qualification

R742compiles one isolated numerical TU for gfx1151,imports the exact R718
native object and links the complete qualifier. Eight actual CTests and
independent review pass;702hashes and two external retirement scans verify.

R743executes13numerical cases,103complete output pairs,76independent FP64
witnesses,19wrong-output controls andthree changed-input graph replays.
Five captured graphs,14nodes,nine edges and42actual pointer values validate
the unchanged native/candidate64thread,one-row geometry. Guards and encoded
operands stay intact. All168timed complete arrays match;both actual loaded
full images equal their expected bytes.

Per shape,two marked warmup pairs precede12measured pairs in alternating
orders. Each arm has equal eight graph-conditioning replays andthree distinct
weight banks,then32graph replays/96complete calls under GPU events. Copies,
archives and the numerical oracle are outside the timed interval. Full saved
CPU replay matches the frozen GPU review;all31artifact hashes are checked
before andafter replay. Raw synthetic arrays remain on.157 outside Git.

## Shared model linkage R744 and actual model execution R745 complete

The actual bench,server andcaptured-bench clients now link the exact qualified
CU object through a private C17 ordinary-AR selector. All original model/core
archives and executor objects remain unchanged. All three clients have the
same complete fatbin:38selected images plus the exact qualified CU image.
No numerical TU is recompiled for this link.

Thirteen actual CTests pass,including ASan/UBSan/LSan. They exercise both
reached shapes,unset/OFF/ON/invalid/empty profile settings,untouched fallback
requests,borrowed arguments,once-only initialization andsticky errors. The
actual linked HIP bridge is intercepted using the actual imported8byte host
key object. Its address is required;the old stored-value mistake is explicitly
rejected. Failed residency,wrong block size andwrong LDS remain errors.

The benefit is not admitted to the normal model yet. R745-r2 now completes
the canonical original-Q2 C1AR/noMTP PP2048/chunk2048/TG128 corpus-walk at
2K/4K/6K/8K, two profiles, two process warmups and full ABBA. All eight commands,
147hashes, exact replay and external retirement pass. AR27.7685to27.7892tok/s
(+0.074536%), positive in both whole-curve orders; two individual order cells
lose. PP guard has mixed order signs. The small positive is retained without
a gain floor. The same supported path still needs long-context qualification
and automatic normal delivery. [Full model test and all samples](Q8-CU-MODE-MODEL8K-R745.md).

- [x] One-axis source,actual ISA/descriptors and exact native control.
- [x] Full GPU arrays/FP64/guards/changed graphs/loaded images.
- [x] Both reached shapes,all timings,exact saved CPU replay andretirement.
- [x] Shared C17model linkage,13tests andthree exact client compositions.
- [x] Actual original-model2K..8K PP2048/TG128 andwhole-model guards: R745-r2.
- [ ] Long-context follow-up andnormal default admission when qualified.

No owned job,waiter,reservation orfuture grant remains. Scope CPU100C,
owner-waived leases=[]/ports=[];no waived-lock reacquisition orport scan is
claimed. Two external scans check owned PID/start/groups absent,KFDempty,
unchanged boot/model metadata andexact registry/receipt links. No model hash,
conversion,install,tuning,foreign cleanup ordeployment occurs.

R743 plan `eb9c090d5ef393357a4a708ab762f31aaa80b3978f841fdd4ca228e968e57861`. Strong `f07b8c97ce42e16b1e04a76f6752ce08bef4c44bdf1c53f8490c90647a96405f`.
Release `890d8aa3bb760ecf336be0f5463a2007a3d649c511f81e15282fbff5d3b738c9` at `2026-11-05T16:26:43.049842+00:00`.

R744 model-link strong `1d4c8a35b70252ed0f699b6d5ac1e74063643c0220b9baf11f8b662e3bdd386b`;release `e8dcc829c1fb0dd255cfe3ce7b4124b65203bf269fd0528699c11e27ab2efe91`.
