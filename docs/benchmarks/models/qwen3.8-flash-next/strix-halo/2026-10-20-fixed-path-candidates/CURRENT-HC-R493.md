<!-- SPDX-License-Identifier: MIT -->
# Current selected HC chain and final-scale ownership — R493

CPU-only intake of selected-R482 R483full8K profile and actual native HCmachine
code. Rehash the complete trace and R486tables;aggregate only phase=prefill.
Cumulative,per-chunk and cold-decode rows are not summed together. No new
profile,throughput or model/default change. HCcosts1,232.647559ms/1,168calls,
23.991765%of the complete prefill kernel sum:

| HC subchain | Kernel ms across four chunks | Calls |
|---|---:|---:|
| down | 348.332584 | 384 |
| Q8_norm_and_mix | 396.389472 | 384 |
| MoE_half_norm_and_mix | 467.599910 | 368 |
| other_retained_HC | 20.325593 | 32 |

The selected MoEhalf/register-even producer alone costs306.242926ms/184calls,
5.960591%of prefill,mean1.664364ms. Q8norm-view producer costs219.796737ms/
192calls,4.278037%. These are diagnostic costs,not predicted savings. A kernel's
span contains interleaved work;its span-minus-duration is not scheduler idle.
All11HCsymbols remain in[the complete table](CURRENT-HC-R493-STAGES.csv).

HCdown uses original F16weights320x10240,F16inputs,F32/half SiLU publication.
Both HCup mixers use original F16weights10240x320,including the Q8-named caller.
The MoEproducer reads existing F16expert outputs and F32routing/shared branch,
residual,gamma,next-injection weights. It does not read/requantize routed Q2
checkpoint weights. C17model scope:hidden2560,four streams,used10,parts3,gate
stride513,2048-row ordinary prefill;wider numerical binding is separate.

Typed roles distinguish tensor footprints from logical row-addressed reuse:
expert output100MiB,residual80MiBread/80MiBwrite,half publication40MiB;gamma40KiB
and next weights160KiBare reused across rows. INJECT/NEXT may alias exactly.
Summing these without cache/alias treatment is not measured DRAM traffic.
Neither a physical bandwidth ceiling nor occupancy has been measured.

ELF-bounded disassembly of the actual23-function selected HCmodule shows four
reciprocal roots in HcMoeHalfRegisterEvenKernel,one in the selected Q8producer.
The latter has four owner lanes per wave for the final ascending eight-partial
fold and broadcasts four scales after reconvergence. The MoEbody still computes
all scales in every lane. Logical source counts per row:1,024final evaluations/
8,192scalar partial reads versus32/256plus broadcasts. These are not issued
instruction/transaction counts or a32xoperator speedup.

Next hypothesis:reuse that exact accepted final fold in the MoEproducer,
retaining runtime denominator,all F32anchors,expert FMA/square-sum/injection
orders,existing half publication,alias rules and all four barriers. The earlier
fixed-width normalization failure does not justify folding the reciprocal to
a different constant. No matrix-tile or model-configuration change is proposed.
Complete GPU arrays/FP64/graphs/images and matched timing remain mandatory.

[Source,typed roles,hash/trace/ISA record](../../../../../development/validation/qwen-current-HC-intake-2026-10-28.json).
