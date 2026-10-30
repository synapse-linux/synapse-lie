<!-- SPDX-License-Identifier: MIT -->
# Selected SSM operand intake R613: exclude a redundant shape variant

This is a local CPU/static audit while R612 runs. No GPU job, kernel, model
caller or new default is introduced. R584 stays selected and MTP stays paused.

The current SSM numerical body already binds `m=16384` and `k=2560` whenever
`kSsmConv` is true. Batch/tails remain dynamic deliberately. Full ELF function
bytes match the selected R606/R584 parent, including every return block. Its
160-byte ABI retains M/K fields at byte32/40, but the shader's only two scalar
argument loads cover bytes0–31 and72–87. It does not read either field. Before
the last argument load, no copy or clobber of the kernel-argument pointer is
present. The compiler descriptor binds the two user SGPRs to that pointer.
Eight wrong-load/base/width/offset/pointer controls make this scoped decoder
refuse. A new variant that merely fixes M/K would add no new specialization.

The remaining operand-reuse trade must be measured rather than inferred:

| Source-derived work at2048 rows | Native BM256/BN128 | Token tile BN256 |
|---|---:|---:|
| Threads / wave32 groups | 256 /8 | 512 /16 |
| CTAs | 1024 | 512 |
| Unique original Q8 weight bytes | 44,564,480 | 44,564,480 |
| Unique original F16 input bytes | 10,485,760 | 10,485,760 |
| Repeated Q8 lane payload bytes | 713,031,680 | 356,515,840 |
| Repeated F16 input lane payload bytes | 671,088,640 | 671,088,640 |
| Matrix LDS bytes | 49,152 | 65,536 |
| F32 accumulator words/thread | 128 | 128 |

Combined instruction payload falls25.757576%, not measured DRAM traffic or a
speed estimate. Wider blocks also change LDS/residency and require two retired
transpose cohorts. Current buffer-mode2 guards explicitly reject wave16;
there is no such current numerical/caller qualification to assume complete.

Historical R246 tested the wider tile with the older global-load parent:
4.809343 to5.289488ms, +9.983597%,0/6 favorable pairs. This negative is not a
current-buffer measurement or a permanent ban on reuse. A current-buffer
adaptation would be materially different, requiring explicit512-thread Q8
ownership, all original codes/scales/K16 operations/history/tails, a full ISA/
actual descriptor audit and full-array GPU/graph/model gates before admission.
Do not bypass guards or repeat the old negative unchanged.

Historical fixed-N2048 R512 also regresses +4.833714%,0/6 favorable pairs. Its
GPU fixture exits0 but the frozen review/window exit1 on a schema metadata
error. The later exact CPU recovery is retained separately; the failed frozen
review is not relabeled PASS. That old global-load scope does not qualify a
current-buffer instance. No such retry is scheduled by this audit.

The useful next investigation concerns operand/resource delivery, with actual
stage and counter evidence. M/K genericity is not an outstanding deficit here.
No hardware bandwidth ceiling, measured occupancy or causal stall explanation
is claimed. R612 remains the only admitted GPU scope; it must finish, strongly
close and release before another window. All frozen R612 sources remain exact.

[Byte-bound audit and historical receipt hashes](../../../../../development/validation/qwen-ssm-operand-intake-2026-10-30.json).
