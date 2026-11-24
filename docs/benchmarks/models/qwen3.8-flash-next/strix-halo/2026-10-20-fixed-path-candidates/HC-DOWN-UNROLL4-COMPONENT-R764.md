<!-- SPDX-License-Identifier: MIT -->
# R764: complete HC-down K16 unroll4 GPU qualification

Correctness passes; this specific variant is slower and stays OFF. Native
0.718534867 to candidate 0.727771859 ms/call:
+1.285531% latency. Only two of twelve measured pairs improve;
both order strata lose (+1.369739% / +1.201640%).
No model benchmark is needed for this unchanged slower component. There is no
new model tok/s, concurrency or task-quality claim from this synthetic fixture.

The sole numerical-body edit is compiler K16 unroll hint2to4. Original F16
operands, two ordered F32 chains, all barriers and both F32/half outputs stay.
120 complete array pairs (104 selected shape,16 separate native fallbacks),216
FP64 witnesses,168 timed-array comparisons, guards and three changed-input graphs
pass. All32 explicit graph arguments and256-byte payload origins are checked.
The HC model's actual pointer alignment is not claimed measured.

R763 compiles HIP and executes all10 CTests with zero skips. Its native control
copy has identical complete machine function, metadata and descriptor resources.
Used VGPR138to170, descriptor reservation248unchanged; static function3652to3756
bytes, scratch0 and LDS50688bytes. This does not prove an occupancy or stall cause.
The frozen build review remains exit1: a disassembly-header filename was included
in its digest. A separate saved CPU audit proves exact identity after one header
pathname substitution, with every instruction byte and complete linked image
checked. R762's missing temporary directory is fixed in the isolated CMake path;
its original failed CTest remains. No numerical oracle or tolerance was changed.

The GPU fixture and frozen GPU review exit0. All33 artifact hashes and unchanged
full-array CPU replay pass;two external retirement scans verify own groups/PIDs
absent, KFDempty and registry/boot/model-stat links. The collector's first saved
replay named the old reader; that failure is retained and corrected by filename
only, with no second GPU execution. Raw float arrays remain hash-bound remotely,
outside Git. Five-FD/port owner waivers remain leases=[]/ports=[];no waived scan
is claimed. Released at 2026-11-05T22:56:21.688435+00:00;no future grant or owned GPU work.

## Every event pair

Each event measures48 complete calls. Both warmups remain visible. First0means
native first; first1means candidate first. Equal conditioning and three distinct
operand banks are unchanged from the complete retained HC protocol.

| Round | Warmup | First | Native ms/call | Candidate ms/call |
|---|---|---|---|---|
| 0 | True | 0 | 0.725980758 | 0.720625004 |
| 1 | True | 1 | 0.715608517 | 0.731489738 |
| 2 | False | 0 | 0.715393465 | 0.725501617 |
| 3 | False | 1 | 0.721159140 | 0.728438140 |
| 4 | False | 0 | 0.723630031 | 0.731045565 |
| 5 | False | 1 | 0.716953437 | 0.726842323 |
| 6 | False | 0 | 0.717605908 | 0.720940829 |
| 7 | False | 1 | 0.716149329 | 0.738656283 |
| 8 | False | 0 | 0.722076654 | 0.714244367 |
| 9 | False | 1 | 0.727005642 | 0.734173854 |
| 10 | False | 0 | 0.714843513 | 0.740673700 |
| 11 | False | 1 | 0.707730373 | 0.730873108 |
| 12 | False | 0 | 0.709541877 | 0.729626496 |
| 13 | False | 1 | 0.730329037 | 0.712246021 |

[Machine-readable result](../../../../../development/validation/qwen-hc-down-unroll4-component-r764-2026-11-05.json).
