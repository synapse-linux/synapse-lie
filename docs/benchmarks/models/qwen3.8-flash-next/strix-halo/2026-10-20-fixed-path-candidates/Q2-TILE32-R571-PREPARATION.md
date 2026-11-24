<!-- SPDX-License-Identifier: MIT -->
# Q2 down BN32 preparation — R571

CPU/build/ISA preparation only. No new GPU launch, numerical qualification,
model run or performance result. Normal R509/R520 and the MTP pause remain.

## Current paid operators

The closed R570 native profile is rehashed and all per-symbol counts/durations
close exactly. These are diagnostic kernel sums, not unprofiled model rates.
At the first physical2K chunk the leading individual operators are:

| Operator | Milliseconds | Kernel share |
| --- | ---: | ---: |
| Q8-stored SSM projection | 153.688 | 12.709% |
| Q2_K down, native BN48 | 148.939 | 12.317% |
| IQ2 paired feature-wide BN128 | 129.790 | 10.733% |
| F16 HC down | 86.385 | 7.144% |

The [complete kernel table](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation/current-kernel-costs.csv)
retains both profiles at2/8/16/128/256K and whole-prefill256K, including all
observed grids and trace allocation fields. Those allocation fields are distinct
from compiler metadata. Long-context attention ranking does not replace the2K
projection priorities.

SSM M16384/K2560 has44,564,480unique Q8_0 weight bytes. The existing tiling
requests713,031,680logical weight bytes and671,088,640input bytes per2048-row
projection. HC down M320/K10240 has6,553,600unique F16 weight bytes, with
419,430,400logical weight and209,715,200input bytes. These are source-level
requests and reuse budgets, not measured DRAM traffic or a memory ceiling.
Existing direct-B, striped-B, panel and lifetime experiments retain their
qualified scopes; none is rerun unchanged here.

## One distinct width axis

The Q2 consumer reuses the canonical `RoutedQ2HalfStorageKernel` template,
original Q2_K scale/min/code decoder, K640/physical768, F16 operand/storage,
ordered K16 WMMA and original output epilogue. Only BN48 becomes BN32.
There is no new weight copy or quantization. The existing normal C17 plan still
rejects BN32; a qualification-only C17 entry validates exact borrowed bindings.
It borrows the same compact bounds and row permutation and creates descriptors
with an explicit32-row stride. Empty experts create no descriptors.

| Static/source quantity | Native48 | Private32 |
| --- | ---: | ---: |
| Accumulator F32 values per lane | 24 | 16 |
| Compiler VGPR | 96 | 108 |
| Compiler SGPR | 38 | 32 |
| LDS bytes | 18560 | 16512 |
| Scratch/spills | 0 | 0 |
| Function instruction packets | 2641 | 2097 |
| Historical48-map descriptor count | 28956 | 38769 |

The compiler allocation contradicts an assumed register saving. Historical
descriptor/weight reconstruction requests grow33.889%; all68667live16-row
matrix steps already exist in the native route. No new WMMA-work saving or
acceleration is asserted. Static barrier totals include alternative epilogues;
their difference is not proof of fewer executed barriers on the selected path.
Actual current R570 gather payloads/maps were not captured; the retained48map
workload is explicitly historical metadata with synthetic gather permutations.

## Evidence and retained failure

Two CTests pass normal and ASan/UBSan/LSan. They verify2,197,344rows,
1,966,080live assignments and231,264padding positions across48banks/two
gather modes, stable ordering, exact ends, empty maps, capacity/overflow/overlap
refusal without partial publication, exact shape and borrowed-pointer guards.
This is integer host ownership, not CPU model inference or GPU numerical proof.

The first complete-module audit exits1: the first rejected4080-byte IQ2
function differs at two PC-relative lookup-table immediates after the new kernel
changes module layout. The first source, object, image, actual failure and logs
remain. The corrected candidate instantiates only BN32 in a separate module;
the selected parent object is reused. All42original functions/full metadata
match the rebuilt native control. Only the new candidate was rebuilt; unchanged
CPU checks were retained. No device command ran in either attempt.
A later publication writer exits1 on an undefined local path alias; its exact
source/failure are retained. The corrected writer reuses and hash-verifies the
existing object archive and accepted checks, without recompilation or retesting.

Local builds are GPU-masked, nice10 and at most2jobs; maximum sampled CPU90.5C
under98C. The source/host/ISA gate closes this preparation only. Remaining:
complete guarded output/FP64/changed-input/actual graph and loaded-image checks,
then balanced full-operator timing including preparation cost. Model/default
delivery remains conditional on that result.

[Receipt](../../../../../development/validation/qwen-q2-tile32-preparation-2026-10-29.json).
