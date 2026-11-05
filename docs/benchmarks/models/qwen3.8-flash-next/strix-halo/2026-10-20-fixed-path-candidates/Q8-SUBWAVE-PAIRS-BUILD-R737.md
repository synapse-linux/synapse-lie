<!-- SPDX-License-Identifier: MIT -->
# R737: actual private Q8 HIP compilation and complete artifact audit

The one private subwave-pair kernel now compiles for gfx1151. All five actual
host CTests pass. The frozen remote reviewer exits1 on a CTest summary-text
assumption;that window remains failed. A separate post-release audit verifies
all618 artifact hashes,the five executed test records and the complete code
objects/instruction bytes. No HIP recompilation or GPU execution is used in
that audit. GPU numerical,graph and performance qualification remain open.

## Actual compiled resources

| Property | Selected R718 native | Private subwave pair |
|---|---:|---:|
| Output rows per CTA | 1 | 2 |
| Threads per CTA | 64 | 32 |
| Physical wave width | 32 | 32 |
| VGPR per thread | 36 | 91 |
| SGPR | 11 | 10 |
| Static LDS bytes | 2560 | 0 |
| Scratch bytes / register spills | 0 / 0 | 0 / 0 |
| Barrier instructions | 1 | 0 |
| Static instruction packets | 175 | 235 |
| Function bytes | 1036 | 1436 |
| Static global128 load instructions | 0 | 20 |
| Explicit pointer arguments | 3 | 3 |
| Kernels in complete imported/private module | 96 | 1 |

These are actual ELF metadata and full-function byte-checked instruction
counts. The different work per CTA prevents interpreting packet counts as a
speed ratio. More registers can offset the removed LDS/barrier;no occupancy,
DRAM bandwidth,operator latency or model tok/s improvement is established.

The native object is extracted from selected R718's
`libgufo_qwen38_flash_next.a:vector.hip.o` without recompilation. Its complete
image SHA256 remains
`c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e`.
The private image SHA256 is
`71a2fd835c2b297a34c50f98ef21c40ecdbad491098aa51a1f01acdf3189e6f6`.
The original three-pointer ABI and native module remain exact. The new object
contains only the one private function;it is not a rebuild of the96 native
functions and no model/default registration selects it.

## Executed tests and retained failures

Configure,build and CTest commands all exit0. Actual CTest records prove
source composition,C17 coordinates and C++20 reduction/entry contracts in
normal and ASan/UBSan/LSan modes. The independent record reader rejects ten
mutations,including missing/duplicate cases,wrong commands,failed/skipped
records and corrupted output. All eighteen lifecycle helpers are preserved;
the CPU method checker rejects48 invalid scope/transport mutations.

The frozen reviewer expected `100% tests passed, 0 tests failed out of 5`.
The installed CTest emitted `100% tests passed out of 5`. Its exact exit1,
traceback,failed strong/release receipts and original source remain untouched.
The post-release reader checks all five actual names,ordinals,commands,
`Test Passed.` records and exact structured outputs,without trusting this
human summary. It does not reclassify the frozen window as passed.

The first local post-audit attempt lacks PyYAML;the second encounters the
local LLVM23 spelling `v_dot4_i32_i8` versus the frozen disassembler's
`v_dot4_i32_iu8`. Both failures remain. The successful independent audit uses
an existing hash-recorded PyYAML installation,without installing dependencies.
It requires identical full code-object bytes,metadata,function extents and
every packet address/encoded word. Only this one observed renderer-name pair
can differ;both raw instruction inventories remain. This changes no kernel.

The initial freeze preparation also stopped locally before SSH when looking
for R735's benchmark under the collected metadata directory. Its exact binary
was already retained at the original pinned local-input path. The corrected
preparation hashes that binary at the pinned path and verifies all147 R735
artifacts;no artifact check is skipped and no model payload is read.

## Closure and open gates

Run `lie-q8-subwave-pairs-build-20261105-r737`,plan SHA256
`1d644cdced2267d8115b03b3d78ad2a8c17017cbbbaeb315ea27cf8958874936`.
GPU visibility is masked throughout. No model inference,model hash,conversion,
installation,tuning,foreign cleanup or selected-product replacement occurs.
The bounded keeper retains CPU100C checks and owned-group retirement. Strong
`001415242dca7ee3f3efd690ce394c5500d8f1e7afe352295b92786000aadcd7`;
release `9b7560bb768fbbdcf1bebb8ff7857642912ffc6f59e1785af9514665cedda098`
at2026-11-05T14:57:19.170606Z. Two independent external scans pass with owned
identities/groups absent,KFD empty,unchanged model metadata and exact registry
links. Leases/ports are owner-waived;no lock or port-scan claim. These are
release-time observations,not a later live admission or future grant.

- [x] Exact selected native image imported;one private numerical TU compiled.
- [x] Five actual CTests and independent full code-object/ISA audit.
- [x] Retain the failed frozen reviewer and distinguish post-release audit.
- [ ] Complete GPU output arrays,FP64 witnesses,changed-input graphs,guards and actual loaded-module proof.
- [ ] Operator timings for both reached shapes with both orders and all samples.
- [ ] Shared-core original-model PP2048/TG128 gate before any normal selection.

Evidence is under
`evidence/q2-ar-prefill-recovery-20261019/r737-q8-subwave-pairs-build/`:
`verification.json` is the failed frozen-window result;
`post-release-audit.json` is the separate passing artifact qualification.
The complete archive and objects remain outside Git,with hashes retained.
[R736 host mapping proof](Q8-SUBWAVE-PAIRS-PREPARATION-R736.md) and
[R735 latest completed model test](ATTENTION-CHUNK2048-MODEL256K-R735.md)
retain their original scope. NormalR718 remains selected,MTP optimization
paused and the2300PP/37ordinary-AR objective remains open.
