<!-- SPDX-License-Identifier: MIT -->
# Deferred HC feature tile128 preparation — R531

Status: private source, C17/sanitizer mapping tests, exact native/legacy
equivalence and static ISA audit complete. No GPU execution, numerical
equivalence, latency, occupancy or model-throughput claim. R509 stays selected,
MTP stays paused and approximately2300 PP /37 AR remains open.

## Distinct hypothesis on the actual selected operation

The R530 fixed-caller surface was slower by2.174943%,all6pairs,despite fewer
static packets. Retain that negative result. This experiment instead changes
only the deferred up/mix feature tile from BM256 to BM128. Both control and
candidate keep the original eleven-argument ABI and dynamic batch/M/K fields.
It is not a repeat of the old HC-down BM32/BN64 negative,whose operator is
M320/K10240;the current up/mix is M10240/K320 with2048rows.

Historical R508 first2K attribution gives46 deferred mixer calls/40.796161ms,
within305.265933ms/24.975%for the full HC family. This is retained diagnostic
attribution,not a new profile or timing measurement. The target is the actual
selected `HcMixDeferredNormKernel`,not the absent old parallel wrapper.

Fix BN128/BK1/WM4/WN2,row-group8 and512threads in both arms. Share the original
body,weights,load reconstruction,K16 low/high chains,F32 gate merge,stream
order,normalization,sigmoid,FMA and existing F32/F16 stores. The private wrapper
accepts the same checked2048-row/deferred/no-Q8 spans. Other rows/phases remain
native;there is no model caller or root build option for the new kernel.

The private geometry flag is scoped only around the new body's inclusion.
Defining it globally causes a deliberate compile failure before the native
kernel. Both global values1and2 are rejected with actual compiler exit1 and
no output object. Remove only the two new guard branches to restore the
previous shared body byte-for-byte. No arithmetic or memory statement changes.

## Static resources and source-priced tradeoffs

| Field | Native BM256 | Private BM128 |
|---|---:|---:|
| Explicit arguments / kernarg bytes | 11 /344 | 11 /344 |
| VGPR / SGPR | 242 /33 | 162 /33 |
| LDS bytes | 24576 | 18432 |
| Scratch / register spills | 0 /0 | 0 /0 |
| Static instruction packets | 3817 | 3326 |
| Static WMMA packets | 16 | 8 |
| Static barrier packets | 26 | 26 |
| Source F32 accumulator values/thread | 128 | 64 |
| Complete-operator CTAs | 640 | 1280 |

Fewer static WMMA packets reflect half the output rows per CTA;the operator
still performs the same useful matrix work across twice as many CTAs. The
source topology has44 CTA barriers per block,so total CTA-barrier instances
grow28160to56320. Logical assigned weight-load bytes remain104857600per
operator,but repeated low-rank activation loads grow52428800to104857600.
These are source request budgets,not physical DRAM traffic or achieved bytes/s.
They explicitly price a possible regression against the smaller register/LDS
footprint. No bandwidth ceiling or occupancy improvement is inferred.

Complete function extents and every static packet are checked against ELF
bytes. All24 original native GPU bodies/full metadata and20 public host
entries remain exact. Rebuilding the older fixed-surface control also preserves
all25 of its numerical bodies/full metadata,including the rejected R530 body.
Full argument metadata,including hidden ABI cells,is identical between the
new parent/candidate. No default executable is replaced or rebuilt.

## CPU proof and remaining GPU gates

Two CTests pass in normal and ASan/UBSan/LSan modes. Each verifies all10485760
native/private output indices with exactly one writer,and original token,
stream,hidden and separately tagged low/high chain provenance. Four deliberate
chain-label corruptions reject. The full eleven-argument graph contract rejects
88 invalid argument/geometry cases per mode;the old seven-argument candidate
signature is refused. Integer provenance tests are not CPU model inference or
GPU numerical qualification. Final chain-tag checks leave all numerical objects
unchanged. An initial Python-audit syntax error/exit1 is retained and corrected;
no numerical kernel or arithmetic oracle changes to repair that audit.

Local GPU-masked sequential numerical compiles,max two CPU build jobs,nice10
and98C bound pass;observed CPU peak79.625C. Global /tmp remains full;all compiler
temporaries use the new owned build directory. No new remote command,stage,
model access,GPU job,lease or reservation is performed. The rejected R530
additional post-replay SSH helper is not retried;its requested authorization
remains separate and unresolved.

Next prepare a complete-array/encoded-FP64 verifier over the exact new object,
with native16x40 versus private16x80 grids,eleven actual arguments in both arms,
changed-input graphs,distinct active poisons,whole loaded module and balanced
complete-operator timing. A useful result still needs shared ordinary-prefill
caller and canonical PP2048/TG128 corpus-walk/AR qualification through256K.
No unchanged fixed-surface or model-curve repeat follows from this preparation.

The [machine preparation record](../../../../../development/validation/qwen-hc-deferred-tile128-preparation-2026-10-28.json)
binds the final sources, objects, retained failures and tests. MIT provenance
remains in `third_party/gufo/qwen-hc-deferred-tile128.json`.
