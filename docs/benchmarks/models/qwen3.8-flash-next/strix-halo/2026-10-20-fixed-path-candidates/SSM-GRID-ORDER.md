<!-- SPDX-License-Identifier: MIT -->
# Current-parent SSM grid traversal — 2026-10-21

This requalifies the retained October5 four-feature-tile grouping on the current owned Q8_0/F16 SSM projection. It is an existing algorithmic candidate, not a new invention. The earlier complete-component result was positive, but its original-model control was saved historical data; it did not establish the current matched model effect.

Only grid traversal changes from one to four neighboring feature tiles before advancing token stripes. BM256/BN128/BK2/WM8/WN1, wave32, K16 WMMA product order, fused four-tap convolution,32-token boundaries, allocation and two launches remain unchanged. No weights are repacked or requantized. A pure C17 plan and unsupported-binding refusal gate the synthetic-only entry. The normal model/default selector remains native.

## Static and CPU qualification

All22parent functions in the projection object and their metadata remain identical. Native and candidate both use220VGPR,19SGPR,49,152B LDS, no spills/scratch and256threads. Candidate kernarg size416B includes hidden arguments; parent160B does not. This metadata difference is retained, not omitted to claim identical resources. No occupancy or memory-bandwidth verdict follows from these numbers.

Four focused C17 geometry/operand checks pass normally and with ASan/UBSan. The planner tests complete coverage and uniqueness of grouped feature/token coordinates across ragged token grids, with refusal leaving outputs untouched. The shared qualification harness preserves the previous wave16 contract and adds the group4-specific proof:4graphnodes,4blocks of256threads, two distinct projection functions and the common boundary kernel. Twelve negative checker controls reject wrong selection, extra launches, bad stores/outputs and invalid timing/FP64 witnesses.

## Complete-operator component result

Native `4.441302772` ms/call; group4 `4.355062539` ms/call; aggregate latency `-1.941778%`.

| Measured round | First arm | Native3calls ms | Group4 3calls ms |
|---:|---|---:|---:|
| 2 | native | 13.0988007 | 13.2453966 |
| 3 | group4 | 13.4617519 | 12.6651306 |
| 4 | native | 13.0014830 | 13.3218746 |
| 5 | group4 | 13.4748306 | 12.6933298 |
| 6 | native | 13.1998777 | 13.5530291 |
| 7 | group4 | 13.7067060 | 12.9123650 |

There is strong order interaction: group4 wins only the three candidate-first pairs and loses the three native-first pairs. Preserve both marked warmups and all six measured pairs. The-1.942% aggregate is not a stable isolated gain or an original-model PP improvement. A matched current-model comparison is required; there is no default promotion from this component.

All22complete array pairs match exactly,44independent FP64 dot witnesses pass,22one-bit corruptions are rejected,19invalid bindings refuse without stores and3graph continuations with changed inputs pass. Complete allocations include guards, required stores and inactive tails. All48timed arrays from three distinct44.56MB weight banks and separate output destinations match archived full references.

The raw gzip remains on the owned remote run and is independently hash-verified and CPU-replayed after release with GPU visibility masked.21artifact hashes verify:20local,1raw archive remote. It is not claimed collected locally.

Plan `343f6801efd7b5bd84bf124d9055483a814ba635cec328e2841a74fdbcadc78e`; strong `1fa27f12695cc74693641b96df06b41ec2e6596142ed5973edc9476e7eb0f184`; release `68317b1b87ff328b4bc0c4f810b7f08c95d9272a8947428b900bdf0cb50430d8`.

## Whole-binary inventory correction

The initial fatbin scanner advanced its cursor by the object size from the previous cursor rather than from the found ELF start. With padding it skipped or rescanned unrelated modules, producing false missing-MTP/extra-HC/vision entries. The initial failing audit is retained. The corrected extractor advances to`start+extent`, validates AMDGPU ELF sections and rejects truncation;5synthetic unit tests cover padding, nested magic, other machine types, sections and bounds. Independent extraction matches every code object without modifying either executable. The complete current parent has1,232device function instances, all byte-identical in the diagnostic model binary, plus exactly one new group4variant. Function instances are not a claim of1,232selected model kernels.

The reusable checker is`tools/qualification/hip_codeobjects.py`. External skill files are not modified. Corrected inventory evidence is under`r139-ssm-group4-model-build/`; the original report is retained, not silently overwritten as a passing extraction.

## Original-model comparison

R140 is the separately frozen same-binary OFF/ON original-Qwen C1 AR comparison, not a claim from the synthetic fixture. It preserves the historical core corpus-walk PP2048/chunk2048/TG128,physical2/4/6/8K, RAM0/liveOFF/SSD0 checkpoint protocol and the selected buffered row I/O in both arms. Eight fresh processes use ABBA+BAAB; no warmups/samples are excluded. Results are recorded after independent review and external retirement.


All eight walks and their32 model jobs exit0. Frozen review exits0 and a separate
local CPU replay reproduces every field. All128 output IDs at each frontier and
all physical input IDs match. Rates aggregate actual tokens over phase time;
no warmup, outlier or slow control is excluded.

| Physical context | Native PP t/s | Group4 PP t/s | PP change | Native AR t/s | Group4 AR t/s | Positive PP pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1661.479 | 1659.511 | -0.118% | 28.035 | 28.034 | 1/4 |
| 4096 | 1564.709 | 1565.334 | +0.040% | 28.045 | 28.044 | 2/4 |
| 6144 | 1538.335 | 1536.774 | -0.101% | 28.062 | 28.044 | 2/4 |
| 8192 | 1519.394 | 1519.960 | +0.037% | 28.059 | 28.045 | 2/4 |

Decision: retain the component-positive diagnostic and every model sample;
keep native SSM in production. Neither positive model cell has consistent paired
improvement; this is an uncertainty/reproducibility decision, not a minimum
percentage threshold. The unchanged decode dispatch provides a guard only.
There is no isolated decode-kernel regression claim and no new task-quality,
MTP, concurrency or256K qualification.

The C17 wrapper counts the actual `lie_hip_qwen_f16_ssm_variant` calls and proves
OFF/ON selection with zero dispatch failures. The model run is unprofiled:
`model_rocprof_launch_proof=false`. The separate synthetic graph establishes the
new function's actual kernel nodes; do not describe that as a model rocprof trace.
The frozen review retains a legacy field named `buffered` for candidate
membership. Both arms use the same selected buffered I/O; only group4 differs.

Plan `03496f5e8c2e90bd01aa15ca42baaefbe73102885df61c7c7580e06f522b1165`;
strong `694950b35b84a2b62b74c941a3ba61d528c0488eac94b20572d9313c2bea60bb`;
release `1b80ad2f42ab08782cb5f34a7a65515cc9a72f04f8a4a0df8c641460e321d219`.
77 collected artifact hashes verify. Two external scans find owned PID/start
identities/groups absent and KFD empty; model metadata and registry release
match. Standing original-FD/GLM-off waivers apply, with no held-five-FD claim.
No new job or future reservation is created.

[Portable qualification record](../../../../../development/validation/qwen-ssm-group4-2026-10-21.json).
Local raw model evidence: `evidence/q2-ar-prefill-recovery-20261019/r140-ssm-group4-model/`.
