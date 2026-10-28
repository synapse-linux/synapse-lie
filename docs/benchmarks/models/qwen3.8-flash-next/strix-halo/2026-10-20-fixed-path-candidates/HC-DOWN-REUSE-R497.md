<!-- SPDX-License-Identifier: MIT -->
# HC-down output reuse: complete matched GPU result — R497

Keep the selected fixed-surface BK256 kernel and normal R482. The larger
160-feature/64-token tile is numerically correct but slower than the selected
kernel. It also has a negative mean against the stage-matched BK128 control.
No model caller, default, MTP or PP/TG measurement changes.

| Comparison | Control ms/call | Candidate ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| selected-reuse | 0.730767343 | 0.929736456 | +27.227423% | 0/12 |
| matched-reuse | 0.927336819 | 0.935995334 | +0.933697% | 3/12 |
| selected-matched | 0.727708730 | 0.924762713 | +27.078689% | 0/12 |

The selected/matched control isolates the K-stage budget cost. The
matched/reuse comparison isolates the larger output tile at the same BK128.
The complete selected/reuse comparison determines admission: it fails.
At this shape, fewer logical operand rereads and source CTA-barrier encounters
do not compensate for the stage/geometry tradeoff. Do not repeat these
unchanged variants. This does not establish an occupancy or DRAM ceiling,
identify a microarchitectural cause, or veto all operand reuse mechanisms.

| Comparison | Order | Control ms/call | Candidate ms/call | Latency change | Faster pairs |
|---|---|---:|---:|---:|---:|
| selected-reuse | AB | 0.731687586 | 0.929059241 | +26.974854% | 0/6 |
| selected-reuse | BA | 0.729847100 | 0.930413670 | +27.480628% | 0/6 |
| matched-reuse | AB | 0.919237574 | 0.937191261 | +1.953106% | 0/6 |
| matched-reuse | BA | 0.935436063 | 0.934799406 | -0.068060% | 3/6 |
| selected-matched | AB | 0.728012681 | 0.925878803 | +27.178939% | 0/6 |
| selected-matched | BA | 0.727404780 | 0.923646622 | +26.978355% | 0/6 |

Every arm receives the same 500 ms idle period and 64 three-bank graph replays
(192 complete calls), excluded from events. Each event covers 16 three-bank
replays, or 48 complete down/SiLU/F32/RN-half calls. Two predeclared warmup
pairs and all 12 measured AB/BA pairs remain. Input/guard checks, copies,
archives, graphs and HSA image capture are outside timing. Graph enqueue cadence
remains part of the complete event scope. No slow sample or order is removed.
[All 42 warm/measured pairs](HC-DOWN-REUSE-R497-PAIRS.csv).

## Numerical, ABI and route evidence

All 360 complete F32/F16 array pairs match exactly. Of these, 312 pairs execute
the explicit 2048-row selected/private comparison; 48 pairs are separately
labelled shared-native fallback checks for other rows. The private entry
refuses those unsupported rows. The qualification does not claim that the
160x64 kernel executed on the fallback cases.

Independent FP64 dot/SiLU witnesses perform 648 scalar checks across the same
18 encoded operand cases repeated in each comparison; these are not 648
distinct input problems. Each dot uses all 10,240 original operand terms. Half publication independently matches RN from
the F32 output. Zero, subnormal, asymmetric and signed input patterns, inactive
tails, guards, 81 GPU binding refusals and 504 timed full-output checks pass.
Three changed-input replays per comparison verify that outputs respond to
changed encoded inputs. All three complete raw archives are byte-identical:
the same operands and exact output bits are retained across matched controls.

Nine actual graphs contain 24 kernel nodes, 96 explicit pointer arguments and
15 checked dependency edges. The inspector binds the actual four-pointer
functions, borrowed spans, 256-thread blocks and grids 5x64 or 2x32. Selected,
stage-matched and reuse functions reside in the audited three-function module;
the two-function native fallback module is also pinned. Both loaded HSA images
match their frozen bytes after timed work. The original numerical/oracle
helpers remain AST-identical; the new four-pointer protocol is explicitly
scoped and does not relax legacy 10/4 or 10/10 policies. Eleven CPU tests,
including untraced ASan/UBSan/LSan with leak detection, pass.

No additional dtype narrowing, requantization or model mutation occurs.
Original F16 inputs/weights, ordered low/high K16 chains, F32 rounding, SiLU,
both outputs and original owned stream/error behavior remain. Static resource
and source-reuse counts are documented in the
[preparation](HC-DOWN-REUSE-PREPARATION-R496.md); they are not speed evidence.

## Closure and retained data

Plan `5d4ab1cdf376f0b4db5aa43fc114ff648149e39c2cb8dd23a905788e3627e2a7`. Driver, all three fixtures, frozen review,
collection, keeper and separate complete-array CPU replay exit 0. All
73 inventory hashes verify: 70 local metadata/code files and three complete
raw gzip archives retained remotely, each 1,065,569,544 bytes. All saved arrays
and the frozen review are independently replayed with GPU visibility masked.
CPU/GPU peaks are 85.875/
58.000 C.

Strong closure `877b12f832449bac94a4346e2a93d454317571a17ffbdc5f0ff35a8e0972c0a8`.
Release `594d096c655908e7c9973ca0ca55c05808e75724c78d20c27c4cb5da9c0cb7d5` at `2026-10-28T00:26:58.905066+00:00`.
Two external owned PID/start/group scans and KFD are empty; boot/model-stat/
registry checks match. Leases are waived and unoperated; no ports were
requested or checked. No owned job, transfer or future grant remains.
The initial local build approval review timed out before creating a process;
one identical retry completed. It was not a GPU or numerical failure.

## Remaining optimization work

P05 and the broader 2300 PP/37 ordinary-AR objective remain open. Preserve
normal R482 and accepted HC/attention/indexer paths. Before another geometry
trial, separate current selected HC update/normalization/next-injection or
up/mix matrix-loop versus epilogue costs with calibrated-overhead diagnostics.
R495 and R497 do not justify a model retry or performance promotion.

[Full sources, all samples, coverage and receipts](../../../../../development/validation/qwen-hc-down-reuse-component-2026-10-28.json).
