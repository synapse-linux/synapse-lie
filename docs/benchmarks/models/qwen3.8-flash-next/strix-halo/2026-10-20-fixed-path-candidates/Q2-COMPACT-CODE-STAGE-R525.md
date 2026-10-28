<!-- SPDX-License-Identifier: MIT -->
# Private Q2 compact raw-code transport — R525

Numerical qualification and exact frozen-array CPU replay pass. Retain the
consistent skew-operand benefit for actual-model route qualification and
native uniform execution. No normal model caller/default changes,no model
throughput claim and no fitted routing/context cutoff. R509 remains selected;
MTP stays paused and2300PP/37AR remain open.

| Frozen distribution | Order | Native ms | Compact ms | Duration change | Faster pairs |
|---|---|---:|---:|---:|---:|
| uniform | all | 2.933302687 | 3.029995229 | +3.296371% | 0/6 |
| uniform | AB | 2.924605667 | 3.029171667 | +3.575388% | 0/3 |
| uniform | BA | 2.941999708 | 3.030818792 | +3.019004% | 0/3 |
| skew | all | 2.934480000 | 2.881655937 | -1.800117% | 6/6 |
| skew | AB | 2.939703625 | 2.873305333 | -2.258673% | 3/3 |
| skew | BA | 2.929256375 | 2.890006542 | -1.339925% | 3/3 |

Each arm is the mean of eight complete eager Q2-down calls after two equal
conditioning calls. Six measured pairs per distribution,balanced AB/BA;
all four declared warm pairs and twelve measured pairs remain in the CSV.
Lower duration is better. These are synthetic complete-operator timings,
not model PP/TG. Uniform has512experts x40live rows,20480slots/512tiles;
skew repeats0/1/15/17/33/49/97over512experts,15476slots/657tiles. The two
patterns have different operands;only within-pair deltas are matched.
Both were frozen before the run. No occupancy,DRAM-bandwidth or cause claim
follows the static VGPR96to88/LDS18560to14464reduction.

Uniform regresses in both orders and all six pairs. Skew improves in both
orders and all six pairs;retain it even though small and uniform is slower.
Two synthetic distributions do not establish an actual-model envelope.
Next compare the same algorithm on retained real model route maps/counts,
using existing typed descriptors without a new host/device wait. Do not fit
a threshold or rerun an unchanged full curve from these two points. Shared
C17 admission and canonical PP2048/TG128/AR guards remain after the useful
actual-route envelope is qualified.

33complete bit-identical array pairs,1,903,382,658compared bytes per arm,
1056encoded FP64 witnesses,three changed-input graph replays,112invalid
binding refusals,twelve actual arguments per function and one dependency
edge pass. Both complete loaded images match the frozen numerical objects.
Original Q2_K bytes,F32 affine/palette,K16 WMMA order,F16 rounding/output
remain unchanged;no new quantization or precision narrowing. This proves
the parent numerical contract on these fixtures,not task-quality parity.

Fixture,masked preflight,frozen CPU review,keeper/driver,collection and
independent full-array CPU replay all exit0.28hashes verify,27metadata/code
artifacts collected locally;the full compressed arrays remain remote and
hash-bound. Two external own PID/start/group/KFD scans pass before and again
after replay;boot/model stat and exact registry release match. Ports are
unassigned/unchecked. No waived lock is operated.

CPU/GPU peaks70.250/55.000C.
Strong `49615d9d4b1af4f4aa7e12fc5db91339a318fe51e084851527a738e0ba4057d3`;
release `9b4b8e7e330c3d3dc158f315c5ea045ee541f5e3fc2f493c6fa06a2fd36178e0` at2026-10-28T14:40:23.171249+00:00.
No owned job,FD,lease,waiter,reservation or future grant remains.

The first local report write failed when the filesystem was almost full;
no numerical input/output changed. Only obsolete R415 server/captured
linked outputs were removed;its measured bench,numerical object/library,
sources and all evidence remain. Selected R509/R482/historical controls
are untouched. Exact hashes/paths and actual free-space observations stay
in the cleanup receipt;logical deleted bytes are not claimed as reclaimed
physical space.
