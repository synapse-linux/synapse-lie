<!-- SPDX-License-Identifier: MIT -->
# IQ2 normal automatic delivery through 256K — R399 frozen plan

Status: prepared/frozen, not GPU admission or a new performance result.
This closes the existing P02 normal-delivery comparison after the R397
private extension result and R398 shared C17 integration. Broader targets,
original precision, HTTP/task quality, cache and concurrency stay open.

Run `lie-q2-iq2-feature-context-normal256k-20261026-r399`; plan SHA256 `2d43259c4cbc50b48e37a0edde380853e6aeb743efad532b245b3e0caf5a4ffd`.
Source `64b68f8028e6eac5b67281e229952f97efd16559`.

| Role | Saved normal executable | SHA256 |
|---|---|---|
| Control R393 | `build/q2-iq2-feature-normal-r393/synapse-lie-bench-captured` | `c434002907e59ebd12fb701acb999b9568a9c4b558f1fae597746f18fc18adba` |
| Candidate R398 | `build/q2-iq2-feature-context-normal-r398/synapse-lie-bench-captured` | `e3b9e3df7dcbe5b2641d883eb7b506f401b656e044907b249eb8a97803503b28` |

Both normal builds use the accepted feature BN128 at physical2K..8K.
R393 falls back to native BN128 later; R398 selects feature BN128 through
physical256K. Neither feature nor late-context override is present. All34
GPU images/1241 functions are exact; only host selection changed. Existing
native BN64, decode/MTP/batch/vision and arithmetic remain unchanged.

| Sequence | Commands | Purpose |
|---|---:|---|
| Paired 2K,16K,256K traces | 6 | TG1 launch/image/count and signed timing attribution |
| One full256K process warmup per build | 2 | Declared warmups retained separately |
| Full256K control/candidate/candidate/control | 4 | Unprofiled PP2048/TG128 comparison |

Every full walk visits all128frontiers in2048-token increments. Physical
input IDs, C1/AR, chunk2048, capacity262273, YaRN2, RAM0/liveOFF/SSD0 and
the existing automatic temporary-checkpoint protocol are fixed. Capture/
restore stay outside suffixPP/TG and inside retained total/counters. The
six diagnostic traces never supply throughput-table samples. Total774
frontiers:512measured,256warmup,6diagnostic. All768complete128-output
vectors must match the hash-bound R397 control and fresh own control.
This is retained-route parity, not original F32 or task-quality proof.

Actual images and all target chunks must agree:2K48new in both builds;
16K192new+192native in R393 versus384new in R398;256K192new+5952native
versus6144new. The original C17 routing bound315 is retained, with a valid
315 and invalid316 method check. Per-kernel, overlap and gap deltas must
close the whole profiled span. Preserve every slow sample, pair sign and
cell range; no minimum-gain cutoff or post-hoc fitted context envelope.

The CPU method rejects 143 deliberately invalid records;
the full14-file sender/receiver roundtrip and both masked build-info
preflights pass. All21ownership/retirement helpers are exact to R394;
its two-binary stage and main owner paths are also exact. These checks
do not establish actual GPU selection or model performance.

Predecessor strong `4143d5ebaed12a78a8c8c3cd9904e4a3d4116dd761ecea995db7ebd5c089f460`;
release `061f3b0d621dd7de6c6d83c17161bff578a05c17c1f24b859e201014afa164ba`.
Fresh boot/registry/KFD/model-stat/storage/RAM/thermal gates repeat before
stage. Whole window13000s; full walks1500s each, long traces900s, short
traces300s, CPU100C. Stop on first failed command; retain failure/review,
retire only owned groups, strong-close/release and independently scan twice.
The five-FD waiver is leases=[]/owner-waived-five-fds: no waived-lock
acquisition, holding, release or reacquisition claim. No model hash/copy/
mutation, remote build/install/tuning, foreign cleanup, service change,
MTP resumption or future grant.

Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r399-iq2-feature-context-normal256k`.
