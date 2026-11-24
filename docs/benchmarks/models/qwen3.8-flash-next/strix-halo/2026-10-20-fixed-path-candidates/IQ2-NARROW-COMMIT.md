<!-- SPDX-License-Identifier: MIT -->
# IQ2 BN64 direct-group commit qualification

R319 completes pending R255 narrow64 numerical qualification against the exact
selected R310/R223 fixed-bound parent. One original-IQ2 paired gate/up640x2560
operator,512experts,256threads/wave32, unchanged encoded weights, half scales,
compact LDS bytes, K16 product/SwiGLU order, bounds and tail semantics.
The Gufo-derived source pin f783fedb and notices remain; this is a requalification
of original-group decode/store, not a newly invented numerical algorithm.

Two conditioning calls then64 complete eager-stream synchronized calls per arm.
Each uniform/skew distribution has two declared warmup pairs and six alternating
AB/BA measured pairs. Complete arrays, independent FP64 and post-main HSA module
inspection are outside both timing arms; no hot observer or GPU preload.

|Distribution|Selected ms|Direct ms|Latency delta|Favorable|Selected range ms|Direct range ms|
|---|---:|---:|---:|---:|---|---|
|Uniform512|5.584296|5.553528|-0.5510%|4/6|5.564197..5.613733|5.532643..5.596489|
|Skew512|5.025939|4.892154|-2.6619%|6/6|5.015783..5.036901|4.872067..4.946277|

Uniform improves4/6 measured pairs; skew improves6/6. Keep every warmup,
slow sample and overlapping range. Means/ranges are observations, not confidence
intervals. No minimum percentage threshold is used. Retain the positive component
for actual shared-model selection and performance qualification, still pending.
[Every timing sample](IQ2-NARROW-COMMIT.csv).

30 complete guarded F32 pairs,960 original-grid/parity FP64 witnesses and three
changed-input graph replays pass. Multi-tile97/129 live-row cases, nonpadded
bounds,8-byte output alignment, full zero-input array and110 invalid-binding
refusals are checked. All timed outputs are compared completely before16 explicit
archive references reuse14 retained complete pairs. Deliberately corrupt CPU
reviewer fixtures reject20 protocols. Parent/candidate HSA-loaded module bytes
match the frozen expected images; original selected parent object also matches
current R310 exactly. This is numerical component evidence, not model/task quality.

ISA1005to976 instructions,104to96VGPR,8ds_bpermute removed. LDS17536/SGPR26,
10barriers/16WMMA and zero scratch/spills remain. All42 native GPU bodies and
metadata stay intact. No occupancy, physical-traffic or bandwidth-ceiling claim.

The preserved R255 numerical binary is relinked only with existing post-main
image inspection; the entire numerical fatbin remains byte-identical. Source
versions of the two historical C17 files are recovered from d62bf46de at their
qualified SHA256; later unused context API additions are not falsely attributed
to that preserved binary. No model executor/selector/default has changed.

Frozen review and independent GPU-masked CPU replay of every saved raw array
agree. All29 artifact hashes verify,28 collected locally; the complete raw gzip
archive stays on .157 at its hash/path and is not claimed local. Strong closure,
release and two external owned PID/start/group/KFD/model/registry checks pass.
Standing owner-waived-five-fds: leases=[], no acquisition/held/released/reacquired
lock claim or future grant. No current owned GPU job or waiter remains.

Plan `d2312f46e3bc822f0dfd55f66959b53c4824cf65c1b5053a3e80e15d5b224be0`.
Strong `75f4edb2e0daf6824b2df047e3b72d3065676d11f997db69bd5f88b184a7cd65`.
Release `7924321ff3d2798f1e33d0eb7d4ba72d5f87b45aaa61e8f9d1b47d614fae667d`.
