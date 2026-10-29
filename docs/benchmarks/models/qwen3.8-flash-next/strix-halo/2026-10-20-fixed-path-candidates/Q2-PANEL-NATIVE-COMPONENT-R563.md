<!-- SPDX-License-Identifier: MIT -->

# Scalar Q2 native access to lossless panels — R563

Complete GPU parity passes. Resident scalar consumption is slower, so the
private adapter is not admitted as the normal decode route. The original Q2
arithmetic, native product selection and original model file remain unchanged.

| Matched synthetic scalar consumer | Mean microseconds per call |
| --- | ---: |
| Native row-major control | 44.245852 |
| Lossless panel field loader | 47.004061 |
| Candidate latency change | +6.233826% |

All12 measured pairs favor native, in both balanced orders. Two declared warmup
pairs are retained separately in the [complete CSV](Q2-PANEL-NATIVE-COMPONENT-R563.csv).
Each arm executes4 replays of the exact captured48-bank chain, after2 conditioning
graphs. The banks cover480 distinct expert IDs in one complete512-expert tensor.
Both arms use the original ten-slot C1 shape,storedK768/logicalK640,M2560,
Q8 activation stride32. Pack/upload/allocation and host checking are outside
resident-consumer timing; this is not a cold-path or whole-model tok/s result.

The same exact R561 scalar control/panel objects and qualified R549 integer pack
are linked into fixture SHA256 `4133c521abf14f5d8c8e235a678af2f28d972d402b58f616dc56c3e895efa6e9`. Native machine
body/metadata matches the retained selected parent. Allthree complete runtime
images match the frozen images, including the third pack role named `carry`
by the existing capture protocol; there is no third timing arm.

All729 complete F32 output pairs match bit-for-bit, including672 timed pairs.
The independently replayed encoded FP64 oracle checks4560 witnesses; physical
padding,asymmetric headers,allinactive and mixed slots,zero/extreme/sparse inputs,
expert/panel boundaries and full output guards pass. Three captured refreshes
change activations,route order and source code words. Actual99nodes/96edges/
1374arguments are checked. One complete512-expert source/panel byte pair is
retained and independently verified. Four rejected entry calls leave outputs
unchanged. No injected real-device failure or original-model quality gate is
claimed.

Static native/panel packets473/527 and VGPR78/79,zero LDS/scratch/spills,are
retained as context. The measured loss is not attributed to address arithmetic,
physical DRAM transactions or occupancy without a discriminating measurement.
No bandwidth ceiling or new storage precision is asserted.

The short-prefill panel gain fromR559 remains retained. This negative scalar
transport result does not erase it or close broaderP03. Before single-copy
model upload,resolve the native-consumer penalty and cover other reached Q2
consumers,source/graph lifetime and the shared plan. Actual duplicated bytes
removed=0;the existing mirrored model cost remains15,854,469,120bytes. Normal
R509/R520 and the MTPpause remain unchanged. No unchanged full-model retry is
justified by this result.

Fixture/frozen review/driver/collection/exact saved-array CPU replay all exit0;
30artifact hashes verify. CPU/GPU sampled peaks75.875/50.000C,CPUlimit100C.
Strong `09eba0b1dcf2bc4ba6d621f388fae82e0fb87958deb340dbfadb9c7caa0b1fbc`;release `6dfe940d9d155cebda31cfc6474bab4a1d48b026e9850945377e1c3fdbfaa5cc` at
2026-10-29T09:13:48.186890+00:00. Two external owned PID/start/group and KFD scans are
clear;boot/modelstat/registry linkage passes. Leases=[]under owner waiver;
no waived lock or port check is claimed. No owned job/waiter/futuregrant.
Raw arrays remain remotely at the qualified run path,hash-bound and fully
CPU-replayed;local metadata and the exact fixture archive are retained.
