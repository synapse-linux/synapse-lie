<!-- SPDX-License-Identifier: MIT -->
# Native-footprint HC chain ownership — R546/R547

Status: source, exact-object linked qualifier and CPU/static checks pass.
Actual GPU numerics and complete-chain timing remain unverified. R509/R520
stays selected; MTP remains paused. No model throughput or quality claim.

The measured R545 matched-geometry mechanism saved 1.169% in all six pairs,
but its retile lost 10.050% against selected native. This follow-up retains
native BM256/BN128/BK1, 512 threads, grid16x40,640CTAs and24KiB LDS. Only
ownership of the original independent low/high K16 chains changes. Each
chain retains ten ordered WMMA updates and the rounded final low+high,
followed by the original four ordered F32 mix FMAs and norm/F32/F16 stores.
No precision, storage format, model or original cooperative-writer change.

The private logical-wave layouts16x1,8x2,4x4 each keep128F32 accumulators per
thread. Only16x1 is spill-free:244VGPR/34SGPR versus native242/33, same24KiB
LDS/512threads. Static barriers26to18, instruction packets3817to3028 and
WMMA16to16 are static observations, not speed or occupancy evidence. The
other layouts spill and remain retained private designs, not numerical or
performance failures. [Full resources](HC-NATIVE-CHAINS-R546-RESOURCES.csv).

All arms request the same157286400A+B payload bytes over640CTAs. Source
HC-gate LDS requests335544320to167772160B and dynamic source barriers per
CTA44to36 are separately derived; neither is physical DRAM traffic. The
retained first2K profile assigns46calls/40.796161ms to the target mixer,
within305.265933ms HC and1222.283691ms total. The entire HC family is not
attributed to this one kernel, and no bandwidth ceiling is inferred.

R546 compilation plus four normal/ASan/UBSan/LSan CTests pass. The CPU map
covers20971520full output indices,16bad maps/184graph refusals; the original
binding covers8245refusals/640tiles. Four global-flag misuse compilations
refuse. All24selected and27prior complete functions/metadata and20public
host bodies remain exact; the full11argument ABI is retained. Removing only
new private branches restores the native body byte-exact.

R547 links the existing R546 HC object and three exact selected archive
members; no numerical shader is rebuilt. All four whole loaded-candidate
images/42functions and the producer/down/native/candidate full bodies are
pinned. These are linked-image checks, not actual GPU load observations.
The original full-chain fixture, numerical arrays, FP64 witnesses, graph
arguments, alias checks and timing code remain byte-exact except the masked
build-info branch. All11 Python helper ASTs remain exact. Both arms keep
the native geometry, so no graph observation is normalized or rewritten.
Six CTests including normal/ASan/UBSan/LSan and reader suites pass; five
incorrect CMake configurations refuse. Original241C17refusals remain.

The next bounded GPU comparison must verify272full array pairs/3128FP64,
24actual nodes/296arguments/21edges,3changed-input replays/12invalid enqueues
and all actual loaded images. Both arms use three distinct timing banks,
24conditioning/96timed complete chains per round, two warm and six measured
balanced pairs; keep every slow sample. The original raw archive is
10450453528uncompressed bytes. Only a useful correctly qualified result
proceeds to the shared model selector and PP2048/chunk2048/TG128 through256K.

All local checks mask GPU visibility, use nice10/max2jobs and CPU ceiling98C;
sanitizers execute outside the sandbox. No .157 command, GPU/model access,
stage, FD/lease, waiter, reservation or future grant occurs in R546/R547.
