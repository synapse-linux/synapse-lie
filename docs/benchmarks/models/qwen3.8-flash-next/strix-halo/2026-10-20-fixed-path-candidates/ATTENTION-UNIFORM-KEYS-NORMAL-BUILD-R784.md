<!-- SPDX-License-Identifier: MIT -->
# R784: normal attention build and shared frontend links qualified

The normal source recipe now compiles the uniform-key attention body itself.
Its early and late complete GPU functions, metadata and descriptor resource
bytes match the exact R777/R780 qualified functions. The ordinary production
artifact has no private uniform-key environment selector and no dependency on
the retained private numerical object. This build result is separate from
actual automatic-default model execution and performance qualification.

| Actual check | Result |
|---|---|
| Canonical public provider source and CMake configuration | Exit 0 |
| Normal numerical HIP translation units compiled | One; exit 0 |
| C17 source recipe, phase/view, enqueue and residency tests | 16/16 CTests pass |
| Real linked compiler handle-object tests | 2/2 CTests pass, normal and ASan/UBSan/LSan |
| Complete early/late functions and resource descriptors | Exact qualified bytes; correct resolved entry addresses |
| Normal bench, server and captured-client links | All three pass; identical shared fatbin |
| Other model archive members | Every byte preserved, including executor and C17 owner |
| Unrelated GPU code objects | All 38 preserved; 39 total objects per frontend |
| Frozen independent review | Exit 0 |
| Collected artifact hashes | 7,509/7,509 verified |
| Independent collected-data CPU audit | Pass; all hashes, tests, functions, archive members and frontend images rechecked |

The public compile database supplies C++20, gfx1151, `-O3`, `-ffast-math`
and `-fno-finite-math-only`. The exact generated arithmetic body is unchanged.
The executor and C17 request/view/caller are not recompiled or modified.
Only `attention-qk-tagged-qualified.o` is replaced in the selected R757 model
archive; original frontend/core objects and all other numerical members stay.
The early/late functions retain wave32, 210 VGPR, 47 SGPR, 29,744 LDS bytes,
zero scratch/spills and the complete ten-argument ABI. These static counts
are not occupancy, bandwidth or timing measurements.

## Failures preserved and corrections bounded

R782 remains a failed HIP build: the generated body omitted the canonical
sibling header search directory. The include-only source correction is
committed and its exact inverse reproduces the earlier source pin.

R783 compiles the numerical object, passes its complete function/resource
assertions and all 16 host CTests. Its standalone linked-key project then
fails linking `lie_qwen_dense_route_make`: it omitted the existing canonical
`src/models/qwen_dense.c` dependency of `qwen_attention.c`. R784 adds that real
provider to the standalone test. No stub, numerical change, production source
change, tolerance relaxation or failed-window relabeling is used.
All 7,226 R783 hashes and its two independent retirement scans pass. Its
strong/release remain `1918cb3b059e9747c43e7e48f1cb525b4fa9d6cb423bf8817e263d9664a2e621`
and `c5f5335b6ed791621d44fbc222282f6a92aaf788056d801431b1593b41209f78`.
An earlier local generator error applied the Python AST parser to CMake;
that local exit 1 and missing-script child exit 2 are also retained. No remote
stage or admission occurred from that local preparation error.

## Qualification boundary and next action

R780 already measured the exact numerical functions through the shared C17
path using the private comparison artifact: whole-curve PP +0.466166%, with
both orders positive and all local losses retained. R784 proves normal build
and link delivery of those functions. **It supplies no new PP/TG measurement.**
The automatic normal model caller must still execute the canonical C1
AR/noMTP PP2048/chunk2048/TG128 corpus walk through all 128 frontiers to 256K,
with fixed physical IDs, cache/reset protocol, complete output witnesses,
separate traces, full warmups and balanced comparison. Normal R757 stays
selected until that gate; R718 is retained, MTP optimization stays paused,
and the broader 2300 PP / 37 AR target remains open.

Plan `c181de4b5af93bd4be6bf201a3dede40fc5595b07f1d6ac425cb73eef16e140a`.
Admission 2026-11-06T04:01:22.942769+00:00, supervisor277256/start133885228.
Build/review/driver exit0. Strong
`a662a7cbdb6fd2939bceb7882eaf227e1df69c3c399c456303076b07293f2977`;
release `a8e0e81ad4f5cd1fd48dc7935dc30dc2e915ee19aa9457882514483619749e50`
at2026-11-06T04:02:42.522796+00:00. External checker passes two empty owned
PID/start/group scans, KFD empty, unchanged boot/model stat and exact registry
receipt links. Those scans precede the local saved-artifact audit; no later
live scan is claimed. Owner-waived leases=[]/ports=[] remain; no waived check
or future grant is claimed. No own job remains. No GPU/model forward, model
payload hash/conversion, installation, tuning, deployment or foreign cleanup.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r784-attention-uniform-keys-normal-build-r3/`;
`verification.json`, `independent-collected-audit.json`, actual command logs,
JUnit records, compiled functions and hash-bound full source/build archive.
Raw trees, binaries, images and archives remain outside Git.
