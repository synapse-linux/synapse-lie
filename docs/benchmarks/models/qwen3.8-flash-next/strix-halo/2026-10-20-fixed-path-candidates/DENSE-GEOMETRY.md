<!-- SPDX-License-Identifier: MIT -->
# Q8 fixed-K and F16 HC staging — October21

Two separate fixed-operand experiments pass exact output checks and regress
complete component latency. Neither changes the normal model path. Both new
device variants are excluded unless their dedicated diagnostic macro is set.
No PP/TG gain or task-quality result follows from either component fixture.

## Selection and measured cost

The retained R78 trace assigns1796.729ms/42.50% of decode kernel time to dense
Q8. The selected K2560 depth10 leaf accounts for1140.528ms of that family.
The same historical trace records96 HC-down prefill calls totaling82.522ms.
These are retained profile costs, not a fresh attribution of the current
product. The parent device bodies are byte-identical to the current selected
ones. The later R107 trace confirms HC's reached2048-row geometry: rocprof's
work-item grid1280x64 and workgroup256x1 correspond to5x64 output tiles,
with320 output columns and2048 input tokens. Grid work-items are not block
counts and must not be mistaken for8192 input rows.

The experiments preserve the original model storage and arithmetic. No new
checkpoint format, precision, model allocation, thread, HTTP path, cache policy
or benchmark implementation is introduced. The standalone tools are synthetic
GPU qualification; their full FP64 reviewers are CPU diagnostics, not model
forward execution. No bandwidth ceiling or achieved occupancy is inferred
from code-object metadata or logical weight bytes.

## Q8 constant K — R108/R109

Parent: `mul_mat_vec_q8_ahead<10>`, original Q8_0 weights and Q8_1 activation.
Candidate: the same `q8_ahead_body.inc`, with K2560 fixed at compile time.
Only ordinary singleton AR shapes M16384/K2560 and M13312/K2560 are eligible,
through the existing C17 lookahead plan. Per-lane block ownership, ten ordered
products, FMA rounding and final butterfly order remain unchanged.

Each complete weight matrix contains44,564,480 or36,208,640 bytes; the input
contains2880 bytes. The candidate does not save any of these bytes. The fixed
form reduces static instructions188->187, VGPR68->59, SGPR14->12 and kernarg
bytes28->24; both use zero LDS/scratch/spills. All95 parent device functions
remain byte-identical in the diagnostic and production compilations.

| Shape | Parent ms/call | Fixed K ms/call | Latency change | Improving pairs |
| --- | ---: | ---: | ---: | ---: |
| M16384/K2560 |0.198847216|0.199743195|+0.451%|0/12|
| M13312/K2560 |0.163818478|0.164091008|+0.166%|1/12|

Each shape has two marked warmups and twelve alternating measured pairs.
Each timed arm executes32 graph replays, rotating three distinct complete
weight banks and separate output destinations,96 calls in total. All samples
are retained. Event timings exclude archive/readback and CPU review.

The independent reviewer checks103 full output-array pairs,76 FP64 witnesses,
19 rejecting one-bit controls and168 complete timed arrays against archived
encoded-operand references. Thirteen numerical cases include zero scales,
signed-code extremes, cancellation, subnormal scales and three graph replays
with changed inputs. Sixteen invalid bindings refuse before enqueue and keep
poisoned output untouched. Complete weights and inputs remain unchanged.

Decision: retain depth10's current runtime-K parent. The new form is diagnostic
only (`LIE_QWEN_Q8_FIXED_K_DIAGNOSTIC=1`), with no model caller. Reduced register
use did not establish an actual speedup. This does not qualify a different
K-partition/reduction algorithm or rule out other shape/format dataflows.

[Source, compiler, resources, complete timing pairs and receipts](../../../../../development/validation/q2-q8-fixed-k-2026-10-21.json).

## F16 HC half-stage pipeline — R110/R111

Parent: `HcDownBk256Kernel<64,32,16,16,256,1>`.
Candidate: the existing template with `<64,32,16,16,128,2>`.
The original source already supports one/two LDS buffers. Halving K-stage
length permits ping-pong buffering at nearly the original LDS budget, keeping
64x32 output geometry, ordered even/odd K16 F32 chains and final addition.
This is one pipeline design; it is separate from the Q8 fixed-K experiment.

At PP2048 the F16 weight matrix is6,553,600 bytes, input41,943,040 bytes and
output2,621,440 bytes. No wider mirror or intermediate tensor is added.
Static instructions566->442 and VGPR138->98 decline, but the loop has80 rather
than40 K stages. Both have80 loop barriers plus initial synchronization.
LDS grows50,688->52,224 bytes; SGPR22 and zero scratch/spills are unchanged.
These are static facts, not a causal closure of the measured slowdown.

| Complete HC projection | Parent | Half stage | Latency change | Improving pairs |
| --- | ---: | ---: | ---: | ---: |
| PP2048, M320/K10240 |0.700647798ms|0.761789156ms|+8.726%|0/12|

Two marked warmups precede twelve alternating measured pairs. Each arm rotates
three distinct full F16 weight/input banks and separate output destinations
through16 graph replays,48 calls per timed arm. Every sample is retained.
All84 complete timed arrays are archived and compared to the full fixed
operand references, not just checksums.

The reviewer checks60 full array pairs,216 FP64 witnesses and18 rejecting
one-bit controls. Fifteen numerical cases cover96/97/127/128/1023/1024/2047/
2048/2049 rows, signed cancellation, zero/subnormal operands and three graph
replays with changed input. Seventeen invalid bindings preserve poisoned
output. Both operand arrays remain unchanged. The original parent device
function remains byte-identical in diagnostic and production compilations.

Decision: keep BK256/one LDS buffer. The new variant is diagnostic only
(`LIE_QWEN_HC_HALF_STAGE_DIAGNOSTIC=1`), with no model caller. The negative
result applies to this matched tile/pipeline, not all possible HC algorithms.

[Source, compiler, resources, complete timing pairs and receipts](../../../../../development/validation/q2-hc-half-stage-2026-10-21.json).

## Evidence and ownership

Each window verifies20 artifact hashes:19 collected locally plus the full raw
archive retained remotely. Fresh independent GPU-masked CPU replays read the
entire archives after release. Raw arrays are not claimed local. The Q8 archive
is719,534,664 bytes; each validation record binds the exact archive hash/path.
No dedicated candidate launch trace or original-model candidate comparison was
run after the negative component results; candidate launch verification is
explicitly unclaimed. Direct fixture API calls and compiled module identities
are retained separately from production selection.

R109 plan `8514ece87bce8ff77689e0eb3bef9e6d7db8fb0090fffb9b7e9ea45816baf1a2`;
strong `8aefb40cbf71cd7032b8001ad17403a5a9181d2ccd59e5669079d133b3b33346`;
release `cd277b47710cf7e19fe08fe94a057cae34839d548ccfa82da5bf68ee9e3c2455`.
R111 plan `40f693fd0ded225c63ce62bbad34790474845757b3f2d84674184a0498b0ac09`;
strong `596d69e5fef5fea7bc30875ec48f810533978612bc5561e99200280d257d6f4f`;
release `b702a6359b3ac52061921fe47073bd653ec54b14dd91f2e16be72afc9ef8b026`.
Both external checks pass two empty owned PID/group scans, KFD empty,
unchanged model metadata and exact release registry tails. Standing original-FD
and GLM-off waivers apply; no held-five-FD or future-grant claim.

The original CPU-test filter selected zero tests and is retained as unqualified.
The corrected `qwen-q8-vector-policy` test executes and passes normally and
under ASan/UBSan. Missing/skipped tests are not reported as passing fixtures.

## Final default-build corpus walk — R113

The production module contains exactly the95 unchanged vector functions and
one unchanged HC-down function from the retained R107 archives. Both new
variants are absent, not dormant per-request branches. Core archive bytes are
identical to the parent. The selected HC prefill fusion and GDN4 default remain;
MTP and the ordinary AR dispatch are unchanged.

The unchanged `synapse-lie-bench --suite corpus-walk-core` uses identical
physical IDs, PP2048/chunk2048/TG128/C1/cache0, no MTP, capacity262273/YaRN2 and
exact temporary checkpoints. This is one delivery observation per product;
no gain is attributed to this refactor or to the excluded variants.

| Physical context | Saved PP t/s | Current PP t/s | Saved TG t/s | Current TG t/s |
| ---: | ---: | ---: | ---: | ---: |
| 2048 |1630.355|1638.180|28.073|28.072|
| 4096 |1546.046|1542.670|28.076|28.060|
| 6144 |1517.658|1515.195|28.073|28.081|
| 8192 |1496.180|1495.947|28.064|28.067|

All same-input output IDs match. A separate8K/TG1 trace confirms192 qualified
HC next-injection fusions,144 GDN4 and zero GDN8/planar-SSM/new-Q8/new-HC calls.
The static normal-module comparison proves both new shader symbols absent;
zero trace matches alone are not used as that proof. Profile timing is not
used as throughput. Frozen review and all40 artifact hashes pass.

Binary: `build/q2-native-geometry-controls-r113/synapse-lie-bench`, SHA256
`bed9410e79af3192af61577cc33c7a4d6258d6c8017d1bb9da6e99aef55d89a7`.
Saved R107 reference SHA256 `c7ee1b9cd1bd5bfd787edfc3173e57397aa37b59957363eea8ec199555d207ef`.
R113 plan `3c2ae2b9c69c30b226be2ba500843a0e034b052445e5087810865c5458ee9301`;
strong `8017fbf7fb62ca9b136ab2eb0df2645a5345b1064c8deca5d22c1fd8dd027c0c`;
release `56e90c183d1dba480c83163baa12ee161ecfc8cc54b0b7c877779383300900cb`.
Two external owned scans, empty KFD, unchanged model metadata and release
registry tail pass. No owned GPU workload or future grant remains.

The larger Q8/F16 projection/fusion/readiness and ordinary-AR objectives remain
open. These negative experiments do not close an A–F refactoring phase or the
2300PP/37AR objective. MTP prefill work remains paused by owner priority.
