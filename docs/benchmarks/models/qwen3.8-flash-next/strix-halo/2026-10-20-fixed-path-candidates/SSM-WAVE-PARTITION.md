<!-- SPDX-License-Identifier: MIT -->
# SSM fixed-tile wave partition — R336 preparation

**R337 result:** full GPU numerical/graph/image gates now pass, but complete
operator4.782103->5.457763ms(+14.129%),all six measured pairs slower. This
exact instance stays private; the native model is unchanged.
[All measured and warm samples, replay and closure](SSM-WAVE-PARTITION-RESULT.md).
The sections below retain the earlier CPU preparation and its corrections.

This private instance changes only wave ownership within the reached original
Q8_0 SSM projection: BM256/BN128/BK2,256threads/eight wave32, from WM8/WN1 to
WM4/WN2. The R335 selected-model trace attributes154.465ms/36calls to this
largest individual prefill kernel. It is not a bandwidth ceiling or a claim
that the Q2 expert format is the dominant cost. M16384/K2560/N2048, original
Q8codes/scales, F16 input and ordered F32 WMMA accumulations remain.

Every wave still owns16 accumulators. Native owns two feature tiles and eight
token tiles; candidate owns four and four. Per whole2048-row operator:

|Source-addressed compute LDS reads|Native bytes|Candidate bytes|
|---|---:|---:|
|Decoded A|2684354560|5368709120|
|B|10737418240|5368709120|
|Combined|13421772800|10737418240|

That is20%fewer source-addressed compute operand reads. Global weight/input
payload713031680/671088640bytes and Q8decode count20971520 stay unchanged.
These are source requests, not physical transactions. The extra live A
fragments can offset the saving. This is distinct from smaller/larger CTA
tiles,16wave variants, row-serial B rereads and register-A exchange; none of
those old negative results is discarded or pooled with this unmeasured case.

|Compiled complete entry|Native|Candidate|
|---|---:|---:|
|VGPR|220|237|
|SGPR|19|19|
|LDS bytes|49152|49152|
|Private scratch/spills|0/0|0/0|
|Kernarg bytes|160|160|
|Static WMMA|64|64|
|Static LDS vector reads|232|216|
|Instruction packets|3877|3767|
|Function bytes|21912|21600|

Instruction counts cover every declared ELF function byte and all return
blocks, excluding alignment padding. The LDS read count is whole-entry,
including the unchanged output transpose; it is not a dynamic hardware count.
No occupancy or performance is inferred from register counts.

The mathematical body is unchanged. Its accepted-shape static assertion now
also permits this exact private instantiation; no normal dispatch selects it.
All23native GPU functions/metadata and11public host bodies remain exact. The
linked qualifier binds all24expected bodies. Its capture wrapper preserves
the complete numerical fatbin and only observes loaded images after main0.
Ten focused CTests pass, including four ASan/UBSan/LeakSanitizer C tests.
Mapping tests cover all32768output coordinates, original K16 order, every
wave-local convolution transpose,7169valid descriptor row counts and refusal
isolation. Existing row-serial/token-reuse/register-A tests stay in the suite.
The shared full-array/FP64/timing reviewer retains all old modes and now
requires exact audited native/candidate graph function names, same grid and
both wave partitions. Compilation and CPU fixtures do not qualify numerics.

Two pre-GPU corrections remain: the first compiler refusal at the existing
shape assertion, and the initial short64-byte private kernel signature.
The final signature is native160bytes, so timing cannot silently include a
kernel-ABI specialization. At preparation, no GPU window had run. R337 now resolves the next
one bounded synthetic full-output/FP64/changed-input graph and actual-loaded-
image qualification, with complete projection plus boundary timing. Any
useful result then needs a shared model caller and canonical PP/TG delivery.
The larger P01/2300PP/37AR objectives and P05's small AR guard remain open.
MTP optimization stays paused. Current model executables are unchanged.

Source provenance: the existing MIT numerical port of independently pinned
Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e, preserving original notices.
[Preparation, hashes and resources](../../../../../development/validation/qwen-ssm-wave-partition-preparation-2026-10-25.json).
