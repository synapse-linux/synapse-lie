<!-- SPDX-License-Identifier: MIT -->
# SSM register-owned A delivery — R247/R248

Full GPU numerical qualification passes, but complete projection plus boundary
latency increases8.5098%, with0of6favorable pairs. The implementation remains
private and unselected. Normal R223, ordinary AR and MTP remain unchanged.

|Complete fixed-operand operator|Mean ms/call|
|---|---:|
|Native decoded-A LDS|4.749427589|
|Register-owned A|5.153593494|

These are GPU component measurements, not model PP/TG. Removing logical LDS
memory traffic does not remove issue cost: the replacement still emits DS
register-exchange instructions. No measured counter assigns causality among
exchange issue, global coalescing, register residency or compiler scheduling.

## All complete-operator timing pairs

Every event includes three distinct44.56MBoriginal-Q8 weight banks and separate
output destinations, in the same captured-graph route. Full outputs of all48
timed calls are checked against retained complete references before reuse.
Checks/transfer/archiving are outside both timing arms; no sample is excluded.

|Round|First arm|Warmup|Native3calls ms|Candidate3calls ms|
|---:|---|---|---:|---:|
|0|native|yes|14.0588684|15.4878740|
|1|candidate|yes|14.2266626|15.2074003|
|2|native|no|14.1982241|15.5251522|
|3|candidate|no|14.3298607|15.2240791|
|4|native|no|13.9509096|15.6303101|
|5|candidate|no|14.3291006|15.1206017|
|6|native|no|14.1465054|16.0037804|
|7|candidate|no|14.5350962|15.2607594|

Two declared warmup pairs remain separate; measured per-call latency uses
18calls per arm across the other six pairs. Whole fixture time9.051sincludes
allocation, initialization, transfer, output checks and archiving. It is not
GPU operator latency. Different historical component runs are not pooled to
claim an absolute-speed regression of the selected model.

## Reached target and priced delivery hypothesis

The [selected-stage ledger](SELECTED-STAGE-LEDGER.md) attributes154.209ms to
the largest normal2K dense projection. Original weights are Q8_0, input F16,
accumulation F32, M16384/K2560/N2048. This is the same native SSM projection
and four-tap convolution, not another wider-token or smaller-K-stage trial.

Retain BM256/BN128/BK2/WM8/WN1,256threads and original global weight/input
payload. Each thread owns one exact decoded feature row's64values. Within
each wave, all lanes exchange the original16-row fragments needed by WMMA.
The matrix loop keeps every original K16 product in order. Global next-stage
raw-weight/input lookahead and native B LDS staging remain. Only decoded A
delivery changes; no original file, precision or persistent mirror changes.

|Source work per complete2048-row operator|Native|Register-owned A|
|---|---:|---:|
|Logical global weight payload bytes|713031680|713031680|
|Logical global input payload bytes|671088640|671088640|
|Q8 K32blocks decoded|20971520|20971520|
|Compute A LDS store bytes|1342177280|0|
|Compute A LDS read bytes|2684354560|0|
|Compute B LDS store bytes|671088640|671088640|
|Compute B LDS read bytes|10737418240|10737418240|
|LDS allocation bytes|49152|36864|
|VGPR|220|234|
|SGPR|19|20|
|Private scratch bytes; spills|0;0|0;0|
|Static WMMA instructions|64|64|
|Static CTA barriers|2|2|
|Static register-exchange `ds_bpermute` instructions|0|64|

These are priced source payloads and static compiler facts, not DRAM traffic,
executed instruction totals, achieved occupancy or a speed prediction. Lane
exchange may cost more issue slots than vector LDS reads. Decoded A remains
live across the next raw prefetch; the extra registers may hurt residency.
The original eight-wave output transpose/convolution and boundary kernel stay
unchanged. No extra output cohort or CTA barrier is introduced.

## Actual ownership and compiled binding

Thread`tid`loads feature`block_row+tid`, K32blocks0and1. Wave`w`, lane`l`
obtains fragment`i`from lane`(l%16)+16*i`of that same wave. Every lane executes
all exchanges before WMMA. This produces the native feature
`block_row+w*32+i*16+(l%16)`without an inactive-lane read or a new rounding.
The CPU proof covers all512fetch tasks, all fragment words and ordered160K16
products. Required output/history/tail ownership is native and still requires
complete GPU array qualification.

All23normal device functions and11normal host entries remain byte-identical.
The actual fixture binds all24provider functions, including the private
`DenseF16SsmRegisterAKernel`. Its C entry is`lie_qualify_ssm_register_a`, called
only by the dedicated qualifier. The real model's shared native SSM caller is
unchanged. The actual four-node graph verifies two distinct256-thread
projections plus their original boundaries; three continuations change inputs
before replay. No normal model launch is claimed.

The private C17 alignment/shape/refusal envelope is now shared by the row-
serial, token-reuse and register-A qualifiers. Existing row-serial/token
contracts remain tested; no public model ABI, allocation or lease changes.
Five focused CTests and three ASan/UBSan/LeakSanitizer CTests pass with GPU
visibility masked. The independent reviewer retains every old schema and adds
discriminating register-A launch/array/FP64 controls. This is CPU qualification,
not inference. The descriptor accepts1024..8192rows; executed GPU qualification covers only
the rows listed below. Local controlled work peaks91.375C, below98C.

The numerical source derives from the existing MIT Gufo port at independent
pin`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. Original notices and SPDX remain;
no additional donor implementation is imported.

## Executed numerical qualification and closure

R248 passes11cases,22full projection/convolution array pairs,44independent FP64
witnesses,22one-bit corruption controls,19invalid bindings and three changed-
input graph continuations. Required finite writes, poisoned unwritten regions,
guards, raw/history/Z/tails and unchanged inputs pass. The GPU row envelope is
1024/1025/1055/1056/2047/2048/2049only; it does not qualify every descriptor
row count through8192.

All21hashes verify:20local metadata/executable artifacts and the full
1,462,789,143-byte gzip retained remotely. Independent GPU-masked CPU replay
checks all2,400,316,160compared bytes per arm and exactly matches the frozen
reviewer. The raw arrays are not claimed collected locally. Workload/review/
launcher/external verifier exit0. GPU-window CPU/GPU peaks81.875/48Cstay below
100C; the CPU replay has a separate bounded thermal/CPU guard.

Plan`36f02fee71ef2de07b748df65583865e4805eb5c24759999419ba957c2d4b9c1`;
strong`951785cb2e3e705a18be0438cf123efe742607929af1641e1e2d1a06e4ea42c6`;
release`5ae4f045463743dfe5056d238a41c30f0256c0bf81b52f6ff151c32f366e90fe`.
Two external scans verify owned PID/start/groups absent, KFD empty, original
model metadata/boot unchanged and exact registry receipts matching. Ports and
BPF are outside scope. Standing original-five-FD/GLM-off waivers apply with no
held/released-lock claim. No inference/modelhash/modelchange, remote build/
install/tuning, foreign cleanup or future grant occurs. No owned GPU job remains.

Normal admission is resolved negatively for this implementation. The next
priority is existing P02 routed-fragment work, using its real reached shapes
and priced decode/delivery costs; no repeated SSM geometry/register trial is
presented as a new hypothesis. Broader P01/P02/P05/R02/P07, all16families and
2300PP/37AR remain open. MTP optimization stays paused.

[Portable CPU/static evidence](../../../../../development/validation/qwen-ssm-register-a-cpu-2026-10-23.json).
[Full GPU result, all samples and exact scope](../../../../../development/validation/qwen-ssm-register-a-2026-10-23.json).
