<!-- SPDX-License-Identifier: MIT -->
# SSM register-owned A delivery — R247 preparation

The private implementation and CPU/static qualification pass. GPU numerical
correctness and complete-operator timing remain pending. Normal R223 remains
selected; ordinary AR and MTP are unchanged.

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
unchanged. A graph gate must verify two distinct256-thread projections plus
their original boundaries; static binding is not a verified GPU launch.

The private C17 alignment/shape/refusal envelope is now shared by the row-
serial, token-reuse and register-A qualifiers. Existing row-serial/token
contracts remain tested; no public model ABI, allocation or lease changes.
Five focused CTests and three ASan/UBSan/LeakSanitizer CTests pass with GPU
visibility masked. The independent reviewer retains every old schema and adds
discriminating register-A launch/array/FP64 controls. This is CPU qualification,
not inference. The descriptor accepts1024..8192rows; no GPU envelope is yet
admitted. Local controlled work peaks91.375C, below98C.

The numerical source derives from the existing MIT Gufo port at independent
pin`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. Original notices and SPDX remain;
no additional donor implementation is imported.

## Remaining gate

Qualify full exact projection/convolution arrays, independent FP64 witnesses,
poison/required stores, guards, changed-input graph replay and invalid bindings
at1024/1025/1055/1056/2047/2048/2049rows before timing. The complete projection
plus boundary comparison uses three distinct44.56MBweight banks, two declared
warmups and six alternating measured pairs, all slow samples retained. A useful
qualified result then needs the actual shared model caller and historical
PP2048/TG128 corpus-walk qualification, separately from ordinaryAR. All16
families and2300PP/37AR remain open; MTP optimization stays paused.

[Portable CPU/static evidence](../../../../../development/validation/qwen-ssm-register-a-cpu-2026-10-23.json).
