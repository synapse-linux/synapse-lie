<!-- SPDX-License-Identifier: MIT -->
# Cooperative SSM input word ownership — R442 private preparation

The private candidate changes which lane fetches each original16-byte F16 B
word, then publishes it to the unchanged native LDS slot. It preserves
original Q8_0 A decoding, B lookahead, tile geometry, total payload, K16 WMMA
order, fused convolution/history/Z/tails and the boundary launch. No new
quantization, narrowing, mirror, extra pass, allocation or model selector.
Normal R420/R421 rates and paused MTP stay unchanged.

## Actual target and priced hypothesis

The selected-artifact retained trace reaches36 stacked SSM calls per2048-token
chunk:153.248406ms/11.654548% at8K and167.642416ms/9.925619% at256K. These
are saved diagnostic profile costs, not new throughput measurements. Shape is
M16384/K2560/N2048 with10240 convolution channels/four taps. The current native
BM256/BN128/BK2/WM8/WN1 operator uses eight wave32,256threads,1024CTAs and40
K64 stages. Real caller and C17 plan remain as recorded in the prior intake.

Native workitem `tid` fetches one K32 block, four adjacent16-byte words.
Each load instruction spans sixteen token rows per wave. The new mapping is:

```text
i = tid + piece * 256          // piece = 0..3
token = i / 8
k32 = (i % 8) / 4
word = i % 4
input_half_offset = (token_base + token) * 2560
                  + (K32_stage + k32) * 32 + word * 8
LDS_slot = native_swizzle(k32, token, word)
```

Eight adjacent lanes now read the128-byte K64 span of one token rather than
distributing one instruction over sixteen token rows. Every original word
still loads once per stage and writes to its original logical shared slot.
Per stage:1024 words/16384bytes; four word loads per thread. Complete repeated
source A/B global payload stays713031680/671088640bytes. There is no global
byte saving or LDS layout/payload/consumer change. Different writer lanes can
also change shared-memory bank behavior; this has not been measured.

The source address model covers32/64/128-byte address groups at every allowed
16-byte input-base alignment modulo128. All24 cases have fewer distinct
per-instruction groups. At aligned base the respective native/private group
counts per stage are1024/512,1024/256 and512/128. Those are grouping proxies,
not asserted hardware transaction sizes, measured cache/DRAM traffic, achieved
bandwidth or a speed prediction. Pointer/tail-mask/register overhead can offset
the possible operand-issue benefit.

R380 direct-B removed cooperative LDS and multiplied global input requests;
this keeps both payload and LDS. R156 changed input timing, R248 changed A
delivery, R246/R158 changed useful tile geometry and R441 changed source
fragment lifetime without reducing allocation. These remain distinct scoped
negatives; none is repeated or assigned new performance numbers.

## Actual source, CPU and ISA qualification

The C17 integer map is used by the real private HIP fetch and publication.
Independent dense-coordinate checks cover every shared slot exactly once,
5,918,720 valid vector words/47,349,760 half coordinates and143,360 zero-tail
words per mode across eight row counts1024/1025/1055/1056/2047/2048/2049/8192.
False tails preserve the address and publish the same zero word without a
dereference. These are CPU address/coverage checks, not GPU numerical evidence
or a new FP arithmetic oracle.

Eight normal/ASan/UBSan/LSan CTests pass. Both new and existing direct-B private
entry identities use the shared enqueue/boundary include. Each entry/mode
checks eight CPU row shapes, all15 raw arguments/queue,152 pre-enqueue basic
pointer/alignment/shape refusals and sticky projection/boundary errors. The
borrowed-pointer entry is not an allocation-extent proof. Original C17
projection policy tests remain unchanged.

All23 selected native GPU bodies/full metadata and11public host entries remain
exact. The prior R378 direct-B numerical function and metadata remain exact;
one distinct private function is added. Same compiled whole-entry128-bit global
load count144,64WMMA and two CTA-barrier instructions do not prove equal dynamic
traffic, but keep wider-load and arithmetic invariants visible.

| Static property | Selected native | Private |
|---|---:|---:|
| Instruction packets |3877|3993|
| VGPR / SGPR |220 / 19|226 / 24|
| LDS bytes |49152|49152|
| Private bytes / spills |0 / 0|0 / 0|
| WMMA instructions |64|64|
| CTA barrier instructions |2|2|
| Kernarg bytes |160|64|

The larger register/instruction count is an explicit cost, not hidden by the
address-group proxy. This is a real distinct addressing/ownership instance,
not the R441 source change that retained the native WMMA operand schedule.
Actual speed, numerical parity, occupancy and physical traffic are unmeasured.

All local work is GPU-masked,nice10/max two jobs, CPU peak82.875C under98C.
No .157 stage/admission/job/FD/lease/waiter/reservation or model payload
operation occurs. Last owned actual release remains R440. Standing waiver is
leases=[]/owner-waived-five-fds, no waived-lock operation or future grant.

## Remaining acceptance

Build the complete native/private operator qualifier with this exact object
and actual private entry. Require complete guarded raw/convolved outputs,
original encoded FP64 witnesses, zero/asymmetric operands, changed-input
graphs with actual pointers/dependencies, full loaded-module identity and
rejecting CPU readers. Then compare complete projection plus boundary at the
actual reached shape, equal per-arm conditioning, balanced orders and all warm/
slow samples. No normal model route follows from compilation alone.

Only a qualified positive reaches the shared C17/model caller and canonical
PP2048/chunk2048/TG128 corpus-walk/ordinary-AR guard before automatic selection.
Broader P01/P05/Q8, original-F32/task quality, serving/concurrency and2300PP/37AR
remain open; MTP optimization stays paused.

[Structured intake/source/CPU/ISA record](../../../../../development/validation/qwen-ssm-b-striped-preparation-2026-10-27.json).
[R441 static finding](SSM-K16-FRAGMENT-R441.md).
