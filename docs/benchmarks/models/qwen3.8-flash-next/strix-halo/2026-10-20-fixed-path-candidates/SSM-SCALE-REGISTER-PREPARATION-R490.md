<!-- SPDX-License-Identifier: MIT -->
# Native-output SSM compact codes and register-scale preparation — R490

Private preparation only. No new GPU launch,numerical qualification,model PP/TG
or default change. Selected normal R482 and paused MTP remain unchanged.
The selected R482 full8K profile attributes618.590ms/144calls,12.040%of prefill,
to this original-Q8 SSM projection plus fused convolution. See
[the complete current attribution](CURRENT-PREFILL-R486.md).

## Evidence-led hypotheses and matched controls

R489 smaller output tiles were numerically correct but slower than native;
the isolated larger K stage helped the smaller tile. This implementation keeps
the native BM256/BN128/WM8/WN1 output reuse instead of doubling the source
operand payload. The actual compiler refuses the native fully decoded BK4panel
at98,304bytes. Compact original codes plus LDS scales and F16 inputs would still
need67,584bytes. Original scale headers in registers remove the final2,048bytes:
BK4codes32,768 plus inputs32,768 total65,536bytes. The postcompute convolution
transpose shares this arena after the unchanged barriers.

Keep three distinct hypotheses and the native external control:

1. Native decoded BK2 versus compact-code/LDS-scale BK2: representation delivery
   only. The older R360negative compact result keeps its original scope; this
   current full160-byte ABI control must not be treated as a new gain.
2. Compact-code/LDS-scale BK2 versus compact-code/register-scale BK2: scale
   residency only. Each native wave owns32feature rows; each lane holds its own
   original half-scale bits and broadcasts to its two native16-row fragments.
3. Identical compact-code/register-scale BK2 versus BK4: K-stage depth only.
   Native remains the external comparison for both private arms.

The original signed Q8 codes and16-bit half-scale headers are not converted
to a narrower representation. Two existing scale headers are packed into a
uint32 register and extracted with integer shifts/masks,then used by the exact
native CodesToHalves arithmetic. Original F16 inputs,F32 accumulators,all160
ordered K16 products,32-token convolution interiors,tails,history and native
boundary are preserved in source. Every wave lane participates in its shuffle.
Current scales survive next-stage lookahead; no cross-wave shuffle is used.

## Source work and actual compiler resources

All arms retain1,024CTAs at2048rows,713,031,680source-addressed original-weight
bytes and671,088,640input bytes. Those are logical source operands,not measured
DRAM transactions. Native and compact BK2 have40K stages/CTA and81,920source
CTA loop barriers across the full operator. BK4 has20stages/CTA and40,960barriers.
Compact consumption reconstructs each original code block in two lane halves,
versus one native producer: this extra decode work is explicit and may outweigh
the saved staging. No physical bandwidth ceiling or occupancy has been measured.

| Role | Static packets/CTA body | VGPR | SGPR | LDS bytes | Private bytes |
|---|---:|---:|---:|---:|---:|
| native | 3877 | 220 | 19 | 49152 | 0 |
| register_scale_BK2 | 3992 | 214 | 19 | 36864 | 0 |
| register_scale_BK4 | 4554 | 256 | 21 | 65536 | 0 |
| compact_scale_LDS_BK2 | 3975 | 215 | 18 | 36864 | 0 |

All roles have zero VGPR/SGPR spills,full160-byte arguments,256threads/wave32.
Both BK2bodies issue64static WMMA packets;BK4issues128but iterates half as often.
Static packet totals are not normalized dynamic work or measured speed. BK4uses
256VGPR and all65,536compiler-admitted LDS bytes;actual residency/execution and
performance remain unverified. All24native full functions and metadata match
both selected R482and its actual R483loaded-image expectation. Three private
functions are added in the same module,including the compact-LDS control.

## Failures retained and focused qualification

The first addressable prefetch arrays emitted80/144private bytes despite zero
compiler spill counters;actual scratch loads/stores were present. Explicit
scalar vector members removed that addressable-array traffic. The first scalar
BK4body still spilled two VGPRs to12private bytes. Lossless packing of the
existing scale headers removes that remaining scratch use. All failed source,
objects,ISA and actual audit exits remain in local evidence. One intermediate
analysis attempt refused an existing extraction directory;fresh directories
fixed artifact handling without relaxing any resource/invariant check.

Six focused CTests pass,normal plus ASan/UBSan/LSan with leak detection enabled
outside ptrace. The shared actual C++ entry is observed in24valid shapes and
456pre-enqueue refusals,including both sticky launch-error positions. The pure
C17map checks original feature/scale addresses,independent native consumer
coordinates,current/next-stage ownership,160K16terms and all65,536scale bit
patterns in lossless paired registers. It is not CPU numerical inference.
Local build is GPU-masked,nice10,max2jobs,CPU98C;highest observed build86.125C.
No .157stage,job,FD/lease,waiter or reservation is created.

## Remaining qualification before admission

- Reuse the complete GPU original-operand/FP64/full-array fixture with exact
 160-byte ABI,pointers,actual graph symbols/grids and whole loaded-module checks.
- Separate native/registerBK2,native/registerBK4,registerBK2/registerBK4 and
 compact-LDS-BK2/registerBK2 comparisons;retain every raw array and slow sample.
- Only numerically qualified full projection-plus-boundary operator timing can
 justify the shared model caller and canonical PP2048/chunk2048/TG128C1 test.
 No automatic route or new model/HTTP/concurrency/quality claim is admitted now.

[Source,resources,commands and failure record](../../../../../development/validation/qwen-ssm-scale-register-preparation-2026-10-27.json).
Provenance:`third_party/gufo/qwen-ssm-scale-register.json`.
Local evidence:`evidence/q2-ar-prefill-recovery-20261019/r490-ssm-scale-register-preparation/`.
2300PP/37AR remain open.
