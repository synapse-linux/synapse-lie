<!-- SPDX-License-Identifier: MIT -->
# R716: private C1 HC-up/mix subwave preparation

Later [R726 corrected full GPU qualification](HC-UP-SUBWAVE-COMPONENT-R726.md)
passes263 complete output pairs and exact saved replay, but operator latency
regresses11.410540% in both orders,0/12 faster pairs. The option remains OFF;
the earlier failures below stay failed. Do not retry that corrected variant
unchanged or treat this historical preparation as its latest status.

Subsequent actual GPU gate: [R721](HC-UP-SUBWAVE-COMPONENT-R721.md) fails its
first exact output comparison. Zero qualified cases/timings;the private path
stays excluded. The CPU/static preparation below is not GPU parity evidence.


A distinct private numerical instance is implemented and compiled for gfx1151.
Four focused normal/ASan/UBSan/LSan tests,source composition,actual host link,
compiled-entry interception and complete native-image import pass. GPU numerics,launches,complete operator
timing and original-model PP/TG remain untested. Normal R654 is unchanged;
the independent R715 full256K model comparison continues under its own plan.

## Measured priority and exact source

Closed R702's ordinary-AR trace reaches97 HcScalarUpMixKernel calls per actual
decode step:3.210715ms in OFF and3.204765ms in ON. This is about8.62% of OFF
kernel time,not a new throughput measurement or bandwidth ceiling. Original
F16 weight shape is10240x320,with F32 low320 and normalized4x2560 values.
The current HcMixPrepared caller is already fused;no new fusion is claimed.
It is distinct from R707's negative HC-down row-pair and the existing R2..R8
MTP input-row batching,which are not retried here.

Reference source is the exact first-party Gufo-derived scalar fusion retained
at tools/qualification/hc_pair/reference_up.inc,SHA256
`232c4e2e421296d1e6b9b724ceb4dac0136d7cd0f7ec28eab6c81e42111a01f0`;it matches the selected R714 source.
MIT attribution remains in the source and third_party/gufo-NOTICE. No DS4 or
sibling-workspace code is imported. Candidate generation is reversible and
keeps the injection suffix byte-identical.

## One scheduling hypothesis

Native:320 blocks x256 threads,one output per32-lane wave.
Candidate:160 blocks x256 threads,two outputs per32-lane wave.
Each16-lane group retains separate low/high original lane accumulators:

    low_lane = physical_lane % 16
    high_lane = low_lane + 16
    low  = original ordered FMA chain for low_lane
    high = original ordered FMA chain for high_lane
    sum = rounded_f32(low + high)
    sum = XOR8, XOR4, XOR2, XOR1 additions within this16-lane group

The first add is exactly the original lower lane's XOR16 add. The synthetic
C17 proof covers819200 coordinates,all2560 single output/injection owners,
all16 ordered32-leaf reduction trees and the partial final K group. Low/high
FMA chains retain their12/8 values. Original F16 weights,F32 accumulation,
four-stream sigmoid/mix order and the ten-block injection path stay unchanged.
No new weight mirror,quantization,F32-to-F16 narrowing or allocation is added.
This is an index/tree proof,not an executed GPU numerical oracle.

## Actual static gate and its limit

The initial standalone control recompilation differs from the selected
functions by24 bytes with identical full metadata. That initial source,
objects,images,logs and mismatch remain. It is not used as the comparator.
The corrected link imports the actual R654 hc_scalar_up_mix.hip.o unchanged;
both full embedded images match their expected bytes. The private candidate's
complete functions/metadata remain identical between the two builds. The
link-only proof executable was not executed. Separate normal/sanitized entry
executables now intercept16 actual-object launches per mode,checking all seven
pointer positions,the real function keys,320/160-block grids,256threads and
the same stream. Enqueue failures propagate. The C17 span owner refuses54
bad bindings per mode before launch,covering missing/short/misaligned/
overflowed/overlapping spans and disabled optional outputs. GPU launch/config/
last-error calls are intercepted;no kernel executes. This does not replace
GPU numerics or actual device-argument/graph verification.

| Complete normal function | Actual native | Private candidate |
|---|---:|---:|
| Static instruction packets | 509 | 568 |
| Used VGPR | 44 | 67 |
| LDS bytes | 128 | 128 |
| Private scratch / spills | 0 | 0 |
| Fixed launch blocks | 320 | 160 |
| Threads per block | 256 | 256 |

Higher per-thread register use and half as many physical waves can change
scheduling or memory delivery. Neither static counts nor fewer blocks prove
a speedup,occupancy benefit,less physical traffic or a hardware ceiling.

## Remaining gates

- Completed:actual compiled seven-pointer entry/refusal/enqueue-error recorder
  on CPU,including ASan/UBSan/LSan. Device-side launch/arguments remain unverified.
- Full native/candidate/gate/injection arrays,FP64 witnesses,guards,tails,
  changed-input graphs and complete loaded-image checks in a bounded GPU fixture.
- Matched complete-operator ABBA over distinct F16 weight banks,preserving all
  warmups and slow samples;no model-rate prediction from component times.
- Only after a supported operator result:shared C17 C1-AR caller,actual model
  dispatch and unchanged PP2048/TG128 corpus-walk. Prefill,MTP and other shapes
  keep their native route. No model selector or future GPU window is granted.

R715 is still active;no R716 remote stage,job,FD,waiter,reservation or GPU run
has occurred. This preparation does not close P01/P05 or2300PP/37ordinaryAR.
