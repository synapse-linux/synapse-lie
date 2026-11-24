<!-- SPDX-License-Identifier: MIT -->
# R691–R693: current SSM readiness and actual LDS-lookahead test

The distinct LDS-fragment lookahead is numerically correct but slower in all
six measured pairs and both orders. It remains private and OFF; normal R654
and all canonical model rates are unchanged. No model PP/TG follows from this
synthetic operator result.

| Complete original-Q8 projection plus convolution boundary | Parent | Lookahead |
|---|---:|---:|
| Mean GPU ms/call | 4.565132350 | 4.763389594 |
| Latency change | reference | +4.342859% |

AB/BA changes: +3.769985% / +4.919188%;0/6 faster pairs.
Three distinct weight banks,24 equal conditioning calls per arm,three complete
operators per event,two warmup pairs;all8 pairs and slow samples retained.

| Round | Status | First | Parent ms/call | Lookahead ms/call | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.385768567 | 4.506112100 | +2.743955% |
| 1 | warmup | candidate | 4.517177900 | 4.738385533 | +4.897032% |
| 2 | measured | parent | 4.568870233 | 4.747145333 | +3.901951% |
| 3 | measured | candidate | 4.552923533 | 4.774078067 | +4.857418% |
| 4 | measured | parent | 4.571523333 | 4.745399167 | +3.803455% |
| 5 | measured | candidate | 4.564176867 | 4.757985433 | +4.246298% |
| 6 | measured | parent | 4.596189167 | 4.761905367 | +3.605513% |
| 7 | measured | candidate | 4.537110967 | 4.793824200 | +5.658077% |

## Selected path and implemented mechanism

R691 preprocesses the exact normal R654 compile recipe and binds its complete
selected SSM ELF function to the retained original-model trace:36 calls and
145.7562255ms per2048-token chunk. Full-token mode is false in this selected
kernel;the lexical full_b0..3 value-consuming assembly is inactive. Removing
that block would not optimize the selected SSM body. The first source-audit
anchor incorrectly expected __global__ after macro preprocessing and failed;
the corrected actual function declaration and its unchanged ISA pass. Both
versions and actual exits are preserved.

R692 composes one private B-fragment consumer from the canonical MIT numerical
port. Each independent token-tile accumulator preloads the next LDS fragment,
then performs the same low/high K16 WMMA sequence. Global Q8 decoding and input
lookahead,grid4,LDS colouring,both cross-wave barriers,convolution/history and
tail publication remain. Shared C17 validation and the original160-byte ABI
are reused;all28 native functions and complete metadata remain exact.

Byte-checked static issue/use analysis finds other WMMA work between LDS issue
and first use for30/32 candidate B fragments,versus0/32 parent fragments.
The intended scheduling change is realized,unlike the old R574 fence ablation.
It costs211→251 usedVGPR;LDS remains49152bytes,64 staticWMMA andzero spills.
These resource counts and the measured loss do not establish an occupancy or
stall-cycle cause. No F32 narrowing,requantization,weight repack or algorithmic
arithmetic change occurs.

## Actual GPU scope and verification

Frozen fixture,independent review and original driver exit0. All22 full array
pairs,44 independentFP64 witness pairs,three changed-input graphs,48 timed
complete-array checks,guards/required stores and25 invalid bindings pass.
Ten array pairs qualify the private2048-row path;six other row-count cases
are native tail controls. Actual graph functions,152 arguments,edges and the
complete29-function loaded module pass. All32 artifact hashes and the exact
saved full-array CPU replay pass;31 metadata artifacts are local and the raw
array archive remains remote. Source/readers are pinned by the frozen plan.

Actual timing-bank pointer residues modulo256 are W/X/conv/history/QKV/out
=[0,32,64,64,64,64] in both arms. This retains the prior SSM fixture envelope;
it is not a measurement of actual SSM model origins and is not the R690 plain
output family. No broader allocation-invariant claim or unchanged model retry.
All source/entry/sanitizer3CTests,17qualifierCTests,five composition checks,
60method and20fresh-state controls pass. An initial CPU-only logical-event
count expected46080 instead of39936;the calculation was corrected without
changing events/assertions and its original source/exit remain. No GPU retry.

Two external scans find owned PID/start/groups absent,KFDempty,unchanged boot/
modelstat and exact registry/strong/release links. They precede CPU replay;
no later scan or waived-lock/port action is claimed. CPU/GPU sampled peaks
73.125/64.000C;CPU bound100C. Owner-waived
leases=[]/ports=[];no owned job,lease,waiter,reservation or future grant remains.
No remote build/install/tuning/model hash/conversion/cleanup or task-quality
claim. MTP optimization remains paused.

Keep this concrete LDS-lookahead candidate OFF. Audit the retained current SSM projection versus fused-convolution stage cost and operand reuse before another distinct SSM candidate; do not infer a hardware ceiling, retry unchanged, or alter AR/MTP.

Plan `817860a5dbcf6aa0bb23b304eb29810f5d53ebfbdf9940d8f7ce239765488660`.
Strong `269a3d121e3ca264762b6bd70b73cfa34c9649b26f198ac64622f98d6ecc2c32`.
Release `bd9e34018ad009611de0a239d077c56e7849a40733c554dd39cb4cad3ecab6c2` at `2026-10-31T22:12:59.117011+00:00`.

[Every warmup/measured pair](SSM-B-LOOKAHEAD-COMPONENT-R693-SAMPLES.csv).
[Prior current-family attribution](CURRENT-PHASE-COSTS-R678.md).
