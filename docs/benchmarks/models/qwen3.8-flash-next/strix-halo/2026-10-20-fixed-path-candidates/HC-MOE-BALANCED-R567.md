<!-- SPDX-License-Identifier: MIT -->

# Balanced HC expert-value preparation — R567

The complete operator improves1.704276007to1.675686857ms/call
(-1.677495%),all six measured pairs favorable.
Every measured candidate sample is faster than every parent sample. Both
balanced orders improve;all warm/slow samples remain. Retain the positive
component for shared-model integration,not an automatic default or model
tok/s claim.

| Order | Parent ms/call | Candidate ms/call | Latency change |
| --- | ---: | ---: | ---: |
| Parent first | 1.703409515 | 1.673397025 | -1.761907% |
| Candidate first | 1.705142498 | 1.677976688 | -1.593169% |

[All eight warm/measured pairs](HC-MOE-BALANCED-R567-PAIRS.csv). Each event covers
two complete in-place continuations after identical stream-ordered resets;
transfers,oracles,graph/HSA capture and CPUchecks are outside events. This is
the selected current issue-fence control,not the old register-even control.
Native machine body/fullmetadata matches selected R509;all12oldfunctions stay.

Only the first producer's value ownership changes:two native waves hold512
values and the other six256;the candidate holds320per wave using8main+2tail
values/thread. Original per-value ordered expert/shared FMAs and all subsequent
residual,norm,half,next-injection math and four barriers remain. Both kernels
use91VGPR,36SGPR,20992bytesLDS,no scratch/spills,112byte/16argument ABI.
Narrower tail requests cost more logical requests but identical bytes;this is
charged in the preparation record,not hidden as a memory-traffic reduction.
No physical transaction/occupancy/bandwidth ceiling or per-wave cause is proved.

All96complete F32/F16 array pairs,737856independent encoded FP64witnesses,
three changed-input graph replays and32timed full-output checks pass. Actual
two nodes/32arguments/22pointers,INJECT/NEXT alias and two complete loaded image
roles are verified. Zero/asymmetric/tail and used1/10/32cases,guards and rejecting
bit/image/argument controls remain. No original-model quality or injected real
device-fault qualification is claimed.

Fixture,maskedpreflight,frozenreview,driver,collection and independent saved-array
CPUreplay exit0;31artifact hashes verify. Raw archive1669204888B
stays remotely hash-bound;30original metadata/code artifacts are archived locally.
Sampled CPU/GPU peaks83.875/40.000C,CPUlimit100C. Strong
`d1040f2b054d16c5791a7cc02214520bb42ef1c9b691b936f6e1769591097aaa`;release`4e0774a9c619791df9ccf98f0f4ebd2f6df536189c1365ba2d26d64c7cb0a404` at2026-10-29T10:30:37.244815+00:00.
Two external owned PID/start/group scans and KFDempty,boot/modelstat/registry
links pass. Leases=[]under waiver;no waived-lock/port verification claim.
No own job/waiter/reservation/futuregrant remains.

Next link the qualified body through the existing shared C17 phase/shape/target
selector and numerical entry,with ordinary2048row prefill only and existing
MTP/decode/other-shape fallbacks. Bench and server must bind the same core and
numerical archive. Then measure canonical original-Q2 PP2048/chunk2048/TG128
corpuswalks with all compatible accepted features. Preserve all small benefits,
old negative experiments and normalR509/R520 until those gates pass;MTPpaused.
