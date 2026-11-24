<!-- SPDX-License-Identifier: MIT -->
# Selective original-Q8 CU model qualification: R817

## Actual failure and retirement

R817 admits at19:23:11UTC and stops before any warmup/ABBA. The control
diagnostic exits0. The candidate's original core client completes its8K/TG4
request with the same four output IDs, but the captured executable exits1:
the required CU image is not loaded. The model workload and frozen reviewer
are not edited or rerun. Fifty collected artifact hashes verify; independent
external two-scan retirement succeeds. Strong:
`6f68241039d79ba1b22f5f7d3a6e226633fdc4c9a67ffd8e80cd1cd901bd9a54`;
release `b4bc99d6d757c3eeb84101c816e8d6d0f8e11d954b6b23681286cc213b2a6f53`
at2026-11-06T19:23:50.250885UTC. No owned workload or future grant remains.

Actual traces show **zero generic-CU launches** in both arms. The candidate
catalog admits policy13 for all three roles, yet all three observe only the
native route. Source inspection identifies the lost boundary: indexer K/Q
omit Dense's existing ordinary-AR argument; shared-down loses it through
Moe/MoePrepare/MoeShared. Defaults remain false. The static composition/link
tests did not exercise those actual caller expressions. Both the frozen trace
and catalog checkers independently reject this saved candidate after collection.

This is an integration failure, not a slower measured CU kernel. No new model
PP/TG is claimed. R757 remains selected. [R818](Q8-ORDINARY-CALLER-PROPAGATION-R818.md)
repairs the private semantic propagation, with a new rejecting source-derived
CPU control; complete host build and fresh GPU model gates remain pending.

## Frozen comparison, not a speed result

R816's private matched control/candidate pair now has a frozen original-model
method. The normal selected artifact remains R757. This comparison changes only
generic Q8 ordinary-AR dispatch in the four R806 qualified cells: indexer-key
128x2560 in eager and graph execution, indexer-query512x2560 in graphs, and
shared-down2560x640 in graphs. The slower2560x6144 cell stays native. No format,
precision, arithmetic, model file, MTP, prefill or cache-policy change is made.

Plan SHA256:
`21c6bfd681c6ce08297264c6ba2315f184ad6070cfba52d538d00c963ada4527`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r817-q8-selective-model256k/`.

The two diagnostics use8K/TG4 to exercise eager, capture and replay. Their
checker requires four complete GPU decode forwards, distinguishes native and
CU geometry per step, and refuses CU in prefill or the unqualified large
shapes. All three admitted host roles, unchanged other catalog entries and
the complete loaded native/CU images are required independently. Host dispatch
is not itself graph execution evidence. Counts and signed phase timing ledgers
must close after pairing the renamed kernels; diagnostics are not speed samples.

Throughput retains the original shared-core corpus-walk: PP2048, chunk2048,
TG128, C1 ordinary AR, all128frontiers from2K through256K. Two full process
warmups precede control/candidate/candidate/control. Identical physical IDs,
context262273, Yarn2, temporary snapshot policy, RAM-cache-off and live-cache-off
remain unchanged. Every full output stream is checked against the saved
capacity-matched reference and the actual control. All samples remain present.

The original model keeper's24lifecycle helpers/main are unchanged. Actual local
CPU method checks pass with242rejecting controls, the complete executable stage
archive roundtrip, wrong final-frontier/trace/image/catalog refusal and real
child exit7 preservation. The separate admission checker verifies all7644R816
artifact hashes and rejects changed predecessor, boot, KFD, model metadata,
resources, temperature, SDK and source-storage evidence. These checks establish
the method, not model launch, numerical task quality or model performance.

Read-only fresh `.157` gates pass against R816; runtime repeats them. CPU100C,
trace900s, walk1500s, review300s, whole12000s. Original FD/port checks stay
owner-waived. Owned strong closure, release and independent external retirement
remain mandatory. No admission or throughput claim is made by freezing.
