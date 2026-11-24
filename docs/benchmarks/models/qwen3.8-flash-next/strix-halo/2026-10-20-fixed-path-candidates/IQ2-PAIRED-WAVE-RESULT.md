<!-- SPDX-License-Identifier: MIT -->
# IQ2 paired-wave component qualification — October 25

R342 BN64 and R343 BN128 complete separate frozen synthetic comparisons of
the [four-wave gate/up ownership candidate](IQ2-PAIRED-WAVE-PREPARATION.md).
Both are numerically exact on the full fixtures. BN64 has a small favorable
mean in both cohorts and is retained for a model comparison. BN128 is slower
in every measured pair and remains private/OFF. The selected R334/R335 normal
product is unchanged; no new model token/s, AR improvement or quality result
is claimed.

Follow-up: the [actual R345 model comparison](IQ2-PAIRED-WAVE-MODEL8K.md)
regresses in all24 same-private depth/block PP pairs. BN64 remains OFF;
the standalone positive below is retained without widening its envelope.

## Matched complete-operator observations

The same binary contains the actual retained native control and one private
candidate. M640/K2560, original IQ2_XXS storage, F16 activations/products,
separate F32 accumulators and the original F32 SwiGLU order are unchanged.
The operation includes both projections, SwiGLU, output stores, the C17
launch wrapper and eager stream synchronization. Times are wall ms per call,
not GPU-only event times or a model throughput estimate. Neither arm uses
profiling or a hot loaded-image observer in its timed region.

| Token tile | Synthetic cohort | Native ms | Paired-wave ms | Latency change | Favorable measured pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| BN64 | uniform | 5.540621 | 5.504599 | -0.6501% | 4/6 |
| BN64 | nonuniform | 4.689850 | 4.687538 | -0.0493% | 4/6 |
| BN128 | uniform | 3.868018 | 3.926025 | +1.4997% | 0/6 |
| BN128 | nonuniform | 3.180379 | 3.205473 | +0.7890% | 0/6 |

Each cohort has eight AB/BA pairs, with two predeclared conditioning rounds
and six measured pairs. Each timed arm averages 64 calls after two untimed
conditioning calls. All 32 warm/measured pairs remain in the
[sample CSV](IQ2-PAIRED-WAVE-SAMPLES.csv); no slow sample is discarded.
The native/candidate ranges overlap in the small BN64 case; its favorable
means are not a claim that every request improves or that the effect is
already reproducible in original-model execution. The two widths have
different descriptor distributions and must not be compared as matched arms.

Both uniform fixtures contain 20480 routed slots and both nonuniform
fixtures 15476, respecting the existing width-selection envelope. These
distributions are synthetic numerical/performance cases, not a histogram
of actual model routes. Cold original GGUF I/O, context depth, row-readiness
waits and serving cache behavior are not measured by these component timers.

## Numerical, image and retirement evidence

Per width: 30 complete native/candidate array pairs, 14 independently stored
pairs plus 16 exact full-array references, 832828400 logical compared bytes
per arm, 960 encoded-IQ2 FP64 witnesses, three changed-input graph replays
plus the base case, and 110 invalid GPU request refusals pass. Every active
output and inactive/guard region is checked, including tails, 8-byte output
alignment, zero input and changed input under graph replay. Exact symbols
and workgroups identify native256 versus candidate128 threads. The independent
array/FP64 helpers are unchanged from the original oracle.

Each actual qualifier preserves all 43 selected control bodies plus its one
private body and the complete three-image numerical fatbin. Post-main HSA
capture binds the actual loaded parent/candidate images and reached function
bodies. Static expected-image validation and eight rejection controls per
width prevent the stale-container failure found in the earlier epilogue
experiment. Equal instructions alone are not substituted for whole-image
identity.

Both fixture commands, frozen reviews and drivers exit 0. Per window, all
28 artifacts are hash verified, with raw full arrays retained remotely and
27 metadata artifacts collected locally. A separate GPU-masked CPU replay
checks every saved array/hash and exactly reproduces the frozen review.
Independent external checks confirm two empty owned PID/start/group scans,
KFD empty, unchanged boot/model metadata and the exact release registry tail.
No HTTP/port qualification is claimed by this portless component scope.

There is no model inference, model payload hash/copy/mutation, remote build,
installation, tuning, global cache flush, foreign cleanup or MTP work. The
standing original-FD waiver is explicit: `leases=[]`,
`lease_policy=owner-waived-five-fds`; no waived lock ownership or future grant.
These receipts qualify only their bounded windows, not current machine
availability or a future admission.

| Scope | Frozen plan SHA256 | Strong closure SHA256 | Release SHA256 |
| --- | --- | --- | --- |
| R342 BN64 | `8b8ad3db12a275a89be2f81403f9e46151c0529bf613c65f86cae0882837ac86` | `ec730c9e2418c673beb537cd5aaf65bd7fd00f7f7ec5d4a6241cd06c6f833b86` | `d923567d7c4fa9d4ab09857b975ea18c237b3efe280a24df4dda9a5b636d50a9` |
| R343 BN128 | `4b5ab11d31812b6f3e91025ae40869247fd8a5d1f3877d5b7d576916de68f37a` | `751327754da614eb0c73c49089a1a403c859569dc35eee5b70c5c82088e642d6` | `ea966ec240b44ea116d03d29d340fd60fe30c0b9b4a5fc88eecbee3d64a54e46` |

## Admission decision and next gate

Keep the exact BN64 body as a prefill model candidate. Its smaller observed
gain is not rejected merely for being small. Implement a private shared C17
model selector, preserve the accepted native BN128 and original row-storage
paths, then verify reached launches/modules and one matched original-model
PP2048/TG128 corpus-walk screen through 8K, with AR reported separately.
The component result alone does not authorize a normal automatic default.

Keep BN128 private/OFF for this instance. More per-wave registers and static
instructions are recorded, but do not identify a causal slowdown without
dynamic evidence. The negative result does not veto paired ownership at
other shapes, schedules or future measured envelopes.

Broader P01/P02/P05, the R335 ordinary-AR guard and current-product active
RAM-cache qualification remain open. The preparation's logical LDS savings
are not physical counters, an occupancy result, a bandwidth ceiling or a
promise of model gains. [Full machine-readable record](../../../../../development/validation/qwen-iq2-paired-wave-qualification-2026-10-25.json).
