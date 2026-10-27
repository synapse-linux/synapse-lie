<!-- SPDX-License-Identifier: MIT -->
# Isolated native WMMA arithmetic discriminator — R475

The saved R473 gate discrepancy is reproduced by an isolated WMMA chain on
identical, fully checked operands. The Q8 reconstruction and scalar GPU F32-FMA
control agree with their literal reference. This changes the next action from
looking for a candidate indexing/dequantization defect to correcting the
unproved scalar-exactness requirement of the synthetic qualifier.

This is one small synthetic diagnostic, not full attention qualification,
original-model inference, a model-quality result or a throughput benchmark.
Normal R467 and paused MTP are unchanged. No numerical product body changed.

## Identity and execution

Plan`f743feb7722deadce915b0ccf954083b0e526986990cc3bae9bc1c609b3b10da`;
source checkpoint`ea2afc3c9`. Executable
`build/attention-arithmetic-r474/lie-attention-arithmetic-captured`, SHA
`670b3811237774331c1ffe67b09f541fba0204e8f1832dfad12480b254319ecf`.
Loaded full image equals the extracted image SHA
`820033c790113e6e070a8b1df4adfac4c7630a61ebbbe2fe4900521e494909c2`.
ISA inspection verifies actual`v_wmma_f32_16x16x16_f16`instructions in the
isolated chain; source/binary/image identity is retained separately from speed.

Admission2026-10-27T19:36:41.613821UTC,supervisor127533/start53096939.
One masked preflight and the single three-kernel fixture exit0. Fixture process
wall0.509635s includes runtime initialization/export, not a kernel-speed figure.
Foreground driver exit0/15.010186s; independent remote review0 and byte-identical
local replay pass. All24collected artifact hashes verify.

The initial local SSH socket restriction occurs before admission and is
preserved. The authorized SSH invocation performs a fresh successful lookup.
Initial offline replay1 expected a remotely staged executable absent from the
collection. A read-only mapping binds its exact local binary and preserves the
original remote argv; the corrected frozen-reader replay is byte-identical.
No qualified receipt/argv or remote workload is edited to obtain that replay.

## Discriminating evidence

Original-format generated payloads cover projection rows256..271,16tokens
repeating three input classes,K2560,weight/input bank0. The first original
R473 witness,row257/token0,is included. The original production Q8 decoder is
reused, with its MIT provenance and exact source pin. Every exported operand
is independently decoded from the saved Q8/F16 bytes.

| Comparison | Checked values | Result |
|---|---:|---|
| GPU reconstructed Q8 values versus literal original payloads | 40960 | All exact; zero sign differences0 |
| Explicit scalar GPU F32-FMA versus integer reference | 256 | All bits exact |
| Every K16 WMMA checkpoint versus integer reference | 40960 | 5768different bits; maximum absolute error9.313225746154785e-9 |
| Final isolated WMMA versus saved native complete-operator gate | 256 | All bits identical |

First checkpoint discrepancy is already atK=16,row256/token0:

```
integer numerator = 240
literal = 240 / 524288 = 0.000457763671875
WMMA = 0.0004577635554596782
literal bits = 972029952
WMMA bits = 972029948
```

At the original full-operator witness,row257/token0:

```
native full-operator bits = 1027599359
isolated WMMA final bits = 1027599359
scalar GPU literal bits = 1027599360
```

This isolates the discrepancy to the WMMA arithmetic path for this tile. It
does not derive the hardware's internal summation/guard-bit implementation or
prove a defect in the hardware. It does disprove the test's assertion that
the scalar exact-grid proof automatically implies bit-exact WMMA accumulation.
There is no reason to rewrite the original dequantizer or replace production
WMMA with the slower scalar control on this evidence.

## Retirement and remaining work

Strong`7beb5eae01cabc7f2874e9b4964488933013a57a07a7c881ccea7fe8a4d542e1`;
release`978f223bc2dab45259ec31431b5d7bf49de18ae81d75922a409862a5d5db0da2`
at19:36:43.069973UTC. Independent external verification passes two empty
owned PID/start/group/KFD scans,unchanged boot/model metadata and exact release
tail. Leases=[]/owner-waived-five-fds; no waived lock operation or future grant.

The next full specialization qualification must explicitly use exact-to-parent
for every native/private output, with the unchanged native image pinned, and
retain the independent literal/FP64 deviations as diagnostics. Preserve all
seven cases, tails, long positions, changed-input replay and complete guards.
Do not present that as original-F32 fidelity or as a newly accepted tolerance.
The old failed literal gate and every contrary result remain retained.

Only after that full actual qualification can complete-operator timings decide
whether this shape propagation deserves model integration. No kernel latency,
PP/TG improvement or quality acceptance is inferred from the present probe.
The larger measured ordinary-AR Q8/HC costs remain the subsequent priority.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r475-attention-arithmetic-gpu/`,
especially`verification.json`,`native-witness-analysis.json`,the complete
`arithmetic.bin`and byte-identical`independent-replay.json`.
