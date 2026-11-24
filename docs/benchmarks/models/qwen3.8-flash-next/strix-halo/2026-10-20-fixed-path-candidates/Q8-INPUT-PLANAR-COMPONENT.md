<!-- SPDX-License-Identifier: MIT -->
# Current two-wave Q8 input planar result — R366

The private layout passes GPU numerics and complete-operator screening.
**The combined model selector is not admitted.** Normal R361 remains selected;
no model mirrors/caller, new prefill/MTP path or precision change is enabled.

|Reached shape|Native ms/call|Planar ms/call|Latency delta|Favorable measured pairs|
|---|---:|---:|---:|---:|
|M16384/K2560|0.191998068|0.191700613|-0.154926%|7/12|
|M13312/K2560|0.156584849|0.158696644|+1.348659%|0/12|

Both current64-thread kernels are measured at96 calls/arm, rotating three
distinct encoded matrices for each actual shape. Two declared warmup and12
measured pairs per shape remain. [All28warm/measured pairs](Q8-INPUT-PLANAR-COMPONENT.csv).
M16384's small positive signal is retained without a minimum percentage veto;
its order strata are-0.343992% native-first and+0.034501% planar-first. It is
not an order-independent improvement. M13312 loses all12 pairs, with both
orders slower(+1.371830/+1.325486%). Do not enable the combined48-tensor route
or reinterpret these measurements as model TG. No post-hoc winning-round filter.

All17 [packing observations](Q8-INPUT-PLANAR-PACKING.csv) remain separate:
M16384 mean0.512846ms(range0.500508..0.524347),M13312 mean0.431345ms
(0.418990..0.437749). This is one-off tensor preparation, not per-token work.
All48 model mirrors would add2,038,824,960bytes; an M16384-only mirror would
still add1,604,321,280bytes and has no qualified model benefit. The weighted
36/12-call component estimate retains the M13312 regression; it is not a
new original-model benchmark. Alignment and lower source-level reconstruction
did not establish a useful combined delivery, and extra static packets are
not a causal timing explanation.

## Numerical, launch and closure evidence

Five actual pack cases include every65536scale bit pattern, tail/guards and
unchanged original storage. The independently replayed archive checks
23,003,905packed blocks,103complete bit-identical output pairs(6,763,392bytes
per arm),76encoded FP64 witnesses and19 one-bit output rejection controls.
Maximum F32-versus-FP64 absolute difference0.474267 is retained within the
unchanged magnitude-scaled oracle tolerance; native/candidate bits are exact.
Three replays independently verify changed activations and immutable weights/
mirrors;168actual timed full destinations match retained references.

Diagnostic and actual timing graphs bind14nodes,49explicit pointers and nine
edges, including every source/mirror/input/output bank. Both actual whole HSA
images agree with the linked audited vector and original selected pack image.
The current64-thread control is retained; this does not compare against the
older scalar path. All96 native vector device bodies/ABI/resources remain exact.

Fixture, frozen review and launcher exit0. All26artifact hashes verify,
including1,421,487,454bytes of compressed raw arrays retained on.157;25metadata/
image artifacts are collected locally. The unchanged reviewer is independently
replayed on the complete saved archive with hashes before/after and exact
agreement. No duplicate local raw archive is claimed. Two external scans find
owned PID/start/groups absent,KFD empty,boot/model metadata and registry exact.
No ports are assigned or assessed. Leases=[]/owner-waived-five-fds: no claim
to acquire/hold/release/reacquire waived locks. No remote build/install/tuning,
model payload access/mutation, foreign cleanup, deployment or future grant.

This closes one load-layout instance, not P01/P05 or2300PP/37AR. Keep the
M16384 candidate/signal for separately justified shape-specific work, without
promoting it from noisy order-dependent component means. Return the next
intake to the current dominant prefill costs; no automatic model rerun or MTP
optimization resumption follows this negative combined result.

Plan `1a36e5c4d332478f3cc3421d1dfb788644ce1ebe99e55af40fc367ec0f330445`.
Strong `c03e61c340a48a0e49cfe32b4e186c6acba006bd012c742830719a2e68a6367f`.
Release `0f7e1023d01d7c60db54f1ade06a9bf1f71ec5de42110baec5ef69c0298a2ff1`.
