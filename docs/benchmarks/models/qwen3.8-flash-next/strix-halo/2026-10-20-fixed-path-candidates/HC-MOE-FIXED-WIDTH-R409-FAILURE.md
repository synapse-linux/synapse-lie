<!-- SPDX-License-Identifier: MIT -->
# HC fixed width R409: numerical failure retained

The private fixed-width candidate fails the first complete-array comparison.
The fixture reports case0, rows16, slot1 (normalization scales), element35,
byte140: control byte160, candidate byte161. The 34 invalid bindings are
correctly refused before this case. The fixture and launcher exit1 without a
timeout. No timing rounds, graph qualification or independent numerical review
are reached. No performance, loaded-image qualification or quality claim follows.

All20 saved artifact hashes verify (19 local; the partial array archive stays
remote). Two independent external scans confirm owned PID/group retirement,
empty KFD, matching registry/boot and unchanged model metadata. Strong/release
retain passed=false because the workload failed; that failure is not rewritten
as a passing qualification. The external retirement check itself passes.

The R408 ISA audit already showed that constant hidden2560 also folds the
normalization reciprocal. The first observed mismatch is consistent with that
risk, but does not by itself prove causality. A separate candidate will retain
the original runtime normalization divisor while specializing integer indexing.
It must pass the unchanged full-array gate; no tolerance will be relaxed to
accept this failed attempt. R406 remains the selected model build.

Plan `93b2427d3dfa3009cd9f2c9477ef96e4aee7db410f950b62b7b3b48ed1cf136e`.
Strong `0039d746a502149346fe1b34acf85766895e1b3b3ac9d00d32a9c240b5b73c93`.
Release `d1e43fedbf3a064c1e095c0d2a2ecbede850b4071630b71936a66c85d7681e45`.
No remaining owned GPU work, model inference, new precision reduction, remote
build/install/tuning, service change or future grant. Leases=[] with the owner
waiver; no waived-lock operation is claimed.

[Failure and independent retirement receipt](../../../../../development/validation/qwen-hc-moe-fixed-width-r409-failure-2026-10-26.json).
