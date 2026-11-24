<!-- SPDX-License-Identifier: MIT -->
# R662: original Q2 reuse-aware model comparison

Run `lie-q2-reuse4-model8k-20261031-r662`, plan SHA256 `caed0c58b3dc6db2704bd207af5eceaceb295a34d0a0ca0b280bc9d9fb471096`.
The exact R661 executable is used at the same path in both arms; only
`LIE_DIAG_Q2_REUSE4=0/1` differs. Normal R654 HC preparation and SSM selection
remain enabled. No numerical object, weight format or model data changes.

Two 8K diagnostic rocprof traces establish exact native/private Q2 dispatch:
48 selected calls in every 2048-token chunk, 192 per profile. Both complete
current native/private images must be observed in both arms. All other kernel
names/counts/geometries and ordinary decode dispatch must match after the
single declared Q2 name normalization. Both arms retain the normal 96 HC packs
and 600 MiB mirror preparation. Traced timings are diagnostic, not PP/TG.

Two complete process warmups precede four measured corpus walks in
control/candidate/candidate/control order. Physical frontiers are 2048,4096,
6144,8192, with PP2048/chunk2048 and TG128 at every frontier. Same physical
input, C1 ordinary AR, MTP off, capacity262273, Yarn2, RAM-cache0/live-cacheoff,
SSD0 and restoreauto. All four complete 128-ID output vectors and all physical
prefixes are checked; no task-quality result is inferred. Report all samples,
means and AB/BA order pairs without a gain floor or fitted context cutoff.

The original keeper retains ownership through collection/hash, independent
review, two owned process/group retirement scans, strong closure and release.
External verification and exact GPU-masked CPU replay follow. The window bound
is 2400s, CPU100C; predeclared profile commands180s, other commands300s,
review300s. Owner-waived leases=[]/ports=[]; no waived-lock action or future
grant. No remote build/install/tuning/model payload hash/conversion/cleanup.

Before freeze, the R660 closure, full CPU replay and all40 remote artifact
hashes were verified. Fresh boot/registry/KFD/model stat/storage/profiler/
resources passed, repeated by the live keeper. Local method checks cover203
refusals, full8case synthetic records/traces, actual archive roundtrip, masked
preflights and a real child exit7;24 ownership helpers remain unchanged.
Twenty-two fresh-state/external-binding refusals are CPU controls, not GPU
inference evidence. Two local setup failures remain in the evidence: an
obsolete donor-plan field and a missing fixed environment key in the offline
reader; both were corrected before freezing or GPU admission.

Selected normal R654 remains unchanged pending actual results. MTP optimization
stays paused. This screen does not qualify 16K–256K or complete the larger
2300PP/37ordinary-AR objectives.
