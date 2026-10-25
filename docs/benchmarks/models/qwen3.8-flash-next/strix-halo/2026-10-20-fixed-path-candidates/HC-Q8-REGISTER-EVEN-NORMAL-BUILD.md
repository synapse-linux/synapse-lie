<!-- SPDX-License-Identifier: MIT -->
# Normal shared HC Q8 register delivery preparation — R361

R352complete numerics, R355balanced short comparison and R357full2K..256K
same-private comparison support retaining this small prefill improvement.
The normal source now defaults ON only in optimized gfx1151 builds, with one
shared bench/server executor and C17 exact override/context eligibility.
No user-facing option or new numerical algorithm. Ordinary2048-row prefill,
zero vision prefix and2K..256Kphysical frontier are required; existing shape,
borrowed-span, adjacent-consumer and sticky enqueue-failure guards stay.
MTP/decode/batch/steering/trace/unsupported target or context remain native.
Other CombinePrepared calls retain their existing default-false scope.

The same C17 kernel-plan interval/override helpers serve the current HC and
IQ2 policies. No duplicate overflow expression or fitted context cutoff.
Three focused CTests pass, including ASan/UBSan/LSan with leak detection;
all128physical context frontiers, capacity/overflow/tail boundaries,184bad
spans and one-use/sticky handoff checks are retained. Normal/diagnostic flags
produce identical source. Format-only source retains native behavior.

Only executor.cpp.o and hc.hip.o replace their R334archive members. Every
other model member, direct reader, IQ2 path and link input stays unchanged.
Bench/server/captured clients have identical numerical fatbins. All1239prior
device functions/ABI/resources and32whole images stay exact; one HC image
adds the exact R352producer. Complete new images are bound independently;
header/debug bytes need not equal the earlier private image. No GPU run,
normal-selection promotion or performance claim yet. Source/default build
is not an actual automatic launch. Historical1570and R334/R353binaries stay.

Next: two diagnostic2K/TG1traces verify48native-to-register producer calls and
all other prefill/decode geometry/counts, then two full-process warmups and
four canonical PP2048/TG128/C1AR2K..8K ABBA walks with no HCoverride. Retain
every sign/sample, collect/replay and externally verify owned retirement.
R357full256Kenvelope is retained; no identical long curve rerun or MTPresumption.
[Exact build/source identities and remaining gates](../../../../../development/validation/qwen-hc-q8-register-even-normal-build-2026-10-25.json).
