<!-- SPDX-License-Identifier: MIT -->
# Four-query shared indexer model comparison — R421 frozen plan

Selected R406 remains the normal reference. This experiment compares its
automatic two-query path with the R420 shared four-query candidate. Both
arms use native HC, the same original Qwen Q2 file, the same early/native-late
IQ2 policy and the same phase/context selector. No diagnostic indexer or HC
override is allowed. The separate R419 component qualification passes exact
score/mask arrays and supports this comparison; its speedups are not model
PP/TG results.

Plan SHA256: `0ab6eaf5e05b66ccf6904d3d39b7aea3e6bce8a7cc96575bb3d3659694f1bc30`. Source checkpoint: `f0e8ea7c90f5babdacfc2626157b1eabc1489ce6`.

The fixed method is C1 AR, no MTP, physical PP2048/chunk2048/TG128, every
2048-token frontier through262144, capacity262273 and YaRN2. Persistent RAM,
live-session and SSD prefix reuse are off. The existing temporary checkpoint
capture/restore protocol remains unchanged: transfer cost is outside suffix
PP/TG and retained in total time and separate counters. Two fresh full-walk
process warmups precede four measured ABBA walks. Six separate TG1 profiles
pair the arms at8K,16K and256K. This is774 frontiers, including512 measured
frontiers and768 complete128-token output vectors. Every raw prefix and
complete output vector must match the retained and fresh selected control.

The loaded scoring image is matched to the actual selected binary in each
arm. At eligible chunks, the control launches two-query grids and the
candidate launches four-query grids; both retain the native mark kernel.
Below8K, native score/mark remains. All unrelated kernel counts and launch
geometries must agree. Complete signed score+mark/other-kernel/overlap/gap/
span ledgers are required; profiled durations do not replace throughput.

CPU method checks pass233 rejecting record/scope/archive
controls and37 rejecting trace controls. Six hash-bound historical
selected-two-query model profiles validate the baseline oracle at all three
depths, including exact repeat geometry. CPU-only four-query fixtures test
the new oracle; they do not prove an actual four-query model launch.
Both actual GPU-masked executable preflights and the14-file stage roundtrip
pass. Protected owner and stage functions retain the qualified implementation.

The completed R419 predecessor, exact registry receipts, boot, original
model metadata/extents, empty KFD, installed profiler/libraries, memory,
storage inventory and CPU sensors are checked before freeze and repeated
before stage. Limits are13000s whole,1500s per full walk,300s per8K/16K
profile and900s per256K profile, CPU100 C. First failure stops the sequence;
owned groups, frozen independent review, hashes, strong closure, release
and independent external scans remain required. Original FD/peer waivers
apply: leases=[], owner-waived-five-fds; no waived-lock ownership claim.

Publish every128-depth cell, both paired signs, slow samples and warmups.
No minimum-gain veto, fitted context cutoff or automatic default promotion.
No new precision reduction, remote build/install/tuning, model hash/copy/
mutation, deployment, MTP resumption or future grant. Model launch, full
output qualification and matched PP/TG remain pending at plan publication.

[Prepared shared source and linkage](INDEXER-QUERY-REUSE4-MODEL-PREPARATION.md).
[Plan validation](../../../../../development/validation/qwen-indexer-query-reuse4-model256k-plan-2026-10-26.json).
