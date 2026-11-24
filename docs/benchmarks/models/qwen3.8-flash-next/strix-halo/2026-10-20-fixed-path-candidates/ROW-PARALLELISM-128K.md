<!-- SPDX-License-Identifier: MIT -->
# Bounded C17 PLE read parallelism through 128K

R216 completes 512 original-Qwen-Q2 jobs: two warmup processes, four uninstrumented
ABBA walks and two separate TG1 observer walks. Frozen review, independent saved-data
CPU replay, 85 artifact hashes and external retirement pass. Numerical module and
all native output IDs are identical. Production remains the selected R201/R202.

## Measured performance

`synapse-lie-bench --suite corpus-walk-core`, `core-corpus-walk-v2`, C1 ordinary AR,
PP2048/chunk2048/TG128, physical 2K..128K in 2048 steps, ctx262273/YARN2,
RAM0/liveOFF/SSD0 and unchanged exact prefix snapshots. Same host executable;
only the private startup reader selection 32/64 differs. Two samples per arm/cell;
rates divide equal work by summed elapsed time. Every slow sample remains.

| Context |32-reader PP t/s |64-reader PP t/s |Change |32-reader AR t/s |64-reader AR t/s |Change |
|---|---:|---:|---:|---:|---:|---:|
|2K|982.114|931.315|-5.172%|27.5782|27.6654|+0.316%|
|4K|960.316|919.317|-4.269%|27.6593|27.7159|+0.205%|
|8K|762.483|909.451|+19.275%|27.2295|27.6770|+1.643%|
|16K|763.507|928.591|+21.622%|27.6756|27.6778|+0.008%|
|32K|947.715|951.002|+0.347%|27.4275|27.5370|+0.399%|
|64K|840.985|1006.215|+19.647%|27.2393|27.2297|-0.035%|
|96K|853.750|915.209|+7.199%|26.7765|26.7867|+0.038%|
|112K|614.422|823.330|+34.001%|26.6814|26.7547|+0.275%|
|128K|631.968|807.101|+27.712%|26.4249|26.5869|+0.613%|

PP means improve 61/64 cells; 24 cells have both adjacent pairs favorable and 10 have
nonoverlapping observed ranges. All three negative PP means are at 2/4/6K. AR
means improve 45/64 cells, with 19 negative means, seven both-pair losses and five ranges
entirely below the control. These are observed ranges, not confidence intervals.

The 2K control itself measures 1633.074 and 702.207 t/s; 64 readers measure 655.251
and 1609.353 t/s. The matching pairs reverse strongly. At 128K the candidate
samples are 1260.761 and 593.531 t/s. A mean gain does not eliminate the tail, and
different context points are different corpus chunks, not 64 repetitions.

This retains every positive result without enabling 64 readers globally or fitting
an 8K threshold from this corpus. The reader receives 32,768 rows at every point,
so context length alone does not explain the issue width. A service-aware
prefill policy and the small-demand/AR guard need qualification. Largest dense/HC
and long-context attention costs remain independent numerical priorities.

## Separate observation and cost

The TG1 observers return 653,478,720/653,480,000 row bytes with 0.34774/0.34754%
encoded-cache hits. Summed submit-to-ready time is 83.219/40.471 s and exposed
wait 81.833/39.083 s. These observers run under their own evolving file-page
histories; they cannot causally subtract time from another uninstrumented pass
or establish SSD bandwidth/decompression time. No global cache flush is used.

The exact reader-owned startup allocation increases from 5,703,936 to 5,966,848 bytes,
a difference of 262,912 bytes. OS stacks are excluded from this counter. Sampled processes use
36 versus 68 threads. Small 16-row AR gathers still issue at most 16 read jobs;
additional sleeping threads and scheduling/resource effects are retained in
the measured AR guard. Whole-process CPU and sampled memory are in the JSON.
Remote CPU peaks at 89.375 C, GPU at 87 C; local guarded checks remain below 98 C.

## Qualification and closure

Twelve private normal/sanitizer fixtures and 16 focused CTest cases pass, covering
bit-exact BF16 rows, duplicate IDs, small demand, EINTR, short reads, all-worker
cancellation and checked retirement. 23 driver/witness and 18 stage/plan malformed
controls pass. The initial fixture setup and observer-link failures remain saved.

Strong closure `eb89c066924c3d1a4b59c53a8618c3c9b830aa82dadc4ae2e91a5e2f55baa64e`;
release `64a25a31168e9c23c81ecbad237da90254889a64ec34936b2c37e138ffaf20fa`.
External two owned PID/start/group scans, KFD, ports, model metadata and exact
registry tail pass. Original-five-FD waiver applies without a held/released-lock
claim. No job or future grant remains in R216. Task quality, MTP, 256K and C2–C8
are separate qualifications. All 16 proposal families remain open.

[All 64 performance cells](ROW-PARALLELISM-128K.csv) ·
[All 128 observer cells](ROW-PARALLELISM-READINESS-128K.csv) ·
[Portable result and raw spreads](../../../../../development/validation/qwen-row-parallelism-2026-10-22.json)

![Full performance and readiness curves](ROW-PARALLELISM-128K.svg)
