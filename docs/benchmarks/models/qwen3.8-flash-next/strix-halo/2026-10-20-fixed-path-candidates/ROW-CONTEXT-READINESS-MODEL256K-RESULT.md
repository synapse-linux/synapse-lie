<!-- SPDX-License-Identifier: MIT -->
# Actual context-retention readiness through 256K

Both original-model diagnostic walks, per-case/full review, foreground launcher/driver and exact read-only CPU replay exit zero. All48collected artifact hashes verify before/after replay. All256snapshots match the actual core query, native outputs, physical inputs and loaded numerical images.

C1 AR, canonical corpus-walk-core, PP2048/chunk2048/TG128, all physical2K..256Kfrontiers,ctx262273/YARN2,RAM0/liveOFF/SSD0/carried-prefix snapshots. Zero process warmups; two diagnostic walks are not an ABBA throughput or task-quality qualification. Normal R223 and the numerical module remain unchanged; MTP stays paused.

## Measured clock observations

| Range | Reader control ms | Reader candidate ms | Core PP control ms | Core PP candidate ms | Owner control us | Owner candidate us |
|:--|--:|--:|--:|--:|--:|--:|
|whole|751.752|1004.151|2236.388|2488.455|13.725|13.306|
|early_native|1287.059|1285.568|2565.915|2565.138|12.840|15.135|
|selected_range|884.015|826.308|2308.732|2251.291|13.767|13.448|
|later_native|594.300|1153.290|2147.969|2706.004|13.741|13.058|
|last_frontier|1397.112|1481.979|3008.683|3090.293|12.030|11.880|

Values are means per frontier in each predeclared range. The last-frontier row is the actual256Kpoint. These spans overlap and are not a disjoint CPU/GPU/physical-I/O partition.

The later-native reader-ready span increases558.990ms per point; core PP increases558.035ms. In10K..128K, reader-ready decreases57.707ms and core PP decreases57.441ms. At256K reader-ready increases84.868ms and PP increases81.610ms, with identical between-snapshot31756reads/10161920encoded bytes/2100hits. Owner resumption is12.030/11.880us at256K and never exceeds36.829us anywhere. No overlapping duration is subtracted or relabeled as isolated GPU work.

The observation therefore localizes this timing shift within read service, including queue/preparation, rather than seconds of stage-owner wakeup. Equal read/byte/hit counts do not prove identical missed rows, page residency or physical bytes. The direct cause of slower service (initial IO, codec CPU/workspace, reclaim or scheduling) and whether it is induced by retention versus process/file history remain unproved. Historical Btrfs callback evidence is not reused as a measured fraction of this new window.

## Selection decision

R275's qualified10K..128Kprefill benefit remains retained. R277 does not promote the private policy or add a fitted winning-context table. The policy was already native above128K; changing only that frontier cutoff does not qualify the inherited history. Existing R02.scope4 still needs a prospective normal resource/phase/context envelope and ordinary-AR/retained-reference checks. The full256Koptimization objective remains open. No unchanged full-curve rerun is justified by this diagnostic alone.

A capacity-bounded normal envelope may leave large-capacity histories entirely native, but its different allocation and resource regime must be qualified prospectively. This is a possible existing-R02 follow-up, not an implemented or admitted feature. Cold read/decompression work and the other proposal families remain open.

## Qualification and closure

The actual model verifies the previously CPU/static-only observer:128valid packets per case;strict uint64/clock/order checks;common fields equal ordinary samples; zero outstanding I/O/output loans;60limited/68native candidate plans;unchanged native numerical bytes and outputs. Every final snapshot omits48reads/15360encoded bytes/2000hits that occur in final AR; the complete2048row gap is retained. Between-snapshot read counts therefore remain explicitly cross-phase.

Plan SHA256 `415ec89f665f0562ec82736b0780fd89a834b9202624dbc93c0bbc59d8d6b7d7`.
Strong closure SHA256 `7df73e12a62e0ee94c7967d8ad04885003e75ebe87f4d59b50e5188e4ba572f4`.
Release SHA256 `cf17ef7470658586c2af3c0d2d9380e725db86e7a7235d75302003eac4ddef27` at `2026-10-23T21:00:48.836299+00:00`.
Two external scans find all owned PID/start identities and groups absent and KFD empty; boot/model metadata/exact registry receipts match. Standing original-five-FD waiver:leases=[],owner-waived-five-fds;no acquired/held/released/reacquired lock claim and no future grant. No remote build/install/tuning,model hash/mutation,service or foreign cleanup.

Read-only replay and analysis peak93.25/83.375C under98C,GPUmasked,nice10. CPUmethod fixtures and the R276sanitizer qualification remain separate from actual model data.

[All256observations](ROW-CONTEXT-READINESS-MODEL256K-POINTS.csv), [clock curves](ROW-CONTEXT-READINESS-MODEL256K.svg), [exact source/reviews/exits/receipts](../../../../../development/validation/qwen-context-readiness-model256k-2026-10-23.json).
[Frozen method](ROW-CONTEXT-READINESS-MODEL256K.md), [R275ABBA result](ROW-CONTEXT-RETENTION-MODEL256K.md).

![Clock curves](ROW-CONTEXT-READINESS-MODEL256K.svg)
