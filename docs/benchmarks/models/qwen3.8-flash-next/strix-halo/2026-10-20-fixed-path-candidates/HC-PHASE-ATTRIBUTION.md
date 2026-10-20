<!-- SPDX-License-Identifier: MIT -->
# HC timing: GPU gain and row-readiness variation

R102 uses the delivered R101 numerical modules, with link-only C17 probes.
An exact reconstruction reproduces R101 ELF SHA256
`325a89597b66a4f2f29ef8cf9933441188b54aa0e2fae6b11e6b35c0daa42ece`;
adding the probes preserves the entire HIP fatbin SHA256
`009e4ad276e42f45e60a1bcc9ada56ed663f99156cde204ae9c4f78c5aa91999`.
The probes forward the original calls, retain failures and do not alter the
benchmark, row-reader policy, model, arithmetic or cache settings. Their normal
and ASan/UBSan forwarding fixtures pass. Probe timing is diagnostic evidence,
not production throughput.

Six fresh-process original-Q2 walks use the same physical IDs, C1 AR,
PP2048/chunk2048/TG128, capacity262273/YaRN2, serving cache0 and forced temporary
checkpoints. Two host-probed walks precede four separate kernel/HIP traces in
control/candidate/candidate/control order. Only HC0/1 changes; GDN stays4.
All24 jobs return the saved128 output IDs; independent review and74 collected
artifact hashes pass. No task-quality gate is implied.

## Reproduced unprofiled diagnostic delay

| Context | Control executor ms | HC executor ms | Control readiness wait ms | HC readiness wait ms | Control after-copy ms | HC after-copy ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|2048|1257.647|1248.788|20.411|29.487|1206.452|1195.459|
|4096|1335.901|1324.957|30.381|27.918|1286.091|1277.688|
|6144|1354.296|1371.064|27.544|52.528|1307.765|1298.681|
|8192|1373.632|1364.394|27.965|28.447|1326.210|1316.466|

The6K candidate is16.768284ms slower overall. Its measured partition closes:

```
executor_delta_ms = before_copy_delta + readiness_delta + memcpy_delta
                  + after_copy_delta
                 = 0.569915 + 24.983258 + 0.299313 - 9.084202
                 = 16.768284
```

The delay occurs while waiting for BF16 PLE rows, before the HC device chain
runs. The post-copy interval improves. This explains this reproduced event;
it does not retroactively identify every R98-R100 event or establish that all
readiness variation is independent of prior process/device history. The actual
memcpy remains approximately1ms. No storage-bandwidth ceiling, clock-throttling
cause or new cache requirement is inferred.

## Paired device attribution

Each profiled phase has exactly36 GDN4 launches and zero GDN8 launches.
HC changes48 native combines into48 fused combines and50 separate injections
into2. Renamed kernels are paired as the complete combine/injection chain.
Means below use two samples per mode. Negative deltas mean less time.

| Context | HC-chain kernel delta ms | All-kernel sum delta ms | GPU busy-union delta after copy ms | Readiness delta ms | Complete executor delta ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
|2048|-14.649|-14.429|-13.995|-1.741|-15.645|
|4096|-14.649|-13.341|-12.992|+8.854|-3.882|
|6144|-14.727|-11.653|-11.631|-11.026|-23.441|
|8192|-14.718|-13.124|-12.697|+1.435|-11.630|

The HC chain saves approximately14.7ms at every frontier. Other kernel changes
and host gaps remain separately accounted; kernel-duration sums are never
added to overlapping HIP API durations. The analysis clips GPU intervals to
the actual monotonic executor/copy boundaries and uses their interval union.
Every phase satisfies the disjoint closure below with zero arithmetic residual:

```
executor = before_copy + readiness_wait + memcpy
         + GPU_busy_union_after_copy + remaining_after_copy
```

The complete per-kernel deltas sum exactly to the reported kernel delta.
This establishes a device improvement, rather than a6K device regression.
It is not an unprofiled tok/s claim or, alone, automatic-default acceptance.
A separate production-binary confirmation retains all samples and the unchanged
whole-owner timing contract.

## Remaining cost and next decision

The first control2K trace, used only as a current attribution example, assigns
376.975ms to routed Q2/IQ2,340.383ms to dense F16-compute projections,
214.338ms to HC projections/other,113.634ms to GDN, and92.355ms to the HC
combine/injection chain. Dense F16 computation includes Q8-stored operands;
it must not be labelled unquantized weight storage. Attention/indexer is
43.210ms. Remaining explicitly named operators total21.075ms, below2% of
kernel time, with their complete symbols retained in the raw attribution.

These numbers keep larger dense projections, HC ownership and GDN work on the
existing optimization queue. They do not justify a duplicate import of already
fused paths, changing precision, or repeating the rejected aligned-Q8 pair or
F16 prepared-weight trials as if new. Row readiness is a separate host/storage
work item. Ordinary AR decode and paused MTP prefill attribution remain open.

The [portable record](../../../../../development/validation/q2-hc-phase-attribution-2026-10-20.json)
binds the plan, probes, executable, partition, kernel deltas and receipts.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r102-hc-phase-attribution/`.
PlanSHA256 `baffd76ac13d610ad90947bd324cc6caa552429106241e22d80abcd05d97f017`.
Strong closure `b895c171b752b6f68531abfda5a434f66d080bb59fc07bac6fe80c55484e295a`;
release `fcb655a4215c5216a75998b83bdcecf6c9b973d49e871ae5df386d3445ee3529`.
Two external scans verify owned PID/groups absent, KFD empty, unchanged model
metadata and matching release registry tail. Standing owner FD/GLM-off waivers
apply; no held-five-FD claim, remote build, tuning or future grant.
