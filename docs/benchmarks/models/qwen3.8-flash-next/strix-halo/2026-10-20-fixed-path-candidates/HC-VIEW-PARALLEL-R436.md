<!-- SPDX-License-Identifier: MIT -->
# Current HC view parallel publication — R436 measured inconclusive/negative

Keep the private variant outside normal selection. It passes all numerical,
argument, graph and loaded-image gates, but complete-chain latency changes
3.120115 to3.129057ms (+0.2866%), with3/6 favorable measured pairs. The observed
ranges overlap and the sign depends on order. This does not qualify a benefit.
Normal R420/R421 PP/AR and paused MTP stay unchanged; no model throughput or
original-F32/task-quality claim follows.

## Actual current path and complete numerical result

The fixture uses the current selected register-even normalized-view producer,
selected down/SiLU, and native/private up/mix in both arms. It preserves the
actual in-place injection and shared normalized/mixed half arena. Only parallel
low/high accumulator LDS publication differs. The selected normal functions
retain their exact bytes and full ABI/resource metadata in the combined module.

All135 complete guarded logical array pairs are bit-identical:120 GPU-output
pairs and15 separately labelled CPU reconstructions from each arm's GPU
residual/scales. Full compared arrays total2,483,784,768bytes; independent F32
reconstruction and960 FP64 producer summaries pass. Original F16 weights and
all read-only operands remain unchanged. Rows96/97/127/128/257/1024/2047/2048/
2049, sparse-magnitude/zero/asymmetric inputs, tails, full untouched half-arena
suffix and omitted-F32 poison checks are retained.

Three actual six-node graphs/five replays pass, including changed inputs.
The18 nodes bind the identical selected producer/down and distinct mixer
functions,186 raw argument values, geometry and15 dependency edges. Complete
loaded HSA producer/mixer/down storage matches the three frozen expected images.
No new precision conversion, quantization, model selector or CPU forward occurs.

## Complete-chain timing, every order retained

Same-process eager producer/down/mix at rows2048/M10240/K320. Before each arm,
the same operands reset and eight complete chains condition that arm. The GPU
event interval covers32 complete chains; copies, host checks/archive and graph
diagnostics stay outside. Enqueue cadence remains inside: these are complete
operator event times, not isolated mixer-kernel times or model PP/TG. Eight
balanced AB/BA pairs retain the first two as declared warmups. All timed full
outputs match the retained reference. Positive latency delta means slower.

| Order | Pairs | Native ms | Private ms | Latency delta | Faster pairs |
|---|---:|---:|---:|---:|---:|
| All |6|3.120115|3.129057|+0.2866%|3/6|
| AB |3|3.122678|3.117102|-0.1786%|2/3|
| BA |3|3.117551|3.141013|+0.7526%|1/3|

Native range3.092979..3.138672ms; private3.111209..3.149599ms. No slower sample
is excluded and no context/activation cutoff is fitted to these observations.
The static28to20 barrier reduction,256to252VGPR and larger24576to33280LDS are
real compiled differences, not a measured cause of this outcome. Physical DRAM
traffic, achieved occupancy, clock-normalized effect and per-kernel attribution
of the small complete-chain change are unmeasured. Historical R204 raw/deferred
positives remain scoped to their old representation; this result is not a
permanent veto on cooperative publication as a family.

[All warm/measured samples](HC-VIEW-PARALLEL-R436-SAMPLES.csv).
[Means, ranges and order strata](HC-VIEW-PARALLEL-R436-TIMES.csv).

## Closure, inventory and independent exact replay

Run `lie-hc-view-parallel-20261027-r436`, plan
`fc12893c29597e62b55f5e53a038c4d5abe5c3e7bc11d62aadfb11bbf4f2abec`.
Admitted2026-10-27T03:16:59.507756Z, supervisor115544/start47214279.
Released03:17:39.152652Z. Fixture, frozen reviewer, keeper/SSH, local driver,
external verifier and separate post-release CPU replay all exit0.

Strong SHA256 `d48bd955652442bac04a1be7c20799c3a6e5edace5d4a994651ba09a1bb24ef1`.
Release SHA256 `9b36452785f71cbc3100d34f479beaf8ec1e382bee09923369695d9685509669`.

All28 inventory hashes verify:27 metadata/code artifacts locally and the full
1,315,188,208-byte gzip archive remotely. Its SHA256 is
`7616953f14a526a5981fffe62692ab6a3c1cd16555afe83c428a123fa94abb74`.
The complete uncompressed archive is2,487,037,512bytes. A separate GPU-masked
CPU replay rehashes every original artifact, rereads every array/proof, and
exactly reproduces the frozen review. Raw arrays are retained on .157 and are
not duplicated locally. Both external owned PID/start/group scans are empty;
KFD empty, boot/model metadata unchanged, registry tail matches release.
Leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.
All foreground/collection tool handles are terminal; no owned GPU work remains.

## Next priority

This closes one current-view P05 experiment, not the broader HC family or the
2300PP/37AR objective. Preserve normal selected HC and accepted IQ2/indexer
defaults. Price the current ordinary-AR Q8 critical path from exact tensors,
reached caller and selected ISA, together with prior negative variants. Do not
infer a physical bandwidth ceiling or an AR gain from the one cold R432
diagnostic step. A distinct current-matched hypothesis must precede another run.

[Current-path preparation](HC-VIEW-PARALLEL-PREPARATION.md).
[Frozen complete scope](HC-VIEW-PARALLEL-R436-PLAN.md).
[Full receipt](../../../../../development/validation/qwen-hc-view-parallel-component-2026-10-27.json).
