<!-- SPDX-License-Identifier: MIT -->

Model follow-up is now complete: [R685](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md)
measures PP2048/TG128 C1 AR through 8K and regresses prefill by 0.173863%.
The private variant stays OFF. The operator results below remain valid in
their isolated scope; they are not a model speedup.

[R688 origin discriminator](OUTPUT-ALLOCATION-ORIGIN-R688.md) subsequently
reproduces the guarded-layout benefit but reverses its sign with aligned
payload origins, at identical values and kernel bytes. R683's timing scope
therefore includes its guarded allocation layout; actual model origins still
need capture. Its numerical results and original measurements are preserved.

# R683: actual complete Q8/F16 output GPU comparison

The complete-tile candidate is retained for shared-model qualification. All 12
measured pairs improve against native and against the shape-only control, in
both execution orders. Normal R654 is unchanged. These are actual synthetic
GPU operator times; original-model PP/TG and task quality remain unmeasured.

| Comparison | Parent ms | Candidate ms | Latency delta | Faster pairs |
|---|---:|---:|---:|---:|
| native / complete tile | 3.134656191 | 3.035415280 | −3.165927% | 12/12 |
| shape only / complete tile | 3.129934122 | 3.006198033 | −3.953313% | 12/12 |
| native / shape only | 3.126820115 | 3.142265135 | +0.493953% | 5/12 |

Native/complete-tile order deltas are AB −2.459522% and BA −3.872315%.
Shape-only has opposing order signs, AB −0.124360% and BA +1.114001%, and is
not selected. No minimum gain floor or fitted context cutoff is applied.

## Reached source and unchanged numerical contract

R681 prices the closed current R677 OFF trace: this recurrent output projection
costs **70.022423 ms per chunk2048**, over 36 calls, 5.505806% of prefill kernel
time. The retained original tensor table has 36 `.ssm_out.weight` matrices,
K6144/M2560, Q8_0, 16,711,680 bytes each. The existing C17 projection owner
selects EIGHT_ROWS and the native eight-wave HIP body. These trace costs are
diagnostic attribution, not new throughput measurements.

The specialized shape is 2048 rows, M2560, K6144: 16×10 CTAs, 256 threads,
wave32. Shape-only replaces twelve native arguments/160 bytes with three
borrowed pointers/24 bytes. Complete-tile additionally proves all A/B/output
packets live and selects the existing named B-register lookahead. Six reversible
edits reuse the sole canonical numerical body. Original Q8 codes and half scales,
existing F16 reconstruction/activations, ascending 384 K16/F32 updates and F32
output remain. No new quantization, packing, precision reduction, retile, grid
change or barrier removal is introduced.

| Body | Used / descriptor-reserved VGPR | SGPR | LDS bytes | Scratch | Static instruction packets |
|---|---:|---:|---:|---:|---:|
| native | 221 / 248 | 25 | 49152 | 0 | 3198 |
| shape only | 220 / 248 | 17 | 49152 | 0 | 2907 |
| complete tile | 220 / 248 | 13 | 49152 | 0 | 792 |

All retain 64 static WMMA sites and two static loop-barrier sites. Static sites
are not dynamic execution counts or measured occupancy. Native function bytes,
full metadata and descriptor resource bytes match selected normal R654. Other
functions included in the qualifier module are unused: the complete module is
not a replacement for the normal SSM module.

Source W/X operand requests stay at 519,045,120 bytes per operator. This is
source accounting, not measured physical DRAM traffic or a bandwidth ceiling.
The concrete numerical runtime caller is `lie_qualify_output_fixed`; normal
bench/server execution is not yet connected to the private candidate.

## Actual tests and preserved failures

Four preparation CTests pass: actual entry normal/sanitized, reversible
composition and integer complete-tile bounds. Each entry mode checks 144
accepted calls, 1248 pre-enqueue refusals and 48 sticky failures with borrowed
streams. Fourteen source-anchor mutations are refused. The bounds proof covers
all 5,242,880 output elements and 245,760 packet bounds without CPU model forward.

The initial non-template declaration failed compilation; the corrected template
passes. The first guard-only compilation needed 64 KiB LDS; selecting existing
named register staging restores 48 KiB. Both original compiler outcomes remain;
neither is presented as GPU evidence.

Three qualifier CTests pass: normal/sanitized actual graph parsing with 268
mutants per mode, plus 41 inherited numerical-reader refusals and 290 additional
compact-ABI/timing refusals. The exact R682 numerical object is linked without
numerical recompilation into three clients. Initial sandbox LSan and unpinned
Python/NumPy failures, helper quoting failure and missing-helper invocation are
retained. Corrected tools/tests pass. No dependency was installed.

All three actual GPU fixtures, masked preflights, frozen reviewer and original
driver exit 0. The saved output includes:

- 252 complete array pairs: 162 target-shape pairs and 90 explicitly native
  fallback pairs, with 4032 independent encoded FP64 witnesses.
- Nine changed-input replays and nine actual graphs, 24 kernel nodes and 144
  argument values; actual function identity is checked before interpreting its
  three- or twelve-argument frame.
- Complete loaded images, every required store, tails, guards, source
  immutability and deliberate one-bit detector checks.
- All 42 warmup/measured pairs: two warmups and twelve balanced AB/BA pairs per
  comparison, three distinct operand banks, equal 500 ms idle and 64 three-bank
  conditioning replays outside events, 48 complete operators per event.

All 76 artifact hashes verify, 73 small artifacts locally and three full raw
archives remotely. A separate GPU-masked CPU replay rehashes all artifacts before
and after, then exactly reproduces the frozen full-array/FP64 review. Synthetic
operands are not captured model activations or task-quality qualification.

Two independent external scans find owned PID/start/groups absent, KFD empty,
unchanged boot/model metadata and exact registry/receipt links. These scans
precede CPU replay; no additional post-replay scan or waived-lock/port operation
is claimed. Driver elapsed 169.129 seconds; sampled peaks are in the typed
validation. CPU bound is 100 C. Waived leases=[]/ports=[]; no owned GPU job,
lease, waiter, reservation or future grant remains. No remote build,
installation, tuning, model hash/conversion or cleanup was performed.

Provenance: independently pinned MIT Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`, original dense F16 projection from
`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`. Existing licenses and
notices remain in `third_party/gufo/LICENSE`, `third_party/gufo-NOTICE` and
`qwen-f16-projection-port.json`. Specialization/qualification glue is first-party
MIT. No external numerical dependency is added.

Plan `d0bf32ca75a26ee16022f3773c3fbeab0a683191351818fd621018164775facc`.
Strong `d28df631416673000e894820a9ef84f39afd8a52d085ebe31278ffe85c7fcd34`.
Release `9a62816d3a9b345cc42433dcf49cb73e06aa8985654ec16dbd9fd414949a81d1`
at `2026-10-31T20:05:54.562817+00:00`.

Next: connect this exact complete-tile object through the shared C17 model
owner, preserve every normal R654 image and native AR/tail path, then measure
the matched PP2048/TG128 C1 AR corpus walk. No default promotion or new model
rate is inferred from this result.

[Every warmup and measured pair](OUTPUT-FIXED-R683-SAMPLES.csv).
[Both execution orders](OUTPUT-FIXED-R683-ORDERS.csv).
[Typed validation](../../../../../development/validation/qwen-output-fixed-r683-2026-10-31.json).
[Current full-phase attribution](CURRENT-PHASE-COSTS-R678.md).
