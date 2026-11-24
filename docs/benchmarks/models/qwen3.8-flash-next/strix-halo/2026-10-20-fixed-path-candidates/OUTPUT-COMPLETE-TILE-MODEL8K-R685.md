<!-- SPDX-License-Identifier: MIT -->

[R690](OUTPUT-MODEL-LOANS-R690.md) completes the subsequent origin observation:
all72 actual model W/X/Y tuples are aligned modulo256 in both arms, matching
R688's slower aligned-component envelope. R685's model measurements remain
unchanged; this does not identify a hardware mechanism or explain its entire
loss by alignment alone.


Follow-up [R688](OUTPUT-ALLOCATION-ORIGIN-R688.md) proves an origin-dependent
ranking reversal in the controlled component: guarded −2.507202% latency,
payload-aligned +0.634872%, with identical source values and full outputs.
The runtime-origin observation was still pending at R688; R690 above closes
that observation. Neither diagnostic establishes a hardware cause or replaces
the model rates below.

# R685: actual complete-tile Q8 output model comparison

The candidate regresses model prefill and stays OFF. The isolated R683 operator
positive remains valid in its own scope; it did not establish a model gain.
All eight original-model commands, preflights, independent review and original
driver exit 0. All 147 artifact hashes, exact saved CPU replay and two external
retirement scans pass. Normal R654 remains selected; MTP optimization is paused.

| Context | OFF PP tok/s | ON PP tok/s | PP change | OFF AR tok/s | ON AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1714.702 | 1712.796 | -0.111150% | 27.7580 | 27.7288 | -0.105254% |
| 4K | 1608.036 | 1605.222 | -0.175025% | 27.7835 | 27.7667 | -0.060589% |
| 6K | 1579.647 | 1575.348 | -0.272126% | 27.7768 | 27.7731 | -0.013296% |
| 8K | 1575.524 | 1573.441 | -0.132190% | 27.7794 | 27.7700 | -0.033980% |
| Aggregate | 1617.580 | 1614.767 | -0.173863% | 27.7744 | 27.7596 | -0.053300% |

Aggregate PP AB/BA: -0.114630% / -0.233013%.
Every context has negative PP in both pairs, including the smallest 2K point.
Aggregate AR AB/BA: +0.075462% / -0.181806%.
AR is an unchanged-dispatch guard with opposing order signs, not a decode
optimization or an identified decode regression cause. All 24 warmup/measured
frontier samples and all context/order strata remain. No gain floor, discarded
slow sample or fitted context cutoff. Rates use total tokens divided by summed
integer phase times, not averages of tok/s.

## Unchanged benchmark and verified call chain

Same saved executable/path/fatbin; sole `LIE_DIAG_OUTPUT_COMPLETE_TILE=0/1`.
Two separate 8K diagnostic traces, two process warmups, then four measured ABBA
corpus walks. C1 ordinary AR, PP2048/chunk2048/TG128, physical 2K/4K/6K/8K,
same IDs, capacity262273/Yarn2, RAM0/liveOFF/SSD0/restore auto. The frontend,
cache protocol, EOS policy, native AR/tail paths and normal HC/SSM stay intact.
No model conversion, new quantization or precision narrowing.

The actual shared C17 API entry calls either the retained native host alias
or exact R682/R683 complete-tile function. Public CMake builds the imported
objects, actual C17 owner and host-only residency bridge. Bench, server and
captured client share the same GPU bytes. No executor rewrite or numerical
recompilation was needed. This is an incremental source/target build, not a
clean full-product build claim.

Each profiled chunk has 36 native target calls in OFF or 36 exact complete-tile
calls in ON: 144 per profile, zero opposite calls and zero target calls in AR.
All other prefill counts/geometries, normalized complete prefill sequences and
ordinary decode counts match. Both complete selected native/private images
match in both arms; this is not a full runtime census of every module.
Both arms retain 96 HC preparation calls and their 600 MiB mirror. All 26
physical-input/frontier records, every full 128-ID walk output and both single
diagnostic outputs pass. This is deterministic regression evidence, not
Terminal Bench or task-quality qualification.

## The model slowdown is observable, not a missing connection

The two diagnostic profiles retain the following target intervals:

| Context | Native target ms | Complete-tile target ms | Delta ms | First dispatch delta ms | Remaining35 delta ms |
|---|---:|---:|---:|---:|---:|
| 2K | 71.318394 | 72.792600 | +1.474206 | -0.181996 | +1.656202 |
| 4K | 70.944885 | 72.017418 | +1.072533 | -0.088358 | +1.160891 |
| 6K | 69.548880 | 72.642802 | +3.093922 | +0.299552 | +2.794370 |
| 8K | 70.440577 | 71.955900 | +1.515323 | +0.110437 | +1.404886 |

Total target delta is 7155984 ns; other kernel delta is
8702420 ns. All-kernel delta is 15858404 ns,
and prefill-span delta is 16764236 ns. The signed kernel,
overlap and gap ledger closes exactly with zero residual. These traces are
excluded from throughput. The extra time is not confined to the first target
dispatch: the remaining 35 calls also regress in all four chunks. A cold-start-only
explanation is therefore unsupported by these observations.

All 144 target intervals and their actual dispatch IDs are published. Ordinals
are not captured model tensor pointers. Registers, LDS and zero scratch remain
the qualified values; cache traffic, physical bandwidth and a cause-specific
hardware explanation are unmeasured. Isolated graph-event averages and in-model
single-kernel intervals have different timing scopes; their absolute times are
not compared as if they were the same benchmark.

The subsequent R690 observation closes the pointer-origin question. Producer
values and stream conditions remain separate from this observation; reconcile
them before another trial of this exact specialization. Do not
repeat it unchanged through 256K or infer a prefix cutoff from these samples.
Larger current Q8/SSM/Q2 stage work and the broader PP/AR goals remain open.

## Tests, failures and complete retirement

R684 passes 12 CPU/sanitizer tests of the actual C17 submit entry and host HIP
residency bridge, plus 13 public-CMake object/scope refusals and normal-OFF
inertness. The initial public target lacked the cross-directory producer rule
for its external objects; its original exit1/log is retained. Explicit producer
dependencies fix it; the actual public targets, three client links and all 37
normal images plus the exact qualified image pass. Numerical GPU code is not
rebuilt. All unrelated archive members and native host text remain exact.

R685 passes 205 method-refusal controls, 22 fresh-state/binding controls, 24
unchanged ownership helpers, full archive roundtrip and real child exit7
preservation. Postprocessing added after freeze is CPU/read-only; the frozen
commands, helpers, traces, assertions and reviewer are unchanged.

Sampled CPU/GPU peaks 78.125/79.000 C; CPU bound100 C.
Driver elapsed 265.431 seconds. Same original supervisor, no restart.
Strong/release and external scans verify owned PID/start/groups absent, KFD
empty, unchanged boot/model metadata and exact registry links. External scans
precede CPU replay; no extra post-replay scan or waived-lock/port operation is
claimed. Waived leases=[]/ports=[]; no owned GPU job, lease, waiter, reservation
or future grant remains. No remote build/install/tuning/model hash/conversion/cleanup.

MIT dense-projection provenance remains at independently pinned Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; the existing licenses and numerical
body are retained. New C17 submission/CMake/residency glue is first-party MIT.

Plan `b35a8e065225fa38f142faba48f6c54cdf8b59beb3b127902e6741386c9009dc`.
Strong `5632fa02d195a1710bca362ebe85dc1c7b18c25c7f1aef6b9eca0fd9c501ff4c`.
Release `01c8edfe2a77a6f23585066b1b4c04625fe7828fa2c19784bfb0c8e8ec634bb6` at `2026-10-31T20:38:58.881961+00:00`.

[Every warmup/measured sample](OUTPUT-COMPLETE-TILE-MODEL8K-R685-SAMPLES.csv).
[Every context/order stratum](OUTPUT-COMPLETE-TILE-MODEL8K-R685-ORDERS.csv).
[Every diagnostic target dispatch](OUTPUT-COMPLETE-TILE-MODEL8K-R685-PROFILE-CALLS.csv).
[Isolated R683 result](OUTPUT-FIXED-R683.md).
[Typed model validation](../../../../../development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json).
