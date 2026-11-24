<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 output same-binary model comparison — R600

The exact R598 numerical image now executes through the real R599 shared C17
model entry. All numerical/dispatch/image, original physical-prefix/full-output,
collection and replay gates pass. The small measured prefill benefit is retained;
normal R584 stays selected while the AR guard and full-context/normal delivery
acceptance remain open. There is no arbitrary minimum-gain cutoff.

## Comparison and all context results

One captured `synapse-lie-bench` binary, one executable path in both arms,
SHA256 `d3e3c5bbb473c9fba9eda654328aa240d620e94de63ad668606522d446e0eff3`.
Only `LIE_DIAG_OUTPUT_Q8_BUFFER` changes0/1. Original Q2 GGUF read-only;
PP2048/chunk2048/TG128, C1 AR, physical corpus IDs, capacity262273,
RAM0/liveOFF/SSD0, yarn2, no MTP. The canonical core corpus-walk contract and
checkpoint timing remain unchanged. No benchmark implementation change.

Two separate8K/TG1 diagnostic profiles, two complete process warmups and four
unprofiled2K/4K/6K/8K walks in control/candidate/candidate/control order. The
profiles are not throughput measurements. Every warmup, sample, slower pair,
checkpoint counter and order stratum is retained in `samples.csv`.

| Context | Control PP | Candidate PP | PP change | Control AR | Candidate AR | AR change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 1700.136 | 1705.009 | +0.2866% | 27.75290 | 27.74080 | -0.0436% |
| 4K | 1594.714 | 1598.441 | +0.2337% | 27.73317 | 27.72454 | -0.0311% |
| 6K | 1570.182 | 1570.894 | +0.0454% | 27.75942 | 27.75302 | -0.0230% |
| 8K | 1564.530 | 1567.781 | +0.2078% | 27.72527 | 27.71391 | -0.0410% |

All rates are tok/s. PP measures the new2048 physical tokens at each context,
not the full historical prefix. Matched aggregate PP is1605.588340 to1608.660344
(+0.191332%);7/8 per-context pairs and all four context means favor the candidate.
The complete-curve AB pair is-0.007356%, BA is+0.390264%; therefore a stable
all-order speedup is not established. The favorable mean is still retained.

AR is27.742683 to27.733061 (-0.034683%). AB is+0.203211%, BA is-0.271987%.
All full output-ID streams match, the same binary/loaded module is used and
ordinary decode dispatch is unchanged. No causal AR regression is established,
but strict AR noninferiority is also unproven. Do not erase this guard or call
the result an automatic normal-delivery acceptance.

## Actual selected kernel and signed attribution

Both profiles have four actual2048-token prefill chunks. Each chunk has36
recurrent-output projections at WG256x1x1 and grid4096x10x1. Candidate trace
has144 buffer32 calls and zero corresponding native calls; control has144
native calls and zero buffer32 calls. Neither projection appears in ordinary
decode. All other normalized kernel counts/geometries and decode counts agree.

The complete27-function image matches R598 byte-for-byte in both arms and
all processes. The two capture roles bind that same complete module; this is
not a complete census of the other35 actual loaded runtime modules. Those35
remain statically byte-exact in the common executable, as established in R599.
The source-qualified policy remains exact2048rows/M2560/K6144, without format,
rounding, tile, accumulation-order or model changes.

Profile target total278.382984 to270.290391ms (-8.092593ms). Complete prefill
kernel delta-3.465077ms; other kernels collectively+4.627516ms. Span delta
-1.845552ms, with interval union/overlap/gap charged explicitly; signed closure
residual0. Every kernel retains its signed row. These profiled deltas do not
explain resource causality or replace the unprofiled PP comparison. No physical
DRAM bandwidth, achieved occupancy or unmeasured hardware ceiling is claimed.

## Method, verification and retirement

Frozen plan `97bbc0b198d83550434cd681eb52e8518910c3bd95c260fb8e0338f64473226b`.
205 CPU method refusals, all declared synthetic records/traces/outputs, actual
masked executable identities, real child exit7 propagation and21 fresh-state
refusals pass. All24 qualified lifecycle helpers/main remain unchanged. Two
local preparation errors are preserved: an `else300` syntax typo before code
execution and a negative depth fixture that became a no-op during16K-to8K
adaptation. They were corrected before SSH/admission; no GPU retry.

Admission2026-10-30T05:12:46.266531+00:00, supervisor166795/start73833413.
Two masked preflights, all eight commands, frozen independent review and driver
exit0. Driver elapsed256.607s. CPU/GPU peak85.375/77C, CPU ceiling100C.
Fresh predecessor, registry/boot/KFD, model metadata, source storage metadata,
RAM/disk and installed profiler/ROCtx checks pass. No payload hash, model
conversion, remote build, installation, host tuning, foreign cleanup or MTP.

All148 artifact hashes verify. The exact frozen reviewer is reproduced on CPU
against the collected records/images/traces and pinned local binary, with all
148 hashes rechecked after replay. Logical remote paths map read-only to those
same verified files; no reviewer assertion, frozen source or data changes.
Two external scans before CPU replay find owned PID/start/groups absent, KFD
empty, unchanged model metadata/boot and matching release tail. No additional
post-replay scan is claimed. Leases=[] under the existing owner waiver, ports=[];
no waived-lock or port-reacquisition claim.

Strong `0bd9f4ee1e0ef1b289c61beb7b5e8fafb992034a2ace9780f549a7fb629b6adb`;
release `0be894720c5dd9e7142bc390b447c4a14fea33dc9175819b4342d2a141715b59`
at2026-10-30T05:17:00.087568+00:00. No own job/waiter/reservation/future grant.
Task quality, HTTP delivery, MTP and a new normal256K curve are not assessed.

## Retention and next boundary

Retain the small PP positive and its complete counterevidence. Do not fit a
post-hoc short-context cutoff or repeat the unchanged component/short curve.
Next qualify this same private candidate over the full256K context curve,
including the unchanged native control and explicit ordinary-AR guard, before
normal delivery. Broader P01/P05 optimization and2300PP/37AR targets remain open.

[Receipt](../../../../../development/validation/qwen-output-q8-address-model8k-2026-10-30.json).
