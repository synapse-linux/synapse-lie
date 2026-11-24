<!-- SPDX-License-Identifier: MIT -->
# R662: actual original-model Q2 reuse-aware comparison

Eight original-model commands, both masked preflights, frozen independent
review and original driver exit0. All 147 collected artifact hashes, exact
GPU-masked saved review replay and two external retirement scans pass.

The candidate fails the frozen PP retention rule and remains OFF. The aggregate AR guard does not have negative signs in both orders; this alone is not evidence of decode improvement or noninferiority. Normal R654 remains selected; MTP optimization stays paused.

| Context | OFF PP tok/s | ON PP tok/s | PP change | OFF AR tok/s | ON AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1713.737 | 1716.453 | +0.1585% | 27.7562 | 27.7934 | +0.1343% |
| 4K | 1608.246 | 1609.074 | +0.0515% | 27.7286 | 27.7612 | +0.1177% |
| 6K | 1581.203 | 1582.046 | +0.0533% | 27.7690 | 27.8064 | +0.1349% |
| 8K | 1578.017 | 1577.020 | -0.0632% | 27.7168 | 27.7680 | +0.1846% |
| Aggregate | 1618.482 | 1619.254 | +0.0478% | 27.7426 | 27.7823 | +0.1429% |

Aggregate PP AB/BA: +0.096253% / -0.000596%.
Aggregate AR AB/BA: +0.103152% / +0.182621%.
All24 warmup/measured frontier samples and all4 context/order strata remain
published. No gain floor, discarded slow sample or fitted context cutoff.
Rates are total tokens divided by summed integer phase times, not averages
of tok/s. These measurements include the full model and selector overhead.

## Protocol and actual call-chain checks

Same executable/path/fatbin, only `LIE_DIAG_Q2_REUSE4=0/1`. Two diagnostic8K
profiles, two full process warmups and four measured ABBA corpus walks.
C1 ordinary AR, PP2048/chunk2048/TG128, physical2/4/6/8K, no MTP, same input,
capacity262273/Yarn2, RAM0/liveoff/SSD0/restoreauto. No model conversion, new
precision narrowing or quantization. R654 normal HC and SSM stay enabled.

Every profiled chunk has48 native target calls in OFF or48 exact private
calls in ON,192 per profile,zero opposite calls. Both complete native/private
loaded images match both arms. All other normalized launch counts/geometries
and ordinary decode counts match. Both arms have96 HC preparation calls and
600MiB mirrors. All26 physical-input/frontier records and all complete128-ID
output vectors pass. This is deterministic numerical/regression evidence,
not Terminal Bench or a task-quality qualification.

The signed diagnostic ledger closes exactly. Profile Q2 operator time delta
is -9955416ns, all-kernel delta -33080580ns
and prefill-span delta -32843345ns. These two traced requests
are diagnostics, excluded from throughput. They do not prove a cache/bandwidth
cause. No 16K–256K, concurrency, MTP or normal-build admission follows here.

## Retirement, provenance and preserved setup failures

Sampled CPU/GPU peaks 76.625/78.000C; CPU100C bound.
Driver elapsed 344.636s. Same original supervisor throughout;
no GPU restart. Strong/release/external scans verify all owned PID/start/groups
absent,KFDempty,unchanged boot/model metadata and exact registry links.
External scans precede CPU replay;no extra post-replay scan or waived lock/
port operation is claimed. Owner-waived leases=[]/ports=[];no owned job,lease,
waiter,reservation or future grant remains.

Two local CPU-only setup failures were corrected before freeze/admission:
the older keeper's obsolete plan-field assumption and one fixed environment
key missing from the offline reader. Their original exit1 logs remain.
Final203 method-refusal controls,22 fresh-state/binding controls,24 unchanged
ownership helpers,full archive roundtrip and real child-exit7 preservation
pass. Postprocessing/observation scripts added after freeze are CPU/read-only;
the frozen keeper, commands, traces and reviewer are unchanged.

Plan `caed0c58b3dc6db2704bd207af5eceaceb295a34d0a0ca0b280bc9d9fb471096`.
Strong `352beaf67f9e712d56774bb3ffa1b6b14975519728637a8642f70401317e88f5`.
Release `4193913280aa3abdf6ceb92e6217d2f0b3d4ce74460b443e54253d4b1ec9c4c9` at `2026-10-31T15:43:25.477460+00:00`.

[Frozen scope](Q2-REUSE4-MODEL8K-R662-PLAN.md).
[Every warmup and measured sample](Q2-REUSE4-MODEL8K-R662-SAMPLES.csv).
[Every AB/BA context stratum](Q2-REUSE4-MODEL8K-R662-ORDERS.csv).
[Source and actual build tests](Q2-REUSE4-MODEL-PREPARATION-R661.md).
