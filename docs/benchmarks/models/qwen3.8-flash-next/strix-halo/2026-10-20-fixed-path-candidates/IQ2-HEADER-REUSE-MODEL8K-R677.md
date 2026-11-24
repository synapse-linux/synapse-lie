<!-- SPDX-License-Identifier: MIT -->
# R677: actual original-model IQ2 header-reuse comparison

Eight original-model commands, both masked preflights, frozen independent
review and original driver exit0. All 147 collected artifact hashes, exact
GPU-masked saved review replay and two external retirement scans pass.

The candidate fails the frozen PP retention rule and remains OFF. The aggregate AR guard does not have negative signs in both orders; this alone is not evidence of decode improvement or noninferiority. Normal R654 remains selected; MTP optimization stays paused.

| Context | OFF PP tok/s | ON PP tok/s | PP change | OFF AR tok/s | ON AR tok/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2K | 1710.936 | 1712.355 | +0.0829% | 27.7429 | 27.7634 | +0.0739% |
| 4K | 1606.166 | 1606.913 | +0.0465% | 27.7279 | 27.7578 | +0.1078% |
| 6K | 1579.621 | 1578.869 | -0.0476% | 27.7721 | 27.7896 | +0.0631% |
| 8K | 1576.245 | 1577.011 | +0.0486% | 27.7406 | 27.7482 | +0.0275% |
| Aggregate | 1616.450 | 1616.960 | +0.0315% | 27.7459 | 27.7648 | +0.0681% |

Aggregate PP AB/BA: -0.094478% / +0.157723%.
Aggregate AR AB/BA: -0.047201% / +0.183424%.
All24 warmup/measured frontier samples and all4 context/order strata remain
published. No gain floor, discarded slow sample or fitted context cutoff.
Rates are total tokens divided by summed integer phase times, not averages
of tok/s. These measurements include the full model and selector overhead.

## Protocol and actual call-chain checks

Same executable/path/fatbin, only `LIE_DIAG_IQ2_HEADER_REUSE=0/1`. Two diagnostic8K
profiles, two full process warmups and four measured ABBA corpus walks.
C1 ordinary AR, PP2048/chunk2048/TG128, physical2/4/6/8K, no MTP, same input,
capacity262273/Yarn2, RAM0/liveoff/SSD0/restoreauto. No model conversion, new
precision narrowing or quantization. R654 normal HC and SSM stay enabled.

Every profiled chunk has48 native wide calls in OFF or48 exact private
wide calls in ON,192 per profile,zero opposite calls. Each arm also retains
192 native64 tail calls per profile;the complete IQ2 operator ledger charges
both wide and tail work. Both complete native/private
loaded images match both arms. All other normalized launch counts/geometries
and ordinary decode counts match. Both arms have96 HC preparation calls and
600MiB mirrors. All26 physical-input/frontier records and all complete128-ID
output vectors pass. This is deterministic numerical/regression evidence,
not Terminal Bench or a task-quality qualification.

The signed diagnostic ledger closes exactly. Profile complete IQ2 wide+tail operator time delta
is -250509ns, all-kernel delta 2748090ns
and prefill-span delta 5237450ns. These two traced requests
are diagnostics, excluded from throughput. They do not prove a cache/bandwidth
cause. No 16K–256K, concurrency, MTP or normal-build admission follows here.

## Retirement, provenance and preserved setup failures

Sampled CPU/GPU peaks 79.000/78.000C; CPU100C bound.
Driver elapsed 254.606s. Same original supervisor throughout;
no GPU restart. Strong/release/external scans verify all owned PID/start/groups
absent,KFDempty,unchanged boot/model metadata and exact registry links.
External scans precede CPU replay;no extra post-replay scan or waived lock/
port operation is claimed. Owner-waived leases=[]/ports=[];no owned job,lease,
waiter,reservation or future grant remains.

The preceding R675 failure remains:ON lacked the lazy native-wide module and
stopped at the strict image guard before warmup/ABBA. R676 corrects only host
residency and tests both actual symbols plus the actual old-bridge mutant.
This R677 scope retains all numerical bytes and all frozen image assertions;
no prior failure is recast as PASS. All207 method-refusal controls,22 fresh-state/binding controls,24 unchanged
ownership helpers,full archive roundtrip and real child-exit7 preservation
pass. Postprocessing/observation scripts added after freeze are CPU/read-only;
the frozen keeper, commands, traces and reviewer are unchanged.

Plan `19deb1b05d66b4d34a37cb442fe930d3f578724108c7cd2abdd9c5fe6e00f778`.
Strong `32b61525e8d4c0d9df73335ec00e4b45b53b3c1ba5e62a60b53af13c04c0f898`.
Release `4231e09c8b0fdacd12945e3e360d7353b221ec845458261ca4b653e29438d0c9` at `2026-10-31T19:00:03.498038+00:00`.

[Preserved preceding failure](IQ2-HEADER-REUSE-MODEL8K-R675-FAILURE.md).
[Every warmup and measured sample](IQ2-HEADER-REUSE-MODEL8K-R677-SAMPLES.csv).
[Every AB/BA context stratum](IQ2-HEADER-REUSE-MODEL8K-R677-ORDERS.csv).
[Shared caller and actual build tests](IQ2-HEADER-REUSE-MODEL-PREPARATION-R674.md).
[Host-only correction](IQ2-HEADER-REUSE-RESIDENCY-FIX-R676.md).
