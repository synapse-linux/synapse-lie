<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 output full-context method — R601

This is the admitted long-context comparison, not its performance result.
R600's small PP positive is retained. Normal R584 and the MTP pause remain;
no automatic selection or new256K throughput is claimed while the run is live.

## Frozen comparison

Plan `319ca6cfafa9b739b260fa01de06e23aa8831cf5e7de231917247786e1ca1fd0`.
Same existing R599 captured bench binary and same executable path in both arms,
SHA `d3e3c5bbb473c9fba9eda654328aa240d620e94de63ad668606522d446e0eff3`.
Only `LIE_DIAG_OUTPUT_Q8_BUFFER` changes0/1. No compilation, new numerical
function, precision narrowing, model conversion or benchmark implementation change.

- Physical original corpus prefixes: every2048tokens from2048 through262144.
- Shared reactive core corpus-walk, PP2048/chunk2048/TG128, C1 AR, no MTP.
- Capacity262273, yarn2, RAM0/liveOFF/SSD0, unchanged temporary snapshot policy.
- Two separate262144-token/TG1 diagnostic profiles, then two full process
  warmups and four complete128-point walks in control/candidate/candidate/control.
- All768 warmup/measured output vectors and physical input prefixes checked;
  two profile first tokens also checked against the complete warmed frontier.
- Exactly36 output projections per chunk and4608 per full profile; only the
  candidate has buffer32 entries. Both arms must preserve all other normalized
  dispatch geometry/counts, ordinary decode and exact loaded target module.

Historical R580 supplies only complete greedy output IDs, bound to its actual
hash-verified full candidate case review. That candidate has the accepted SSM
numerical lineage used by R584. The identical full token input is rehashed;
no historical timing is reused. New results must come from the actual R601 runs.

## Bounds and ownership

Each profile<=900s, each full walk<=1500s, final review<=300s, whole<=12000s;
CPU100C. Stop at the first failed command, numerical/dispatch/image gate, live
ownership change, resource or thermal error. The keeper retains the qualified
owned-process/group lifecycle, retirement, strong closure and release. Existing
owner waiver remains leases=[]/owner-waived-five-fds and ports=[]; no lock or
port claim. Collection/hash, exact frozen saved-review CPU replay and external
two-scan verification are required after completion. No future grant.

All24 lifecycle helpers/main remain unchanged.206 CPU refusal controls pass,
including final-frontier output/input corruption and final-chunk kernel/grid
failures; all eight complete synthetic case/oracle protocols are exercised.
The synthetic protocol is not model inference or GPU numerical evidence.
21 fresh-state refusals pass. Local method peak88.625C<98C, GPUvisibilitymasked.
Fresh R600148hash/exact replay/closure, registry/boot/KFD/model metadata, source
storage metadata, profiler/ROCtx, RAM/disk and CPU checks pass before admission.
Original model bytes are neither hashed nor changed; no remote build, install,
tuning, service change or foreign cleanup.

## Actual admission and pending work

Admitted2026-10-30T05:36:39.524954+00:00, supervisor167399/start73972627;
both masked preflights exit0. Local driver handle19566,
launcher3498930/start36003341. The first complete control256K trace exits0;
its original per-case numerical/dispatch/module gate passes. Candidate trace
is active at this record. Further progress remains in the owned journal and
read-only observation snapshots; no completed throughput comparison is inferred.

After all phases, preserve every warmup, measured sample, slow pair, context
and order stratum. Publish all128 matched PP/TG cells, aggregate complete-curve
rates, unchanged-AR guard and signed diagnostic closure. No post-hoc context
cutoff or gain floor. Actual long-context/normal admission and broader P01/P05
optimization remain open. This scope does not close roadmap E or resume MTP.

[Method receipt](../../../../../development/validation/qwen-output-q8-address-model256k-method-2026-10-30.json).
