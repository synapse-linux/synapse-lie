<!-- SPDX-License-Identifier: MIT -->
# Actual original-model attention-mask overlap through256K — R428

Both original-model corpus walks and the frozen independent reviewer exit0.
All57 collected hashes and exact unchanged CPU replay pass. All256 physical
prefixes and first output vectors match the retained same-geometry witness;
host dispatch, direct-original storage, snapshot counters and original route
remain equal. This is TG1 diagnostic evidence, not a PP2048/TG128 benchmark,
original-F32 fidelity or task-quality qualification. R420 remains selected.

## Actual mask and module qualification

All48 records at8K/32K/128K/256K pass complete before/after mask equality,
guards and the independent arbitrary-precision oracle for all172,032 counts.
Each depth has12 call ordinals. The ABI does not expose actual layer IDs.
The actual early/late attention launch and counter operands/geometry/symbol
are checked by the R427 bridge. Actual loaded attention image604,904bytes
SHAab5dbe1f... and counter image44,088bytes SHAdd0d8949... match their complete
qualified images exactly; both original indexer captures also pass. All35
numerical images were retained exactly in the private client.

## Source work derived from the real masks

The table counts existing-source WMMA wave invocations for the measured masks
under one/two/four-query packing. It includes whole16-key tiles and row padding.
The four-query group is the control. It does not report a compiled alternative,
executed alternative instruction count, physical DRAM bytes or predicted tok/s.
Logical K/V requests retain the original F16 layout; no precision change occurs.

| Context | Hypothetical queries/CTA | Source WMMA-call delta | Logical K/V request ratio | Range across12 call ordinals |
|---:|---:|---:|---:|---:|
| 8192 | 1 | -26.890% | 2.1872x | -33.099% .. -13.103% |
| 8192 | 2 | +1.109% | 1.5159x | -4.224% .. +8.061% |
| 32768 | 1 | -47.398% | 1.5730x | -53.805% .. -35.551% |
| 32768 | 2 | -15.211% | 1.2710x | -19.953% .. -7.097% |
| 131072 | 1 | -49.485% | 1.5105x | -56.057% .. -33.786% |
| 131072 | 2 | -17.466% | 1.2371x | -23.668% .. -4.877% |
| 262144 | 1 | -48.612% | 1.5366x | -56.237% .. -30.373% |
| 262144 | 2 | -16.873% | 1.2460x | -23.687% .. -2.587% |

One-query packing reduces source matrix-call counts in every recorded call:
26.890% at8K,47.398% at32K,49.485% at128K and48.612% at256K in aggregate.
It simultaneously increases logical K/V requests by2.1872x/1.5730x/1.5105x/
1.5366x. Row utilization is75% versus native100%; CTA count is four times
larger. Those costs remain visible. Two-query packing increases matrix work
1.109% at8K in aggregate, with both signs across its calls. It reduces matrix
work15.211%..17.466% at the longer depths, with1.2371x..1.2710x logical K/V
requests and twice the CTA count. No sign is dropped and no context cutoff is
fitted from source-work figures.

The derived75 source-work cases agree with the independently enumerated
integer/set audit. All144 per-call/layout rows and all12 aggregate rows are
retained. These observations prioritize a private one-query shared-body prefill
candidate. Correctness, ISA/resources, complete operator latency across overlap
patterns, model behavior and matched PP2048/TG128 remain open before a normal
selector change. Ordinary decode/MTP retain their existing routes.

## Owned closure

Admitted2026-10-26T23:18:35.880915Z, supervisor112995/start45787778;
released23:27:21.498784Z. Actual foreground exit0 in535.730s. Strong SHA256
`446511b29610031da734532cde51e9ff2da918bfac064f34055f3495b2306587`;
release SHA256
`45464479cf3883c7f6fbcaefa76f8bd27f17bf6044c1716525f6c7b878894423`.
Two external scans confirm owned PID/start/groups absent, KFD empty and exact
boot/registry/release/model stat. CPU/GPU peaks92.625/88C. Owner waiver remains
leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.
The raw1,612,881,280-byte masks and complete57-artifact inventory are preserved;
collection uses a59,517,370-byte compressed archive. No model hash/copy/mutation,
remote build/install/tuning, foreign cleanup, deployment or MTP resumption.

[All source-work rows](ATTENTION-MASK-OBSERVER-R428-WORK.csv),
[aggregate rows](ATTENTION-MASK-OBSERVER-R428-SUMMARY.csv),
[source/run/replay/closure receipt](../../../../../development/validation/qwen-attention-mask-observer-model256k-2026-10-27.json).
