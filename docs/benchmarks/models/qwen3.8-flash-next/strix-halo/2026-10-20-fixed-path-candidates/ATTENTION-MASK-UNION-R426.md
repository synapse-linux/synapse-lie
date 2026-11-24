<!-- SPDX-License-Identifier: MIT -->
# Integer attention-mask counter: actual GPU qualification — R426

The saved R423 counter/R424 fixture passes its first actual gfx1151 GPU
qualification. All35 complete archive records and7,798 counters agree
with the independent whole-row-bitset oracle and separate bit-at-a-time
fixture witness. Full before/after masks, output guards and all35 complete
output arrays remain available; no prefix-only or aggregate-only check.

The35 cases include rows1/2/3/4/5/7/8/9/17/33 at8K/32K/256K, full2048
rows at8K/256K, and three changed-input9-row/32K graph replays. Empty,
full, deterministic random and correlated masks exercise visible-prefix
clipping, partial groups and causal tail union. These are synthetic masks,
not measurements of an original model or a smaller attention kernel.

The actual graph contains one pinned kernel node, no dependencies,
grid3x1x1/block32x1x1/zero dynamic LDS and all three correct arguments.
The by-value plan and disjoint loans verify. HSA-loaded counter image
bytes match the complete44,088-byte compiled image exactly:
`dd0d894955b26af04a2b2a80362cff2e690089335c09f19d294f27a331a6e103`.

The masked identity, fixture, frozen independent reviewer, SSH/keeper
and foreground driver all exit0. All23 artifact hashes and the unchanged
complete local CPU replay pass. Two external scans find owned identities/
groups absent and KFD empty; original boot/model metadata and exact
release registry match. No ports or HTTP service were assigned or tested.

Plan `6eb00a98b6872212ac46098aa095077590787a15285e87037cab626fba490aa7`.
Strong `3761de5f168911b85fbd4ed71a416ec359de135b08c1273aa41daf730789b237`; release `0a53d3e50270e5ef74645ca89a2e3197f0776758994451e209e1bd6b4f7d1efe`.
Raw complete archive: 72059804 bytes, SHA256 `28cfe028c054586536a35977649555e153359304fa42d3c75186201d850789ab`.
CPU/GPU observed peaks 67.875/39.000 C.
Leases=[]/owner-waived-five-fds; no waived-lock operation or future grant.

## Next original-model evidence

R420 remains the selected normal inference build. No model was loaded
by this fixture and no PP/TG, task quality or real mask-overlap result is
claimed. The next step is an explicit opt-in observer at the actual
attention-mask boundary, with unchanged numerical modules, bounded
snapshot lifetimes and whole-mask/count replay. Instrumented diagnostic
timings must not become throughput samples. Smaller query groups remain
an unimplemented hypothesis until that overlap and numerical work pass.

No numerical-default change, added quantization, remote build/install,
model hash/copy/mutation, tuning, foreign cleanup, deployment or MTP resumption.
The broader2300PP/37AR targets remain open.

[All35 case records](ATTENTION-MASK-UNION-R426-CASES.csv).
[Source and closure receipt](../../../../../development/validation/qwen-attention-mask-union-qualification-2026-10-26.json).
