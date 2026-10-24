<!-- SPDX-License-Identifier: MIT -->
# HC balanced three-arm model comparison — October25

R331 reuses the exact R326 normal and R328 private products from R329.
Normal N uses native HC; private P0 disables HC register-even; P1 enables it
in the same private executable. IQ2 wide is automatic in all arms. No new
model/kernel build, weight copy, benchmark algorithm or precision change.
Canonical PP2048/chunk2048/TG128/C1 AR/capacity262273/YaRN2/RAM0/liveOFF/SSD0,
same physical2K/4K/6K/8K prefixes/native output128IDs and temporary snapshots.
One new private-OFF2K/TG1 diagnostic trace verifies its previously unobserved
launch; previous normal/ON launch qualification is reused without its timings.
Three declared complete-process8K warmups precede all six permutations of
N/P0/P1:18measured walks, six observations per arm per context. Each arm
occupies each within-block position twice and has the same mean sequence
index. All85frontiers(72measured/12warm/1diagnostic) remain; no discarded jobs.

|Context|N PP|P0 PP|P1 PP|N AR|P0 AR|P1 AR|
|---|---:|---:|---:|---:|---:|---:|
|2K|1657.998|1655.084|1661.365|27.769|27.757|27.759|
|4K|1561.847|1557.582|1562.431|27.769|27.757|27.775|
|6K|1535.313|1531.658|1537.148|27.783|27.781|27.785|
|8K|1519.075|1516.709|1519.222|27.765|27.758|27.774|

Rates divide total actual tokens by total phase time, not mean rates.

|Context|Contrast|PP delta|AR delta|PP positive/negative blocks|AR positive/negative blocks|
|---|---|---:|---:|---:|---:|
|2K|host: private-off/normal|-0.1758%|-0.0429%|3/3|2/4|
|2K|delivery: private-on/private-off|+0.3795%|+0.0052%|4/2|4/2|
|2K|total: private-on/normal|+0.2031%|-0.0377%|4/2|3/3|
|4K|host: private-off/normal|-0.2731%|-0.0429%|1/5|2/4|
|4K|delivery: private-on/private-off|+0.3113%|+0.0640%|3/3|3/3|
|4K|total: private-on/normal|+0.0374%|+0.0211%|3/3|2/4|
|6K|host: private-off/normal|-0.2381%|-0.0090%|1/5|3/3|
|6K|delivery: private-on/private-off|+0.3584%|+0.0154%|4/2|4/2|
|6K|total: private-on/normal|+0.1195%|+0.0064%|3/3|3/3|
|8K|host: private-off/normal|-0.1558%|-0.0259%|2/4|2/4|
|8K|delivery: private-on/private-off|+0.1657%|+0.0581%|3/3|4/2|
|8K|total: private-on/normal|+0.0097%|+0.0322%|4/2|4/2|

Private-OFF/normal includes the host route and code-image delivery; it is
not a direct CPU-time counter and does not identify a sole CPU cause.
P1/P0 isolates enabling the same qualified HC body inside the same artifact.
P1/N measures the complete candidate against the accepted normal product.
All three aggregate ratios close algebraically; this is not a confidence
interval or a removal of order/platform variation. Keep every signed block.
[All84 unprofiled observations, including declared warmups](HC-THREE-ARM8K-SAMPLES.csv);
[all72 within-block contrasts](HC-THREE-ARM8K-CONTRASTS.csv).

The same-artifact HC delivery improves all four mean PP cells by0.166..0.379%.
Against accepted normal, every mean PP cell remains positive,0.010..0.203%,
with14positive/10negative within-block PP contrasts. Retain the small gains
and every negative sample. Private-OFF itself is slower than normal at all
four PP means,0.156..0.273%; this does not establish a sole host CPU cause.

The earlier R329 uniformly negative AR means do not repeat: total AR is
-0.0377/+0.0211/+0.0064/+0.0322% at2/4/6/8K,12positive/12negative blocks.
There is no causal AR speedup or zero-CPU-cost claim. The balanced short-context
discriminator is complete; HC remains private OFF pending supported-context
envelope and normal automatic delivery/guard qualification. IQ2 wide remains
normal ON. Broader P05 and2300PP/37ordinary-AR objectives stay open.

The new private-OFF trace verifies46native HC calls, no register-even launch
and unchanged other prefill/decode dispatches. Full post-main HSA image
bytes and every new native output/physical prefix pass. No task-quality,
new long-context/C2-C8/HTTP/MTP, physical-bandwidth or default-promotion claim.
All357 collected hashes, exact independent frozen CPU replay and
two independent external owned-process/group/KFD/model/boot/registry
checks pass. Original source remains direct, empty payload-cache inventory,
zero copy/verification/scratch; no model payload hash/mutation, remote build,
install/tuning/global cache flush/foreign cleanup. Leases=[] under the owner
waiver; no waived-lock ownership/release/reacquisition claim or future grant.

Plan `23fe551c9887e7f6b888a52eb291bd53aa810c49dad4d5a41924d96be6ee370f`.
Strong `4131dfb1e6cbdc27a13a1342e00c9ebbf56ab2c875003e0aa91b82301a6ca58c`.
Release `4fc6878515d55970326bc69b9def26cd14c8aa2b404aed76d958bdd38f289b80`.
