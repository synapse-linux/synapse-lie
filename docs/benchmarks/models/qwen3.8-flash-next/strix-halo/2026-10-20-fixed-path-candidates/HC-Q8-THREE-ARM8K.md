<!-- SPDX-License-Identifier: MIT -->
# HC balanced three-arm model comparison — October25

R355 reuses the exact R334 normal and R353 private products from R354.
Normal N uses native Q8-view HC; private P0 disables Q8 register delivery; P1 enables it
in the same private executable. IQ2 wide is automatic in all arms. No new
model/kernel build, weight copy, benchmark algorithm or precision change.
Canonical PP2048/chunk2048/TG128/C1 AR/capacity262273/YaRN2/RAM0/liveOFF/SSD0,
same physical2K/4K/6K/8K prefixes/native output128IDs and temporary snapshots.
One private-OFF2K/TG1 diagnostic trace checks its current
launch; R354OFF/ON launch qualification is reused without its timings.
Three declared complete-process8K warmups precede all six permutations of
N/P0/P1:18measured walks, six observations per arm per context. Each arm
occupies each within-block position twice and has the same mean sequence
index. All85frontiers(72measured/12warm/1diagnostic) remain; no discarded jobs.

|Context|N PP|P0 PP|P1 PP|N AR|P0 AR|P1 AR|
|---|---:|---:|---:|---:|---:|---:|
|2K|1672.066|1671.895|1681.937|27.755|27.740|27.768|
|4K|1570.941|1569.978|1580.797|27.758|27.746|27.756|
|6K|1546.539|1545.910|1554.774|27.775|27.776|27.769|
|8K|1527.514|1529.558|1536.910|27.766|27.754|27.759|

Rates divide total actual tokens by total phase time, not mean rates.

|Context|Contrast|PP delta|AR delta|PP positive/negative blocks|AR positive/negative blocks|
|---|---|---:|---:|---:|---:|
|2K|host: private-off/normal|-0.0102%|-0.0526%|3/3|2/4|
|2K|delivery: private-on/private-off|+0.6006%|+0.1013%|6/0|4/2|
|2K|total: private-on/normal|+0.5904%|+0.0487%|6/0|4/2|
|4K|host: private-off/normal|-0.0613%|-0.0423%|3/3|3/3|
|4K|delivery: private-on/private-off|+0.6891%|+0.0370%|6/0|4/2|
|4K|total: private-on/normal|+0.6274%|-0.0053%|6/0|2/4|
|6K|host: private-off/normal|-0.0406%|+0.0013%|2/4|2/4|
|6K|delivery: private-on/private-off|+0.5734%|-0.0219%|6/0|2/4|
|6K|total: private-on/normal|+0.5325%|-0.0206%|6/0|3/3|
|8K|host: private-off/normal|+0.1338%|-0.0422%|4/2|3/3|
|8K|delivery: private-on/private-off|+0.4807%|+0.0168%|6/0|3/3|
|8K|total: private-on/normal|+0.6151%|-0.0253%|6/0|2/4|

Private-OFF/normal includes the host route and code-image delivery; it is
not a direct CPU-time counter and does not identify a sole CPU cause.
P1/P0 isolates enabling the R352-qualified Q8 producer inside the same artifact.
P1/N measures the complete candidate against the accepted normal product.
All three aggregate ratios close algebraically; this is not a confidence
interval or a removal of order/platform variation. Keep every signed block.
[All84 unprofiled observations, including declared warmups](HC-Q8-THREE-ARM8K-SAMPLES.csv);
[all72 within-block contrasts](HC-Q8-THREE-ARM8K-CONTRASTS.csv).

The new private-OFF trace verifies48native HC Q8 producer calls, no Q8 register-delivery launch
and unchanged other prefill/decode dispatches. Full post-main HSA image
bytes and every new native output/physical prefix pass. No task-quality,
new long-context/C2-C8/HTTP/MTP, physical-bandwidth or default-promotion claim.
All357 collected hashes, exact independent frozen CPU replay and
two independent external owned-process/group/KFD/model/boot/registry
checks pass. No ports are assigned, so no unassigned port availability is claimed. Original source remains direct, empty payload-cache inventory,
zero copy/verification/scratch; no model payload hash/mutation, remote build,
install/tuning/global cache flush/foreign cleanup. Leases=[] under the owner
waiver; no waived-lock ownership/release/reacquisition claim or future grant.


## Decision after the balanced discriminator

Retain the small positive prefill instance. Every within-block PP comparison is
positive both for same-private ON/OFF(24/24)and complete ON/normal(24/24).
Same-private depth means improve0.481..0.689%; complete means0.532..0.627%.
The artifact-only OFF/normal PP comparison has mixed signs(-0.061..+0.134%),
so it does not explain away the positive delivery effect.

The uniform small negative AR sign in R354does not reproduce under balanced
order. Same-private AR means range-0.0219..+0.1013%,13positive/11negative
within-block pairs. Complete ON/normal means range-0.0253..+0.0487%,11positive/
13negative pairs. All signs and old R354values remain. These observations do
not prove a zero-cost guarantee, causal AR improvement, one CPU/GPU resource
cause or equivalence at unmeasured contexts. Stop repeating this same short
sign discriminator; qualify the supported long-context envelope next, keeping
the normal default unchanged until its delivery gate. Broader targets remain.

Plan `2b1ee1bd3c8ae9fc1faef8159cef9a12f8fb3d9ed817f1645ea2f0d4674227ad`.
Strong `648130ccf5738786c6c71c446a43b64cfb4a38d13abcf8b1a1d87b05f68c77fd`.
Release `47fe4e666d519a97020fb7e5df40b42fca2e20e276312dec786e20adcc914fe3`.
