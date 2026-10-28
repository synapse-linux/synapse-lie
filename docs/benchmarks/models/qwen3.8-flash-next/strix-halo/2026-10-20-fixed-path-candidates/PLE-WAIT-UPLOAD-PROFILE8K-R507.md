<!-- SPDX-License-Identifier: MIT -->
# PLE read/wait/upload correlation — R507

Two actual shared-core corpus walks, original Qwen Q2, C1 AR/noMTP,
PP2048/chunk2048/TG128 at2K/4K/6K/8K,capacity262273/YaRN2,
RAM0/liveOFF/SSD0. Both use the same R506 private diagnostic executable,
HCissue-fenceOFF. Kernel/HIP/HSA/async-copy/marker traces and JSON ancestry
are diagnostic, not unprofiled throughput measurements. NormalR482 unchanged.

| Walk | Context | Owner wait ms | H2D copy ms | Adjacent GPU gap ms | Gap outside copy ms |
|---|---:|---:|---:|---:|---:|
| profile-off-a | 2048 | 1.791560 | 0.318153 | 0.333473 | 0.015320 |
| profile-off-a | 4096 | 1.245273 | 0.315033 | 0.328024 | 0.012991 |
| profile-off-a | 6144 | 1.287871 | 0.316353 | 0.328482 | 0.012129 |
| profile-off-a | 8192 | 1.248093 | 0.316233 | 0.328552 | 0.012319 |
| profile-off-b | 2048 | 1.865518 | 0.320393 | 0.334413 | 0.014020 |
| profile-off-b | 4096 | 1.276631 | 0.321873 | 0.335132 | 0.013259 |
| profile-off-b | 6144 | 1.227042 | 0.319232 | 0.331592 | 0.012360 |
| profile-off-b | 8192 | 1.235182 | 0.318633 | 0.330992 | 0.012359 |

Each upload is exactly20MiB. C17 records, marker range, HIP argument pointers,
byte count and stream match. Async-copy internal IDs name HSA calls; following
the actual JSON ancestor leads to the matching hipMemcpyAsync. Requiring
copy and HIP IDs to be equal would silently lose all eight transfers.
The reader has completed13.234–19.222ms before the owner enters its wait.
The owner wait/copy lasts1.227–1.866ms and returns8.866–10.270ms before
HcCombineVec4 finishes on the consuming GPU stream. The matching upload
API lasts0.041649–0.063229ms, also outside the adjacent GPU gap.

At the HcCombineVec4→Narrow boundary the gap is0.328024–0.335132ms;
its exact transfer covers0.315033–0.321873ms, leaving0.012129–0.015320ms.
For all eight observations gap=copy-intersection+remainder with zero closure
error. The observed host wait and enqueue intersect that GPU gap for0ns.
This is evidence of hidden owner-side PLE preparation in these traces, not a
reason to claim the whole machine idle or a bandwidth ceiling.

The earlier R50583–105ms gaps did not recur. The diagnostic executable and
trace configuration differ, so this does not identify their historical cause
or prove an unprofiled speedup. No PLE bypass or zero-copy rewrite is justified
as the dominant C1 optimization from these measurements. Preserve that open
intermittency and return to full-context HC qualification and measured major
kernel costs. No added quantization, activation narrowing or MTP resumption.

All eight physical prefixes/full128-ID vectors and four whole loaded HCimages
pass; all69collected hashes and exact frozen-review CPU replay pass. Independent
correlation adds25rejecting CPU controls (wrong pointers/size/stream, ancestry,
queue, timestamps, direction and interval bounds). Three owned process groups
are absent in two independent post-release scans; KFD empty and modelstat,
boot and registry receipts unchanged. Leases=[]/owner-waived-five-fds; no
waived lock was operated. No ports assigned/checked; no future grant.

CPU/GPU peaks88.375/70.000C. Strong `14aafc2282f14374834968b1128f5df90951a4394a28f369d0af4c4f15196617`; release `a46f62afac57b224338579538dc093ac9dd0241f0d57944f07a69486f1524867`.
