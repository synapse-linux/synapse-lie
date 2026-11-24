<!-- SPDX-License-Identifier: MIT -->
# HC complete-context decision and next costs — R508

All128 canonical PP2048/TG128 C1 AR/noMTP frontiers from2K through256K pass.
Same executable/path/module and input; only the process-static HC issue-boundary
policy differs. Prefix-reuse RAM/SSD caches are disabled. Temporary prefix
capture/restore is excluded from suffix PP/TG and remains in recorded totals.
All768 full128-ID warmup/measured vectors and two separate first-token diagnostics
pass; every context and slow sample is retained.

Equal-token full-curve PP changes from 1384.282822 to 1386.093092 tok/s (+0.130773%). The two
paired aggregate changes are -0.090591%/0.352804%;122/128 cell means improve but only
27/128 have both pairs positive. Retain this small benefit for actual normal
shared bench/server delivery qualification; do not infer all-cell noninferiority
or fit context cutoffs to these two paired repeats. Normal R482 stays selected.
Unchanged-dispatch AR guard is 26.597219 to 26.582041 tok/s (-0.057065%); this is not a causal
AR optimization or evidence of a changed decode algorithm.

The candidate measures1377.010 PP at128K and1278.402 at256K. The earlier reported
800 PP collapse is not reproduced by this fixed protocol. This is a same-binary
diagnostic comparison, not a new normal-delivery256K qualification.

The 256K trace repricing closes all phase ledgers and leaves no unclassified
kernel. Last-chunk candidate shares are routed23.25%, HC18.54%, attention WMMA
13.79%, indexer13.19%, SSM9.93% and recurrent GDN/PLE7.45%. The same trace's
indexer growth is:

| Chunk ends at | Indexer ms | Kernel-time share | Calls |
|---:|---:|---:|---:|
| 8192 | 10.547944 | 0.7995% | 96 |
| 65536 | 51.675845 | 3.4839% | 96 |
| 131072 | 105.161262 | 6.7292% | 96 |
| 262144 | 222.196670 | 13.1868% | 96 |

The calls stay96 while their work grows. The reached score prototype uses F32
queries, F16 keys and F32 output; do not describe this stage as8-bit weights from
the model filename. Inspect its actual C17 caller/shape, masks and retained
specializations next. These are diagnostic kernel durations, not throughput,
sustained-AR, occupancy or measured DRAM traffic. Whole-runtime HC image checks
cover16 images; no complete inventory of other runtime modules is claimed.

The next SSM component experiment R512 retained full numerical parity under a
corrected read-only CPU analysis but regressed operator latency4.8337% in all
six pairs, so it remains OFF. Its original metadata-review exit1 is preserved.
No full-model SSM rerun is needed for this negative candidate. Next complete
normal HC delivery qualification and investigate long-context indexer costs;
the broader2300 PP/37 AR targets and paused MTP work remain open.

[All128 contexts](HC-MOE-MATCHED-MODEL256K-R508.csv),
[all samples](HC-MOE-MATCHED-MODEL256K-R508-SAMPLES.csv),
[stage table](HC-MOE-MATCHED-MODEL256K-R508-STAGES.csv).
The complete per-kernel CSV stays in hash-bound local evidence, avoiding a
24 MB repeated-symbol table in repository docs.
