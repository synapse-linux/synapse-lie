<!-- SPDX-License-Identifier: MIT -->
# R727: selected R718 phase costs from the closed R720 traces

Reanalysis only: no new GPU request or throughput measurement. Both complete
R720 traces are hash-bound to their closed window and normal R718 admission.
Every trace row is classified: zero unknown names/duration. Preparation,
128 original2048-token prefill chunks and one diagnostic decode step remain
separate. Kernel sums include instrumentation and are not model PP/TG.

| Phase | Family | Kernel ms per chunk/step | Share | Calls per chunk/step |
|---|---|---:|---:|---:|
| prefill | routed experts and preparation | 385.808521 | 25.2556% | 288.000000 |
| prefill | attention and indexer | 322.839438 | 21.1335% | 143.156250 |
| prefill | dense Q8/F16 matrix projection | 317.418569 | 20.7787% | 218.000000 |
| prefill | HC projection and mixing | 308.002076 | 20.1623% | 292.000000 |
| prefill | GDN and PLE recurrent state | 124.375223 | 8.1418% | 257.000000 |
| prefill | Q8 and small dense projection | 52.292302 | 3.4231% | 84.906250 |
| prefill | normalization | 5.279088 | 0.3456% | 17.906250 |
| prefill | Q8 activation quantization | 5.090750 | 0.3332% | 25.000000 |
| prefill | expert router | 3.285728 | 0.2151% | 48.000000 |
| prefill | activation and casts | 1.369041 | 0.0896% | 4.000000 |
| prefill | expert counts and combine | 0.818782 | 0.0536% | 49.000000 |
| prefill | embedding | 0.571039 | 0.0374% | 1.000000 |
| prefill | runtime buffer operations | 0.466065 | 0.0305% | 242.000000 |
| decode | Q8 and small dense projection | 18.950197 | 50.9527% | 303.000000 |
| decode | HC projection and mixing | 7.050740 | 18.9578% | 290.000000 |
| decode | routed experts and preparation | 4.798043 | 12.9008% | 96.000000 |
| decode | attention and indexer | 4.001614 | 10.7594% | 96.000000 |
| decode | GDN and PLE recurrent state | 1.238047 | 3.3288% | 149.000000 |
| decode | Q8 activation quantization | 0.424786 | 1.1422% | 314.000000 |
| decode | expert router | 0.280914 | 0.7553% | 48.000000 |
| decode | expert counts and combine | 0.164836 | 0.4432% | 48.000000 |
| decode | activation and casts | 0.140433 | 0.3776% | 109.000000 |
| decode | normalization | 0.127797 | 0.3436% | 18.000000 |
| decode | runtime buffer operations | 0.007360 | 0.0198% | 1.000000 |
| decode | embedding | 0.006960 | 0.0187% | 1.000000 |

## Choice and implementation boundary

Attention is the largest individual selected prefill kernel at long contexts:
late171.449852ms/chunk plus early42.902432ms/chunk over the
full128-chunk diagnostic. These weighted phase numbers are not independent
context samples. Experts remain the largest aggregate prefill family25.2556%;
Q8/small-dense remains50.9527% of the one-step decode trace. Neither is declared
finished or bandwidth-bound by this table. HC-up R726 remains a measured loss.

The selected attention source still takes dynamic n_tokens and first_query_group
although the existing ordinary-prefill C17 model owner selects complete2048-row
chunks and all query groups. R728 specializes only those two aliases in a
private object. The original numerical body, mask/tag compaction, key order,
Q/K/V conversions, softmax, PV, barriers, tail policy and ten-argument ABI remain.
C17 validates the same borrowed views; partial rows and last-only calls retain
the exact selected tagged control. No production/model default is changed.

The actual byte-checked R712/R718 ISA already hoists the three P fragments
across both output-dimension tiles and uses LDS128 for the initial four tags.
Those mechanisms are not proposed again as new optimizations. New stage bytes
are priced from actual24/2heads,dim256,F32Q/gate/out,F16cache and native16-key
staging; repeated requests/cache/DRAM and a physical ceiling remain distinct.
No model-rate gain or hardware cause is inferred before actual qualification.

[All families](CURRENT-PHASE-COSTS-R727-FAMILIES.csv),
[every kernel](CURRENT-PHASE-COSTS-R727-KERNELS.csv).
CPU-only reanalysis is not GPU numerical, graph, performance or quality evidence.
