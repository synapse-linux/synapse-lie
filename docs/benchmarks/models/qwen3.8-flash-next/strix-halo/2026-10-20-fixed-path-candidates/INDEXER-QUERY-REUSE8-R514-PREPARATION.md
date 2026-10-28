<!-- SPDX-License-Identifier: MIT -->
# Eight-query key reuse preparation — R514

R508 retained profiles price the reached F32-query/F16-pooled-key indexer.
At the last256K chunk,score takes142.023ms(8.429%) and mark80.174ms(4.758%):
48calls each. The same96calls cost10.548ms at8K and222.197ms at256K.
This is increasing per-call work, not evidence for a launch-count fix.

The actual C17 selector already admits four-query key reuse at ordinary
PP2048,8K..256K,512-row selection calls,4heads,128dimensions,ratio4,
budget512,max_blocks65600,mask_words2050. Captured/decode/speculation/other
shapes retain native selection. No new context cutoff is fitted.

This private candidate changes only ownership from four to eight adjacent
queries over each loaded key. Queries remain F32, pooled keys remain original
F16, scores remain F32, and each query retains the original FMA/reduction tree.
The complete stable rank/tie/mask function is unchanged. Production source,
runtime defaults and model files are unchanged by this preparation.

| Arm | Static packets | Function bytes | VGPR | SGPR | Scratch bytes | LDS bytes |
|---|---:|---:|---:|---:|---:|---:|
| selected_four | 2411 | 14980 | 164 | 82 | 0 | 0 |
| rebuilt_four | 2411 | 14980 | 164 | 82 | 0 | 0 |
| reuse_eight | 4603 | 28836 | 164 | 82 | 0 | 0 |

The rebuilt four-query control matches the selected object function bytes
and complete ABI/resource metadata exactly. Both new widths keep wave32,
256-thread groups and312kernarg bytes. Static instruction counts cover the
full ELF function extent; no occupancy, DRAM traffic or speed follows from them.

21,483 integer ownership/causal-bound cases pass over row counts2..1024 and
tail groups. Reversing the three generator substitutions restores the entire
production source exactly. No numerical GPU check or performance test has run.

Hypothesis: eight-query reuse halves logical key fetches and score CTA count
for full groups, at the cost of a larger instruction body. Cache transactions,
instruction-cache behavior and actual timings remain unmeasured. Do not quote
a physical bandwidth ceiling from this logical model.

Before model integration, require complete score+mark comparison at8K/32K/
128K/256K against selected four-query and native controls, every causal/tail
residue, empty rows, ties/cancellation/subnormal inputs, independent F32 oracle,
full arrays, changed-input graph replay, exact loaded images and balanced
unfiltered timing rounds. A score-only improvement cannot admit the operator.

[Stage rows](INDEXER-QUERY-REUSE8-R514-STAGES.csv).
