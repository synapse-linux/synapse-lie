<!-- SPDX-License-Identifier: MIT -->
# SSM output-tile and K-stage ablation — R489

Keep the native SSM in normal R482. Both smaller-tile implementations pass
complete GPU numerics but regress full projection-plus-convolution latency.
The larger K stage does help against its matched smaller-tile BK2control;
that favorable ablation is preserved,not misreported as a native/model gain.
No normal caller/default,model PP/TG,precision or paused-MTP change follows.

## Complete numerical and runtime qualification

Three comparison processes each pass11cases at seven row counts,22complete
projection/convolution array pairs,44encoded FP64 witness records,19binding
refusals,three changed-input replays and48timed full-array checks. Across
processes:66full pairs and144timed checks. All retained arrays are identical
across all three comparisons;all three full gzip archives have the same hash.
Required finite writes,poisoned untouched raw interiors,guards,tails,history
and original codes/scales/inputs all pass. Each numerical oracle retains its
original AST,including22one-bit rejection controls per comparison.

There are44case/sample witness IDs but28distinct encoded Q8/input pairs,
repeated in the three comparisons. Frozen legacy labels`unique_case_shapes`
and`unique_FP64_witness_records`name IDs,not distinct row/operand payloads;
actual coverage is seven row counts and28distinct encoded witness pairs.
This clarification changes no frozen byte,FP64 tolerance or numerical gate.
Native/private parity does not establish original-F32 model or task quality.

All nine actual graphs,48kernel nodes,456raw host argument values and39edges
pass. Exact function names,all12projection arguments,both full160-byte ABIs,
72zero attention bytes,borrowed pointers and native boundary are checked.
Every loaded HSA image matches the complete26-function audited module,with
24native bodies/full metadata unchanged. The matched BK2/BK4process actually
launches the two private entries; it is not an unselected-sibling comparison.

## Complete-operator timing

Same-process AB/BA pairs with three distinct weight banks/three full operators
per event interval,eight equal conditioning graph replays per arm outside
those events,eight pairs with two declared warmups and all six measured pairs.
Every timed full output matches retained references. Copies,host checks,
archives and graph construction are outside timing. These are operator ms,
not model PP/TG;positive delta means slower.

| Comparison | Order | Control ms/operator | Candidate ms/operator | Latency delta | Faster pairs |
|---|---|---:|---:|---:|---:|
| native-bk2 | all | 4.859745661 | 9.706698100 | +99.7368% | 0/6 |
| native-bk2 | AB | 4.891617989 | 9.664168244 | +97.5659% | 0/3 |
| native-bk2 | BA | 4.827873333 | 9.749227956 | +101.9363% | 0/3 |
| native-bk4 | all | 4.884567250 | 7.617573528 | +55.9519% | 0/6 |
| native-bk4 | AB | 4.913684200 | 7.630317689 | +55.2871% | 0/3 |
| native-bk4 | BA | 4.855450300 | 7.604829367 | +56.6246% | 0/3 |
| bk2-bk4 | all | 9.578837072 | 7.674703067 | -19.8786% | 6/6 |
| bk2-bk4 | AB | 9.558788511 | 7.639552856 | -20.0782% | 3/3 |
| bk2-bk4 | BA | 9.598885633 | 7.709853278 | -19.6797% | 3/3 |

Native controls remain separate for their distinct processes. Both smaller
tiles double source-addressed global operands and decode work. The BK2small
tile quadruples source loop CTA barriers;BK4halves that versus matched BK2,
but still doubles native. Static per-CTA packet/accumulator reductions did
not imply less whole-operator work. These priced costs agree with the adverse
result but are not dynamic transaction,occupancy or clock-normalized causal
measurements. No physical DRAM ceiling is claimed.

The K-stage ablation is favorable in all six pairs and both orders,while the
whole smaller-tile design remains slower. A distinct future larger-K design
must keep native useful-output reuse or otherwise price its extra operands;
do not retry these unchanged small tiles or benchmark them on the model.

[Every warm/measured sample](SSM-SMALL-TILE-R489-SAMPLES.csv).
[All order strata and ranges](SSM-SMALL-TILE-R489-TIMES.csv).
[Frozen protocol](SSM-SMALL-TILE-R489-PLAN.md).
[Source/ISA work budgets](SSM-SMALL-TILE-PREPARATION-R487.md).

## Closure and exact CPU replay

Run`lie-ssm-small-tile-20261027-r489`,plan`3a409d23c7d488e13ef0eadc7d36b6434e9f89b6426a1919ebcf90bcf17385b0`,
source commit`689b4d201df2f41fa6c6bd6c182c97c9df686d5d`. Admitted2026-10-27T22:25:10.439254+00:00,
supervisor130281/start54107575.
All three fixtures,frozen reviewer,keeper/SSH/driver,collection,external checker
and independent post-release CPU replay exit0. Driver duration116.078s.
Strong`adff7e5a906bdba15c0d60ea131e59651eb51431b741da5e57eaef2b4355e579`;release`721590c9f6a8072dbbd13f97bf77cc60d8499adbe87c8f05278a8fed35b1905f`,
at2026-10-27T22:26:59.211494+00:00.

All80inventory hashes verify:77metadata/code files locally and three complete
1,462,789,143-byte gzip archives remotely. Raw SHA256
`d21d8ebe2186e10c59bf6375e6cf526dcc2fe65e10b9e2343877c734a88427a3`. Each layout is4,800,633,024uncompressed
bytes;no raw archive is claimed copied locally. GPU-masked independent CPU
replay rehashes every artifact,rereads all three archives and exactly reproduces
the frozen review. Two external owned PID/start/group scans and KFD are empty;
boot/model stat and registry tail match. Ports were not configured or checked.
CPU/GPU peaks79.750/66.000C. Standing leases=[]/owner-waived-five-fds;
no waived lock was operated. No owned GPU job,transfer or future grant remains.
Normal R482artifacts are unchanged;2300PP/37AR remain open.
