<!-- SPDX-License-Identifier: MIT -->
# R802: reconcile prefill costs with the selected numeric control

Later per-context decomposition: [R823](SELECTED-PREFILL-CONTEXT-COSTS-R823.md). R802 remains the historical global-average intake;no new throughput claim.

This is local CPU analysis of an already closed R785 control trace, using the
unchanged frozen trace reader and existing family rules. No new model request,
GPU profile, numerical change or throughput result is produced. Original Mini
R792 remains the sole active `.157` workload.

The exact R757 captured control executable is bound through its SHA256 and
R785's retained inventory. The complete CSV is re-read: all 128 actual chunks,
57 names, 213756 calls, counts, durations, geometry records and interval totals
match the saved case review. Prefill excludes the one diagnostic decode step.
All kernel duration is classified. Analysis exits 0 in 2.34 seconds; observed
local CPU peak is 63.25 C, below the 98 C local analysis bound.

R785's original whole-window reviewer and driver exits remain 1. Its successful
control-case review, separate corrected CPU review and independent retirement
are distinct records; this intake does not rewrite the original failure.
The unselected R784 candidate is not used as the current control.

## Selected-control instrumented costs

These are averages across 128 complete chunk2048 intervals over physical256K,
not first-2K costs or canonical PP/TG rates. No MTP is used in this trace.

| Family | Kernel ms/chunk | Share | Calls/chunk |
| --- | ---: | ---: | ---: |
| routed experts and preparation | 373.910851 | 25.2132% | 288 |
| attention and indexer | 311.554784 | 21.0085% | 143.15625 |
| dense Q8/F16 matrix projection | 305.171346 | 20.5781% | 218 |
| HC projection and mixing | 304.343644 | 20.5222% | 292 |
| GDN and PLE recurrent state | 121.526151 | 8.1946% | 257 |
| Q8 and small dense projection | 49.885575 | 3.3638% | 84.90625 |
| normalization | 5.213971 | 0.3516% | 17.90625 |
| Q8 activation quantization | 5.041972 | 0.3400% | 25 |
| expert router | 3.162043 | 0.2132% | 48 |
| activation and casts | 1.354338 | 0.0913% | 4 |
| expert counts and combine | 0.809816 | 0.0546% | 49 |
| embedding | 0.571505 | 0.0385% | 1 |
| runtime buffer operations | 0.448067 | 0.0302% | 242 |

The four largest families account for 87.3220% of instrumented kernel time.
The largest individual entries include late attention 164.469326 ms/chunk,
SSM dense projection 149.622449, routed Q2 down 143.682726, routed IQ2 direct
commit 133.617640 and HC down 88.272674. Their tensor formats, resources and
existing negative variants still require the corresponding source/ISA and
complete-operator records; duration alone does not identify an instruction,
occupancy or physical bandwidth bottleneck.

Kernel sum is 189823240005 ns, union 189823239829 ns, instrumented span
191552626518 ns, gap 1729386689 ns and overlap 176 ns. The signed accounting
identity closes exactly. Profile gaps are not measured production scheduler
overhead or a speedup opportunity by themselves.

## Keep historical references separate

The old `CURRENT.json` priority pointer named selected R406/R407 traces. The
R629 table belongs to R627 and R669 to R654. R759 is a useful complete family
intake, but its retained analysis and displayed control table identify the
then-selected R718; its other arm contains the R757 candidate. Those records
are preserved, rather than relabeled as current measurements. This intake
updates only the live priority pointer to the exact R757 control in R785.

Reuse these closed profiles before admitting another profile. The prepared
generic-Q8 CU operator remains an ordinary-AR hypothesis; its separate decode
cost is [R786](Q8-GENERIC-CU-PREPARATION-R786.md). It is not a solution for the
largest prefill families. Actual private HIP build/operator validation waits
for Mini release through the existing [R801 method](Q8-GENERIC-CU-BUILD-METHOD-R801.md).
Do not repeat unchanged HC, SSM, routed or attention negatives listed in
[the experiment index](LATEST-EXPERIMENT-TESTS.md). The 2300 PP / 37 ordinary-AR
objective remains open; no selected default or future GPU grant changes.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r802-current-selected-prefill-reconciliation/`.
`analysis.json` binds every source/input SHA and retains all family/kernel
rows; `families.csv` is the compact table. Full traces remain local evidence.
