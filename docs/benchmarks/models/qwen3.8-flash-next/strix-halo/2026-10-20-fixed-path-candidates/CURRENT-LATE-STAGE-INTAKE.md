<!-- SPDX-License-Identifier: MIT -->
# Current short/late-context kernel-cost intake

This is a CPU-only analysis of hash-verified R396diagnostic traces. It starts
no model/GPU job. The actual256Kmodel command exited0, but R396qualification
remains failed because of the preserved geometry checker limit160. A separate
source-derived315-bound postmortem validates its trace. R397requalification is
a separate window; none of its pending throughput is represented here.

Every observed PP/decode dispatch is classified; kernel-duration sums and call
counts reconcile. The four completed short-case profile span/union/gap totals
also match their frozen receipts. Prefix256K contains128sequential2048chunks;
a chunk here is not a TG128 corpus-walk performance sample. Whole-prefix
inter-chunk gaps are not attributed to individual chunk interiors.

## Prefill cost changes with context

| Physical context | HC ms | Q8 SSM ms | IQ2 gate/up ms | Q2 down ms | Attention/indexer ms | All kernels ms |
|---:|---:|---:|---:|---:|---:|---:|
|2048|308.158|153.776|211.382|149.646|44.056|1219.041|
|8192|307.900|153.100|213.272|150.451|150.895|1329.939|
|32768|309.546|157.058|214.771|143.180|224.117|1406.270|
|65536|312.013|157.613|214.570|142.850|264.531|1449.282|
|131072|313.010|158.782|215.547|143.378|339.579|1529.557|
|196608|310.264|158.720|216.087|143.954|394.529|1583.647|
|262144|315.063|166.835|227.670|149.372|475.356|1710.147|

At2K, HCowns25.28%of kernel time and Q8SSM12.61%. At256K, attention/
indexer owns27.80%, HC18.42%and Q8SSM9.76%. The currently tested lateBN128
IQ2 target is8.49%at256K; native64tail adds4.82%. These are diagnostic cost
shares, not projected gains, achieved occupancy, bandwidth ceilings or causal
explanations of unprofiled latency. F16compute is not proof of F16stored weights.

The last256Kchunk separates attention/indexer into12residual-WMMA calls
(233.567ms),48F32query score calls(160.714ms),48exact mask/rank calls
(80.735ms), and small pool/rope/state work. Native scoring and mark output
semantics retain non-negative score ordering and lowest-index ties. Do not
narrow F32queries or replace the arithmetic tree as an unmeasured shortcut.

## Ordinary AR remains a separate target

One actual decode step is independently identified by48router and48Q2down
calls over48layers. At2K, Q8dense owns41.57%(14.130ms), HC20.71%(7.042ms).
At256K, Q8dense is38.01%(14.167ms), HC18.92%(7.052ms), attention/indexer
10.88%(4.055ms). Kernel sum/span are33.994/43.034ms at2K and37.277/56.659ms
at256K. Instrumented first-step gaps are not steady TG128host scheduling costs
or a causal decode gain. Logical/physical traffic and a hardware ceiling
remain unpriced here; no throughput is derived from these single-step times.

## Retained positive indexer work still needs normal delivery

The earlier [R299float-carry result](INDEXER-CARRY-MODEL256K.md) retains a
roughly8–9ms selected-kernel saving but mixed full-model pairs and a historical
slow-reader baseline. Its positive component is not discarded. Current
`cmake/provider/Source.cmake` applies its host binding only under explicit
`LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC`; the runtime builder likewise adds
the numerical object only for that private option. The current R395/R396trace
selects native`SelectScoreKernel`, not`IndexerQueryFloatCarryScore`. The
experiment was not deleted; automatic normal delivery was never closed.
That is an existing integration/qualification gap, not proof of a removed fix.

After the current late-IQ2curve, recheck the retained exact carry against the
current original-row reader and shared C17shape/phase/client route before
proposing another scalar score variant. Preserve originalF32queries, parent
bits/rank/masks/ties, native decode/MTP/fallback and exact module provenance.
Keep accepted small gains if supported; old840t/s timings are not the current
baseline. Late mask/rank and residual-WMMA remain individually measured work
items; a score-only result does not close them. At short context the larger
HC/Q8SSM rows remain large measured cost items. These duration rows identify
contracts to inspect; byte/instruction pricing is required before selecting a
new variant or claiming a bandwidth limit. No new code/default/lease or
admission follows this intake. MTPoptimization remains paused.

[All selected role/cell statistics](CURRENT-LATE-STAGE-INTAKE.csv);
[all selected kernels, counts and p95](CURRENT-LATE-KERNEL-INTAKE.csv);
[hash/source/phase coverage record](../../../../../development/validation/qwen-current-late-stage-intake-2026-10-26.json).
