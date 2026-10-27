<!-- SPDX-License-Identifier: MIT -->
# R458 selected ordinary-AR logical weight ledger

The seven priced groups account for 67.218% of kernel time in the retained 8K
cold-step diagnostic,66.532% at 16K and 61.507% at 256K. This prices original
fixed Q8/F16 paths using the actual selected R420 symbol/call/grid inventory;
it is not another throughput run, a new precision route or a DRAM measurement.

| Operator | Logical stored weights/step (MB) |8K kernel ms|16K kernel ms|256K kernel ms|
|---|---:|---:|---:|---:|
|SSM Q8 input stack|1604.321|6.908822|6.932823|6.950620|
|Attention Q8 input stack|434.504|1.870272|1.878513|1.870152|
|Q8 output projections|892.682|4.168053|4.189012|4.169057|
|Shared expert Q8 gate/up|167.117|0.888459|0.893379|0.884133|
|Q8 vocabulary|675.430|2.869246|2.925406|2.867127|
|HC F16 down|635.699|2.955839|2.966087|2.973998|
|HC F16 up/mix|635.699|3.191076|3.196760|3.215429|

## Evidence and interpretation

All three traces belong to selected captured binary
`385d1f48932b64816f60ff446b29786c1faba31b4696d842e144a1096d27fa28`.
Their frozen review/strong closure and R432 CSV hashes are retained. All seven
reached symbols bind uniquely to full native ELF metadata among 35 extracted
selected modules. One diagnostic decode step is derived from recorded calls,
not from the requested TG128 count of the separate unprofiled corpus walks.

The retained original descriptor catalog contains 1224 tensors. The SSM stack
is 36 pairs of Q8 tensors with K=2560 and outputs 10240+6144; the attention stack
is 12 triples with outputs 12288+512+512. Actual cooperative launch grids match
M=16384 and M=13312, 64 threads. HC has 96 layer down/up pairs plus the output pair:
97 calls each, original F16 weights. The vocabulary is original Q8 with
248320 outputs andK=2560, preserved in its lossless planar representation.

At 8K the logical weight-bytes/kernel-duration proxies are 232.21 GB/s for SSM,
232.32 for the attention stack,235.40 for vocabulary,214.17 for Q8 output,
188.10 for shared gate/up,215.07 for HC down and 199.21 for HC up/mix.
These values price a logical read of each stored weight once; physical reads
can differ through reuse, repeated lane loads and cache behavior. Operand
pointers, residency and DRAM counters were not captured. Consequently none
of these numbers is a physical ceiling or a proof that a stage is bandwidth
bound. No external or theoretical bandwidth limit is used.

Unpriced kernel time remains 11.145/11.561/14.351 ms at 8K/16K/256K;
whole-step gaps are 8.896/19.406/19.509 ms. The cold-step gaps are not the
sustained AR benchmark, launch overhead or a cause attributed to the host.
All phase sums and overlap/gap closure remain explicit.

## Next work

Use the large fixed-path costs when choosing new hypotheses. Scalar argument
removal alone does not remove these logical weight reads. Distinguish fixed
state/operand transport, redundant passes and reuse from arithmetic changes;
preserve original Q8/F16/F32 values. Price the remaining routed/state paths
before assigning them a bandwidth verdict. A physical ceiling requires new
appropriate measurements; an admitted speedup requires the unchanged matched
C1 corpus protocol. No kernel/default/MTP change or model-quality claim here.

CPU analysis exits 0 in 4.184 s, peak 80.875 C < 98 C, GPU visibility masked.
The [machine receipt](../../../../../development/validation/qwen-current-ar-fixed-byte-ledger-2026-10-27.json)
binds the inputs, seven complete metadata records and CPU result. Existing
GPU coordination is unchanged; this analysis creates no admission or future grant.
