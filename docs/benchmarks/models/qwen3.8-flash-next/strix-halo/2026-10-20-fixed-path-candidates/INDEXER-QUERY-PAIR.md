<!-- SPDX-License-Identifier: MIT -->
# Indexer query pairs: exact, with a context-dependent benefit

R232 qualifies the private scorer and fixes the preceding fixture's stream
ordering error. The complete **score + stable top-k mark** operator improves
at8K and32K but regresses at128K. The candidate is retained for scoped model
integration; it is **not a global default**. Selected normal R223 is unchanged.

| Context | Native ms/operator | Query-pair ms/operator | Latency change | Favorable pairs |
|---|---:|---:|---:|---:|
| 8K | 0.509671 | 0.338568 | −33.571% | 12/12 |
| 32K | 0.820819 | 0.718637 | −12.449% | 12/12 |
| 128K | 2.439304 | 2.566410 | +5.211% | 0/12 |

These are synthetic operator milliseconds, **not model token rates**. At8K,
observed native/candidate ranges are0.500228–0.518623/0.331468–0.346211ms;
at32K,0.817448–0.827895/0.713478–0.730654ms; at128K,
2.413836–2.460894/2.544269–2.588224ms. All42 paired rounds are retained in
the [CSV](INDEXER-QUERY-PAIR.csv), including two declared warmups per context.
Each arm executes12 complete operators: three operand banks and four graph
replays. Ordering alternates. No slow sample or negative context is dropped.
Initialization, transfers, checks and archiving occur outside both event spans.

The existing native scorer already reuses one pooled key across four heads.
The private variant additionally reuses that key across two adjacent query
rows, with independent causal bounds. Queries and scores remain F32; keys
retain their original F16 bits. The four FMA chains, binary reduction tree,
head order and native mark kernel are unchanged. No query narrowing, changed
quantization, approximate ranking or CPU inference is introduced.

Actual selected-model traces establish512 query rows per prefill score call
and one per decode call. The fixed capacity is65,600 pooled blocks, with
ratio4, budget512 and256 threads. Query pairing changes the score grid from
512×257 to256×257; mark remains512 CTAs. Native singleton decode is separate.
There is no selected score dispatch at the first2K prefill point, so this
candidate cannot explain a2K model gain.

The compiler audit reports115→180VGPR,86→80SGPR and zero spills, private
scratch and LDS for both scorers. Sixteen static wide key-load instructions
are retained while two query instances execute. These are static counts, not
physical DRAM transactions or measured occupancy. Lower query-grid overhead,
key reuse and greater register pressure are plausible factors; no separate
per-kernel or resource-causal attribution was collected. Three context points
do not establish an unmeasured crossover or a general selector threshold.

Numerical qualification verifies56 complete score/mask array pairs over28
encoded input records, including odd rows, tails, budget crossing, bypass,
ties, cancellation and subnormal keys. An independent CPU reviewer checks
8,253 complete mask rows and172,951,380 live scores for stable ranking, with
320 F32-tree/FP64 witnesses; maximum witness error to FP64 is6.78608e-6.
Input/output guards, inactive cells and input immutability pass. Three graph
replays change queries and positions;504 timed full-array comparisons pass.
Negative controls reject matching poison, wrong masks, one-bit defects,
permuted rows/keys, changed reduction orders and malformed graph/timing logs.
Six focused host tests, including ASan/UBSan, pass separately.

The fixture links the exact selected native object. HSA loader enumeration
captures the **actual loaded** native and candidate memory-backed images;
their complete stored hashes match the frozen expected images. Four native
functions/resources remain unchanged, with one private scorer added. This
is actual synthetic launch evidence, not original-model selection evidence.

The earlier R231 failure is preserved. Its default-stream `hipMemset` could
run asynchronously against kernels on a nonblocking stream: all123,296 score
differences are poison in the native arm, with zero computed-value differences.
R232 orders fills on the execution stream before event markers. Actual device
function bytes and resource records are identical between attempts; only the
host fixture changes. Complete comparisons now pass without weakening gates.
This resolves a qualification-fixture defect, not a demonstrated product bug.

Frozen review and an identical independent CPU replay of the saved arrays
pass. All25 artifact hashes verify; full arrays remain hashed remotely.
Peak observed CPU/GPU temperatures are82.125/46.000C. Strong closure
`626b11edd7b490916ee624e61f9e0b618b34ee784caedbd91fd74d1280e70d26`;
release `eb7169cb6ad57f8f644d3dd0958f46abd7ad198be6aeb01a4bb9ca1bd06ec0e8`.
External two owned PID/group scans, empty KFD, unchanged boot/model metadata
and registry identity pass. Ports are outside this synthetic scope. Standing
original-five-FD/GLM-off waivers entail no held/released-lock claim. No owned
GPU job, waiter, reservation or future grant remains. No model inference,
model hash/change, remote build/install/tuning or task-quality test occurred.

Plan `2bca389c452b759212c3a9e213be3a10ef14953567f477973c161def041b8017`.
Derived code retains the MIT notice and Gufo source pin
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e` through the preserved native scorer.
[Complete validation](../../../../../development/validation/qwen-indexer-query-pair-2026-10-22.json).

Next: qualify a shared C17 selector using the actual phase/position envelope,
preserve mutable graph positions and native decode, then compare original-model
PP2048/TG128 through128K. Retain the two favorable component points; retain
native behavior at the measured128K negative point. Do not infer model gains
or promote an unmeasured threshold. All16 proposal families and2300PP/37AR
targets remain open; MTP optimization remains paused.
