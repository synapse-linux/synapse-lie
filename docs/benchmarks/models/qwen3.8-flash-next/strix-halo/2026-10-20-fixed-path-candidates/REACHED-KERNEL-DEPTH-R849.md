<!-- SPDX-License-Identifier: MIT -->
# Reached compiled-kernel depth and remaining cost: R849

This local CPU audit extends the three-operator R844 inspection to the union
of kernels reached by the closed R842 OFF profiles. It uses the exact saved
R840 captured binary and all40 SHA-verified embedded images. No remote command,
GPU runtime, model payload read, rebuild, optimization admission or new model
timing is performed. The separately admitted original Mini R848 continues.

## Coverage and actual specialization

The40 compiled images contain1253 metadata entries with1058 unique demangled
names. The two saved OFF traces reach73 names across prefill and ordinary AR.
**71 map uniquely to retained compiled functions**; all71 complete functions,
metadata blocks, descriptors and observed launch bounds independently replay.
The remaining two are runtime `copyBuffer` and `fillBufferAligned` entries,
whose own code objects are not available in this retained image catalog.

The matched entries cover99.96726% of prefill kernel duration and99.93700% of
the four-forward8K AR profile. The uncovered durations remain explicitly
62430976ns over the128 prefill chunks and85998ns over the four AR forwards.
No missing name is counted as covered or assigned zero cost. Recorded runtime
loaded-image identities cover only the diagnostic indexer targets; the other
joins bind the exact linked image and observed function name. They do not
establish a separately captured runtime module hash for every operator.

The reached own subset has65 operator bases and71 variants.61 bases have one
reached variant; the largest has four. This describes these actual shapes and
routes, not all compiled alternatives or proof that unused variants are
eligible. Kernel counts alone neither establish missing imports nor speed.

- Used VGPR counts range from3 to256. All71 report zero private-segment scratch
  and zero SGPR/VGPR spill counts. This is compiler metadata, not a measurement
  of dynamic memory traffic or physical occupancy.
- 38 entries declare static LDS.70 use wave32; one Q8 blocked-WMMA entry uses
  wave64. A universal wave32 assertion would incorrectly reject that real entry.
- Kernarg bytes have median288,p90=336,max416. Explicit metadata argument count
  has median8,max16. The total includes hidden ABI arguments/padding where
  present; it must not be interpreted as that many bytes of model decisions.
- Actual observed workgroups are retained separately from metadata maximum
  bounds. A declared1024 maximum does not mean that1024threads were launched.

## Remaining measured operator cost

The following are **saved profiled kernel milliseconds**, not new throughput
measurements. Prefill averages include all128 PP2048 context frontiers through
256K; AR averages divide the separately observed four8K forwards by four.

| Reached operator | PP ms/chunk, mean of128 | Used VGPR | LDS bytes | Kernarg bytes |
| --- | ---: | ---: | ---: | ---: |
| Tagged attention QK |165.407|215|29744|328|
| SSM fixed-grid input projection |150.698|211|49152|160|
| Routed Q2 half-storage down |144.313|96|18560|96|
| Routed IQ2 direct-commit |134.514|142|25728|96|
| HC-down |88.876|138|50688|32|
| GDN row-split |83.060|120|10400|52|

The full six-context ranking includes every kernel, not only these rows. At2K,
Q2 routed down149.803ms and SSM146.468ms lead; at256K, tagged attention230.404ms,
SSM158.072ms and Q2 routed down148.954ms lead. Long-context attention growth
and the large fixed cost are distinct optimization problems.

| Ordinary AR operator,8K | ms/forward | Used VGPR | Kernarg bytes |
| --- | ---: | ---: | ---: |
| Fixed Q8 CU matvec |8.710|36|24|
| Other Q8 matvec |4.476|14|48|
| HC scalar up/mix |3.222|44|56|
| HC-down F16 vector |2.967|13|24|

The two Q8 matvec entries sum13.185747ms per profiled forward. The largest
already has only three borrowed pointer arguments and no compiler-reported
scratch. Removing generic host checks or counting total kernarg bytes is not
evidence of a solution for that measured device interval. Its next hypothesis
must price actual operand delivery/reuse and preserve the selected arithmetic.
No bandwidth ceiling, occupancy limit or predicted speedup is derived here.

## Consequences and remaining qualification

R845's private HC-down paired-feature implementation remains the next already
prepared numerical candidate. R847's frozen build never staged/admitted and is
deferred while the owner-requested Mini runs. It requires a fresh predecessor
and live checks after Mini release. Actual HIP resource neutrality, full GPU
arrays, changed-input graph checks and operator timing are still missing.
Only a qualified operator win can proceed to shared-core model integration and
an unprofiled canonical PP2048/TG128 comparison. The other dominant families
above remain open; one HC component cannot establish the overall2300PP/37AR
objective. No normal default changes follow from this audit.

Nine deliberate extraction faults are rejected. Attempt1 correctly stops when
LLVM prints a zero-filled alignment word as `v_illegal` beyond ELF `st_size`.
Attempt2 uses exact ELF start/stop addresses and then stops on the overbroad
wave32-only assumption. Attempt3 accepts the actual typed32/64 wave metadata
and fully byte-checks every declared function, including all return blocks.
The shared machine-code reader is unchanged; no function bytes are trimmed.
Both original failures, exact analyzer sources, logs and command exit codes
remain retained. The successful independent replay covers all71 functions.
Peak local temperature63.125C across the three analyses, below98C.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r849-reached-kernel-depth-audit/`:
`attempt3/analysis.json`, `verification.json`, `reached-kernel-depth.csv`,
`launch-and-catalog-depth.json`, `operator-variants.json`, complete private
LLVM outputs and all failed/successful thermal records. No new GPU scope,
MTP change, format narrowing, model-quality claim or future grant.
