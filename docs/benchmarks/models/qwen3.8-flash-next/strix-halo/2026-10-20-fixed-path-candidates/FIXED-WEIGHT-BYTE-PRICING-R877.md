<!-- SPDX-License-Identifier: MIT -->
# R877: tensor-priced fixed-path costs in the retained AR profile

CPU-only repricing of the closed R842 native control profile at8K/TG4. This is
not a new normal-build, Mini/MTP or unprofiled throughput measurement. Original
Q8_0 weights and both F16 HC matrices are priced from the retained tensor
inventory, with actual reached shapes and call multiplicities.

**Six reached kernel names cover ten priced tensor roles and67.7509% of this
profile's AR kernel time.** That is not the number of kernels in the binary.
The remaining32.2491% is explicitly retained as unpriced operator time, not
hidden in an unknown family or assigned an assumed byte count.

| Reached weight role | Original matrices | Logical MB/forward | Kernel ms/forward | Logical weight GB/s |
| --- | ---: | ---: | ---: | ---: |
| SSM stacked input, Q8_0 | 72 | 1604.321 | 6.852722 | 234.114 |
| Output/shared-down/PLE-value, Q8_0 | 97 | 892.682 | 4.178092 | 213.658 |
| HC-up weights, F16 | 97 | 635.699 | 3.221786 | 197.313 |
| HC-down weights, F16 | 97 | 635.699 | 2.966722 | 214.277 |
| Vocabulary, lossless Q8 planes | 1 | 675.430 | 2.858577 | 236.282 |
| Attention stacked input, Q8_0 | 36 | 434.504 | 1.857192 | 233.957 |
| Shared gate/up pair, Q8_0 | 96 | 167.117 | 0.886597 | 188.493 |
| PLE key, Q8_0 | 1 | 27.853 | 0.143356 | 194.291 |
| Indexer query projection, Q8_0 | 12 | 16.712 | 0.097757 | 170.951 |
| Indexer key projection, Q8_0 | 12 | 4.178 | 0.056628 | 73.778 |

MB and GB are decimal. The last column divides unique logical stored weight
bytes by profiled kernel duration; **it is not measured DRAM traffic or an
independently calibrated bandwidth ceiling**. Inputs, outputs, repeated loads,
state traffic and extra fused-operator operands are not fully priced. In
particular, HC-up/mix does more work than reading its up matrix. These rates
must not exclude a candidate or be used to declare the37 ordinary-AR target
impossible. No saturation or bandwidth-bound classification is established.

All327 target Q8 matrices total3,822,796,800 logical bytes per forward. The
194 HC up/down matrices add1,271,398,400 bytes. Combined weight footprint:
5,094,195,200 bytes, not an estimate from an approximate active-parameter label.
Other F16/F32/BF16 operators, routed experts, KV and recurrent state remain
outside this byte total. This is not a complete-model bytes/token equation.

## Checks and provenance

- The token divisor is derived twice:192 router calls/48 layers and144 GDN
  calls/36 layers both give four actual forwards. Vocabulary4,HC388 and all
  Q8 shape-specific counts independently agree. TG4 is not presented as TG128.
- All327 Q8 names appear exactly once. The original code8/block34-per32-price
  agrees with each tensor's actual logical/padded span and8.5bpw. Both97-matrix
  HC groups independently agree with F16/16bpw. No weights are read, converted,
  narrowed or requantized by this analysis.
- The original normalized inventory retains tensor-table SHA256
  `d536904a508ba32bab46c137e02e4e8312f50ccb1955150c91c3a8ebe76a0579`.
  That upstream table payload is not rehashed here. Both retained model plans
  agree on path, bytes, inode, mtime and ctime; their device numbers differ
  (53/52) across the recorded scopes. This is metadata binding, not a new full
  model hash or fresh target observation.
- The exact R842 raw trace and saved independent review rehash to its strong
  receipt; the qualified TG4 phase reader reproduces the saved proof. Census,
  geometry and interval arithmetic agree with the independent partition.
  Priced23.119428ms plus unpriced11.004739ms exactly close34.124167ms of kernel
  time per actual forward. This is not the entire client-step duration.
- A second reader independently sums bytes/durations/CSV values and closes
  them against the earlier R844 family table. A separate cardinality check
  binds all six actual names and their ten observed shape/role cases.
- Sixteen wrong-evidence controls refuse altered byte widths/spans/groups,
  duplicate tensors, wrong call/forward multiplicities, geometry and intervals.
  An exploratory use of the old TG1-only partitioner fails on this TG4 trace;
  no prices are published from it. Its refusal is preserved and the qualified
  TG4 oracle is used instead. The old TG1 helper is unchanged.

The guarded analysis passes with CPU peak55.625 C below98 C; the independent
readers also pass. GPU visibility is masked. All originals and source/input
hashes remain unchanged. No new hardware run, counter claim or model speedup
is introduced.

## Consequence for the existing queue

The small measured Q8 weight-hint benefit still proceeds through its pending
normal R874 build and R876 actual-route/MTP-exclusion/PP-AR gates. These byte
rates neither replace those gates nor justify another equivalent load trial.
The generic Q8 name serves several different roles/shapes; a future change
must identify the concrete one and preserve unsupported fallbacks.

Prefill remains a separate regime: R844's own PP table, including its large
dense/HC and routed costs and long-context attention growth, determines that
queue. This AR ledger cannot predict a PP gain. No new numerical axis or
format change is selected here; larger PP/ordinary-AR targets remain open.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r877-tensor-priced-fixed-path-audit/`.
`analysis.json` SHA256
`4119d31a01b6e7722e146ea5cc2634538952982528664a9d75efcc3c094ab3fb`;
`verification.json`, `fixed-kernel-cardinality.json` and
`priced-fixed-roles.csv` retain the complete sums, actual names and original
tensor membership. No raw trace, model payload, executable or object is added.
