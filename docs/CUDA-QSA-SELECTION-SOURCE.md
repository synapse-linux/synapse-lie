<!-- SPDX-License-Identifier: MIT -->
# QSA parallel integer selection source conversion

Following `276f3c1d`, the long-row selector now translates the original parallel
histogram digit selection rather than scanning bins on one thread. Its common
integer sum, prefix and maximum helpers also use parallel warp trees for the
cross-warp stage. This is an uncompiled source increment. Configuration, builds,
preparation, tests and GPU/model execution remain postponed by owner instruction.

## Original algorithm and native mapping

Reference is the complete TensorFold v0.6.1 `attention.py` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, specifically `_select_tiles`,
`_select`, `_block_keys` and `_launch_select`.

After every original radix-byte histogram, all256 digits participate in:

```
atleast = sum(hist) - cumsum(hist) + hist
d = max(where(atleast >= need, digits, -1))
need -= sum(where(digits > d, hist, 0))
cut |= uint64(d) << shift
```

Native `select_digit` computes those same integer operations in parallel.
Threads0..255 own the256 histogram bins; higher threads in the existing
512-thread variant contribute zero. Candidate `d+1` uses zero for the original
`-1` sentinel, preserving the unsigned maximum's order. Each valid pass has a
positive rank and enough matching keys, so the winning digit is a real bin.

The native shared cutoff retains all leading bytes at their original positions,
using OR with `digit<<shift`, rather than appending bytes to a compact prefix.
Leading-key comparisons now use the original full-prefix right shifts. Native
cut storage remains U32 because ordered F32 keys occupy exactly32 bits;
comparison shifts explicitly promote to U64, as the original `_block_keys` does.

| Helper | Current native parallel stages |
|---|---|
| Sum | Warp XOR tree, shared warp totals, replicated cross-warp XOR tree. |
| Inclusive prefix | Warp up-shuffle scan, shared warp totals, replicated scan of those totals, broadcast total/prior-warp prefix. |
| Maximum | Warp XOR maximum, shared warp maxima, replicated cross-warp XOR maximum. |

Shared warp slots remain the existing16 entries. Each helper publishes its
writers with a CTA barrier and retires all readers before the next helper
overwrites the slots. Integer counts are bounded by the validated score extent;
this source change introduces no wider extent or floating-point reduction.
Native reduction layout and sentinel encoding are explicit mappings, not a
claim of identical compiler instructions or physical threads-to-register layout.
The digit stage now has the three helper publish/retire barrier pairs and its
final cutoff-publish barrier; the preceding serial stage had one final barrier.
That follows the explicit parallel source composition, with performance and
actual original generated synchronization still unaccepted.

## Complete path and preserved contracts

The same source serves actual serial/prompt/storage and multistream attention
through their existing guarded QSA enqueue. Launch policy stays: register keys
and33 halvings through32768 launch blocks; otherwise four radix-byte passes,
TB4096/256 threads for rows>=64 or TB8192/512 threads below. Ordered listing,
lower-ID score ties, signed-zero key ordering, TOP early stop, incomplete tail,
generic admitted ratio/budget and selected ratio4/TOP512/IDW2052 stay.

Small-row cutoff sums and both listing paths also reach the common parallel
sum/prefix helpers. Their producer placement and loop boundaries stay. Histogram
construction retains existing warp-aggregated native shared atomics; exact
original histogram lowering remains an installed/generated acceptance gate.

The existing `Shared` declaration, public ABI/State, fault contract, status/span
loans and streams stay. No allocation, HOST worker, GPU launch or C17 reactive
scheduling change is introduced. Historical original/native qualification
receipts retain their source identities and do not qualify this increment.

Current integer results/order/guards, shared hazards, generated layout/resources,
graph replay, whole-model identity and matched long-context performance remain
deferred. There is no measured gain or whole-engine parity claim.

[Source derivation](../third_party/tensorfold-qsa-selection-source-audit.json).
[Conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
