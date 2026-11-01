<!-- SPDX-License-Identifier: MIT -->
# R703: current ordinary-decode Q8 shapes and source-byte pricing

CPU-only analysis of both closed, hash-verified R701 traces and their existing
C17 reached-dispatch catalogs. No new model request, GPU build, benchmark or
candidate is introduced by this source intake. It was recorded while R702
was active. R702 has since closed with mixed model evidence. The proposed
kernel is now implemented in [R704](Q8-FIXED6144-PREPARATION-R704.md), with
GPU qualification still open. Normal R654 remains selected and MTP
optimization stays paused.

The C17 host catalog is not GPU-launch proof by itself. Here its per-shape
counts and route masks also reconcile with the selected GPU symbols, complete
trace geometry and call counts in the same process. The two arms have the
same20 reached-shape rows in total. The divisor is one actually observed
decode step, independently counted from Embed, not the separate TG128 test.

## Current reached work

| Q8 path | Calls/step | Original logical weight bytes/step | OFF kernel ms/step | ON kernel ms/step |
|---|---:|---:|---:|---:|
| Specialized K2560, two waves | 48 | 2038824960 | 8.821373 | 8.827254 |
| Generic, one wave | 122 | 941424640 | 4.437160 | 4.447646 |
| Planar vocabulary, one wave | 1 | 675430400 | 2.856686 | 2.865006 |

The generic path is not covered by the existing K2560 cooperative admission.
It has no CTA barrier in its current selected one-wave specialization. A
blanket removal of block synchronization cannot optimize a barrier absent
from this path. The specialized K2560 path retains its own one-barrier,
two-wave product/scale reduction; earlier transport negatives remain separate.

## Generic shapes from the reached C17 catalog

| Actual roles | M | K | Calls/step | Original weight bytes/step |
|---|---:|---:|---:|---:|
| SSM output and attention output | 2560 | 6144 | 48 | 802160640 |
| Shared down | 2560 | 640 | 48 | 83558400 |
| PLE value | 2560 | 2560 | 1 | 6963200 |
| PLE key | 10240 | 2560 | 1 | 27852800 |
| Indexer query | 512 | 2560 | 12 | 16711680 |
| Indexer key | 128 | 2560 | 12 | 4177920 |

The48 K6144 calls represent85.207101% of this generic path's logical weight
bytes. That is a source-work concentration, not85% of its measured time.
All97 M2560 calls share the same generic symbol/geometry and total4.154971ms
in OFF; the saved trace does not resolve their three K values separately.
The other groups are M10240:0.131596ms, M512:0.096156ms and M128:0.054437ms.
Do not assign the entire4.154971ms to K6144 or fit a speedup from byte share.

An additional CPU-only source-order interpretation joins GDN/attention output
markers, router boundaries, paired shared-gate markers and the PLE key/value
order to the reached catalog. All selected markers and97 M2560 events share
one queue in each saved profile. Their sum exactly recovers the original
M2560 interval total. This interpretation assigns the following intervals:

| Source-order role | K | Calls/step | OFF ms | ON ms |
|---|---:|---:|---:|---:|
| SSM/attention output | 6144 | 48 | 3.637345 | 3.635866 |
| Shared down | 640 | 48 | 0.481547 | 0.491988 |
| PLE value | 2560 | 1 | 0.036079 | 0.036839 |

This is an inference from retained provider source and trace order, without
direct kernel-argument capture or a verified identity of the compiled C++
object. It does not remove the geometry-only ambiguity above or establish a
new performance gain. Four altered event sequences per arm (missing projection
marker, router, PLE key, or mixed queue) are rejected. Use the interpretation
to focus the next fixed-operand hypothesis; actual candidate selection,
numerics and operator/model measurements remain required.
[Every inferred association](Q8-CURRENT-SHAPE-PRICE-R703-SOURCE-ORDER.csv).

The arithmetic is `weight_bytes = M * (K / 32) * 34`: original Q8_0 holds
32 signed8 codes and one original16-bit scale. Q8_1 input use is `(K/32)*36`;
its padded allocation is recorded separately, notably for K640. Outputs are
F32. No new quantization, F32-to-F16 conversion or representation change occurs.

Dividing these logical weight bytes by kernel intervals gives212.168,
231.123 and236.438 GB/s for generic, cooperative and vocabulary OFF paths.
These are logical-source ratios, not physical DRAM counters or measured
hardware ceilings. They cannot prove bandwidth saturation or set a tok/s
limit. Paired gate and other small non-Q8 bodies in the larger family remain
outside this byte price; the full family's bandwidth verdict is unverified.

## Next distinct hypothesis

The unimplemented candidate envelope is original Q8_0, ordinary AR rows1,
M2560/K6144. Test fixed-K loop/address specialization while preserving the
original dot products, scale application, F32 update order and wave butterfly.
Keep the generic fallback for every other envelope, prefill and MTP. This is
not a repeat of the K2560 transport variants and has no performance prediction.
Inspect emitted code and numerical invariants before any admitted GPU test.

This source intake started no new window. The then-pending R702 full-context
gate is now completed, with no group8 normal promotion. Static eligibility, implemented source, actual selection, numerics,
operator timing and model benefit remain distinct requirements.

[Every reached shape in both arms](Q8-CURRENT-SHAPE-PRICE-R703.csv).
[Source receipt](../../../../../development/validation/qwen-current-q8-shape-price-r703-2026-11-01.json).
[Underlying actual model test and all kernel/family rows](SSM-GROUP8-MODEL8K-R701.md).
