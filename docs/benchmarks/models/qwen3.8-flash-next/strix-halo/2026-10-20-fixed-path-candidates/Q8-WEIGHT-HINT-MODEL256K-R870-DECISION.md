<!-- SPDX-License-Identifier: MIT -->
# Q8 weight hint: positive AR result, normal delivery pending

The complete R870 canonical comparison qualifies a small ordinary-AR benefit:
all128 context points improve in both order pairs, from+0.240081% to+0.461049%.
Retain this improvement for shared normal-delivery integration; no arbitrary
minimum gain threshold discards it. The normal default has not changed.

| Context | Control PP | Hint PP | PP delta | Control AR | Hint AR | AR delta | AR faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1711.921 | 1709.589 | -0.1362% | 27.79866 | 27.90926 | +0.3979% | 2/2 |
| 4096 | 1607.391 | 1606.821 | -0.0354% | 27.76312 | 27.88182 | +0.4275% | 2/2 |
| 6144 | 1582.283 | 1579.614 | -0.1687% | 27.79819 | 27.92152 | +0.4437% | 2/2 |
| 8192 | 1575.058 | 1575.697 | +0.0406% | 27.79733 | 27.90154 | +0.3749% | 2/2 |
| 16384 | 1536.075 | 1535.840 | -0.0153% | 27.73805 | 27.85212 | +0.4112% | 2/2 |
| 32768 | 1499.259 | 1499.793 | +0.0357% | 27.58950 | 27.70763 | +0.4282% | 2/2 |
| 65536 | 1460.035 | 1459.295 | -0.0507% | 27.27247 | 27.38183 | +0.4010% | 2/2 |
| 131072 | 1391.532 | 1391.321 | -0.0152% | 26.63149 | 26.73158 | +0.3759% | 2/2 |
| 196608 | 1343.133 | 1342.851 | -0.0210% | 26.00710 | 26.10613 | +0.3808% | 2/2 |
| 262144 | 1291.183 | 1290.577 | -0.0469% | 25.44629 | 25.51370 | +0.2649% | 2/2 |

The unchanged prefill dispatch has mixed guard timings:18cells improve in both
pairs,34worsen in both,and76have opposing signs. Pointwise PP deltas span
-0.221076% to+0.298044%. These observations are retained, not converted into
a prefill gain or silently discarded. Their cause is not isolated by this run.
Across the heterogeneous curve, pooled PP changes-0.023333%;its order pairs
are+0.005149% and-0.051783%. That pooled number is descriptive, not a matched
context cell. Pooled AR changes+0.368366%,with both order pairs positive.

Same actual R868 executable, original Q8 weights and arithmetic; two process
warmups then unprofiled ABBA,PP2048/TG128/C1/cache0,noMTP,all2Ksteps to256K.
All768samples retained,512measured; all measured output-ID streams coincide
as diagnostics. No task-quality inference or new precision conversion.
Review,108collected hashes,exact CPU walk replay and external retirement pass.
Remote sampled CPU/GPU peaks87/83C;local publication peak86.875C.

[Complete protocol and generated report](Q8-WEIGHT-HINT-MODEL256K-R870.md).
[All128 cells and order pairs](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r870-q8-weight-hint-model256k/all-contexts.csv).
[All768 samples](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r870-q8-weight-hint-model256k/all-samples.csv).

The next step is the existing shared C17 owner/numerical leaf, with explicit
ordinary/non-MTP semantics and measured gfx1151 shapes. No separate bench/
server selector or permanent user option. Normal-link/module/caller checks
and prefill guards remain required before default promotion. Larger PP/AR
targets remain open;this incremental gain does not close them.

Strong SHA256:`ab81afa7597090ea5d32d23e5c1bcdc5d070bcdba3455e824e84e6add7ec4c5a`.
Release SHA256:`9009c963d6ed07d9c08ddb3385e59cd9122ed852a61b9a7049e9aeb6f95ab890` at`2026-11-07T17:42:41.278649+00:00`.
No owned job,waiter,reservation or future grant remains from this window.
