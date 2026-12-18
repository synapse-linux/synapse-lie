<!-- SPDX-License-Identifier: MIT -->
# Q4 routed projections under fixed decode histories

G01.B, ECO-P0-02/05. In the [earlier control](../README.md) extending
the expert path beyond 8K changed the seventh choice at 14K. Which
part matters? This crossover changes the gate/up pair and the down
projection independently during ordinary prompt calls. All four arms
use the same decoder, tokens and earlier prefill path. No default changes.

## How to read the result

On December 17 the original Halo Q4 C1 AR benchmark traversed nine
2,048-token frontiers through 18K, context capacity 262,273, YaRN2,
no serving cache. At each frontier we observed seven target score
vectors **before** forcing the retained IDs. See [the command builder](cross_review.py).
Snapshot restoration keeps the effect of prior prompt chunks. Relative
to the original late path, all 28 earlier vectors per arm match. Both
endpoints reproduce all 63 vector hashes from the earlier control.
The six IDs preceding the 14K decision were 11, 198, 11, 198, 11, 198.

| Change beyond 8K | Logit 11 minus 248068 at 14K | Winner | Changed winners / 35 | Down error | Router-weighted error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | +2.161860 | 11 | 0 | 1.249697% | 0.841262% |
| Gate/up | +0.072769 | 11 | 4 | 0.961981% | 0.710952% |
| Down | +0.224381 | 11 | 1 | 0.809759% | 0.471746% |
| Both | −0.321753 | 248068 | 7 | 0.055639% | 0.030138% |

Each single switch narrows the margin. Only the combination reverses
it on this history. The interaction (both − gate − down + neither)
is +1.542957 logits, so adding the two isolated shifts would overstate
the combined shift. These are 35 late decisions on a fixed stream per
arm. Their match counts measure sensitivity to the original trajectory.
They cannot grade new answers or identify the first downstream layer
that would change the winner on its own.

The last two columns concern the first affected chunk only. At layer
zero of the fifth chunk (8K → 10K), all 2,048 input vectors, 20,480
expert assignments and routing scores have identical hashes. The middle
buffer matches across each pair having the same gate. A change to down
then changes the output in each pair. The [local oracle](../../../../experts/projection.py)
checks the final row against the 30 original GGUF slices for its ten
experts. The errors are relative L2 against the F64 projection of those
stored weights, first over the ten concatenated outputs and then over
their weighted sum before shared experts and HC. The middle error falls
from 0.879373% to 0.060347% on the wide gate. The two crossed outputs
agree with the corresponding operand-conversion predictions within
0.00001% relative to the reference norm. This evidence concerns one
row. It cannot certify full-model accuracy, general task quality or speed.

## Boundaries and replay

[Host generation](factor.py) requires a pinned composed source, delegates
row capture to the existing observer and emits private files outside the
provider. The gate-only control widens the F16 middle before the original
projection. The down-only control narrows the original F32 middle for
the wide MXFP4 projection. Never time the casts and synchronizing copies
as an optimization. The first relink reordered the HIP section and failed
the binary check. Substituting the member in a temporary archive preserved
the original 40,613,616-byte HIP section exactly. Only that build ran.
For each arm the observer checks layer order on five late chunks, all
240 host paths and the submitted wide-down calls. Hashes of the resulting
data check execution effects. This is separate from an ISA profile.

Local scope `evidence/g01-q4-projection-20261217-r1` contains the build
and link receipts, generated host, runner, plan, 42 hashed artifacts,
closure and external checks. The provider pin is `170342c0c`.
On the retained checkout with those inputs, run the following from the
unified tree. The first command only needs host fixtures. The second
also requires NumPy (tested with 2.4.6), the original Q4 GGUF and parent evidence. Neither launches
a GPU job.

```sh
r=tools/qualification/row-backing/residency/late/profile
i=$r/integrated
c=$i/choices/components
export PYTHONPATH="$c:$i/choices:$i/shared:$i:$r:$r/experts:tools/qualification/qwen-mtp-confidence"
python3 -B -m unittest discover -s "$c/projection"
bash evidence/g01-q4-projection-20261217-r1/restart.sh
```

The [natural-stop follow-up](natural/README.md) passed both 14K chat
tasks with identical outputs. Keep the automatic cutoff at 8K while
testing more varied tasks before deciding on a longer horizon.
Retain beneficial prompt choices independently of decode timing.
