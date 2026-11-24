<!-- SPDX-License-Identifier: MIT -->
# R735: existing early/late envelopes and final decision

The full original-model comparison is complete and negative for prefill:
1398.563002 to1397.040264tok/s,-0.108879%.
AB-0.164325% and BA-0.053372% both lose. Keep normalR718.

The early/late groups below come from the existing traced kernel predicate,
fixed before this experiment. The unchanged dense2K point is separate;it does
not select the candidate. No threshold is selected from observed winning rows.

| Existing envelope | Contexts | Control PP tok/s | Candidate PP tok/s | PP change | AB | BA |
|---|---:|---:|---:|---:|---:|---:|
| unchanged_dense | 1 | 1711.012707 | 1713.499435 | +0.145337% | +0.408196% | -0.117169% |
| existing_early_variant | 31 | 1506.364004 | 1504.681685 | -0.111681% | -0.092838% | -0.130535% |
| existing_late_variant | 96 | 1364.436649 | 1362.933511 | -0.110165% | -0.189966% | -0.030266% |

Active early contexts are4K..64K;active late contexts are66K..256K. Both lose
in both orders. The three individual PP contexts positive in both pairs are
20K,204K and220K;they remain in the complete result as scoped evidence,without
admitting a fitted selector. The unchanged dense2K mean is positive but its
order signs oppose,so it supplies no evidence for this attention specialization.

The grouping exactly partitions all128frontiers and both phases' summed times.
`existing-envelope-analysis.json` under the R735 evidence directory binds every
group to the independently verified result,review and analyzer. It neither
changes the frozen full-curve decision nor creates a new model test.

The diagnostic pair has all127 sparse attention chunk totals slower,plus
positive time in unchanged kernels. Signed target/other/kernel/gap/overlap/span
closure is exact. That counterevidence agrees in direction with the unprofiled
PP loss,but does not establish its magnitude or a clock/cache/bandwidth cause.
Unchanged AR dispatch has a small positive aggregate and opposing order signs;
no AR optimization is inferred.

All8commands/review,147hashes,768full output streams,loaded images,exact saved
CPU replay,independent publication verification and two retirement scans pass.
The numerical and model-functional gates are complete;the performance decision
is negative. Quality is not assessed,normalR718 remains selected,MTPpaused,
PP2300/ordinaryAR37 remain open. No new GPU scope is launched by this review.

[Complete model curve](ATTENTION-CHUNK2048-MODEL256K-R735.md).
[Every measured/warmup sample](ATTENTION-CHUNK2048-MODEL256K-R735-SAMPLES.csv).
[Previously selected normal artifact](ATTENTION-TAGGED-NORMAL-MODEL256K-R720-ADMISSION.md).
