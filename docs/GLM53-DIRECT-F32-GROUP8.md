<!-- SPDX-License-Identifier: MIT -->
# GLM F32 router eight-token grouping screen on .155

The saved original-model 256K trace assigns 103.714 GPU seconds to the
original F32 router groups, or 6.85% of its prefill kernel sum. The active
kernel reuses each immutable F32 weight over four tokens while preserving
each token's ascending F32 FMA and warp reduction. An isolated experiment
grouped eight tokens only for the original K4096/M288 router. The default
path and the Q8 K128 projections were unchanged.

Both masked gfx1151 `Release` builds exited 0. The eight-token body used
18 VGPR and no private scratch or spills, versus 20 VGPR and no spills for
the four-token body. Its static instruction count rose from 280 to 509;
this is not a dynamic work or throughput measurement. An initial non-Release
build misleadingly showed extensive spills, and the first ISA inspector
also selected a `.kd` descriptor rather than only kernels. Those failed or
ineligible outputs are retained; the corrected `Release` resource report
supersedes them.

The `.155` component used 2,048 synthetic input tokens and a 4,718,592-byte
read-only host-mapped F32 router weight, matching the model's mapping
mechanism. Every F32 output byte in each binary matched the original
per-token GPU projection. Each arm completed three warmups and nine timed
calls. The chronological group4/group8/group4 sequence gave:

| Arm | Median call, ms | Change of group8 against arm |
| --- | ---: | ---: |
| First group4 | 17.953 | −7.629% |
| Group8 | 16.583 | — |
| Group4 recheck | 16.524 | **+0.361% slower** |

The first control drifted. Group8 failed the
[frozen screen](../config/glm53-direct-f32-group8-screen-contract.json), which required
at least 5% lower latency and a rechecked control before model work. It is
not promoted, and no original-model quality or PP/TG request was launched.
The candidate's full 2,048-token output equality does not establish its
ragged-token behavior because the performance screen stopped before that
additional fixture. Nine correlated calls per window do not give a
confidence interval. All three component commands and independent strong
closures exited 0; each left KFD empty and the original `.155` lease free.
The .157 was not used.

The active source was restored to the last committed group4 implementation.
The reproducible [experimental patch](../experiments/glm53-direct-f32-group8.patch)
passes `git apply --check` from that state. The negative result directs
attention to the long-context DSA score producer and exact refinement,
which account for almost all measured growth between the two 128K halves
of the saved trace.

[All raw timings and closures](../evidence/glm53-direct-f32-group8-screen-r1/summary.json),
[Release ISA resources](../evidence/glm53-direct-f32-group8-static-r1/isa-release.json),
[local build receipt](../evidence/glm53-direct-f32-group8-static-r1/build-receipt.json),
[256K profile](GLM53-256K-PROFILE.md).
