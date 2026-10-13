<!-- SPDX-License-Identifier: MIT -->
# Gufo kernel skill applied to original-Q2 GLM

The official Gufo [`optimize-kernel` skill](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/.agents/skills/optimize-kernel/SKILL.md)
is present in the independently fetched Gufo source at pin
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. On 2026-10-13 its bytes
matched upstream `main` (SHA256
`95b0bd898e7e103cd520e057c4209b73f0fc6554c6f2458d9868c1e533e6c084`).
The skill is an experiment guide, not a GLM kernel implementation. Gufo has
no GLM model documentation at this pin, so LIE's original-format contracts,
current kernel profile and Kyojin source map remain the model references.

The immediately useful parts, checked against LIE's current code, are:

| Gufo instruction | LIE observation | Next action |
| --- | --- | --- |
| Compare one reached shape and a complete request with identical production weights, prompt and cache state | The Q8 BN256 ABBA used exact physical 16K, C1/chunk2048/TG128/cache0; it lost 2.284% PP despite halving logical repeated weight reads | Keep BN256 OFF. Do not infer a bandwidth win from CTA count or a synthetic `hipMalloc` operator alone. |
| Profile stage totals, launch counts, GPU busy time and wall span separately from model loading | The 467.560-tok/s trace predates the selected 481.909-tok/s four-wave PV build. The first BN256 control command spent about five minutes including cold model readiness, while its timed PP was about 34 seconds | Refresh one selected-bin production profile before assigning current cost to IQ2, Q8 or PV; report readiness separately from PP/TG. |
| Tune real ragged MoE shapes, not only full tiles, and inspect VGPR/LDS and generated ISA | The isolated original-IQ2 6/7/8 live-tile candidate raises VGPR 143→256. The mean 56.9 expert assignments per 2K chunk does not establish its live-tile distribution | Run the already built opt-in histogram once on original 16K input. Its stream synchronization excludes its timing from performance results. Use measured frequencies to choose reached branches, then screen the independent candidate. |
| Reproduce production weight placement in GEMV microbenchmarks | LIE registers original GGUF weights with `hipHostRegisterMapped` in `src/models/glm53/numeric.hip.inc`; its scratch uses `hipMalloc` | Make the next Q8 K4096 decode operator probe read mapped Q8_0 weights and report the full request. Existing group-count and two-row toggles were slower; examine coalescing, scale reuse and dynamic traffic instead of increasing tile size alone. |
| Separate ordinary AR from speculative verification and compare generated-token throughput | LIE's 15.104-tok/s AR and 6.213-tok/s MTP numbers are separate workloads | Use the already built MTP burst trace to locate predictor, verify and correction cost before transferring Gufo's batch/weight-reuse ideas. Keep MTP results out of the AR checkpoint. |

The skill recommends independent numerical qualification. For this roadmap,
the user's instruction takes precedence: numerical differences and token IDs
are recorded as diagnostics, not vetoes on measured PP/TG gains. Valid input,
memory safety, command exit and timer identity remain necessary to interpret a
performance sample. Its advice to keep only winners also applies to phase
scope: a prefill winner can be selected without changing decode, and vice
versa. The BN256 candidate is a measured prefill regression and stays OFF.
