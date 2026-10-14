<!-- SPDX-License-Identifier: MIT -->
# KDA F_A/G_A shared-input trial

Pinned Kyojin prioritizes small KDA input consumers before its large QKV
projection. LIE already owns the original antirez Q8_0 projections and a
paired Qwen dense path. This first-party C17 graph trial pairs `F_A` and
`G_A`, both 4096→128 Q8_0 consumers of the same normalized activation, so
the GPU input quantization runs once. Their separate F32 outputs live in
`GB_LOWRANK` and the retired `GB_Q_RANK` buffer. `F_B` and `G_B` consume
their respective outputs after the pair in the existing FIFO stream. No
weight conversion, Kyojin executor, persistent state, ABI or DECODE path is
changed. This adapts a shared-input opportunity; it is not Kyojin's exact
EXL3 projection implementation.

The C17 batch graph verifies original tensor bindings and the new output
lifetimes; Release and ASan/UBSan layout/graph tests pass. The existing
paired Qwen numerical fixture is already qualified. The model runs below
use the same original GGUF, 16,384 physical IDs, eight 2048-token chunks,
context capacity32,768, cache off, greedy AR and TG128 as the saved parent.
Both new runs preserve **all 128 generated parent IDs**. This does not
establish full-logit or state quality equality.

| Measure | Saved parent r1 | Saved parent r2 | Pair r1 | Pair r2 |
|---|---:|---:|---:|---:|
| Prefill seconds | 66.723714 | 67.175051 | 77.995432 | 67.904016 |
| Prefill tokens/s | 245.550 | 243.900 | 210.064 | 241.282 |
| Q8 input-quantizer calls | see parent trace | 2008 | **1736** | **1736** |
| Q8 input-quantizer seconds | see parent trace | 0.656893 | 0.608030 | 0.608253 |
| Q8 128×128 GEMM seconds, same 1464 calls | see parent trace | 5.612419 | 6.165105 | 5.923699 |
| Decode seconds | 12.577806 | 14.816202 | 23.573180 | 14.326935 |
| Complete job seconds | 84.569306 | 87.558725 | 134.762219 | 93.545329 |

Both candidate runs remove exactly **272 quantizer calls** and about
0.049 seconds of measured Q8 quantization. The unchanged Q8 GEMM kernel is
slower in both new traces, and complete prefill remains below both saved
parent observations. KDA, PV and decode also vary despite unchanged kernels.
The first candidate run is much slower across those unrelated stages; no
outlier is removed or single cause claimed. A second identical run narrows
the gap but still does not show a complete-model gain. This is not promoted.
The active source and rebuilt bench binary are byte-identical to the prior
positive sparse-query checkpoint, SHA256
`498ef547da6f70acb40a4c5742c65da8984243448272081685ba89897df916a6`.
The reapplicable patch, exact candidate binary, frozen source, both compressed
traces, host-test failures/corrections, actual exits and analyses are saved.

Both owner-reserved .155 model windows exit0 and pass independent strong
closure. Original model six-stat identity remains unchanged, owned process
groups retire, KFD is empty and the original lease is free. Four start/final
peer notices per window were attempted, but the MCP loopback transport
failed; no delivery is claimed. No .157, foreign process, service,
dependency, tuning or model conversion action occurred.

The next Kyojin mechanism with more plausible payoff is **fusing the KDA
gate and chunk-local cumulative preparation**. The pinned source reports a
larger local saving for that path than for its small-first reorder. LIE's
original gate arithmetic, recurrent-state continuation and tails must be
checked before any phase-specific port. Kyojin's EXL3 quantizer and MTP
decode remain separate format/state work.

- [Exact machine-readable comparison and closures](../config/glm53-kda-fa-ga-pair-trial.json)
- [Reapplicable C17 graph patch](../experiments/glm53-kda-fa-ga-pair.patch)
- [First model trace](../config/glm53-kda-fa-ga-pair-model16k-attribution.json), [identical repeat](../config/glm53-kda-fa-ga-pair-model16k-r2-attribution.json)
- [Pinned Kyojin KDA path](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/gated_delta_net.py#L1478)
